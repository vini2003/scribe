//! AVX-512 elementwise, normalization, Depthwise Conv1d, and Relative-Position Attention kernels.

use std::arch::x86_64::*;

use crate::pool::CcdPool;

/// Fast vectorized `exp(x)` accurate to ~1e-6 relative error, clamped to avoid underflow/overflow.
///
/// # Safety
/// Caller must run on a CPU supporting `avx512f`.
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn exp_ps_avx512(x: __m512) -> __m512 {
    let min_x = _mm512_set1_ps(-88.0f32);
    let max_x = _mm512_set1_ps(88.0f32);
    let x = _mm512_max_ps(_mm512_min_ps(x, max_x), min_x);

    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm512_set1_ps(0.693_359_4_f32);
    let ln2_lo = _mm512_set1_ps(-2.121_944_4e-4_f32);

    let fx = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, log2e));
    let r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    let r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    let c5 = _mm512_set1_ps(1.987_569_1e-4_f32);
    let c4 = _mm512_set1_ps(1.398_199_9e-3_f32);
    let c3 = _mm512_set1_ps(8.333_452e-3_f32);
    let c2 = _mm512_set1_ps(4.166_579_6e-2_f32);
    let c1 = _mm512_set1_ps(1.666_666_6e-1_f32);
    let c0 = _mm512_set1_ps(5e-1_f32);
    let one = _mm512_set1_ps(1.0f32);

    let mut p = _mm512_fmadd_ps(c5, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, c1);
    p = _mm512_fmadd_ps(p, r, c0);
    let r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, one));

    // Scale by 2^fx via exponent bits
    let k_i32 = _mm512_cvtps_epi32(fx);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(k_i32, _mm512_set1_epi32(127)),
        23,
    ));
    _mm512_mul_ps(p, pow2n)
}

/// Row-wise LayerNorm (`D = 1024`, `D % 16 == 0`): `out = (x - mean) * inv_std * w + b`.
pub fn layer_norm(
    rows: usize,
    dim: usize,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    out: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(dim % 16, 0);
    let x_addr = x.as_ptr() as usize;
    let w_addr = w.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let o_addr = out.as_mut_ptr() as usize;

    let run = |r0: usize, r1: usize| unsafe {
        layer_norm_avx512(
            r0,
            r1,
            dim,
            x_addr as *const f32,
            w_addr as *const f32,
            b_addr as *const f32,
            eps,
            o_addr as *mut f32,
        );
    };

    if rows >= 32 {
        pool.parallel_for(rows, |_, s, e| run(s, e));
    } else {
        run(0, rows);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn layer_norm_avx512(
    r0: usize,
    r1: usize,
    dim: usize,
    x: *const f32,
    w: *const f32,
    b: *const f32,
    eps: f32,
    out: *mut f32,
) {
    let inv_d = 1.0f32 / (dim as f32);
    for r in r0..r1 {
        let xp = x.add(r * dim);
        let op = out.add(r * dim);

        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= dim {
            s0 = _mm512_add_ps(s0, _mm512_loadu_ps(xp.add(i)));
            s1 = _mm512_add_ps(s1, _mm512_loadu_ps(xp.add(i + 16)));
            i += 32;
        }
        while i < dim {
            s0 = _mm512_add_ps(s0, _mm512_loadu_ps(xp.add(i)));
            i += 16;
        }
        let mean = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_d;
        let vmean = _mm512_set1_ps(mean);

        let mut v0 = _mm512_setzero_ps();
        let mut v1 = _mm512_setzero_ps();
        let mut j = 0usize;
        while j + 32 <= dim {
            let d0 = _mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmean);
            let d1 = _mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 16)), vmean);
            v0 = _mm512_fmadd_ps(d0, d0, v0);
            v1 = _mm512_fmadd_ps(d1, d1, v1);
            j += 32;
        }
        while j < dim {
            let d0 = _mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmean);
            v0 = _mm512_fmadd_ps(d0, d0, v0);
            j += 16;
        }
        let var = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1)) * inv_d;
        let vinv = _mm512_set1_ps(1.0f32 / (var + eps).sqrt());

        let mut k = 0usize;
        while k < dim {
            let xv = _mm512_sub_ps(_mm512_loadu_ps(xp.add(k)), vmean);
            let norm = _mm512_mul_ps(xv, vinv);
            let y = _mm512_fmadd_ps(norm, _mm512_loadu_ps(w.add(k)), _mm512_loadu_ps(b.add(k)));
            _mm512_storeu_ps(op.add(k), y);
            k += 16;
        }
    }
}

/// Fused LayerNorm + per-row INT8 quantization (`i8`, `scale`, `row_sum_128`), saving a RAM pass.
pub fn layer_norm_quantize_i8(
    rows: usize,
    dim: usize,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    norm_out: &mut [f32],
    dst_i8: &mut [i8],
    scales: &mut [f32],
    row_sums_128: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(dim % 16, 0);
    let x_addr = x.as_ptr() as usize;
    let w_addr = w.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let n_addr = norm_out.as_mut_ptr() as usize;
    let d_addr = dst_i8.as_mut_ptr() as usize;
    let sc_addr = scales.as_mut_ptr() as usize;
    let rs_addr = row_sums_128.as_mut_ptr() as usize;

    let run = |r0: usize, r1: usize| unsafe {
        layer_norm_q_i8_avx512(
            r0,
            r1,
            dim,
            x_addr as *const f32,
            w_addr as *const f32,
            b_addr as *const f32,
            eps,
            n_addr as *mut f32,
            d_addr as *mut i8,
            sc_addr as *mut f32,
            rs_addr as *mut f32,
        );
    };

    if rows >= 32 {
        pool.parallel_for(rows, |_, s, e| run(s, e));
    } else {
        run(0, rows);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn layer_norm_q_i8_avx512(
    r0: usize,
    r1: usize,
    dim: usize,
    x: *const f32,
    w: *const f32,
    b: *const f32,
    eps: f32,
    norm_out: *mut f32,
    dst_i8: *mut i8,
    scales: *mut f32,
    row_sums_128: *mut f32,
) {
    let inv_d = 1.0f32 / (dim as f32);
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let vmin = _mm512_set1_ps(-127.0f32);
    let vmax = _mm512_set1_ps(127.0f32);

    for r in r0..r1 {
        let xp = x.add(r * dim);
        let np = norm_out.add(r * dim);
        let dp = dst_i8.add(r * dim);

        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= dim {
            s0 = _mm512_add_ps(s0, _mm512_loadu_ps(xp.add(i)));
            s1 = _mm512_add_ps(s1, _mm512_loadu_ps(xp.add(i + 16)));
            i += 32;
        }
        let mean = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_d;
        let vmean = _mm512_set1_ps(mean);

        let mut v0 = _mm512_setzero_ps();
        let mut v1 = _mm512_setzero_ps();
        let mut j = 0usize;
        while j + 32 <= dim {
            let d0 = _mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmean);
            let d1 = _mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 16)), vmean);
            v0 = _mm512_fmadd_ps(d0, d0, v0);
            v1 = _mm512_fmadd_ps(d1, d1, v1);
            j += 32;
        }
        let var = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1)) * inv_d;
        let vinv = _mm512_set1_ps(1.0f32 / (var + eps).sqrt());

        let mut vmax_abs = _mm512_setzero_ps();
        let mut k = 0usize;
        while k < dim {
            let xv = _mm512_sub_ps(_mm512_loadu_ps(xp.add(k)), vmean);
            let y = _mm512_fmadd_ps(
                _mm512_mul_ps(xv, vinv),
                _mm512_loadu_ps(w.add(k)),
                _mm512_loadu_ps(b.add(k)),
            );
            _mm512_storeu_ps(np.add(k), y);
            let ya = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(y), sign_mask));
            vmax_abs = _mm512_max_ps(vmax_abs, ya);
            k += 16;
        }

        let max_abs = _mm512_reduce_max_ps(vmax_abs);
        let scale = (max_abs / 127.0f32).max(1e-12f32);
        let inv_scale = _mm512_set1_ps(1.0f32 / scale);
        *scales.add(r) = scale;

        let mut sum_i32 = _mm512_setzero_si512();
        let mut qk = 0usize;
        while qk < dim {
            let v = _mm512_mul_ps(_mm512_loadu_ps(np.add(qk)), inv_scale);
            let vc = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax);
            let qi = _mm512_cvtps_epi32(vc);
            sum_i32 = _mm512_add_epi32(sum_i32, qi);
            _mm_storeu_si128(dp.add(qk) as *mut __m128i, _mm512_cvtepi32_epi8(qi));
            qk += 16;
        }
        *row_sums_128.add(r) = (_mm512_reduce_add_epi32(sum_i32) as f32) * 128.0f32;
    }
}

/// In-place SiLU (`x * sigmoid(x)`) across `buf`, parallelized over rows of length `dim`.
pub fn silu_inplace(rows: usize, dim: usize, buf: &mut [f32], pool: &CcdPool) {
    debug_assert_eq!(dim % 16, 0);
    let addr = buf.as_mut_ptr() as usize;
    let run = |r0: usize, r1: usize| unsafe { silu_avx512(r0, r1, dim, addr as *mut f32) };
    if rows >= 32 {
        pool.parallel_for(rows, |_, s, e| run(s, e));
    } else {
        run(0, rows);
    }
}

/// Fused SiLU + per-row INT8 quantization (`x -> silu(x) -> i8`), eliminating an extra pass over `[T, 4096]`.
pub fn silu_and_quantize_i8(
    rows: usize,
    dim: usize,
    buf: &mut [f32],
    dst_i8: &mut [i8],
    scales: &mut [f32],
    row_sums_128: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(dim % 16, 0);
    let b_addr = buf.as_mut_ptr() as usize;
    let d_addr = dst_i8.as_mut_ptr() as usize;
    let sc_addr = scales.as_mut_ptr() as usize;
    let rs_addr = row_sums_128.as_mut_ptr() as usize;

    let run = |r0: usize, r1: usize| unsafe {
        silu_q_i8_avx512(
            r0,
            r1,
            dim,
            b_addr as *mut f32,
            d_addr as *mut i8,
            sc_addr as *mut f32,
            rs_addr as *mut f32,
        );
    };
    if rows >= 16 {
        pool.parallel_for(rows, |_, s, e| run(s, e));
    } else {
        run(0, rows);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn silu_avx512(r0: usize, r1: usize, dim: usize, buf: *mut f32) {
    let one = _mm512_set1_ps(1.0f32);
    let neg_one = _mm512_set1_ps(-1.0f32);
    for r in r0..r1 {
        let p = buf.add(r * dim);
        let mut i = 0usize;
        while i < dim {
            let x = _mm512_loadu_ps(p.add(i));
            let emx = exp_ps_avx512(_mm512_mul_ps(x, neg_one));
            let y = _mm512_div_ps(x, _mm512_add_ps(one, emx));
            _mm512_storeu_ps(p.add(i), y);
            i += 16;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn silu_q_i8_avx512(
    r0: usize,
    r1: usize,
    dim: usize,
    buf: *mut f32,
    dst_i8: *mut i8,
    scales: *mut f32,
    row_sums_128: *mut f32,
) {
    let one = _mm512_set1_ps(1.0f32);
    let neg_one = _mm512_set1_ps(-1.0f32);
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let vmin = _mm512_set1_ps(-127.0f32);
    let vmax = _mm512_set1_ps(127.0f32);

    for r in r0..r1 {
        let p = buf.add(r * dim);
        let dp = dst_i8.add(r * dim);

        let mut vmax_abs = _mm512_setzero_ps();
        let mut i = 0usize;
        while i < dim {
            let x = _mm512_loadu_ps(p.add(i));
            let emx = exp_ps_avx512(_mm512_mul_ps(x, neg_one));
            let y = _mm512_div_ps(x, _mm512_add_ps(one, emx));
            _mm512_storeu_ps(p.add(i), y);
            let ya = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(y), sign_mask));
            vmax_abs = _mm512_max_ps(vmax_abs, ya);
            i += 16;
        }

        let max_abs = _mm512_reduce_max_ps(vmax_abs);
        let scale = (max_abs / 127.0f32).max(1e-12f32);
        let inv_scale = _mm512_set1_ps(1.0f32 / scale);
        *scales.add(r) = scale;

        let mut sum_i32 = _mm512_setzero_si512();
        let mut qk = 0usize;
        while qk < dim {
            let v = _mm512_mul_ps(_mm512_loadu_ps(p.add(qk)), inv_scale);
            let vc = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax);
            let qi = _mm512_cvtps_epi32(vc);
            sum_i32 = _mm512_add_epi32(sum_i32, qi);
            _mm_storeu_si128(dp.add(qk) as *mut __m128i, _mm512_cvtepi32_epi8(qi));
            qk += 16;
        }
        *row_sums_128.add(r) = (_mm512_reduce_add_epi32(sum_i32) as f32) * 128.0f32;
    }
}

/// GLU over `[T, 2 * C]` -> `[T, C]`: `out[t, c] = x[t, c] * sigmoid(x[t, c + C])`.
pub fn glu(rows: usize, c: usize, input: &[f32], out: &mut [f32], pool: &CcdPool) {
    debug_assert_eq!(c % 16, 0);
    let in_addr = input.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let run = |r0: usize, r1: usize| unsafe {
        glu_avx512(r0, r1, c, in_addr as *const f32, out_addr as *mut f32)
    };
    if rows >= 32 {
        pool.parallel_for(rows, |_, s, e| run(s, e));
    } else {
        run(0, rows);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn glu_avx512(r0: usize, r1: usize, c: usize, input: *const f32, out: *mut f32) {
    let one = _mm512_set1_ps(1.0f32);
    let neg_one = _mm512_set1_ps(-1.0f32);
    for r in r0..r1 {
        let a = input.add(r * 2 * c);
        let b = a.add(c);
        let dst = out.add(r * c);
        let mut i = 0usize;
        while i < c {
            let va = _mm512_loadu_ps(a.add(i));
            let vb = _mm512_loadu_ps(b.add(i));
            let sig = _mm512_div_ps(
                one,
                _mm512_add_ps(one, exp_ps_avx512(_mm512_mul_ps(vb, neg_one))),
            );
            _mm512_storeu_ps(dst.add(i), _mm512_mul_ps(va, sig));
            i += 16;
        }
    }
}

/// Depthwise 1D convolution (`kernel = 9`, `pad = 4`) + SiLU on row-major `[T, C]` (`C = 1024`).
///
/// Weights `dw_w` are `[C, 9]` (channel-major, so we pre-transpose or load strided? Wait:
/// in `.zen`, `dw.w` is `[1024, 9]`. Let's pass pre-transposed `[9, 1024]` OR transpose once at load!).
pub fn depthwise_conv1d_k9_silu(
    t_len: usize,
    c: usize,
    input: &[f32],
    w_9xc: &[f32],
    bias: &[f32],
    out: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(c % 16, 0);
    debug_assert!(w_9xc.len() >= 9 * c);
    let in_addr = input.as_ptr() as usize;
    let w_addr = w_9xc.as_ptr() as usize;
    let b_addr = bias.as_ptr() as usize;
    let o_addr = out.as_mut_ptr() as usize;

    let run = |t0: usize, t1: usize| unsafe {
        dw_conv1d_k9_silu_avx512(
            t0,
            t1,
            t_len,
            c,
            in_addr as *const f32,
            w_addr as *const f32,
            b_addr as *const f32,
            o_addr as *mut f32,
        );
    };
    if t_len >= 32 {
        pool.parallel_for(t_len, |_, s, e| run(s, e));
    } else {
        run(0, t_len);
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv1d_k9_silu_avx512(
    t0: usize,
    t1: usize,
    t_len: usize,
    c: usize,
    input: *const f32,
    w_9xc: *const f32,
    bias: *const f32,
    out: *mut f32,
) {
    let one = _mm512_set1_ps(1.0f32);
    let neg_one = _mm512_set1_ps(-1.0f32);

    for t in t0..t1 {
        let dst = out.add(t * c);
        let mut ch = 0usize;
        while ch < c {
            let mut acc = _mm512_loadu_ps(bias.add(ch));
            for tap in 0..9usize {
                let src_t = t as isize + (tap as isize) - 4;
                if src_t >= 0 && (src_t as usize) < t_len {
                    let xv = _mm512_loadu_ps(input.add((src_t as usize) * c + ch));
                    let wv = _mm512_loadu_ps(w_9xc.add(tap * c + ch));
                    acc = _mm512_fmadd_ps(xv, wv, acc);
                }
            }
            let emx = exp_ps_avx512(_mm512_mul_ps(acc, neg_one));
            let y = _mm512_div_ps(acc, _mm512_add_ps(one, emx));
            _mm512_storeu_ps(dst.add(ch), y);
            ch += 16;
        }
    }
}

/// Multi-head Relative Position Self-Attention (`n_heads = 8`, `head_dim = 128`, `d_model = 1024`).
///
/// Uses 1-head-per-core L2-cache-resident execution with BF16 `vdpbf16ps` (`4 x 16` tiles)
/// for `(Q + pos_u) K^T + rel_shift((Q + pos_v) P_pos^T)`, vectorized AVX-512 softmax,
/// and 4-query-blocked `Attn @ V`.
#[allow(clippy::too_many_arguments)]
pub fn rel_pos_attention_fast(
    t_len: usize,
    n_heads: usize,
    head_dim: usize,
    max_rel: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    pos_u: &[f32],
    pos_v: &[f32],
    p_pos_bf16_heads: &[u16],
    p_tiles_per_head: usize,
    scratch: &mut [f32], // needs >= n_heads * (t_len_pad16 * 64 + t_len * 128) floats
    out: &mut [f32],
    pool: &CcdPool,
) {
    let d_model = n_heads * head_dim;
    debug_assert_eq!(head_dim, 128);
    let q_addr = q.as_ptr() as usize;
    let k_addr = k.as_ptr() as usize;
    let v_addr = v.as_ptr() as usize;
    let pu_addr = pos_u.as_ptr() as usize;
    let pv_addr = pos_v.as_ptr() as usize;
    let pp_addr = p_pos_bf16_heads.as_ptr() as usize;
    let sc_addr = scratch.as_mut_ptr() as usize;
    let o_addr = out.as_mut_ptr() as usize;

    let t_pad16 = (t_len + 15) & !15;
    // Per head scratch: k_bf16 packed [t_pad16 * 128 u16 = t_pad16 * 64 f32] + v_head [t_len * 128 f32]
    let per_head_f32 = t_pad16 * 64 + t_len * 128;
    debug_assert!(scratch.len() >= n_heads * per_head_f32);

    pool.parallel_for(n_heads, |_, h_start, h_end| unsafe {
        rel_attn_bf16_heads(
            h_start,
            h_end,
            t_len,
            t_pad16,
            d_model,
            max_rel,
            p_tiles_per_head,
            per_head_f32,
            q_addr as *const f32,
            k_addr as *const f32,
            v_addr as *const f32,
            pu_addr as *const f32,
            pv_addr as *const f32,
            pp_addr as *const u16,
            sc_addr as *mut f32,
            o_addr as *mut f32,
        );
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
unsafe fn f32_to_bf16_128(src: *const f32, dst: *mut u16) {
    let bias_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut i = 0usize;
    while i < 128 {
        let v = _mm512_loadu_si512(src.add(i) as *const __m512i);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(v, 16), one);
        let rb = _mm512_add_epi32(bias_base, lsb);
        let rounded = _mm512_srli_epi32(_mm512_add_epi32(v, rb), 16);
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm512_cvtepi32_epi16(rounded));
        i += 16;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[allow(clippy::too_many_arguments)]
unsafe fn rel_attn_bf16_heads(
    h_start: usize,
    h_end: usize,
    t_len: usize,
    t_pad16: usize,
    d_model: usize,
    max_rel: usize,
    p_tiles_per_head: usize,
    per_head_f32: usize,
    q_ptr: *const f32,
    k_ptr: *const f32,
    v_ptr: *const f32,
    pu_ptr: *const f32,
    pv_ptr: *const f32,
    pp_ptr: *const u16,
    sc_ptr: *mut f32,
    out_ptr: *mut f32,
) {
    const HEAD_DIM: usize = 128;
    let inv_sqrt_d = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let v_inv_sqrt = _mm512_set1_ps(inv_sqrt_d);
    let bias_base = _mm512_set1_epi32(0x7FFF);
    let one_i32 = _mm512_set1_epi32(1);

    let k_tiles = t_pad16 / 16;
    let mut qu_bf16 = [0u16; 4 * 128];
    let mut qv_bf16 = [0u16; 4 * 128];

    let max_scores_stride = t_pad16.max(64);
    let mut scores_buf = vec![0.0f32; 4 * max_scores_stride];
    let pos_stride = max_scores_stride + 32;
    let mut pos_buf = vec![0.0f32; 4 * pos_stride];

    for h in h_start..h_end {
        let h_off = h * HEAD_DIM;
        let head_sc = sc_ptr.add(h * per_head_f32);
        let k_packed = head_sc as *mut u16; // [k_tiles, 64, 16, 2] u16
        let v_head = head_sc.add(t_pad16 * 64); // [t_len, 128] f32

        // Pack K_h into [k_tiles, 64, 16, 2] BF16 and copy V_h contiguously [t_len, 128]
        let k_tile_stride = 64 * 16 * 2; // 2048 u16
        std::ptr::write_bytes(k_packed, 0, k_tiles * k_tile_stride);

        let mut tmp_k = [0u16; 128];
        for t in 0..t_len {
            let kt = k_ptr.add(t * d_model + h_off);
            f32_to_bf16_128(kt, tmp_k.as_mut_ptr());
            let tile = t / 16;
            let row16 = t % 16;
            let dst_tile = k_packed.add(tile * k_tile_stride);
            for kp in 0..64 {
                *dst_tile.add(kp * 32 + row16 * 2) = tmp_k[kp * 2];
                *dst_tile.add(kp * 32 + row16 * 2 + 1) = tmp_k[kp * 2 + 1];
            }

            let vr = v_ptr.add(t * d_model + h_off);
            let vd = v_head.add(t * 128);
            let mut c = 0usize;
            while c < 128 {
                _mm512_storeu_ps(vd.add(c), _mm512_loadu_ps(vr.add(c)));
                c += 16;
            }
        }

        let p_head = pp_ptr.add(h * p_tiles_per_head * k_tile_stride);
        let pu = pu_ptr.add(h_off);
        let pv = pv_ptr.add(h_off);

        let mut q0 = 0usize;
        while q0 < t_len {
            let q_cnt = (t_len - q0).min(4);
            // Prepare qu_bf16[0..q_cnt] and qv_bf16[0..q_cnt]
            for r in 0..q_cnt {
                let qr = q_ptr.add((q0 + r) * d_model + h_off);
                let qu_dst = qu_bf16.as_mut_ptr().add(r * 128);
                let qv_dst = qv_bf16.as_mut_ptr().add(r * 128);
                let mut i = 0usize;
                while i < 128 {
                    let qv_raw = _mm512_loadu_ps(qr.add(i));
                    let vu = _mm512_add_ps(qv_raw, _mm512_loadu_ps(pu.add(i)));
                    let vv = _mm512_add_ps(qv_raw, _mm512_loadu_ps(pv.add(i)));

                    let ui = _mm512_castps_si512(vu);
                    let u_rb = _mm512_add_epi32(
                        bias_base,
                        _mm512_and_si512(_mm512_srli_epi32(ui, 16), one_i32),
                    );
                    let u_bf =
                        _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(ui, u_rb), 16));
                    _mm256_storeu_si256(qu_dst.add(i) as *mut __m256i, u_bf);

                    let vi = _mm512_castps_si512(vv);
                    let v_rb = _mm512_add_epi32(
                        bias_base,
                        _mm512_and_si512(_mm512_srli_epi32(vi, 16), one_i32),
                    );
                    let v_bf =
                        _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(vi, v_rb), 16));
                    _mm256_storeu_si256(qv_dst.add(i) as *mut __m256i, v_bf);
                    i += 16;
                }
            }

            // 1) Q_u @ K_h^T -> scores_buf[r, 0..t_pad16]
            for kt in 0..k_tiles {
                let b_ptr = k_packed.add(kt * k_tile_stride) as *const __m512i;
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let qp0 = qu_bf16.as_ptr() as *const i32;
                let qp1 = qu_bf16.as_ptr().add(128) as *const i32;
                let qp2 = qu_bf16.as_ptr().add(256) as *const i32;
                let qp3 = qu_bf16.as_ptr().add(384) as *const i32;
                for kp in 0..64 {
                    let bv: __m512bh = std::mem::transmute(_mm512_loadu_si512(b_ptr.add(kp)));
                    a0 = _mm512_dpbf16_ps(
                        a0,
                        bv,
                        std::mem::transmute(_mm512_set1_epi32(*qp0.add(kp))),
                    );
                    if q_cnt > 1 {
                        a1 = _mm512_dpbf16_ps(
                            a1,
                            bv,
                            std::mem::transmute(_mm512_set1_epi32(*qp1.add(kp))),
                        );
                    }
                    if q_cnt > 2 {
                        a2 = _mm512_dpbf16_ps(
                            a2,
                            bv,
                            std::mem::transmute(_mm512_set1_epi32(*qp2.add(kp))),
                        );
                    }
                    if q_cnt > 3 {
                        a3 = _mm512_dpbf16_ps(
                            a3,
                            bv,
                            std::mem::transmute(_mm512_set1_epi32(*qp3.add(kp))),
                        );
                    }
                }
                let col = kt * 16;
                _mm512_storeu_ps(scores_buf.as_mut_ptr().add(col), a0);
                if q_cnt > 1 {
                    _mm512_storeu_ps(scores_buf.as_mut_ptr().add(max_scores_stride + col), a1);
                }
                if q_cnt > 2 {
                    _mm512_storeu_ps(scores_buf.as_mut_ptr().add(2 * max_scores_stride + col), a2);
                }
                if q_cnt > 3 {
                    _mm512_storeu_ps(scores_buf.as_mut_ptr().add(3 * max_scores_stride + col), a3);
                }
            }

            // 2) Q_v @ P_h^T over overlapping relative-position tiles
            let q_last = q0 + q_cnt - 1;
            let p_min = max_rel - q_last;
            let p_max = max_rel + (t_len - 1) - q0;
            let pt_start = p_min / 16;
            let pt_end = p_max / 16 + 1;
            let p_base = pt_start * 16;

            for pt in pt_start..pt_end {
                let b_ptr = p_head.add(pt * k_tile_stride) as *const __m512i;
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let qp0 = qv_bf16.as_ptr() as *const i32;
                let qp1 = qv_bf16.as_ptr().add(128) as *const i32;
                let qp2 = qv_bf16.as_ptr().add(256) as *const i32;
                let qp3 = qv_bf16.as_ptr().add(384) as *const i32;
                for kp in 0..64 {
                    let bv: __m512bh = std::mem::transmute(_mm512_loadu_si512(b_ptr.add(kp)));
                    a0 = _mm512_dpbf16_ps(
                        a0,
                        bv,
                        std::mem::transmute(_mm512_set1_epi32(*qp0.add(kp))),
                    );
                    if q_cnt > 1 {
                        a1 = _mm512_dpbf16_ps(
                            a1,
                            bv,
                            std::mem::transmute(_mm512_set1_epi32(*qp1.add(kp))),
                        );
                    }
                    if q_cnt > 2 {
                        a2 = _mm512_dpbf16_ps(
                            a2,
                            bv,
                            std::mem::transmute(_mm512_set1_epi32(*qp2.add(kp))),
                        );
                    }
                    if q_cnt > 3 {
                        a3 = _mm512_dpbf16_ps(
                            a3,
                            bv,
                            std::mem::transmute(_mm512_set1_epi32(*qp3.add(kp))),
                        );
                    }
                }
                let col = (pt - pt_start) * 16;
                _mm512_storeu_ps(pos_buf.as_mut_ptr().add(col), a0);
                if q_cnt > 1 {
                    _mm512_storeu_ps(pos_buf.as_mut_ptr().add(pos_stride + col), a1);
                }
                if q_cnt > 2 {
                    _mm512_storeu_ps(pos_buf.as_mut_ptr().add(2 * pos_stride + col), a2);
                }
                if q_cnt > 3 {
                    _mm512_storeu_ps(pos_buf.as_mut_ptr().add(3 * pos_stride + col), a3);
                }
            }

            // 3) Combine (S_qk + S_pos) * inv_sqrt_d and Softmax per query
            for r in 0..q_cnt {
                let sp = scores_buf.as_mut_ptr().add(r * max_scores_stride);
                let p_off = (max_rel - (q0 + r)) - p_base;
                let pp = pos_buf.as_ptr().add(r * pos_stride + p_off);

                let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
                let mut k_i = 0usize;
                while k_i + 16 <= t_len {
                    let s = _mm512_mul_ps(
                        _mm512_add_ps(_mm512_loadu_ps(sp.add(k_i)), _mm512_loadu_ps(pp.add(k_i))),
                        v_inv_sqrt,
                    );
                    _mm512_storeu_ps(sp.add(k_i), s);
                    vmax = _mm512_max_ps(vmax, s);
                    k_i += 16;
                }
                let mut max_s = _mm512_reduce_max_ps(vmax);
                while k_i < t_len {
                    let s = (*sp.add(k_i) + *pp.add(k_i)) * inv_sqrt_d;
                    *sp.add(k_i) = s;
                    if s > max_s {
                        max_s = s;
                    }
                    k_i += 1;
                }

                let vmax_s = _mm512_set1_ps(max_s);
                let mut vsum = _mm512_setzero_ps();
                let mut e_i = 0usize;
                while e_i + 16 <= t_len {
                    let e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sp.add(e_i)), vmax_s));
                    _mm512_storeu_ps(sp.add(e_i), e);
                    vsum = _mm512_add_ps(vsum, e);
                    e_i += 16;
                }
                let mut sum_exp = _mm512_reduce_add_ps(vsum);
                while e_i < t_len {
                    let e = (*sp.add(e_i) - max_s).exp();
                    *sp.add(e_i) = e;
                    sum_exp += e;
                    e_i += 1;
                }

                let inv_sum = 1.0f32 / sum_exp;
                let vinv = _mm512_set1_ps(inv_sum);
                let mut n_i = 0usize;
                while n_i + 16 <= t_len {
                    _mm512_storeu_ps(
                        sp.add(n_i),
                        _mm512_mul_ps(_mm512_loadu_ps(sp.add(n_i)), vinv),
                    );
                    n_i += 16;
                }
                while n_i < t_len {
                    *sp.add(n_i) *= inv_sum;
                    n_i += 1;
                }
            }

            // 4) Attn @ V_h: load each V_h[k] ONCE into 8 ZMMs (two 64-dim halves) to feed q_cnt queries!
            for half in 0..2 {
                let c_off = half * 64;
                let mut o0 = [_mm512_setzero_ps(); 4];
                let mut o1 = [_mm512_setzero_ps(); 4];
                let mut o2 = [_mm512_setzero_ps(); 4];
                let mut o3 = [_mm512_setzero_ps(); 4];

                let sp0 = scores_buf.as_ptr();
                let sp1 = sp0.add(max_scores_stride);
                let sp2 = sp0.add(2 * max_scores_stride);
                let sp3 = sp0.add(3 * max_scores_stride);

                for k_i in 0..t_len {
                    let vr = v_head.add(k_i * 128 + c_off);
                    let v0 = _mm512_loadu_ps(vr);
                    let v1 = _mm512_loadu_ps(vr.add(16));
                    let v2 = _mm512_loadu_ps(vr.add(32));
                    let v3 = _mm512_loadu_ps(vr.add(48));

                    let w0 = _mm512_set1_ps(*sp0.add(k_i));
                    o0[0] = _mm512_fmadd_ps(w0, v0, o0[0]);
                    o0[1] = _mm512_fmadd_ps(w0, v1, o0[1]);
                    o0[2] = _mm512_fmadd_ps(w0, v2, o0[2]);
                    o0[3] = _mm512_fmadd_ps(w0, v3, o0[3]);

                    if q_cnt > 1 {
                        let w1 = _mm512_set1_ps(*sp1.add(k_i));
                        o1[0] = _mm512_fmadd_ps(w1, v0, o1[0]);
                        o1[1] = _mm512_fmadd_ps(w1, v1, o1[1]);
                        o1[2] = _mm512_fmadd_ps(w1, v2, o1[2]);
                        o1[3] = _mm512_fmadd_ps(w1, v3, o1[3]);
                    }
                    if q_cnt > 2 {
                        let w2 = _mm512_set1_ps(*sp2.add(k_i));
                        o2[0] = _mm512_fmadd_ps(w2, v0, o2[0]);
                        o2[1] = _mm512_fmadd_ps(w2, v1, o2[1]);
                        o2[2] = _mm512_fmadd_ps(w2, v2, o2[2]);
                        o2[3] = _mm512_fmadd_ps(w2, v3, o2[3]);
                    }
                    if q_cnt > 3 {
                        let w3 = _mm512_set1_ps(*sp3.add(k_i));
                        o3[0] = _mm512_fmadd_ps(w3, v0, o3[0]);
                        o3[1] = _mm512_fmadd_ps(w3, v1, o3[1]);
                        o3[2] = _mm512_fmadd_ps(w3, v2, o3[2]);
                        o3[3] = _mm512_fmadd_ps(w3, v3, o3[3]);
                    }
                }

                let dst0 = out_ptr.add(q0 * d_model + h_off + c_off);
                for g in 0..4 {
                    _mm512_storeu_ps(dst0.add(g * 16), o0[g]);
                }
                if q_cnt > 1 {
                    let dst1 = out_ptr.add((q0 + 1) * d_model + h_off + c_off);
                    for g in 0..4 {
                        _mm512_storeu_ps(dst1.add(g * 16), o1[g]);
                    }
                }
                if q_cnt > 2 {
                    let dst2 = out_ptr.add((q0 + 2) * d_model + h_off + c_off);
                    for g in 0..4 {
                        _mm512_storeu_ps(dst2.add(g * 16), o2[g]);
                    }
                }
                if q_cnt > 3 {
                    let dst3 = out_ptr.add((q0 + 3) * d_model + h_off + c_off);
                    for g in 0..4 {
                        _mm512_storeu_ps(dst3.add(g * 16), o3[g]);
                    }
                }
            }

            q0 += q_cnt;
        }
    }
}

/// Multi-head Relative Position Self-Attention (`n_heads = 8`, `head_dim = 128`, `d_model = 1024`).
///
/// Computes `softmax(( (Q + pos_u) K^T + rel_shift((Q + pos_v) P_pos^T) ) / sqrt(128)) V`
/// in AVX-512 with zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn rel_pos_attention(
    t_len: usize,
    n_heads: usize,
    head_dim: usize,
    max_rel: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    pos_u: &[f32],
    pos_v: &[f32],
    p_pos: &[f32],
    out: &mut [f32],
    pool: &CcdPool,
) {
    let d_model = n_heads * head_dim;
    debug_assert_eq!(head_dim, 128);
    let q_addr = q.as_ptr() as usize;
    let k_addr = k.as_ptr() as usize;
    let v_addr = v.as_ptr() as usize;
    let pu_addr = pos_u.as_ptr() as usize;
    let pv_addr = pos_v.as_ptr() as usize;
    let pp_addr = p_pos.as_ptr() as usize;
    let o_addr = out.as_mut_ptr() as usize;

    let total_jobs = n_heads * t_len;
    pool.parallel_for(total_jobs, |_, j_start, j_end| unsafe {
        rel_attn_worker(
            j_start,
            j_end,
            t_len,
            n_heads,
            d_model,
            max_rel,
            q_addr as *const f32,
            k_addr as *const f32,
            v_addr as *const f32,
            pu_addr as *const f32,
            pv_addr as *const f32,
            pp_addr as *const f32,
            o_addr as *mut f32,
        );
    });
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn rel_attn_worker(
    j_start: usize,
    j_end: usize,
    t_len: usize,
    _n_heads: usize,
    d_model: usize,
    max_rel: usize,
    q_ptr: *const f32,
    k_ptr: *const f32,
    v_ptr: *const f32,
    pu_ptr: *const f32,
    pv_ptr: *const f32,
    pp_ptr: *const f32,
    out_ptr: *mut f32,
) {
    const HEAD_DIM: usize = 128;
    let inv_sqrt_d = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let max_rel_i = max_rel as isize;
    let max_p_idx = (2 * max_rel) as isize;

    // Fast path stack buffer up to T=2048 (~163s chunk); dynamically sized fallback if larger.
    let mut stack_scores = [0.0f32; 2048];
    let mut heap_scores = Vec::new();
    let scores: &mut [f32] = if t_len <= 2048 {
        &mut stack_scores[..t_len]
    } else {
        heap_scores.resize(t_len, 0.0f32);
        &mut heap_scores[..]
    };

    for job in j_start..j_end {
        let h = job / t_len;
        let q_idx = job % t_len;
        let h_off = h * HEAD_DIM;

        let q_row = q_ptr.add(q_idx * d_model + h_off);
        let pu = pu_ptr.add(h_off);
        let pv = pv_ptr.add(h_off);

        // Load q_u = q + pos_u and q_v = q + pos_v into 8 ZMM registers each.
        let qu0 = _mm512_add_ps(_mm512_loadu_ps(q_row), _mm512_loadu_ps(pu));
        let qu1 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(16)), _mm512_loadu_ps(pu.add(16)));
        let qu2 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(32)), _mm512_loadu_ps(pu.add(32)));
        let qu3 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(48)), _mm512_loadu_ps(pu.add(48)));
        let qu4 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(64)), _mm512_loadu_ps(pu.add(64)));
        let qu5 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(80)), _mm512_loadu_ps(pu.add(80)));
        let qu6 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(96)), _mm512_loadu_ps(pu.add(96)));
        let qu7 = _mm512_add_ps(
            _mm512_loadu_ps(q_row.add(112)),
            _mm512_loadu_ps(pu.add(112)),
        );

        let qv0 = _mm512_add_ps(_mm512_loadu_ps(q_row), _mm512_loadu_ps(pv));
        let qv1 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(16)), _mm512_loadu_ps(pv.add(16)));
        let qv2 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(32)), _mm512_loadu_ps(pv.add(32)));
        let qv3 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(48)), _mm512_loadu_ps(pv.add(48)));
        let qv4 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(64)), _mm512_loadu_ps(pv.add(64)));
        let qv5 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(80)), _mm512_loadu_ps(pv.add(80)));
        let qv6 = _mm512_add_ps(_mm512_loadu_ps(q_row.add(96)), _mm512_loadu_ps(pv.add(96)));
        let qv7 = _mm512_add_ps(
            _mm512_loadu_ps(q_row.add(112)),
            _mm512_loadu_ps(pv.add(112)),
        );

        let mut max_s = f32::NEG_INFINITY;
        for k_idx in 0..t_len {
            let kr = k_ptr.add(k_idx * d_model + h_off);
            let p_idx =
                (max_rel_i + (k_idx as isize - q_idx as isize)).clamp(0, max_p_idx) as usize;
            let pr = pp_ptr.add(p_idx * d_model + h_off);

            let mut a0 = _mm512_mul_ps(qu0, _mm512_loadu_ps(kr));
            let mut a1 = _mm512_mul_ps(qu1, _mm512_loadu_ps(kr.add(16)));
            let mut a2 = _mm512_mul_ps(qu2, _mm512_loadu_ps(kr.add(32)));
            let mut a3 = _mm512_mul_ps(qu3, _mm512_loadu_ps(kr.add(48)));
            a0 = _mm512_fmadd_ps(qu4, _mm512_loadu_ps(kr.add(64)), a0);
            a1 = _mm512_fmadd_ps(qu5, _mm512_loadu_ps(kr.add(80)), a1);
            a2 = _mm512_fmadd_ps(qu6, _mm512_loadu_ps(kr.add(96)), a2);
            a3 = _mm512_fmadd_ps(qu7, _mm512_loadu_ps(kr.add(112)), a3);

            a0 = _mm512_fmadd_ps(qv0, _mm512_loadu_ps(pr), a0);
            a1 = _mm512_fmadd_ps(qv1, _mm512_loadu_ps(pr.add(16)), a1);
            a2 = _mm512_fmadd_ps(qv2, _mm512_loadu_ps(pr.add(32)), a2);
            a3 = _mm512_fmadd_ps(qv3, _mm512_loadu_ps(pr.add(48)), a3);
            a0 = _mm512_fmadd_ps(qv4, _mm512_loadu_ps(pr.add(64)), a0);
            a1 = _mm512_fmadd_ps(qv5, _mm512_loadu_ps(pr.add(80)), a1);
            a2 = _mm512_fmadd_ps(qv6, _mm512_loadu_ps(pr.add(96)), a2);
            a3 = _mm512_fmadd_ps(qv7, _mm512_loadu_ps(pr.add(112)), a3);

            let sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            let s = _mm512_reduce_add_ps(sum) * inv_sqrt_d;
            *scores.get_unchecked_mut(k_idx) = s;
            if s > max_s {
                max_s = s;
            }
        }

        // Vectorized softmax over scores[0..t_len]
        let vmax = _mm512_set1_ps(max_s);
        let mut vsum = _mm512_setzero_ps();
        let sp = scores.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= t_len {
            let e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sp.add(i)), vmax));
            _mm512_storeu_ps(sp.add(i), e);
            vsum = _mm512_add_ps(vsum, e);
            i += 16;
        }
        let mut sum_exp = _mm512_reduce_add_ps(vsum);
        while i < t_len {
            let e = (*sp.add(i) - max_s).exp();
            *sp.add(i) = e;
            sum_exp += e;
            i += 1;
        }
        let inv_sum = 1.0f32 / sum_exp;
        let vinv = _mm512_set1_ps(inv_sum);
        let mut j = 0usize;
        while j + 16 <= t_len {
            _mm512_storeu_ps(sp.add(j), _mm512_mul_ps(_mm512_loadu_ps(sp.add(j)), vinv));
            j += 16;
        }
        while j < t_len {
            *sp.add(j) *= inv_sum;
            j += 1;
        }

        // Weighted sum of V[0..t_len, h] in 8 ZMM accumulators
        let mut o0 = _mm512_setzero_ps();
        let mut o1 = _mm512_setzero_ps();
        let mut o2 = _mm512_setzero_ps();
        let mut o3 = _mm512_setzero_ps();
        let mut o4 = _mm512_setzero_ps();
        let mut o5 = _mm512_setzero_ps();
        let mut o6 = _mm512_setzero_ps();
        let mut o7 = _mm512_setzero_ps();

        for k_idx in 0..t_len {
            let w = _mm512_set1_ps(*sp.add(k_idx));
            let vr = v_ptr.add(k_idx * d_model + h_off);
            o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr), o0);
            o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(16)), o1);
            o2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(32)), o2);
            o3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(48)), o3);
            o4 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(64)), o4);
            o5 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(80)), o5);
            o6 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(96)), o6);
            o7 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vr.add(112)), o7);
        }

        let dst = out_ptr.add(q_idx * d_model + h_off);
        _mm512_storeu_ps(dst, o0);
        _mm512_storeu_ps(dst.add(16), o1);
        _mm512_storeu_ps(dst.add(32), o2);
        _mm512_storeu_ps(dst.add(48), o3);
        _mm512_storeu_ps(dst.add(64), o4);
        _mm512_storeu_ps(dst.add(80), o5);
        _mm512_storeu_ps(dst.add(96), o6);
        _mm512_storeu_ps(dst.add(112), o7);
    }
}
