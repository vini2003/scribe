//! Cache-blocked AVX-512 VNNI INT8 GEMM (`vpdpbusd`) over `[N/64, K/4, 64, 4]` packed weights.
//!
//! Weights are stored offline as `u8 = w_i8 + 128`, activations as per-row quantized `i8`.
//! Using `vpdpbusd(acc, b_u8, a_i8)` accumulates `(w_i8 + 128) * a_i8`, which is corrected
//! in the epilogue by subtracting `128.0 * sum_k(a_i8[row, k])`.

use std::arch::x86_64::*;

use crate::pool::CcdPool;

const NR: usize = 64;
const KC: usize = 512; // 512 * 64 = 32 KB -> stays inside Zen 5 48 KB L1D

/// Quantizes `M` rows of length `K` (`K % 16 == 0`) from `f32` into `i8`,
/// producing per-row `scales[M]` and `row_sums_128[M] = 128.0 * sum_k(q[m, k])`.
pub fn quantize_rows_i8(
    m: usize,
    k: usize,
    src: &[f32],
    dst_i8: &mut [i8],
    scales: &mut [f32],
    row_sums_128: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(k % 16, 0);
    debug_assert!(src.len() >= m * k);
    debug_assert!(dst_i8.len() >= m * k);

    let s_addr = src.as_ptr() as usize;
    let d_addr = dst_i8.as_mut_ptr() as usize;
    let sc_addr = scales.as_mut_ptr() as usize;
    let rs_addr = row_sums_128.as_mut_ptr() as usize;

    let run = |r0: usize, r1: usize| unsafe {
        quantize_rows_i8_avx512(
            r0,
            r1,
            k,
            s_addr as *const f32,
            d_addr as *mut i8,
            sc_addr as *mut f32,
            rs_addr as *mut f32,
        );
    };

    if m >= 32 {
        pool.parallel_for(m, |_, s, e| run(s, e));
    } else {
        run(0, m);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_rows_i8_avx512(
    r0: usize,
    r1: usize,
    k: usize,
    src: *const f32,
    dst: *mut i8,
    scales: *mut f32,
    row_sums_128: *mut f32,
) {
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let vmin = _mm512_set1_ps(-127.0f32);
    let vmax = _mm512_set1_ps(127.0f32);

    for r in r0..r1 {
        let sp = src.add(r * k);
        let dp = dst.add(r * k);

        let mut vmax_abs = _mm512_setzero_ps();
        let mut i = 0usize;
        while i < k {
            let v = _mm512_loadu_ps(sp.add(i));
            let va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
            vmax_abs = _mm512_max_ps(vmax_abs, va);
            i += 16;
        }
        let max_abs = _mm512_reduce_max_ps(vmax_abs);
        let scale = (max_abs / 127.0f32).max(1e-12f32);
        let inv_scale = _mm512_set1_ps(1.0f32 / scale);
        *scales.add(r) = scale;

        let mut sum_i32 = _mm512_setzero_si512();
        let mut j = 0usize;
        while j < k {
            let v = _mm512_mul_ps(_mm512_loadu_ps(sp.add(j)), inv_scale);
            let vc = _mm512_min_ps(_mm512_max_ps(v, vmin), vmax);
            let qi = _mm512_cvtps_epi32(vc);
            sum_i32 = _mm512_add_epi32(sum_i32, qi);
            let q8 = _mm512_cvtepi32_epi8(qi);
            _mm_storeu_si128(dp.add(j) as *mut __m128i, q8);
            j += 16;
        }
        let tot = _mm512_reduce_add_epi32(sum_i32);
        *row_sums_128.add(r) = (tot as f32) * 128.0f32;
    }
}

/// Computes `out[M, N] = (A_i8 * B_u8^T - row_sum_128) * (a_scale * w_scale) + opt_bias`
/// (or adds `alpha * result` onto `residual`).
///
/// `b_packed` must be laid out as `[N / 64, K / 4, 64, 4]`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_vnni(
    m: usize,
    k: usize,
    n: usize,
    a_i8: &[i8],
    a_scales: &[f32],
    a_row_sums_128: &[f32],
    b_packed: &[u8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    residual_scale: Option<(&[f32], f32)>,
    out: &mut [f32],
    pool: &CcdPool,
) {
    gemm_vnni_impl(
        m,
        k,
        n,
        a_i8,
        a_scales,
        a_row_sums_128,
        b_packed,
        w_scales,
        bias,
        residual_scale,
        false,
        out,
        pool,
    );
}

/// Same as `gemm_vnni`, fusing `max(0, x)` ReLU into the f32 store epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemm_vnni_relu(
    m: usize,
    k: usize,
    n: usize,
    a_i8: &[i8],
    a_scales: &[f32],
    a_row_sums_128: &[f32],
    b_packed: &[u8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    residual_scale: Option<(&[f32], f32)>,
    out: &mut [f32],
    pool: &CcdPool,
) {
    gemm_vnni_impl(
        m,
        k,
        n,
        a_i8,
        a_scales,
        a_row_sums_128,
        b_packed,
        w_scales,
        bias,
        residual_scale,
        true,
        out,
        pool,
    );
}

/// Computes `Q`, `K`, and `V` projections from shared `A_i8` in one `CcdPool` dispatch,
/// eliminating 2 out of 3 thread-pool barriers per attention layer.
#[allow(clippy::too_many_arguments)]
pub fn gemm_vnni_qkv(
    m: usize,
    k: usize,
    n: usize,
    a_i8: &[i8],
    a_scales: &[f32],
    a_row_sums_128: &[f32],
    wq_packed: &[u8],
    wq_scales: &[f32],
    wk_packed: &[u8],
    wk_scales: &[f32],
    wv_packed: &[u8],
    wv_scales: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(n % NR, 0);
    debug_assert_eq!(k % 4, 0);
    let n_tiles = n / NR;
    let a_addr = a_i8.as_ptr() as usize;
    let as_addr = a_scales.as_ptr() as usize;
    let ar_addr = a_row_sums_128.as_ptr() as usize;
    let bq_addr = wq_packed.as_ptr() as usize;
    let wsq_addr = wq_scales.as_ptr() as usize;
    let bk_addr = wk_packed.as_ptr() as usize;
    let wsk_addr = wk_scales.as_ptr() as usize;
    let bv_addr = wv_packed.as_ptr() as usize;
    let wsv_addr = wv_scales.as_ptr() as usize;
    let q_addr = q_out.as_mut_ptr() as usize;
    let k_addr = k_out.as_mut_ptr() as usize;
    let v_addr = v_out.as_mut_ptr() as usize;

    pool.parallel_for(3 * n_tiles, |_, t0, t1| unsafe {
        for gnt in t0..t1 {
            let (b_addr, ws_addr, out_addr, nt) = if gnt < n_tiles {
                (bq_addr, wsq_addr, q_addr, gnt)
            } else if gnt < 2 * n_tiles {
                (bk_addr, wsk_addr, k_addr, gnt - n_tiles)
            } else {
                (bv_addr, wsv_addr, v_addr, gnt - 2 * n_tiles)
            };
            run_vnni_tiles::<false>(
                k,
                n,
                0,
                m,
                nt,
                nt + 1,
                a_addr,
                as_addr,
                ar_addr,
                b_addr,
                ws_addr,
                0,
                0,
                0.0,
                out_addr,
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn gemm_vnni_impl(
    m: usize,
    k: usize,
    n: usize,
    a_i8: &[i8],
    a_scales: &[f32],
    a_row_sums_128: &[f32],
    b_packed: &[u8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    residual_scale: Option<(&[f32], f32)>,
    apply_relu: bool,
    out: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(n % NR, 0);
    debug_assert_eq!(k % 4, 0);
    debug_assert!(a_i8.len() >= m * k);
    debug_assert!(b_packed.len() >= n * k);
    debug_assert!(out.len() >= m * n);

    let n_tiles = n / NR;
    let a_addr = a_i8.as_ptr() as usize;
    let as_addr = a_scales.as_ptr() as usize;
    let ar_addr = a_row_sums_128.as_ptr() as usize;
    let b_addr = b_packed.as_ptr() as usize;
    let ws_addr = w_scales.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let bias_addr = bias.map(|b| b.as_ptr() as usize).unwrap_or(0);
    let (res_addr, res_alpha) = match residual_scale {
        Some((r, alpha)) => (r.as_ptr() as usize, alpha),
        None => (0usize, 0.0f32),
    };

    let m_blocks = m.div_ceil(6);
    if n_tiles >= pool.num_threads() * 2 || m_blocks == 1 {
        pool.parallel_for(n_tiles, |_, nt_start, nt_end| unsafe {
            if apply_relu {
                run_vnni_tiles::<true>(
                    k, n, 0, m, nt_start, nt_end, a_addr, as_addr, ar_addr, b_addr, ws_addr,
                    bias_addr, res_addr, res_alpha, out_addr,
                );
            } else {
                run_vnni_tiles::<false>(
                    k, n, 0, m, nt_start, nt_end, a_addr, as_addr, ar_addr, b_addr, ws_addr,
                    bias_addr, res_addr, res_alpha, out_addr,
                );
            }
        });
    } else {
        let total_jobs = m_blocks * n_tiles;
        pool.parallel_for(total_jobs, |_, j_start, j_end| unsafe {
            for job in j_start..j_end {
                let mb = job / n_tiles;
                let nt = job % n_tiles;
                let m0 = mb * 6;
                let m1 = (m0 + 6).min(m);
                if apply_relu {
                    run_vnni_tiles::<true>(
                        k,
                        n,
                        m0,
                        m1,
                        nt,
                        nt + 1,
                        a_addr,
                        as_addr,
                        ar_addr,
                        b_addr,
                        ws_addr,
                        bias_addr,
                        res_addr,
                        res_alpha,
                        out_addr,
                    );
                } else {
                    run_vnni_tiles::<false>(
                        k,
                        n,
                        m0,
                        m1,
                        nt,
                        nt + 1,
                        a_addr,
                        as_addr,
                        ar_addr,
                        b_addr,
                        ws_addr,
                        bias_addr,
                        res_addr,
                        res_alpha,
                        out_addr,
                    );
                }
            }
        });
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_vnni_tiles<const APPLY_RELU: bool>(
    k: usize,
    n: usize,
    m_start: usize,
    m_end: usize,
    nt_start: usize,
    nt_end: usize,
    a_addr: usize,
    as_addr: usize,
    ar_addr: usize,
    b_addr: usize,
    ws_addr: usize,
    bias_addr: usize,
    res_addr: usize,
    res_alpha: f32,
    out_addr: usize,
) {
    let a_ptr = a_addr as *const i8;
    let as_ptr = as_addr as *const f32;
    let ar_ptr = ar_addr as *const f32;
    let b_ptr = b_addr as *const u8;
    let ws_ptr = ws_addr as *const f32;
    let bias_ptr = bias_addr as *const f32;
    let res_ptr = res_addr as *const f32;
    let out_ptr = out_addr as *mut f32;

    for nt in nt_start..nt_end {
        let n_off = nt * NR;
        let b_tile = b_ptr.add(nt * k * NR);
        let ws_tile = ws_ptr.add(n_off);
        let bp = if bias_addr != 0 {
            Some(bias_ptr.add(n_off))
        } else {
            None
        };

        let mut row = m_start;
        while row + 6 <= m_end {
            micro_vnni_direct::<6, APPLY_RELU>(
                k,
                n,
                a_ptr.add(row * k),
                as_ptr.add(row),
                ar_ptr.add(row),
                b_tile,
                ws_tile,
                bp,
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            );
            row += 6;
        }
        let rem = m_end - row;
        if rem > 0 {
            let res_opt = if res_addr != 0 {
                Some((res_ptr.add(row * n + n_off), res_alpha))
            } else {
                None
            };
            match rem {
                5 => micro_vnni_direct::<5, APPLY_RELU>(
                    k,
                    n,
                    a_ptr.add(row * k),
                    as_ptr.add(row),
                    ar_ptr.add(row),
                    b_tile,
                    ws_tile,
                    bp,
                    res_opt,
                    out_ptr.add(row * n + n_off),
                ),
                4 => micro_vnni_direct::<4, APPLY_RELU>(
                    k,
                    n,
                    a_ptr.add(row * k),
                    as_ptr.add(row),
                    ar_ptr.add(row),
                    b_tile,
                    ws_tile,
                    bp,
                    res_opt,
                    out_ptr.add(row * n + n_off),
                ),
                3 => micro_vnni_direct::<3, APPLY_RELU>(
                    k,
                    n,
                    a_ptr.add(row * k),
                    as_ptr.add(row),
                    ar_ptr.add(row),
                    b_tile,
                    ws_tile,
                    bp,
                    res_opt,
                    out_ptr.add(row * n + n_off),
                ),
                2 => micro_vnni_direct::<2, APPLY_RELU>(
                    k,
                    n,
                    a_ptr.add(row * k),
                    as_ptr.add(row),
                    ar_ptr.add(row),
                    b_tile,
                    ws_tile,
                    bp,
                    res_opt,
                    out_ptr.add(row * n + n_off),
                ),
                1 => micro_vnni_direct::<1, APPLY_RELU>(
                    k,
                    n,
                    a_ptr.add(row * k),
                    as_ptr.add(row),
                    ar_ptr.add(row),
                    b_tile,
                    ws_tile,
                    bp,
                    res_opt,
                    out_ptr.add(row * n + n_off),
                ),
                _ => {}
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_vnni_direct<const MR: usize, const APPLY_RELU: bool>(
    k: usize,
    ldc: usize,
    a: *const i8,
    a_scales: *const f32,
    a_row_sums: *const f32,
    b_tile: *const u8,
    w_scales: *const f32,
    bias: Option<*const f32>,
    residual: Option<(*const f32, f32)>,
    out: *mut f32,
) {
    let mut acc = [[_mm512_setzero_si512(); 4]; MR];
    let k_quads = k / 4;
    let kc_quads = KC / 4;

    let mut kp0 = 0usize;
    while kp0 < k_quads {
        let kpend = (kp0 + kc_quads).min(k_quads);
        let mut kq = kp0;
        while kq + 2 <= kpend {
            let bp0 = b_tile.add(kq * 256) as *const __m512i;
            _mm_prefetch(b_tile.add((kq + 4) * 256) as *const i8, _MM_HINT_T0);
            let b0 = _mm512_loadu_si512(bp0);
            let b1 = _mm512_loadu_si512(bp0.add(1));
            let b2 = _mm512_loadu_si512(bp0.add(2));
            let b3 = _mm512_loadu_si512(bp0.add(3));
            for r in 0..MR {
                let va = _mm512_set1_epi32(*(a.add(r * k + kq * 4) as *const i32));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], b0, va);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], b1, va);
                acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], b2, va);
                acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], b3, va);
            }

            let bp1 = b_tile.add((kq + 1) * 256) as *const __m512i;
            let c0 = _mm512_loadu_si512(bp1);
            let c1 = _mm512_loadu_si512(bp1.add(1));
            let c2 = _mm512_loadu_si512(bp1.add(2));
            let c3 = _mm512_loadu_si512(bp1.add(3));
            for r in 0..MR {
                let va = _mm512_set1_epi32(*(a.add(r * k + (kq + 1) * 4) as *const i32));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], c0, va);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], c1, va);
                acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], c2, va);
                acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], c3, va);
            }
            kq += 2;
        }
        while kq < kpend {
            let bp = b_tile.add(kq * 256) as *const __m512i;
            let b0 = _mm512_loadu_si512(bp);
            let b1 = _mm512_loadu_si512(bp.add(1));
            let b2 = _mm512_loadu_si512(bp.add(2));
            let b3 = _mm512_loadu_si512(bp.add(3));
            for r in 0..MR {
                let va = _mm512_set1_epi32(*(a.add(r * k + kq * 4) as *const i32));
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], b0, va);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], b1, va);
                acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], b2, va);
                acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], b3, va);
            }
            kq += 1;
        }
        kp0 = kpend;
    }

    vnni_epilogue::<MR, APPLY_RELU>(
        ldc, a_scales, a_row_sums, w_scales, bias, residual, &acc, out,
    );
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn vnni_epilogue<const MR: usize, const APPLY_RELU: bool>(
    ldc: usize,
    a_scales: *const f32,
    a_row_sums: *const f32,
    w_scales: *const f32,
    bias: Option<*const f32>,
    residual: Option<(*const f32, f32)>,
    acc: &[[__m512i; 4]; MR],
    out: *mut f32,
) {
    let ws0 = _mm512_loadu_ps(w_scales);
    let ws1 = _mm512_loadu_ps(w_scales.add(16));
    let ws2 = _mm512_loadu_ps(w_scales.add(32));
    let ws3 = _mm512_loadu_ps(w_scales.add(48));

    let zero = _mm512_setzero_ps();
    let (has_bias, bb0, bb1, bb2, bb3) = if let Some(bp) = bias {
        (
            true,
            _mm512_loadu_ps(bp),
            _mm512_loadu_ps(bp.add(16)),
            _mm512_loadu_ps(bp.add(32)),
            _mm512_loadu_ps(bp.add(48)),
        )
    } else {
        (false, zero, zero, zero, zero)
    };

    for (r, row_acc) in acc.iter().enumerate() {
        let va_scale = _mm512_set1_ps(*a_scales.add(r));
        let v_rsum = _mm512_set1_ps(*a_row_sums.add(r));
        let sc0 = _mm512_mul_ps(va_scale, ws0);
        let sc1 = _mm512_mul_ps(va_scale, ws1);
        let sc2 = _mm512_mul_ps(va_scale, ws2);
        let sc3 = _mm512_mul_ps(va_scale, ws3);

        let mut f0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(row_acc[0]), v_rsum), sc0);
        let mut f1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(row_acc[1]), v_rsum), sc1);
        let mut f2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(row_acc[2]), v_rsum), sc2);
        let mut f3 = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(row_acc[3]), v_rsum), sc3);

        if has_bias {
            f0 = _mm512_add_ps(f0, bb0);
            f1 = _mm512_add_ps(f1, bb1);
            f2 = _mm512_add_ps(f2, bb2);
            f3 = _mm512_add_ps(f3, bb3);
        }

        if APPLY_RELU {
            f0 = _mm512_max_ps(f0, zero);
            f1 = _mm512_max_ps(f1, zero);
            f2 = _mm512_max_ps(f2, zero);
            f3 = _mm512_max_ps(f3, zero);
        }

        let dst = out.add(r * ldc);
        if let Some((rp, alpha)) = residual {
            let rr = rp.add(r * ldc);
            let va = _mm512_set1_ps(alpha);
            _mm512_storeu_ps(dst, _mm512_fmadd_ps(f0, va, _mm512_loadu_ps(rr)));
            _mm512_storeu_ps(
                dst.add(16),
                _mm512_fmadd_ps(f1, va, _mm512_loadu_ps(rr.add(16))),
            );
            _mm512_storeu_ps(
                dst.add(32),
                _mm512_fmadd_ps(f2, va, _mm512_loadu_ps(rr.add(32))),
            );
            _mm512_storeu_ps(
                dst.add(48),
                _mm512_fmadd_ps(f3, va, _mm512_loadu_ps(rr.add(48))),
            );
        } else {
            _mm512_storeu_ps(dst, f0);
            _mm512_storeu_ps(dst.add(16), f1);
            _mm512_storeu_ps(dst.add(32), f2);
            _mm512_storeu_ps(dst.add(48), f3);
        }
    }
}
