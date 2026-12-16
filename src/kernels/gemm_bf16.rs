//! Cache-blocked AVX-512 BF16 GEMM (`vdpbf16ps`) over `[N/64, K/2, 64, 2]` packed weights.

use std::arch::x86_64::*;

use crate::pool::CcdPool;

const NR: usize = 64;

/// Converts `M * K` `f32` values to packed `u16` bfloat16 (round-to-nearest-even).
pub fn quantize_f32_to_bf16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bf16") && is_x86_feature_detected!("avx512f") {
            unsafe { f32_to_bf16_avx512_bf16(src, dst) };
            return;
        }
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            unsafe { f32_to_bf16_avx512(src, dst) };
            return;
        }
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = scalar_f32_to_bf16(*s);
    }
}

#[inline]
fn scalar_f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let rb = 0x7FFFu32 + ((u >> 16) & 1);
    ((u.wrapping_add(rb)) >> 16) as u16
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn f32_to_bf16_avx512_bf16(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();

    while i + 32 <= n {
        let lo = _mm512_loadu_ps(sp.add(i));
        let hi = _mm512_loadu_ps(sp.add(i + 16));
        let packed: __m512i = std::mem::transmute(_mm512_cvtne2ps_pbh(hi, lo));
        _mm512_storeu_si512(dp.add(i) as *mut __m512i, packed);
        i += 32;
    }
    while i + 16 <= n {
        let v = _mm512_loadu_ps(sp.add(i));
        let packed: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(v));
        _mm256_storeu_si256(dp.add(i) as *mut __m256i, packed);
        i += 16;
    }
    while i < n {
        *dp.add(i) = scalar_f32_to_bf16(*sp.add(i));
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn f32_to_bf16_avx512(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let bias_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);

    while i + 16 <= n {
        let v = _mm512_loadu_si512(sp.add(i) as *const __m512i);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(v, 16), one);
        let rb = _mm512_add_epi32(bias_base, lsb);
        let rounded = _mm512_srli_epi32(_mm512_add_epi32(v, rb), 16);
        let packed = _mm512_cvtepi32_epi16(rounded);
        _mm256_storeu_si256(dp.add(i) as *mut __m256i, packed);
        i += 16;
    }
    while i < n {
        let u = (*sp.add(i)).to_bits();
        let rb = 0x7FFFu32 + ((u >> 16) & 1);
        *dp.add(i) = ((u.wrapping_add(rb)) >> 16) as u16;
        i += 1;
    }
}

/// Computes `out[M, N] = A_bf16[M, K] * B_bf16^T + opt_bias` (or `residual + alpha * out`).
///
/// `b_packed` must be laid out as `[N / 64, K / 2, 64, 2]`.
pub fn gemm_bf16(
    m: usize,
    k: usize,
    n: usize,
    a_bf16: &[u16],
    b_packed: &[u16],
    bias: Option<&[f32]>,
    residual_scale: Option<(&[f32], f32)>,
    out: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(n % NR, 0);
    debug_assert_eq!(k % 2, 0);
    debug_assert!(a_bf16.len() >= m * k);
    debug_assert!(b_packed.len() >= n * k);
    debug_assert!(out.len() >= m * n);

    let n_tiles = n / NR;
    let a_addr = a_bf16.as_ptr() as usize;
    let b_addr = b_packed.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let bias_addr = bias.map(|b| b.as_ptr() as usize).unwrap_or(0);
    let (res_addr, res_alpha) = match residual_scale {
        Some((r, alpha)) => (r.as_ptr() as usize, alpha),
        None => (0usize, 0.0f32),
    };

    let m_blocks = m.div_ceil(6);
    if n_tiles >= pool.num_threads() * 2 || m_blocks == 1 {
        pool.parallel_for(n_tiles, |_, nt_start, nt_end| unsafe {
            run_bf16_tiles(
                k, n, 0, m, nt_start, nt_end, a_addr, b_addr, bias_addr, res_addr, res_alpha,
                out_addr,
            );
        });
    } else {
        let total_jobs = m_blocks * n_tiles;
        pool.parallel_for(total_jobs, |_, j_start, j_end| unsafe {
            for job in j_start..j_end {
                let mb = job / n_tiles;
                let nt = job % n_tiles;
                let m0 = mb * 6;
                let m1 = (m0 + 6).min(m);
                run_bf16_tiles(
                    k,
                    n,
                    m0,
                    m1,
                    nt,
                    nt + 1,
                    a_addr,
                    b_addr,
                    bias_addr,
                    res_addr,
                    res_alpha,
                    out_addr,
                );
            }
        });
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_bf16_tiles(
    k: usize,
    n: usize,
    m_start: usize,
    m_end: usize,
    nt_start: usize,
    nt_end: usize,
    a_addr: usize,
    b_addr: usize,
    bias_addr: usize,
    res_addr: usize,
    res_alpha: f32,
    out_addr: usize,
) {
    let a_ptr = a_addr as *const u16;
    let b_ptr = b_addr as *const u16;
    let out_ptr = out_addr as *mut f32;
    let bias_ptr = bias_addr as *const f32;
    let res_ptr = res_addr as *const f32;

    for nt in nt_start..nt_end {
        let n_off = nt * NR;
        let b_tile = b_ptr.add(nt * k * NR);

        let mut row = m_start;
        while row + 6 <= m_end {
            micro_bf16::<6>(
                k,
                n,
                a_ptr.add(row * k),
                b_tile,
                if bias_addr != 0 {
                    Some(bias_ptr.add(n_off))
                } else {
                    None
                },
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            );
            row += 6;
        }
        match m_end - row {
            5 => micro_bf16::<5>(
                k,
                n,
                a_ptr.add(row * k),
                b_tile,
                if bias_addr != 0 {
                    Some(bias_ptr.add(n_off))
                } else {
                    None
                },
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            ),
            4 => micro_bf16::<4>(
                k,
                n,
                a_ptr.add(row * k),
                b_tile,
                if bias_addr != 0 {
                    Some(bias_ptr.add(n_off))
                } else {
                    None
                },
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            ),
            3 => micro_bf16::<3>(
                k,
                n,
                a_ptr.add(row * k),
                b_tile,
                if bias_addr != 0 {
                    Some(bias_ptr.add(n_off))
                } else {
                    None
                },
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            ),
            2 => micro_bf16::<2>(
                k,
                n,
                a_ptr.add(row * k),
                b_tile,
                if bias_addr != 0 {
                    Some(bias_ptr.add(n_off))
                } else {
                    None
                },
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            ),
            1 => micro_bf16::<1>(
                k,
                n,
                a_ptr.add(row * k),
                b_tile,
                if bias_addr != 0 {
                    Some(bias_ptr.add(n_off))
                } else {
                    None
                },
                if res_addr != 0 {
                    Some((res_ptr.add(row * n + n_off), res_alpha))
                } else {
                    None
                },
                out_ptr.add(row * n + n_off),
            ),
            _ => {}
        }
    }
}

#[target_feature(enable = "avx512f,avx512bf16,avx512vl")]
unsafe fn micro_bf16<const MR: usize>(
    k: usize,
    ldc: usize,
    a: *const u16,
    b_tile: *const u16,
    bias: Option<*const f32>,
    residual: Option<(*const f32, f32)>,
    out: *mut f32,
) {
    let mut acc = [[_mm512_setzero_ps(); 4]; MR];
    let k_pairs = k / 2;

    for kp in 0..k_pairs {
        let bp = b_tile.add(kp * 128) as *const __m512i;
        let b0: __m512bh = std::mem::transmute(_mm512_loadu_si512(bp));
        let b1: __m512bh = std::mem::transmute(_mm512_loadu_si512(bp.add(1)));
        let b2: __m512bh = std::mem::transmute(_mm512_loadu_si512(bp.add(2)));
        let b3: __m512bh = std::mem::transmute(_mm512_loadu_si512(bp.add(3)));
        for r in 0..MR {
            let pair_u32 = *(a.add(r * k + kp * 2) as *const i32);
            let va: __m512bh = std::mem::transmute(_mm512_set1_epi32(pair_u32));
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], b0, va);
            acc[r][1] = _mm512_dpbf16_ps(acc[r][1], b1, va);
            acc[r][2] = _mm512_dpbf16_ps(acc[r][2], b2, va);
            acc[r][3] = _mm512_dpbf16_ps(acc[r][3], b3, va);
        }
    }

    if let Some(bp) = bias {
        let b0 = _mm512_loadu_ps(bp);
        let b1 = _mm512_loadu_ps(bp.add(16));
        let b2 = _mm512_loadu_ps(bp.add(32));
        let b3 = _mm512_loadu_ps(bp.add(48));
        for r in 0..MR {
            acc[r][0] = _mm512_add_ps(acc[r][0], b0);
            acc[r][1] = _mm512_add_ps(acc[r][1], b1);
            acc[r][2] = _mm512_add_ps(acc[r][2], b2);
            acc[r][3] = _mm512_add_ps(acc[r][3], b3);
        }
    }

    if let Some((rp, alpha)) = residual {
        let va = _mm512_set1_ps(alpha);
        for r in 0..MR {
            let rr = rp.add(r * ldc);
            let dst = out.add(r * ldc);
            _mm512_storeu_ps(dst, _mm512_fmadd_ps(acc[r][0], va, _mm512_loadu_ps(rr)));
            _mm512_storeu_ps(
                dst.add(16),
                _mm512_fmadd_ps(acc[r][1], va, _mm512_loadu_ps(rr.add(16))),
            );
            _mm512_storeu_ps(
                dst.add(32),
                _mm512_fmadd_ps(acc[r][2], va, _mm512_loadu_ps(rr.add(32))),
            );
            _mm512_storeu_ps(
                dst.add(48),
                _mm512_fmadd_ps(acc[r][3], va, _mm512_loadu_ps(rr.add(48))),
            );
        }
    } else {
        for r in 0..MR {
            let dst = out.add(r * ldc);
            _mm512_storeu_ps(dst, acc[r][0]);
            _mm512_storeu_ps(dst.add(16), acc[r][1]);
            _mm512_storeu_ps(dst.add(32), acc[r][2]);
            _mm512_storeu_ps(dst.add(48), acc[r][3]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cvtne2ps_pbh_matches_scalar() {
        let src: Vec<f32> = (0..83)
            .map(|i| ((i as f32) - 41.5) * 0.13729 - (i % 7) as f32 * 1.11)
            .collect();
        let mut dst = vec![0u16; src.len()];
        quantize_f32_to_bf16(&src, &mut dst);
        for (idx, (&s, &got)) in src.iter().zip(dst.iter()).enumerate() {
            let want = scalar_f32_to_bf16(s);
            assert_eq!(got, want, "mismatch at index {idx} for {s}");
        }
    }
}
