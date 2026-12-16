//! Cache-blocked AVX-512 FP32 GEMM over NR=64 packed weights `[N/64, K, 64]`.

use std::arch::x86_64::*;

use crate::pool::CcdPool;

const NR: usize = 64;
const KC: usize = 128; // 128 * 64 * 4 = 32 KB -> fits inside Zen 5 48 KB L1D

/// Computes `out[M, N] = A[M, K] * B^T + opt_bias` (or adds `scale * out` onto `residual`).
///
/// `b_packed` must be laid out as `[N / 64, K, 64]`.
pub fn gemm_f32(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b_packed: &[f32],
    bias: Option<&[f32]>,
    residual_scale: Option<(&[f32], f32)>,
    out: &mut [f32],
    pool: &CcdPool,
) {
    debug_assert_eq!(n % NR, 0);
    debug_assert!(a.len() >= m * k);
    debug_assert!(b_packed.len() >= n * k);
    debug_assert!(out.len() >= m * n);

    let n_tiles = n / NR;
    let a_addr = a.as_ptr() as usize;
    let b_addr = b_packed.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let bias_addr = bias.map(|b| b.as_ptr() as usize).unwrap_or(0);
    let (res_addr, res_alpha) = match residual_scale {
        Some((r, alpha)) => (r.as_ptr() as usize, alpha),
        None => (0usize, 0.0f32),
    };

    // Split across N-tiles if >= 2*threads, else split M into 6-row blocks * N-tiles.
    let m_blocks = m.div_ceil(6);
    if n_tiles >= pool.num_threads() * 2 || m_blocks == 1 {
        pool.parallel_for(n_tiles, |_, nt_start, nt_end| unsafe {
            run_tile_range(
                m, k, n, 0, m, nt_start, nt_end, a_addr, b_addr, bias_addr, res_addr, res_alpha,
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
                run_tile_range(
                    m,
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

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_tile_range(
    _m_tot: usize,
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
    let a_ptr = a_addr as *const f32;
    let b_ptr = b_addr as *const f32;
    let out_ptr = out_addr as *mut f32;
    let bias_ptr = bias_addr as *const f32;
    let res_ptr = res_addr as *const f32;

    for nt in nt_start..nt_end {
        let n_off = nt * NR;
        let b_tile = b_ptr.add(nt * k * NR);

        let mut row = m_start;
        while row + 6 <= m_end {
            micro_f32::<6>(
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
        let rem = m_end - row;
        match rem {
            5 => micro_f32::<5>(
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
            4 => micro_f32::<4>(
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
            3 => micro_f32::<3>(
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
            2 => micro_f32::<2>(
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
            1 => micro_f32::<1>(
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

#[target_feature(enable = "avx512f")]
unsafe fn micro_f32<const MR: usize>(
    k: usize,
    ldc: usize,
    a: *const f32,
    b_tile: *const f32,
    bias: Option<*const f32>,
    residual: Option<(*const f32, f32)>,
    out: *mut f32,
) {
    let mut acc = [[_mm512_setzero_ps(); 4]; MR];

    let mut k0 = 0usize;
    while k0 < k {
        let kend = (k0 + KC).min(k);
        for kk in k0..kend {
            let bp = b_tile.add(kk * NR);
            let b0 = _mm512_loadu_ps(bp);
            let b1 = _mm512_loadu_ps(bp.add(16));
            let b2 = _mm512_loadu_ps(bp.add(32));
            let b3 = _mm512_loadu_ps(bp.add(48));
            for r in 0..MR {
                let va = _mm512_set1_ps(*a.add(r * k + kk));
                acc[r][0] = _mm512_fmadd_ps(va, b0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(va, b1, acc[r][1]);
                acc[r][2] = _mm512_fmadd_ps(va, b2, acc[r][2]);
                acc[r][3] = _mm512_fmadd_ps(va, b3, acc[r][3]);
            }
        }
        k0 = kend;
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
            let r0 = _mm512_loadu_ps(rr);
            let r1 = _mm512_loadu_ps(rr.add(16));
            let r2 = _mm512_loadu_ps(rr.add(32));
            let r3 = _mm512_loadu_ps(rr.add(48));
            let dst = out.add(r * ldc);
            _mm512_storeu_ps(dst, _mm512_fmadd_ps(acc[r][0], va, r0));
            _mm512_storeu_ps(dst.add(16), _mm512_fmadd_ps(acc[r][1], va, r1));
            _mm512_storeu_ps(dst.add(32), _mm512_fmadd_ps(acc[r][2], va, r2));
            _mm512_storeu_ps(dst.add(48), _mm512_fmadd_ps(acc[r][3], va, r3));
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
