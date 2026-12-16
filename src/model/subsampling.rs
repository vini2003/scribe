//! 8x FastConformer `dw_striding` Conv2d subsampling frontend.
//!
//! Executes in NHWC (`[T, F, 256]`) layout with AVX-512 across channels and `CcdPool`
//! parallelism across time frames, followed by the `[4096 -> 1024]` linear projection.

use std::arch::x86_64::*;

use anyhow::Result;

use crate::arena::InferenceArena;
use crate::kernels::{gemm_bf16, gemm_f32, gemm_vnni};
use crate::pool::CcdPool;
use crate::weights::{Precision, ZenWeights};

pub enum Pointwise256Weight {
    F32(Vec<f32>),
    Vnni { packed: Vec<u8>, scale: Vec<f32> },
}

fn pack_nr64_vnni_256(w_nk: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let n_tiles = n / 64;
    let k_quads = k / 4;
    let mut packed = vec![128u8; n_tiles * k_quads * 256];
    let mut scale = vec![1e-12f32; n];
    for row in 0..n {
        let src = &w_nk[row * k..(row + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = (max_abs / 127.0f32).max(1e-12f32);
        scale[row] = sc;
        let inv = 1.0f32 / sc;
        let nt = row / 64;
        let rr = row % 64;
        for kq in 0..k_quads {
            for b4 in 0..4 {
                let q = (src[kq * 4 + b4] * inv).round().clamp(-127.0, 127.0) as i32;
                packed[nt * k_quads * 256 + kq * 256 + rr * 4 + b4] = (q + 128) as u8;
            }
        }
    }
    (packed, scale)
}

pub struct SubsamplingWeights<'a> {
    pub conv0_w_9x256: Vec<f32>, // transposed [9, 256] for SIMD across 256 ch
    pub conv0_b: &'a [f32],
    pub conv2_w_9x256: Vec<f32>, // [9, 256]
    pub conv2_b: &'a [f32],
    pub conv3_w: Pointwise256Weight,
    pub conv3_b: &'a [f32],
    pub conv5_w_9x256: Vec<f32>, // [9, 256]
    pub conv5_b: &'a [f32],
    pub conv6_w: Pointwise256Weight,
    pub conv6_b: &'a [f32],
    pub out_b: &'a [f32],
    pub out_w_f32: Option<&'a [f32]>,
    pub out_w_bf16: Option<&'a [u16]>,
    pub out_w_vnni: Option<(&'a [u8], &'a [f32])>,
}

fn pack_nr64_f32(w_nk: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    for nt in 0..(n / 64) {
        for kk in 0..k {
            for r in 0..64 {
                out[nt * k * 64 + kk * 64 + r] = w_nk[(nt * 64 + r) * k + kk];
            }
        }
    }
    out
}

fn transpose_k9_256(w_256x9: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; 9 * 256];
    for c in 0..256 {
        for k in 0..9 {
            out[k * 256 + c] = w_256x9[c * 9 + k];
        }
    }
    out
}

impl<'a> SubsamplingWeights<'a> {
    pub fn load(w: &'a ZenWeights) -> Result<Self> {
        let conv0_w_9x256 = transpose_k9_256(w.slice_f32("enc.pre.conv0.w")?);
        let conv2_w_9x256 = transpose_k9_256(w.slice_f32("enc.pre.conv2.w")?);
        let conv3_raw = w.slice_f32("enc.pre.conv3.w")?;
        let conv5_w_9x256 = transpose_k9_256(w.slice_f32("enc.pre.conv5.w")?);
        let conv6_raw = w.slice_f32("enc.pre.conv6.w")?;

        let (conv3_w, conv6_w) = if w.precision == Precision::Int8Vnni {
            let (p3, s3) = pack_nr64_vnni_256(conv3_raw, 256, 256);
            let (p6, s6) = pack_nr64_vnni_256(conv6_raw, 256, 256);
            (
                Pointwise256Weight::Vnni {
                    packed: p3,
                    scale: s3,
                },
                Pointwise256Weight::Vnni {
                    packed: p6,
                    scale: s6,
                },
            )
        } else {
            (
                Pointwise256Weight::F32(pack_nr64_f32(conv3_raw, 256, 256)),
                Pointwise256Weight::F32(pack_nr64_f32(conv6_raw, 256, 256)),
            )
        };

        let (out_w_f32, out_w_bf16, out_w_vnni) = match w.precision {
            Precision::F32 => (Some(w.slice_f32("enc.pre.out.w")?), None, None),
            Precision::Bf16 => (None, Some(w.slice_u16("enc.pre.out.w")?), None),
            Precision::Int8Vnni => (
                None,
                None,
                Some((
                    w.slice_u8("enc.pre.out.w")?,
                    w.slice_f32("enc.pre.out.w.scale")?,
                )),
            ),
        };

        Ok(Self {
            conv0_w_9x256,
            conv0_b: w.slice_f32("enc.pre.conv0.b")?,
            conv2_w_9x256,
            conv2_b: w.slice_f32("enc.pre.conv2.b")?,
            conv3_w,
            conv3_b: w.slice_f32("enc.pre.conv3.b")?,
            conv5_w_9x256,
            conv5_b: w.slice_f32("enc.pre.conv5.b")?,
            conv6_w,
            conv6_b: w.slice_f32("enc.pre.conv6.b")?,
            out_b: w.slice_f32("enc.pre.out.b")?,
            out_w_f32,
            out_w_bf16,
            out_w_vnni,
        })
    }
}

/// Runs `pre_encode` on `[128, t_mel]` mel features, writing `[t_enc, 1024]` into `arena.x`.
/// Returns `t_enc = ((t_mel - 1) / 8) + 1`.
pub fn run_subsampling(
    sw: &SubsamplingWeights<'_>,
    mel_128xt: &[f32],
    t_mel: usize,
    arena: &mut InferenceArena,
    pool: &CcdPool,
) -> usize {
    let t1 = (t_mel - 1) / 2 + 1;
    let f1 = 64usize;
    let t2 = (t1 - 1) / 2 + 1;
    let f2 = 32usize;
    let t3 = (t2 - 1) / 2 + 1;
    let f3 = 16usize;
    debug_assert_eq!(t3, (t_mel - 1) / 8 + 1);

    // Transpose mel [128, t_mel] -> [t_mel, 128] inside arena.ff_hidden
    let mel_txf_addr = arena.ff_hidden.as_mut_ptr() as usize;
    let mel_in_addr = mel_128xt.as_ptr() as usize;
    pool.parallel_for(t_mel, |_, t0, t1| unsafe {
        let src = mel_in_addr as *const f32;
        let dst = mel_txf_addr as *mut f32;
        for t in t0..t1 {
            for f in 0..128 {
                *dst.add(t * 128 + f) = *src.add(f * t_mel + t);
            }
        }
    });
    let mel_txf = &arena.ff_hidden[..t_mel * 128];

    // 1) conv0: [t_mel, 128] -> [t1, 64, 256] + ReLU into sub_a
    conv0_stride2_relu(
        mel_txf,
        t_mel,
        128,
        t1,
        f1,
        &sw.conv0_w_9x256,
        sw.conv0_b,
        &mut arena.sub_a[..t1 * f1 * 256],
        pool,
    );

    // 2) conv2 (dw, no ReLU): [t1, 64, 256] -> [t2, 32, 256] into sub_b
    dw_conv_stride2(
        &arena.sub_a[..t1 * f1 * 256],
        t1,
        f1,
        t2,
        f2,
        &sw.conv2_w_9x256,
        sw.conv2_b,
        &mut arena.sub_b[..t2 * f2 * 256],
        pool,
    );

    // 3) conv3 (1x1 pointwise + ReLU): [t2*32, 256] -> [t2*32, 256] into sub_a
    let m3 = t2 * f2;
    run_pw256_relu(
        m3,
        &arena.sub_b[..m3 * 256],
        &sw.conv3_w,
        sw.conv3_b,
        &mut arena.sub_i8[..m3 * 256],
        &mut arena.sub_scale[..m3],
        &mut arena.sub_row_sum[..m3],
        &mut arena.sub_a[..m3 * 256],
        pool,
    );

    // 4) conv5 (dw, no ReLU): [t2, 32, 256] -> [t3, 16, 256] into sub_b
    dw_conv_stride2(
        &arena.sub_a[..t2 * f2 * 256],
        t2,
        f2,
        t3,
        f3,
        &sw.conv5_w_9x256,
        sw.conv5_b,
        &mut arena.sub_b[..t3 * f3 * 256],
        pool,
    );

    // 5) conv6 (1x1 pointwise + ReLU): [t3*16, 256] -> [t3*16, 256] into sub_a
    let m6 = t3 * f3;
    run_pw256_relu(
        m6,
        &arena.sub_b[..m6 * 256],
        &sw.conv6_w,
        sw.conv6_b,
        &mut arena.sub_i8[..m6 * 256],
        &mut arena.sub_scale[..m6],
        &mut arena.sub_row_sum[..m6],
        &mut arena.sub_a[..m6 * 256],
        pool,
    );

    // 6) Reorder per frame [16 (f), 256 (c)] -> [256 (c), 16 (f)] into arena.sub_col[..t3*4096]
    let src_addr = arena.sub_a.as_ptr() as usize;
    let dst_addr = arena.sub_col.as_mut_ptr() as usize;
    pool.parallel_for(t3, |_, t0, t1| unsafe {
        let s = src_addr as *const f32;
        let d = dst_addr as *mut f32;
        for t in t0..t1 {
            let sf = s.add(t * 4096);
            let df = d.add(t * 4096);
            for f in 0..16 {
                for c in 0..256 {
                    *df.add(c * 16 + f) = *sf.add(f * 256 + c);
                }
            }
        }
    });

    // 7) Linear out [t3, 4096] -> [t3, 1024] into arena.x
    if let Some(w_f32) = sw.out_w_f32 {
        gemm_f32::gemm_f32(
            t3,
            4096,
            1024,
            &arena.sub_col[..t3 * 4096],
            w_f32,
            Some(sw.out_b),
            None,
            &mut arena.x[..t3 * 1024],
            pool,
        );
    } else if let Some(w_bf16) = sw.out_w_bf16 {
        gemm_bf16::quantize_f32_to_bf16(
            &arena.sub_col[..t3 * 4096],
            &mut arena.a_bf16[..t3 * 4096],
        );
        gemm_bf16::gemm_bf16(
            t3,
            4096,
            1024,
            &arena.a_bf16[..t3 * 4096],
            w_bf16,
            Some(sw.out_b),
            None,
            &mut arena.x[..t3 * 1024],
            pool,
        );
    } else if let Some((w_vnni, w_scale)) = sw.out_w_vnni {
        gemm_vnni::quantize_rows_i8(
            t3,
            4096,
            &arena.sub_col[..t3 * 4096],
            &mut arena.a_i8[..t3 * 4096],
            &mut arena.a_scale[..t3],
            &mut arena.a_row_sum[..t3],
            pool,
        );
        gemm_vnni::gemm_vnni(
            t3,
            4096,
            1024,
            &arena.a_i8[..t3 * 4096],
            &arena.a_scale[..t3],
            &arena.a_row_sum[..t3],
            w_vnni,
            w_scale,
            Some(sw.out_b),
            None,
            &mut arena.x[..t3 * 1024],
            pool,
        );
    }

    t3
}

#[allow(clippy::too_many_arguments)]
fn conv0_stride2_relu(
    in_tf: &[f32],
    t_in: usize,
    f_in: usize,
    t_out: usize,
    f_out: usize,
    w_9x256: &[f32],
    bias: &[f32],
    out_tfc: &mut [f32],
    pool: &CcdPool,
) {
    let in_addr = in_tf.as_ptr() as usize;
    let w_addr = w_9x256.as_ptr() as usize;
    let b_addr = bias.as_ptr() as usize;
    let o_addr = out_tfc.as_mut_ptr() as usize;

    pool.parallel_for(t_out, |_, t0, t1| unsafe {
        conv0_avx512(
            t0,
            t1,
            t_in,
            f_in,
            f_out,
            in_addr as *const f32,
            w_addr as *const f32,
            b_addr as *const f32,
            o_addr as *mut f32,
        );
    });
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv0_avx512(
    t0: usize,
    t1: usize,
    t_in: usize,
    f_in: usize,
    f_out: usize,
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: *const f32,
    out_ptr: *mut f32,
) {
    let zero = _mm512_setzero_ps();
    // Tile channel chunks of 16 outside `fo` so the 9 weight vectors + bias stay pinned in 10 ZMM registers!
    for to in t0..t1 {
        let mut c = 0usize;
        while c < 256 {
            let bv = _mm512_loadu_ps(b_ptr.add(c));
            let w0 = _mm512_loadu_ps(w_ptr.add(c));
            let w1 = _mm512_loadu_ps(w_ptr.add(256 + c));
            let w2 = _mm512_loadu_ps(w_ptr.add(2 * 256 + c));
            let w3 = _mm512_loadu_ps(w_ptr.add(3 * 256 + c));
            let w4 = _mm512_loadu_ps(w_ptr.add(4 * 256 + c));
            let w5 = _mm512_loadu_ps(w_ptr.add(5 * 256 + c));
            let w6 = _mm512_loadu_ps(w_ptr.add(6 * 256 + c));
            let w7 = _mm512_loadu_ps(w_ptr.add(7 * 256 + c));
            let w8 = _mm512_loadu_ps(w_ptr.add(8 * 256 + c));
            let ws = [w0, w1, w2, w3, w4, w5, w6, w7, w8];

            for fo in 0..f_out {
                let mut acc = bv;
                for kh in 0..3isize {
                    let ti = (to as isize) * 2 + kh - 1;
                    if ti >= 0 && (ti as usize) < t_in {
                        let row = in_ptr.add((ti as usize) * f_in);
                        for kw in 0..3isize {
                            let fi = (fo as isize) * 2 + kw - 1;
                            if fi >= 0 && (fi as usize) < f_in {
                                let xv = _mm512_set1_ps(*row.add(fi as usize));
                                acc =
                                    _mm512_fmadd_ps(xv, ws[(kh as usize) * 3 + (kw as usize)], acc);
                            }
                        }
                    }
                }
                let dst = out_ptr.add((to * f_out + fo) * 256 + c);
                _mm512_storeu_ps(dst, _mm512_max_ps(acc, zero));
            }
            c += 16;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dw_conv_stride2(
    in_tfc: &[f32],
    t_in: usize,
    f_in: usize,
    t_out: usize,
    f_out: usize,
    w_9x256: &[f32],
    bias: &[f32],
    out_tfc: &mut [f32],
    pool: &CcdPool,
) {
    let in_addr = in_tfc.as_ptr() as usize;
    let w_addr = w_9x256.as_ptr() as usize;
    let b_addr = bias.as_ptr() as usize;
    let o_addr = out_tfc.as_mut_ptr() as usize;

    pool.parallel_for(t_out, |_, t0, t1| unsafe {
        dw_conv_stride2_avx512(
            t0,
            t1,
            t_in,
            f_in,
            f_out,
            in_addr as *const f32,
            w_addr as *const f32,
            b_addr as *const f32,
            o_addr as *mut f32,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_pw256_relu(
    m: usize,
    input: &[f32],
    w: &Pointwise256Weight,
    bias: &[f32],
    a_i8: &mut [i8],
    a_scale: &mut [f32],
    a_row_sum: &mut [f32],
    out: &mut [f32],
    pool: &CcdPool,
) {
    match w {
        Pointwise256Weight::F32(wp) => {
            gemm_f32::gemm_f32(m, 256, 256, input, wp, Some(bias), None, out, pool);
            relu_inplace_parallel(out, pool);
        }
        Pointwise256Weight::Vnni { packed, scale } => {
            gemm_vnni::quantize_rows_i8(m, 256, input, a_i8, a_scale, a_row_sum, pool);
            gemm_vnni::gemm_vnni_relu(
                m,
                256,
                256,
                a_i8,
                a_scale,
                a_row_sum,
                packed,
                scale,
                Some(bias),
                None,
                out,
                pool,
            );
        }
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_conv_stride2_avx512(
    t0: usize,
    t1: usize,
    t_in: usize,
    f_in: usize,
    f_out: usize,
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: *const f32,
    out_ptr: *mut f32,
) {
    let f_safe_end = (f_in / 2).min(f_out);
    for to in t0..t1 {
        let t_interior = to >= 1 && (2 * to + 1) < t_in;
        let mut c = 0usize;
        while c < 256 {
            let bv = _mm512_loadu_ps(b_ptr.add(c));
            let w0 = _mm512_loadu_ps(w_ptr.add(c));
            let w1 = _mm512_loadu_ps(w_ptr.add(256 + c));
            let w2 = _mm512_loadu_ps(w_ptr.add(2 * 256 + c));
            let w3 = _mm512_loadu_ps(w_ptr.add(3 * 256 + c));
            let w4 = _mm512_loadu_ps(w_ptr.add(4 * 256 + c));
            let w5 = _mm512_loadu_ps(w_ptr.add(5 * 256 + c));
            let w6 = _mm512_loadu_ps(w_ptr.add(6 * 256 + c));
            let w7 = _mm512_loadu_ps(w_ptr.add(7 * 256 + c));
            let w8 = _mm512_loadu_ps(w_ptr.add(8 * 256 + c));
            let ws = [w0, w1, w2, w3, w4, w5, w6, w7, w8];

            if t_interior && f_safe_end > 1 {
                let t_base = to * 2 - 1;
                let r0 = in_ptr.add(t_base * f_in * 256 + c);
                let r1 = in_ptr.add((t_base + 1) * f_in * 256 + c);
                let r2 = in_ptr.add((t_base + 2) * f_in * 256 + c);

                // Boundary fo = 0
                dw_boundary_fo(to, 0, t_in, f_in, f_out, c, bv, &ws, in_ptr, out_ptr);

                // Branch-free interior fo in 1..f_safe_end
                for fo in 1..f_safe_end {
                    let fc = (fo * 2 - 1) * 256;
                    let mut acc = bv;
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(fc)), w0, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(fc + 256)), w1, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(fc + 512)), w2, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(fc)), w3, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(fc + 256)), w4, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(fc + 512)), w5, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(fc)), w6, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(fc + 256)), w7, acc);
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(fc + 512)), w8, acc);
                    _mm512_storeu_ps(out_ptr.add((to * f_out + fo) * 256 + c), acc);
                }

                // Boundary tail fo >= f_safe_end
                for fo in f_safe_end..f_out {
                    dw_boundary_fo(to, fo, t_in, f_in, f_out, c, bv, &ws, in_ptr, out_ptr);
                }
            } else {
                for fo in 0..f_out {
                    dw_boundary_fo(to, fo, t_in, f_in, f_out, c, bv, &ws, in_ptr, out_ptr);
                }
            }

            c += 16;
        }
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dw_boundary_fo(
    to: usize,
    fo: usize,
    t_in: usize,
    f_in: usize,
    f_out: usize,
    c: usize,
    bv: __m512,
    ws: &[__m512; 9],
    in_ptr: *const f32,
    out_ptr: *mut f32,
) {
    let mut acc = bv;
    for kh in 0..3isize {
        let ti = (to as isize) * 2 + kh - 1;
        if ti >= 0 && (ti as usize) < t_in {
            for kw in 0..3isize {
                let fi = (fo as isize) * 2 + kw - 1;
                if fi >= 0 && (fi as usize) < f_in {
                    let k = (kh as usize) * 3 + (kw as usize);
                    let xv = _mm512_loadu_ps(
                        in_ptr.add(((ti as usize) * f_in + (fi as usize)) * 256 + c),
                    );
                    acc = _mm512_fmadd_ps(xv, ws[k], acc);
                }
            }
        }
    }
    _mm512_storeu_ps(out_ptr.add((to * f_out + fo) * 256 + c), acc);
}

fn relu_inplace_parallel(buf: &mut [f32], pool: &CcdPool) {
    let n = buf.len();
    if n < 16_384 {
        relu_inplace(buf);
        return;
    }
    let addr = buf.as_mut_ptr() as usize;
    let chunk = n.div_ceil(pool.num_threads());
    pool.parallel_for(pool.num_threads(), |_, s, e| {
        let start = (s * chunk).min(n);
        let end = (e * chunk).min(n);
        if start < end {
            let slice = unsafe {
                std::slice::from_raw_parts_mut((addr as *mut f32).add(start), end - start)
            };
            relu_inplace(slice);
        }
    });
}

fn relu_inplace(buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { relu_avx512(buf) };
            return;
        }
    }
    for v in buf.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn relu_avx512(buf: &mut [f32]) {
    let zero = _mm512_setzero_ps();
    let n = buf.len();
    let p = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(p.add(i));
        _mm512_storeu_ps(p.add(i), _mm512_max_ps(v, zero));
        i += 16;
    }
    while i < n {
        if *p.add(i) < 0.0 {
            *p.add(i) = 0.0;
        }
        i += 1;
    }
}
