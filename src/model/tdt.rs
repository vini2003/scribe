//! Token-and-Duration Transducer (TDT) decoder: L2-resident parallel VNNI LSTM + Joint net.
//!
//! At model load time (~8 ms once), packs `joint.enc`, `joint.pred`, `joint.out`, and both
//! 2560x640 LSTM `W` and `R` matrices into INT8 VNNI `NR=64` panels so every step executes
//! out of per-core L2 cache across `CcdPool` with minimal DRAM bandwidth.

use std::arch::x86_64::*;

use anyhow::Result;

use crate::arena::InferenceArena;
use crate::kernels::gemm_vnni;
use crate::kernels::ops::exp_ps_avx512;
use crate::pool::CcdPool;
use crate::weights::ZenWeights;

const PRED_H: usize = 640;
const D_MODEL: usize = 1024;
const VOCAB_SIZE: usize = 8193;
const OUT_TOTAL: usize = 8198;
const OUT_PAD: usize = 8256; // 129 * 64
const BLANK_ID: usize = 8192;
const DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];

struct VnniMat {
    packed: Vec<u8>,
    scale: Vec<f32>,
}

impl VnniMat {
    fn from_f32(w_nk: &[f32], n: usize, k: usize) -> Self {
        let n_pad = (n + 63) & !63;
        let n_tiles = n_pad / 64;
        let k_quads = k / 4;
        let mut packed = vec![128u8; n_tiles * k_quads * 256];
        let mut scale = vec![1e-12f32; n_pad];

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

        Self { packed, scale }
    }
}

pub struct TdtDecoder<'a> {
    pub embed: &'a [f32],
    lstm0_w: VnniMat, // [2560, 640]
    lstm0_r: VnniMat, // [2560, 640]
    lstm0_b: &'a [f32],
    lstm1_w: VnniMat, // [2560, 640]
    lstm1_r: VnniMat, // [2560, 640]
    lstm1_b: &'a [f32],
    joint_enc: VnniMat, // [640, 1024]
    joint_enc_b: &'a [f32],
    joint_pred: VnniMat, // [640, 640]
    joint_pred_b: &'a [f32],
    joint_out: VnniMat, // [8256, 640]
    joint_out_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DecodedOutput {
    pub tokens: Vec<usize>,
    pub frames: Vec<usize>,
    pub text: String,
    pub words: Vec<WordTimestamp>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

impl<'a> TdtDecoder<'a> {
    pub fn load(w: &'a ZenWeights) -> Result<Self> {
        let raw_b = w.slice_f32("joint.out.b")?;
        let mut joint_out_b = vec![-1e9f32; OUT_PAD];
        joint_out_b[..OUT_TOTAL].copy_from_slice(raw_b);

        Ok(Self {
            embed: w.slice_f32("dec.embed")?,
            lstm0_w: VnniMat::from_f32(w.slice_f32("dec.lstm0.w")?, 4 * PRED_H, PRED_H),
            lstm0_r: VnniMat::from_f32(w.slice_f32("dec.lstm0.r")?, 4 * PRED_H, PRED_H),
            lstm0_b: w.slice_f32("dec.lstm0.b")?,
            lstm1_w: VnniMat::from_f32(w.slice_f32("dec.lstm1.w")?, 4 * PRED_H, PRED_H),
            lstm1_r: VnniMat::from_f32(w.slice_f32("dec.lstm1.r")?, 4 * PRED_H, PRED_H),
            lstm1_b: w.slice_f32("dec.lstm1.b")?,
            joint_enc: VnniMat::from_f32(w.slice_f32("joint.enc.w")?, PRED_H, D_MODEL),
            joint_enc_b: w.slice_f32("joint.enc.b")?,
            joint_pred: VnniMat::from_f32(w.slice_f32("joint.pred.w")?, PRED_H, PRED_H),
            joint_pred_b: w.slice_f32("joint.pred.b")?,
            joint_out: VnniMat::from_f32(w.slice_f32("joint.out.w")?, OUT_TOTAL, PRED_H),
            joint_out_b,
        })
    }

    pub fn greedy_decode(
        &self,
        t_enc: usize,
        arena: &mut InferenceArena,
        vocab: &[String],
        pool: &CcdPool,
    ) -> DecodedOutput {
        // 1) Precompute enc_proj[0..t_enc, 640] in ONE batched VNNI GEMM across all CCD cores,
        // reusing pre-allocated arena buffers with zero heap allocations.
        let enc_out = &arena.x[..t_enc * D_MODEL];
        let enc_i8 = &mut arena.a_i8[..t_enc * D_MODEL];
        let enc_sc = &mut arena.a_scale[..t_enc];
        let enc_rs = &mut arena.a_row_sum[..t_enc];
        gemm_vnni::quantize_rows_i8(t_enc, D_MODEL, enc_out, enc_i8, enc_sc, enc_rs, pool);
        let enc_proj_all = &mut arena.y[..t_enc * PRED_H];
        gemm_vnni::gemm_vnni(
            t_enc,
            D_MODEL,
            PRED_H,
            enc_i8,
            enc_sc,
            enc_rs,
            &self.joint_enc.packed,
            &self.joint_enc.scale,
            Some(self.joint_enc_b),
            None,
            enc_proj_all,
            pool,
        );

        let mut h0 = [0.0f32; PRED_H];
        let mut c0 = [0.0f32; PRED_H];
        let mut h1 = [0.0f32; PRED_H];
        let mut c1 = [0.0f32; PRED_H];
        let mut pred_proj = [0.0f32; PRED_H];
        let mut joint_i8 = [0i8; PRED_H];

        self.step_pred(
            BLANK_ID,
            &mut h0,
            &mut c0,
            &mut h1,
            &mut c1,
            &mut pred_proj,
            pool,
        );

        let mut tokens = Vec::with_capacity(t_enc / 2);
        let mut frames = Vec::with_capacity(t_enc / 2);

        let mut t = 0usize;
        let max_sym_per_step = 10usize;
        while t < t_enc {
            let enc_proj = &enc_proj_all[t * PRED_H..(t + 1) * PRED_H];
            let mut sym_count = 0usize;
            while sym_count < max_sym_per_step && t < t_enc {
                let (j_scale, j_rsum) = unsafe {
                    relu_add_quantize_640(
                        enc_proj.as_ptr(),
                        pred_proj.as_ptr(),
                        joint_i8.as_mut_ptr(),
                    )
                };

                let (tok, dur_idx) = joint_out_vnni_argmax(
                    &joint_i8,
                    j_scale,
                    j_rsum,
                    &self.joint_out.packed,
                    &self.joint_out.scale,
                    &self.joint_out_b,
                    pool,
                );
                let step = DURATIONS[dur_idx];

                if tok != BLANK_ID {
                    tokens.push(tok);
                    frames.push(t);
                    self.step_pred(
                        tok,
                        &mut h0,
                        &mut c0,
                        &mut h1,
                        &mut c1,
                        &mut pred_proj,
                        pool,
                    );
                    sym_count += 1;
                }

                if step > 0 {
                    t += step;
                    break;
                } else if tok == BLANK_ID {
                    t += 1;
                    break;
                }
            }
            if sym_count >= max_sym_per_step {
                t += 1;
            }
        }

        let (text, words) = tokens_to_text_and_words(&tokens, &frames, vocab, 0);
        DecodedOutput {
            tokens,
            frames,
            text,
            words,
        }
    }

    fn step_pred(
        &self,
        tok: usize,
        h0: &mut [f32; PRED_H],
        c0: &mut [f32; PRED_H],
        h1: &mut [f32; PRED_H],
        c1: &mut [f32; PRED_H],
        pred_proj: &mut [f32; PRED_H],
        pool: &CcdPool,
    ) {
        let emb = &self.embed[tok * PRED_H..(tok + 1) * PRED_H];
        lstm_step_vnni(
            emb,
            &self.lstm0_w,
            &self.lstm0_r,
            self.lstm0_b,
            h0,
            c0,
            pool,
        );
        lstm_step_vnni(h0, &self.lstm1_w, &self.lstm1_r, self.lstm1_b, h1, c1, pool);

        let mut h1_i8 = [0i8; PRED_H];
        let (sc, rs) = unsafe { quantize_vec_640(h1.as_ptr(), h1_i8.as_mut_ptr()) };
        matvec_vnni_parallel(
            PRED_H,
            &h1_i8,
            sc,
            rs,
            &self.joint_pred.packed,
            &self.joint_pred.scale,
            self.joint_pred_b,
            pred_proj,
            pool,
        );
    }
}

fn lstm_step_vnni(
    x: &[f32],
    w: &VnniMat,
    r: &VnniMat,
    b: &[f32],
    h: &mut [f32; PRED_H],
    c: &mut [f32; PRED_H],
    pool: &CcdPool,
) {
    let mut x_i8 = [0i8; PRED_H];
    let mut h_i8 = [0i8; PRED_H];
    let (x_sc, x_rs) = unsafe { quantize_vec_640(x.as_ptr(), x_i8.as_mut_ptr()) };
    let (h_sc, h_rs) = unsafe { quantize_vec_640(h.as_ptr(), h_i8.as_mut_ptr()) };

    let mut gates = [0.0f32; 4 * PRED_H];
    let n_tiles = (4 * PRED_H) / 64; // 40 tiles
    let xi_addr = x_i8.as_ptr() as usize;
    let hi_addr = h_i8.as_ptr() as usize;
    let wp_addr = w.packed.as_ptr() as usize;
    let ws_addr = w.scale.as_ptr() as usize;
    let rp_addr = r.packed.as_ptr() as usize;
    let rs_addr = r.scale.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let g_addr = gates.as_mut_ptr() as usize;

    pool.parallel_for(n_tiles, |_, t0, t1| unsafe {
        lstm_gates_vnni_tiles(
            t0,
            t1,
            xi_addr as *const i8,
            x_sc,
            x_rs,
            hi_addr as *const i8,
            h_sc,
            h_rs,
            wp_addr as *const u8,
            ws_addr as *const f32,
            rp_addr as *const u8,
            rs_addr as *const f32,
            b_addr as *const f32,
            g_addr as *mut f32,
        );
    });

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { lstm_apply_gates_avx512(gates.as_ptr(), c.as_mut_ptr(), h.as_mut_ptr()) };
            return;
        }
    }
    for j in 0..PRED_H {
        let i_g = 1.0f32 / (1.0f32 + (-gates[j]).exp());
        let o_g = 1.0f32 / (1.0f32 + (-gates[PRED_H + j]).exp());
        let f_g = 1.0f32 / (1.0f32 + (-gates[2 * PRED_H + j]).exp());
        let c_g = gates[3 * PRED_H + j].tanh();
        let c_new = f_g * c[j] + i_g * c_g;
        c[j] = c_new;
        h[j] = o_g * c_new.tanh();
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn lstm_apply_gates_avx512(gates: *const f32, c: *mut f32, h: *mut f32) {
    let one = _mm512_set1_ps(1.0f32);
    let two = _mm512_set1_ps(2.0f32);
    let neg_one = _mm512_set1_ps(-1.0f32);
    let neg_two = _mm512_set1_ps(-2.0f32);
    let lo = _mm512_set1_ps(-20.0f32);
    let hi = _mm512_set1_ps(20.0f32);

    let mut j = 0usize;
    while j < PRED_H {
        let gi = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(gates.add(j)), lo), hi);
        let go = _mm512_min_ps(
            _mm512_max_ps(_mm512_loadu_ps(gates.add(PRED_H + j)), lo),
            hi,
        );
        let gf = _mm512_min_ps(
            _mm512_max_ps(_mm512_loadu_ps(gates.add(2 * PRED_H + j)), lo),
            hi,
        );
        let gc = _mm512_loadu_ps(gates.add(3 * PRED_H + j));

        let i_g = _mm512_div_ps(
            one,
            _mm512_add_ps(one, exp_ps_avx512(_mm512_mul_ps(gi, neg_one))),
        );
        let o_g = _mm512_div_ps(
            one,
            _mm512_add_ps(one, exp_ps_avx512(_mm512_mul_ps(go, neg_one))),
        );
        let f_g = _mm512_div_ps(
            one,
            _mm512_add_ps(one, exp_ps_avx512(_mm512_mul_ps(gf, neg_one))),
        );

        let gc2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(gc, neg_two), lo), hi);
        let sig_c = _mm512_div_ps(one, _mm512_add_ps(one, exp_ps_avx512(gc2)));
        let c_g = _mm512_fmsub_ps(two, sig_c, one);

        let c_old = _mm512_loadu_ps(c.add(j));
        let c_new = _mm512_fmadd_ps(f_g, c_old, _mm512_mul_ps(i_g, c_g));
        _mm512_storeu_ps(c.add(j), c_new);

        let cn2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(c_new, neg_two), lo), hi);
        let sig_n = _mm512_div_ps(one, _mm512_add_ps(one, exp_ps_avx512(cn2)));
        let th_c = _mm512_fmsub_ps(two, sig_n, one);
        _mm512_storeu_ps(h.add(j), _mm512_mul_ps(o_g, th_c));

        j += 16;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn lstm_gates_vnni_tiles(
    t0: usize,
    t1: usize,
    x: *const i8,
    x_sc: f32,
    x_rs: f32,
    h: *const i8,
    h_sc: f32,
    h_rs: f32,
    wp: *const u8,
    ws: *const f32,
    rp: *const u8,
    rs: *const f32,
    b: *const f32,
    out: *mut f32,
) {
    const K_QUADS: usize = PRED_H / 4; // 160
    let vx_sc = _mm512_set1_ps(x_sc);
    let vx_rs = _mm512_set1_ps(x_rs);
    let vh_sc = _mm512_set1_ps(h_sc);
    let vh_rs = _mm512_set1_ps(h_rs);

    for nt in t0..t1 {
        let wt = wp.add(nt * K_QUADS * 256);
        let rt = rp.add(nt * K_QUADS * 256);

        let mut wa0 = _mm512_setzero_si512();
        let mut wa1 = _mm512_setzero_si512();
        let mut wa2 = _mm512_setzero_si512();
        let mut wa3 = _mm512_setzero_si512();

        let mut ra0 = _mm512_setzero_si512();
        let mut ra1 = _mm512_setzero_si512();
        let mut ra2 = _mm512_setzero_si512();
        let mut ra3 = _mm512_setzero_si512();

        for kq in 0..K_QUADS {
            let vx = _mm512_set1_epi32(*(x.add(kq * 4) as *const i32));
            let vh = _mm512_set1_epi32(*(h.add(kq * 4) as *const i32));
            let wqp = wt.add(kq * 256) as *const __m512i;
            let rqp = rt.add(kq * 256) as *const __m512i;

            wa0 = _mm512_dpbusd_epi32(wa0, _mm512_loadu_si512(wqp), vx);
            wa1 = _mm512_dpbusd_epi32(wa1, _mm512_loadu_si512(wqp.add(1)), vx);
            wa2 = _mm512_dpbusd_epi32(wa2, _mm512_loadu_si512(wqp.add(2)), vx);
            wa3 = _mm512_dpbusd_epi32(wa3, _mm512_loadu_si512(wqp.add(3)), vx);

            ra0 = _mm512_dpbusd_epi32(ra0, _mm512_loadu_si512(rqp), vh);
            ra1 = _mm512_dpbusd_epi32(ra1, _mm512_loadu_si512(rqp.add(1)), vh);
            ra2 = _mm512_dpbusd_epi32(ra2, _mm512_loadu_si512(rqp.add(2)), vh);
            ra3 = _mm512_dpbusd_epi32(ra3, _mm512_loadu_si512(rqp.add(3)), vh);
        }

        let off = nt * 64;
        for (g, (wa, ra)) in [(wa0, ra0), (wa1, ra1), (wa2, ra2), (wa3, ra3)]
            .into_iter()
            .enumerate()
        {
            let goff = off + g * 16;
            let w_part = _mm512_mul_ps(
                _mm512_sub_ps(_mm512_cvtepi32_ps(wa), vx_rs),
                _mm512_mul_ps(vx_sc, _mm512_loadu_ps(ws.add(goff))),
            );
            let r_part = _mm512_mul_ps(
                _mm512_sub_ps(_mm512_cvtepi32_ps(ra), vh_rs),
                _mm512_mul_ps(vh_sc, _mm512_loadu_ps(rs.add(goff))),
            );
            let sum = _mm512_add_ps(_mm512_add_ps(w_part, r_part), _mm512_loadu_ps(b.add(goff)));
            _mm512_storeu_ps(out.add(goff), sum);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn matvec_vnni_parallel(
    n_pad: usize,
    x_i8: &[i8; PRED_H],
    x_sc: f32,
    x_rs: f32,
    wp: &[u8],
    ws: &[f32],
    b: &[f32],
    out: &mut [f32],
    pool: &CcdPool,
) {
    let n_tiles = n_pad / 64;
    let xi_addr = x_i8.as_ptr() as usize;
    let wp_addr = wp.as_ptr() as usize;
    let ws_addr = ws.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let o_addr = out.as_mut_ptr() as usize;

    pool.parallel_for(n_tiles, |_, t0, t1| unsafe {
        joint_out_vnni_tiles_write(
            t0,
            t1,
            xi_addr as *const i8,
            x_sc,
            x_rs,
            wp_addr as *const u8,
            ws_addr as *const f32,
            b_addr as *const f32,
            o_addr as *mut f32,
        );
    });
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn joint_out_vnni_tiles_write(
    t0: usize,
    t1: usize,
    x: *const i8,
    x_scale: f32,
    x_rsum: f32,
    w_vnni: *const u8,
    w_scale: *const f32,
    bias: *const f32,
    out: *mut f32,
) {
    const K_QUADS: usize = PRED_H / 4;
    let vx_scale = _mm512_set1_ps(x_scale);
    let vx_rsum = _mm512_set1_ps(x_rsum);

    for nt in t0..t1 {
        let wt = w_vnni.add(nt * K_QUADS * 256);
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();

        for kq in 0..K_QUADS {
            let va = _mm512_set1_epi32(*(x.add(kq * 4) as *const i32));
            let wp = wt.add(kq * 256) as *const __m512i;
            a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(wp), va);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(wp.add(1)), va);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(wp.add(2)), va);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(wp.add(3)), va);
        }

        let off = nt * 64;
        for (g, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
            let goff = off + g * 16;
            let sc = _mm512_mul_ps(vx_scale, _mm512_loadu_ps(w_scale.add(goff)));
            let f = _mm512_fmadd_ps(
                _mm512_sub_ps(_mm512_cvtepi32_ps(acc), vx_rsum),
                sc,
                _mm512_loadu_ps(bias.add(goff)),
            );
            _mm512_storeu_ps(out.add(goff), f);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_vec_640(src: *const f32, dst_i8: *mut i8) -> (f32, f32) {
    let sign_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let mut vmax = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < PRED_H {
        let v = _mm512_loadu_ps(src.add(i));
        let va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign_mask));
        vmax = _mm512_max_ps(vmax, va);
        i += 16;
    }
    let scale = (_mm512_reduce_max_ps(vmax) / 127.0f32).max(1e-12f32);
    let inv = _mm512_set1_ps(1.0f32 / scale);
    let vmin = _mm512_set1_ps(-127.0f32);
    let vmax_c = _mm512_set1_ps(127.0f32);
    let mut sum_i32 = _mm512_setzero_si512();
    let mut j = 0usize;
    while j < PRED_H {
        let v = _mm512_mul_ps(_mm512_loadu_ps(src.add(j)), inv);
        let q = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(v, vmin), vmax_c));
        sum_i32 = _mm512_add_epi32(sum_i32, q);
        _mm_storeu_si128(dst_i8.add(j) as *mut __m128i, _mm512_cvtepi32_epi8(q));
        j += 16;
    }
    (scale, (_mm512_reduce_add_epi32(sum_i32) as f32) * 128.0f32)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn relu_add_quantize_640(
    enc_proj: *const f32,
    pred_proj: *const f32,
    dst_i8: *mut i8,
) -> (f32, f32) {
    let zero = _mm512_setzero_ps();
    let mut tmp = [0.0f32; PRED_H];
    let mut vmax = zero;
    let mut i = 0usize;
    while i < PRED_H {
        let s = _mm512_max_ps(
            _mm512_add_ps(
                _mm512_loadu_ps(enc_proj.add(i)),
                _mm512_loadu_ps(pred_proj.add(i)),
            ),
            zero,
        );
        _mm512_storeu_ps(tmp.as_mut_ptr().add(i), s);
        vmax = _mm512_max_ps(vmax, s);
        i += 16;
    }
    let scale = (_mm512_reduce_max_ps(vmax) / 127.0f32).max(1e-12f32);
    let inv = _mm512_set1_ps(1.0f32 / scale);
    let cap = _mm512_set1_ps(127.0f32);
    let mut sum_i32 = _mm512_setzero_si512();
    let mut j = 0usize;
    while j < PRED_H {
        let q = _mm512_cvtps_epi32(_mm512_min_ps(
            _mm512_mul_ps(_mm512_loadu_ps(tmp.as_ptr().add(j)), inv),
            cap,
        ));
        sum_i32 = _mm512_add_epi32(sum_i32, q);
        _mm_storeu_si128(dst_i8.add(j) as *mut __m128i, _mm512_cvtepi32_epi8(q));
        j += 16;
    }
    (scale, (_mm512_reduce_add_epi32(sum_i32) as f32) * 128.0f32)
}

#[derive(Clone, Copy)]
struct LocalBest {
    tok_idx: usize,
    tok_val: f32,
    dur_idx: usize,
    dur_val: f32,
}

#[allow(clippy::too_many_arguments)]
fn joint_out_vnni_argmax(
    x_i8: &[i8; PRED_H],
    x_scale: f32,
    x_rsum: f32,
    w_vnni: &[u8],
    w_scale: &[f32],
    bias: &[f32],
    pool: &CcdPool,
) -> (usize, usize) {
    let n_tiles = OUT_PAD / 64; // 129
    let x_addr = x_i8.as_ptr() as usize;
    let w_addr = w_vnni.as_ptr() as usize;
    let ws_addr = w_scale.as_ptr() as usize;
    let b_addr = bias.as_ptr() as usize;

    let mut per_worker = [LocalBest {
        tok_idx: 0,
        tok_val: f32::NEG_INFINITY,
        dur_idx: 0,
        dur_val: f32::NEG_INFINITY,
    }; 32];
    let pw_addr = per_worker.as_mut_ptr() as usize;

    pool.parallel_for(n_tiles, |tid, t0, t1| unsafe {
        let best = joint_out_vnni_tiles_argmax(
            t0,
            t1,
            x_addr as *const i8,
            x_scale,
            x_rsum,
            w_addr as *const u8,
            ws_addr as *const f32,
            b_addr as *const f32,
        );
        *(pw_addr as *mut LocalBest).add(tid) = best;
    });

    let mut best_tok = (0usize, f32::NEG_INFINITY);
    let mut best_dur = (0usize, f32::NEG_INFINITY);
    let used = pool.num_threads().min(n_tiles);
    for b in &per_worker[..used] {
        if b.tok_val > best_tok.1 {
            best_tok = (b.tok_idx, b.tok_val);
        }
        if b.dur_val > best_dur.1 {
            best_dur = (b.dur_idx, b.dur_val);
        }
    }
    (best_tok.0, best_dur.0)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn joint_out_vnni_tiles_argmax(
    t0: usize,
    t1: usize,
    x: *const i8,
    x_scale: f32,
    x_rsum: f32,
    w_vnni: *const u8,
    w_scale: *const f32,
    bias: *const f32,
) -> LocalBest {
    const K_QUADS: usize = PRED_H / 4; // 160
    let vx_scale = _mm512_set1_ps(x_scale);
    let vx_rsum = _mm512_set1_ps(x_rsum);

    let mut best_tok_idx = 0usize;
    let mut best_tok_val = f32::NEG_INFINITY;
    let mut best_dur_idx = 0usize;
    let mut best_dur_val = f32::NEG_INFINITY;
    let mut buf = [0.0f32; 64];

    for nt in t0..t1 {
        let wt = w_vnni.add(nt * K_QUADS * 256);
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();

        let mut kq = 0usize;
        while kq + 2 <= K_QUADS {
            let va0 = _mm512_set1_epi32(*(x.add(kq * 4) as *const i32));
            let wp0 = wt.add(kq * 256) as *const __m512i;
            a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(wp0), va0);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(wp0.add(1)), va0);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(wp0.add(2)), va0);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(wp0.add(3)), va0);

            let va1 = _mm512_set1_epi32(*(x.add((kq + 1) * 4) as *const i32));
            let wp1 = wt.add((kq + 1) * 256) as *const __m512i;
            a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(wp1), va1);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(wp1.add(1)), va1);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(wp1.add(2)), va1);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(wp1.add(3)), va1);
            kq += 2;
        }
        while kq < K_QUADS {
            let va = _mm512_set1_epi32(*(x.add(kq * 4) as *const i32));
            let wp = wt.add(kq * 256) as *const __m512i;
            a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(wp), va);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(wp.add(1)), va);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(wp.add(2)), va);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(wp.add(3)), va);
            kq += 1;
        }

        let off = nt * 64;
        if off + 64 <= VOCAB_SIZE {
            let mut v_best = _mm512_set1_ps(best_tok_val);
            for (g, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
                let goff = off + g * 16;
                let sc = _mm512_mul_ps(vx_scale, _mm512_loadu_ps(w_scale.add(goff)));
                let f = _mm512_fmadd_ps(
                    _mm512_sub_ps(_mm512_cvtepi32_ps(acc), vx_rsum),
                    sc,
                    _mm512_loadu_ps(bias.add(goff)),
                );
                let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(f, v_best);
                if mask != 0 {
                    _mm512_storeu_ps(buf.as_mut_ptr(), f);
                    let mut m = mask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        let v = buf[lane];
                        if v > best_tok_val {
                            best_tok_val = v;
                            best_tok_idx = goff + lane;
                        }
                        m &= m - 1;
                    }
                    v_best = _mm512_set1_ps(best_tok_val);
                }
            }
        } else {
            for (g, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
                let goff = off + g * 16;
                let sc = _mm512_mul_ps(vx_scale, _mm512_loadu_ps(w_scale.add(goff)));
                let f = _mm512_fmadd_ps(
                    _mm512_sub_ps(_mm512_cvtepi32_ps(acc), vx_rsum),
                    sc,
                    _mm512_loadu_ps(bias.add(goff)),
                );
                _mm512_storeu_ps(buf.as_mut_ptr().add(g * 16), f);
            }
            for (i, &v) in buf.iter().enumerate() {
                let idx = off + i;
                if idx < VOCAB_SIZE {
                    if v > best_tok_val {
                        best_tok_val = v;
                        best_tok_idx = idx;
                    }
                } else if idx < OUT_TOTAL && v > best_dur_val {
                    best_dur_val = v;
                    best_dur_idx = idx - VOCAB_SIZE;
                }
            }
        }
    }

    LocalBest {
        tok_idx: best_tok_idx,
        tok_val: best_tok_val,
        dur_idx: best_dur_idx,
        dur_val: best_dur_val,
    }
}

pub fn tokens_to_text_and_words(
    tokens: &[usize],
    frames: &[usize],
    vocab: &[String],
    offset_ms: u64,
) -> (String, Vec<WordTimestamp>) {
    let mut full = String::new();
    let mut words = Vec::new();
    let mut cur_word = String::new();
    let mut cur_start = 0u64;
    let mut cur_end = 0u64;

    for (&tok, &fr) in tokens.iter().zip(frames.iter()) {
        let piece = vocab.get(tok).map(|s| s.as_str()).unwrap_or("");
        if piece.is_empty() || (piece.starts_with("<|") && piece.ends_with("|>")) {
            continue;
        }
        let ms = offset_ms + (fr as u64) * 80;
        let starts_new = piece.starts_with('\u{2581}');
        let clean = piece.trim_start_matches('\u{2581}');

        if starts_new && !cur_word.is_empty() {
            words.push(WordTimestamp {
                word: std::mem::take(&mut cur_word),
                start_ms: cur_start,
                end_ms: cur_end.max(cur_start + 80),
            });
            cur_start = ms;
        } else if cur_word.is_empty() {
            cur_start = ms;
        }
        cur_word.push_str(clean);
        cur_end = ms + 80;

        if starts_new {
            full.push(' ');
        }
        full.push_str(clean);
    }

    if !cur_word.is_empty() {
        words.push(WordTimestamp {
            word: cur_word,
            start_ms: cur_start,
            end_ms: cur_end.max(cur_start + 80),
        });
    }

    (full.trim().to_string(), words)
}
