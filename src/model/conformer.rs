//! 24-layer FastConformer encoder supporting FP32, BF16 (`vdpbf16ps`), and INT8 VNNI (`vpdpbusd`).

use anyhow::Result;

use crate::arena::InferenceArena;
use crate::kernels::{gemm_bf16, gemm_f32, gemm_vnni, ops};
use crate::pool::CcdPool;
use crate::weights::{Precision, ZenWeights};

const D_MODEL: usize = 1024;
const D_FF: usize = 4096;
const N_HEADS: usize = 8;
const HEAD_DIM: usize = 128;

pub enum LinearWeight<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
    Vnni { packed: &'a [u8], scale: &'a [f32] },
}

impl<'a> LinearWeight<'a> {
    fn load(w: &'a ZenWeights, name: &str) -> Result<Self> {
        Ok(match w.precision {
            Precision::F32 => Self::F32(w.slice_f32(name)?),
            Precision::Bf16 => Self::Bf16(w.slice_u16(name)?),
            Precision::Int8Vnni => Self::Vnni {
                packed: w.slice_u8(name)?,
                scale: w.slice_f32(&format!("{name}.scale"))?,
            },
        })
    }
}

pub struct ConformerLayer<'a> {
    pub norm_ff1_w: &'a [f32],
    pub norm_ff1_b: &'a [f32],
    pub ff1_w1: LinearWeight<'a>,
    pub ff1_w2: LinearWeight<'a>,

    pub norm_sa_w: &'a [f32],
    pub norm_sa_b: &'a [f32],
    pub attn_wq: LinearWeight<'a>,
    pub attn_wk: LinearWeight<'a>,
    pub attn_wv: LinearWeight<'a>,
    pub attn_wo: LinearWeight<'a>,
    pub pos_u: &'a [f32],
    pub pos_v: &'a [f32],
    pub p_pos: &'a [f32],
    /// Pre-packed per-head BF16 `[8, p_tiles_per_head, 64, 16, 2]` for fast `vdpbf16ps` attention.
    pub p_pos_bf16_heads: Vec<u16>,
    pub p_tiles_per_head: usize,

    pub norm_conv_w: &'a [f32],
    pub norm_conv_b: &'a [f32],
    pub conv_pw1: LinearWeight<'a>,
    pub conv_dw_w_9xc: Vec<f32>, // transposed [9, 1024] for SIMD across channels
    pub conv_dw_b: &'a [f32],
    pub conv_pw2: LinearWeight<'a>,

    pub norm_ff2_w: &'a [f32],
    pub norm_ff2_b: &'a [f32],
    pub ff2_w1: LinearWeight<'a>,
    pub ff2_w2: LinearWeight<'a>,

    pub norm_out_w: &'a [f32],
    pub norm_out_b: &'a [f32],
}

#[derive(Default, Debug, Clone)]
pub struct EncoderTimings {
    pub ffn_ns: u64,
    pub attn_gemm_ns: u64,
    pub attn_flash_ns: u64,
    pub conv_ns: u64,
    pub norm_quant_ns: u64,
}

pub struct ConformerEncoder<'a> {
    pub layers: Vec<ConformerLayer<'a>>,
    pub max_rel: usize,
    pub norm_eps: f32,
    pub precision: Precision,
}

impl<'a> ConformerEncoder<'a> {
    pub fn load(w: &'a ZenWeights) -> Result<Self> {
        let mut layers = Vec::with_capacity(w.hp.n_layers);
        for l in 0..w.hp.n_layers {
            let dw_raw = w.slice_f32(&format!("l{l}.conv.dw.w"))?; // [1024, 9]
            let mut conv_dw_w_9xc = vec![0.0f32; 9 * D_MODEL];
            for c in 0..D_MODEL {
                for k in 0..9 {
                    conv_dw_w_9xc[k * D_MODEL + c] = dw_raw[c * 9 + k];
                }
            }

            let p_pos = w.slice_f32(&format!("l{l}.attn.p_pos"))?;
            let p_len = 2 * w.hp.max_rel + 1;
            let p_tiles_per_head = p_len.div_ceil(16);
            let mut p_pos_bf16_heads = vec![0u16; N_HEADS * p_tiles_per_head * 64 * 16 * 2];
            for h in 0..N_HEADS {
                for p in 0..p_len {
                    let tile = p / 16;
                    let row16 = p % 16;
                    let src = &p_pos[p * D_MODEL + h * HEAD_DIM..p * D_MODEL + (h + 1) * HEAD_DIM];
                    let dst_tile = &mut p_pos_bf16_heads[(h * p_tiles_per_head + tile) * 2048
                        ..(h * p_tiles_per_head + tile + 1) * 2048];
                    for kp in 0..64 {
                        let u0 = src[kp * 2].to_bits();
                        let b0 = ((u0.wrapping_add(0x7FFFu32 + ((u0 >> 16) & 1))) >> 16) as u16;
                        let u1 = src[kp * 2 + 1].to_bits();
                        let b1 = ((u1.wrapping_add(0x7FFFu32 + ((u1 >> 16) & 1))) >> 16) as u16;
                        dst_tile[kp * 32 + row16 * 2] = b0;
                        dst_tile[kp * 32 + row16 * 2 + 1] = b1;
                    }
                }
            }

            layers.push(ConformerLayer {
                norm_ff1_w: w.slice_f32(&format!("l{l}.norm_ff1.w"))?,
                norm_ff1_b: w.slice_f32(&format!("l{l}.norm_ff1.b"))?,
                ff1_w1: LinearWeight::load(w, &format!("l{l}.ff1.w1"))?,
                ff1_w2: LinearWeight::load(w, &format!("l{l}.ff1.w2"))?,

                norm_sa_w: w.slice_f32(&format!("l{l}.norm_sa.w"))?,
                norm_sa_b: w.slice_f32(&format!("l{l}.norm_sa.b"))?,
                attn_wq: LinearWeight::load(w, &format!("l{l}.attn.wq"))?,
                attn_wk: LinearWeight::load(w, &format!("l{l}.attn.wk"))?,
                attn_wv: LinearWeight::load(w, &format!("l{l}.attn.wv"))?,
                attn_wo: LinearWeight::load(w, &format!("l{l}.attn.wo"))?,
                pos_u: w.slice_f32(&format!("l{l}.attn.pos_u"))?,
                pos_v: w.slice_f32(&format!("l{l}.attn.pos_v"))?,
                p_pos: w.slice_f32(&format!("l{l}.attn.p_pos"))?,
                p_pos_bf16_heads,
                p_tiles_per_head,

                norm_conv_w: w.slice_f32(&format!("l{l}.norm_conv.w"))?,
                norm_conv_b: w.slice_f32(&format!("l{l}.norm_conv.b"))?,
                conv_pw1: LinearWeight::load(w, &format!("l{l}.conv.pw1"))?,
                conv_dw_w_9xc,
                conv_dw_b: w.slice_f32(&format!("l{l}.conv.dw.b"))?,
                conv_pw2: LinearWeight::load(w, &format!("l{l}.conv.pw2"))?,

                norm_ff2_w: w.slice_f32(&format!("l{l}.norm_ff2.w"))?,
                norm_ff2_b: w.slice_f32(&format!("l{l}.norm_ff2.b"))?,
                ff2_w1: LinearWeight::load(w, &format!("l{l}.ff2.w1"))?,
                ff2_w2: LinearWeight::load(w, &format!("l{l}.ff2.w2"))?,

                norm_out_w: w.slice_f32(&format!("l{l}.norm_out.w"))?,
                norm_out_b: w.slice_f32(&format!("l{l}.norm_out.b"))?,
            });
        }

        Ok(Self {
            layers,
            max_rel: w.hp.max_rel,
            norm_eps: w.hp.norm_eps,
            precision: w.precision,
        })
    }

    /// Runs all 24 Conformer layers in-place on `arena.x[..t_len * 1024]`.
    pub fn forward(
        &self,
        t_len: usize,
        arena: &mut InferenceArena,
        pool: &CcdPool,
        profile: bool,
    ) -> EncoderTimings {
        let mut tm = EncoderTimings::default();
        let n_m1024 = t_len * D_MODEL;
        let n_m2048 = t_len * 2048;
        let n_m4096 = t_len * D_FF;

        for layer in &self.layers {
            // 1) FFN1: x += 0.5 * ff1_w2(silu(ff1_w1(norm_ff1(x))))
            let t0 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_norm_and_prep(
                self.precision,
                t_len,
                D_MODEL,
                &arena.x[..n_m1024],
                layer.norm_ff1_w,
                layer.norm_ff1_b,
                self.norm_eps,
                &mut arena.norm[..n_m1024],
                &mut arena.a_bf16[..n_m1024],
                &mut arena.a_i8[..n_m1024],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            if let Some(s) = t0 {
                tm.norm_quant_ns += s.elapsed().as_nanos() as u64;
            }

            let t1 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_linear(
                t_len,
                D_MODEL,
                D_FF,
                &arena.norm[..n_m1024],
                &arena.a_bf16[..n_m1024],
                &arena.a_i8[..n_m1024],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.ff1_w1,
                None,
                &mut arena.ff_hidden[..n_m4096],
                pool,
            );
            run_silu_and_prep(
                self.precision,
                t_len,
                D_FF,
                &mut arena.ff_hidden[..n_m4096],
                &mut arena.a_bf16[..n_m4096],
                &mut arena.a_i8[..n_m4096],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            run_linear(
                t_len,
                D_FF,
                D_MODEL,
                &arena.ff_hidden[..n_m4096],
                &arena.a_bf16[..n_m4096],
                &arena.a_i8[..n_m4096],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.ff1_w2,
                Some((&arena.x[..n_m1024], 0.5f32)),
                &mut arena.y[..n_m1024],
                pool,
            );
            if let Some(s) = t1 {
                tm.ffn_ns += s.elapsed().as_nanos() as u64;
            }

            // 2) Self-Attention: y += wo(RelPosAttn(wq(norm_sa(y)), wk(...), wv(...)))
            let t2 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_norm_and_prep(
                self.precision,
                t_len,
                D_MODEL,
                &arena.y[..n_m1024],
                layer.norm_sa_w,
                layer.norm_sa_b,
                self.norm_eps,
                &mut arena.norm[..n_m1024],
                &mut arena.a_bf16[..n_m1024],
                &mut arena.a_i8[..n_m1024],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            if let Some(s) = t2 {
                tm.norm_quant_ns += s.elapsed().as_nanos() as u64;
            }

            let t3 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let (
                LinearWeight::Vnni {
                    packed: wqp,
                    scale: wqs,
                },
                LinearWeight::Vnni {
                    packed: wkp,
                    scale: wks,
                },
                LinearWeight::Vnni {
                    packed: wvp,
                    scale: wvs,
                },
            ) = (&layer.attn_wq, &layer.attn_wk, &layer.attn_wv)
            {
                gemm_vnni::gemm_vnni_qkv(
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    &arena.a_i8[..n_m1024],
                    &arena.a_scale[..t_len],
                    &arena.a_row_sum[..t_len],
                    wqp,
                    wqs,
                    wkp,
                    wks,
                    wvp,
                    wvs,
                    &mut arena.q[..n_m1024],
                    &mut arena.k[..n_m1024],
                    &mut arena.v[..n_m1024],
                    pool,
                );
            } else {
                run_linear(
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    &arena.norm[..n_m1024],
                    &arena.a_bf16[..n_m1024],
                    &arena.a_i8[..n_m1024],
                    &arena.a_scale[..t_len],
                    &arena.a_row_sum[..t_len],
                    &layer.attn_wq,
                    None,
                    &mut arena.q[..n_m1024],
                    pool,
                );
                run_linear(
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    &arena.norm[..n_m1024],
                    &arena.a_bf16[..n_m1024],
                    &arena.a_i8[..n_m1024],
                    &arena.a_scale[..t_len],
                    &arena.a_row_sum[..t_len],
                    &layer.attn_wk,
                    None,
                    &mut arena.k[..n_m1024],
                    pool,
                );
                run_linear(
                    t_len,
                    D_MODEL,
                    D_MODEL,
                    &arena.norm[..n_m1024],
                    &arena.a_bf16[..n_m1024],
                    &arena.a_i8[..n_m1024],
                    &arena.a_scale[..t_len],
                    &arena.a_row_sum[..t_len],
                    &layer.attn_wv,
                    None,
                    &mut arena.v[..n_m1024],
                    pool,
                );
            }
            if let Some(s) = t3 {
                tm.attn_gemm_ns += s.elapsed().as_nanos() as u64;
            }

            let t4 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if self.precision == Precision::F32 {
                ops::rel_pos_attention(
                    t_len,
                    N_HEADS,
                    HEAD_DIM,
                    self.max_rel,
                    &arena.q[..n_m1024],
                    &arena.k[..n_m1024],
                    &arena.v[..n_m1024],
                    layer.pos_u,
                    layer.pos_v,
                    layer.p_pos,
                    &mut arena.attn_out[..n_m1024],
                    pool,
                );
            } else {
                ops::rel_pos_attention_fast(
                    t_len,
                    N_HEADS,
                    HEAD_DIM,
                    self.max_rel,
                    &arena.q[..n_m1024],
                    &arena.k[..n_m1024],
                    &arena.v[..n_m1024],
                    layer.pos_u,
                    layer.pos_v,
                    &layer.p_pos_bf16_heads,
                    layer.p_tiles_per_head,
                    &mut arena.attn_scratch,
                    &mut arena.attn_out[..n_m1024],
                    pool,
                );
            }
            if let Some(s) = t4 {
                tm.attn_flash_ns += s.elapsed().as_nanos() as u64;
            }

            let t5 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            prep_only(
                self.precision,
                t_len,
                D_MODEL,
                &arena.attn_out[..n_m1024],
                &mut arena.a_bf16[..n_m1024],
                &mut arena.a_i8[..n_m1024],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            run_linear(
                t_len,
                D_MODEL,
                D_MODEL,
                &arena.attn_out[..n_m1024],
                &arena.a_bf16[..n_m1024],
                &arena.a_i8[..n_m1024],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.attn_wo,
                Some((&arena.y[..n_m1024], 1.0f32)),
                &mut arena.x[..n_m1024],
                pool,
            );
            if let Some(s) = t5 {
                tm.attn_gemm_ns += s.elapsed().as_nanos() as u64;
            }

            // 3) Conv Module: x += pw2(silu(dw_conv(glu(pw1(norm_conv(x))))))
            let t6 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_norm_and_prep(
                self.precision,
                t_len,
                D_MODEL,
                &arena.x[..n_m1024],
                layer.norm_conv_w,
                layer.norm_conv_b,
                self.norm_eps,
                &mut arena.norm[..n_m1024],
                &mut arena.a_bf16[..n_m1024],
                &mut arena.a_i8[..n_m1024],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            if let Some(s) = t6 {
                tm.norm_quant_ns += s.elapsed().as_nanos() as u64;
            }

            let t7 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_linear(
                t_len,
                D_MODEL,
                2048,
                &arena.norm[..n_m1024],
                &arena.a_bf16[..n_m1024],
                &arena.a_i8[..n_m1024],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.conv_pw1,
                None,
                &mut arena.ff_hidden[..n_m2048],
                pool,
            );
            ops::glu(
                t_len,
                D_MODEL,
                &arena.ff_hidden[..n_m2048],
                &mut arena.q[..n_m1024],
                pool,
            );
            if self.precision == Precision::Int8Vnni {
                ops::depthwise_conv1d_k9_silu_quantize_i8(
                    t_len,
                    D_MODEL,
                    &arena.q[..n_m1024],
                    &layer.conv_dw_w_9xc,
                    layer.conv_dw_b,
                    &mut arena.k[..n_m1024],
                    &mut arena.a_i8[..n_m1024],
                    &mut arena.a_scale[..t_len],
                    &mut arena.a_row_sum[..t_len],
                    pool,
                );
            } else {
                ops::depthwise_conv1d_k9_silu(
                    t_len,
                    D_MODEL,
                    &arena.q[..n_m1024],
                    &layer.conv_dw_w_9xc,
                    layer.conv_dw_b,
                    &mut arena.k[..n_m1024],
                    pool,
                );
                prep_only(
                    self.precision,
                    t_len,
                    D_MODEL,
                    &arena.k[..n_m1024],
                    &mut arena.a_bf16[..n_m1024],
                    &mut arena.a_i8[..n_m1024],
                    &mut arena.a_scale[..t_len],
                    &mut arena.a_row_sum[..t_len],
                    pool,
                );
            }
            run_linear(
                t_len,
                D_MODEL,
                D_MODEL,
                &arena.k[..n_m1024],
                &arena.a_bf16[..n_m1024],
                &arena.a_i8[..n_m1024],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.conv_pw2,
                Some((&arena.x[..n_m1024], 1.0f32)),
                &mut arena.y[..n_m1024],
                pool,
            );
            if let Some(s) = t7 {
                tm.conv_ns += s.elapsed().as_nanos() as u64;
            }

            // 4) FFN2: y += 0.5 * ff2_w2(silu(ff2_w1(norm_ff2(y))))
            let t8 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_norm_and_prep(
                self.precision,
                t_len,
                D_MODEL,
                &arena.y[..n_m1024],
                layer.norm_ff2_w,
                layer.norm_ff2_b,
                self.norm_eps,
                &mut arena.norm[..n_m1024],
                &mut arena.a_bf16[..n_m1024],
                &mut arena.a_i8[..n_m1024],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            if let Some(s) = t8 {
                tm.norm_quant_ns += s.elapsed().as_nanos() as u64;
            }

            let t9 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            run_linear(
                t_len,
                D_MODEL,
                D_FF,
                &arena.norm[..n_m1024],
                &arena.a_bf16[..n_m1024],
                &arena.a_i8[..n_m1024],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.ff2_w1,
                None,
                &mut arena.ff_hidden[..n_m4096],
                pool,
            );
            run_silu_and_prep(
                self.precision,
                t_len,
                D_FF,
                &mut arena.ff_hidden[..n_m4096],
                &mut arena.a_bf16[..n_m4096],
                &mut arena.a_i8[..n_m4096],
                &mut arena.a_scale[..t_len],
                &mut arena.a_row_sum[..t_len],
                pool,
            );
            run_linear(
                t_len,
                D_FF,
                D_MODEL,
                &arena.ff_hidden[..n_m4096],
                &arena.a_bf16[..n_m4096],
                &arena.a_i8[..n_m4096],
                &arena.a_scale[..t_len],
                &arena.a_row_sum[..t_len],
                &layer.ff2_w2,
                Some((&arena.y[..n_m1024], 0.5f32)),
                &mut arena.ff_out[..n_m1024],
                pool,
            );
            if let Some(s) = t9 {
                tm.ffn_ns += s.elapsed().as_nanos() as u64;
            }

            // 5) norm_out -> arena.x
            let t10 = if profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            ops::layer_norm(
                t_len,
                D_MODEL,
                &arena.ff_out[..n_m1024],
                layer.norm_out_w,
                layer.norm_out_b,
                self.norm_eps,
                &mut arena.x[..n_m1024],
                pool,
            );
            if let Some(s) = t10 {
                tm.norm_quant_ns += s.elapsed().as_nanos() as u64;
            }
        }

        tm
    }
}

#[allow(clippy::too_many_arguments)]
fn run_norm_and_prep(
    prec: Precision,
    rows: usize,
    dim: usize,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    norm_out: &mut [f32],
    a_bf16: &mut [u16],
    a_i8: &mut [i8],
    a_scale: &mut [f32],
    a_row_sum: &mut [f32],
    pool: &CcdPool,
) {
    match prec {
        Precision::F32 => ops::layer_norm(rows, dim, x, w, b, eps, norm_out, pool),
        Precision::Bf16 => {
            ops::layer_norm(rows, dim, x, w, b, eps, norm_out, pool);
            gemm_bf16::quantize_f32_to_bf16(norm_out, a_bf16);
        }
        Precision::Int8Vnni => {
            ops::layer_norm_quantize_i8(
                rows, dim, x, w, b, eps, norm_out, a_i8, a_scale, a_row_sum, pool,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_silu_and_prep(
    prec: Precision,
    rows: usize,
    dim: usize,
    buf: &mut [f32],
    a_bf16: &mut [u16],
    a_i8: &mut [i8],
    a_scale: &mut [f32],
    a_row_sum: &mut [f32],
    pool: &CcdPool,
) {
    match prec {
        Precision::F32 => ops::silu_inplace(rows, dim, buf, pool),
        Precision::Bf16 => {
            ops::silu_inplace(rows, dim, buf, pool);
            gemm_bf16::quantize_f32_to_bf16(buf, a_bf16);
        }
        Precision::Int8Vnni => {
            ops::silu_and_quantize_i8(rows, dim, buf, a_i8, a_scale, a_row_sum, pool);
        }
    }
}

fn prep_only(
    prec: Precision,
    rows: usize,
    dim: usize,
    x: &[f32],
    a_bf16: &mut [u16],
    a_i8: &mut [i8],
    a_scale: &mut [f32],
    a_row_sum: &mut [f32],
    pool: &CcdPool,
) {
    match prec {
        Precision::F32 => {}
        Precision::Bf16 => gemm_bf16::quantize_f32_to_bf16(x, a_bf16),
        Precision::Int8Vnni => {
            gemm_vnni::quantize_rows_i8(rows, dim, x, a_i8, a_scale, a_row_sum, pool)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_linear(
    m: usize,
    k: usize,
    n: usize,
    a_f32: &[f32],
    a_bf16: &[u16],
    a_i8: &[i8],
    a_scale: &[f32],
    a_row_sum: &[f32],
    w: &LinearWeight<'_>,
    residual: Option<(&[f32], f32)>,
    out: &mut [f32],
    pool: &CcdPool,
) {
    match w {
        LinearWeight::F32(bp) => gemm_f32::gemm_f32(m, k, n, a_f32, bp, None, residual, out, pool),
        LinearWeight::Bf16(bp) => {
            gemm_bf16::gemm_bf16(m, k, n, a_bf16, bp, None, residual, out, pool)
        }
        LinearWeight::Vnni { packed, scale } => gemm_vnni::gemm_vnni(
            m, k, n, a_i8, a_scale, a_row_sum, packed, scale, None, residual, out, pool,
        ),
    }
}
