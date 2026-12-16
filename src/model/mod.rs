pub mod conformer;
pub mod subsampling;
pub mod tdt;

use std::time::Instant;

use anyhow::Result;

use crate::arena::InferenceArena;
use crate::audio::{decode_audio_bytes, MelExtractor, TARGET_SAMPLE_RATE};
use crate::pool::CcdPool;
use crate::weights::ZenWeights;
use conformer::{ConformerEncoder, EncoderTimings};
use subsampling::{run_subsampling, SubsamplingWeights};
use tdt::{tokens_to_text_and_words, TdtDecoder, WordTimestamp};

/// Max samples per encoder chunk (~60s at 16 kHz -> ~750 frames <= max_rel=1024).
const CHUNK_SAMPLES: usize = 60 * TARGET_SAMPLE_RATE as usize;

#[derive(Debug, Clone, serde::Serialize)]
pub struct TranscribeStats {
    pub audio_secs: f64,
    pub decode_ms: f64,
    pub mel_ms: f64,
    pub subsampling_ms: f64,
    pub encoder_ms: f64,
    pub tdt_ms: f64,
    pub total_ms: f64,
    pub rtfx: f64,
    pub enc_ffn_ms: f64,
    pub enc_attn_gemm_ms: f64,
    pub enc_attn_flash_ms: f64,
    pub enc_conv_ms: f64,
    pub enc_norm_quant_ms: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub words: Vec<WordTimestamp>,
    pub duration_secs: f64,
    pub stats: TranscribeStats,
}

pub struct ParakeetEngine<'a> {
    pub weights: &'a ZenWeights,
    pub mel: MelExtractor,
    pub sub: SubsamplingWeights<'a>,
    pub enc: ConformerEncoder<'a>,
    pub tdt: TdtDecoder<'a>,
}

impl<'a> ParakeetEngine<'a> {
    pub fn new(weights: &'a ZenWeights) -> Result<Self> {
        let hann = weights.slice_f32("mel.hann_window")?;
        let fb = weights.slice_f32("mel.filterbank")?;
        let mel = MelExtractor::new(hann, fb)?;
        let sub = SubsamplingWeights::load(weights)?;
        let enc = ConformerEncoder::load(weights)?;
        let tdt = TdtDecoder::load(weights)?;
        Ok(Self {
            weights,
            mel,
            sub,
            enc,
            tdt,
        })
    }

    /// Runs transcription on raw audio bytes (WAV, MP3, FLAC, OGG, AAC).
    pub fn transcribe_bytes(
        &self,
        bytes: &[u8],
        hint_ext: Option<&str>,
        arena: &mut InferenceArena,
        pool: &CcdPool,
        profile: bool,
    ) -> Result<TranscriptionResult> {
        let t0 = Instant::now();
        let samples = decode_audio_bytes(bytes, hint_ext)?;
        let decode_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut res = self.transcribe_samples(&samples, arena, pool, profile)?;
        res.stats.decode_ms = decode_ms;
        res.stats.total_ms += decode_ms;
        res.stats.rtfx = if res.stats.total_ms > 0.0 {
            (res.duration_secs * 1000.0) / res.stats.total_ms
        } else {
            0.0
        };
        Ok(res)
    }

    /// Runs transcription on 16 kHz mono `f32` PCM samples.
    pub fn transcribe_samples(
        &self,
        samples: &[f32],
        arena: &mut InferenceArena,
        pool: &CcdPool,
        profile: bool,
    ) -> Result<TranscriptionResult> {
        let t_start = Instant::now();
        let audio_secs = samples.len() as f64 / TARGET_SAMPLE_RATE as f64;
        if samples.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                words: Vec::new(),
                duration_secs: 0.0,
                stats: TranscribeStats {
                    audio_secs: 0.0,
                    decode_ms: 0.0,
                    mel_ms: 0.0,
                    subsampling_ms: 0.0,
                    encoder_ms: 0.0,
                    tdt_ms: 0.0,
                    total_ms: 0.0,
                    rtfx: 0.0,
                    enc_ffn_ms: 0.0,
                    enc_attn_gemm_ms: 0.0,
                    enc_attn_flash_ms: 0.0,
                    enc_conv_ms: 0.0,
                    enc_norm_quant_ms: 0.0,
                },
            });
        }

        let mut all_text = String::new();
        let mut all_words = Vec::new();
        let mut mel_ms = 0.0f64;
        let mut sub_ms = 0.0f64;
        let mut enc_ms = 0.0f64;
        let mut tdt_ms = 0.0f64;
        let mut enc_tm = EncoderTimings::default();

        // Split long audio into <=60s chunks (finding quiet energy valley near split boundary when > 60s).
        let chunks = split_audio_chunks(samples, CHUNK_SAMPLES);
        for (start_sample, end_sample) in chunks {
            let chunk = &samples[start_sample..end_sample];
            let offset_ms = ((start_sample as f64 / TARGET_SAMPLE_RATE as f64) * 1000.0) as u64;

            let tm0 = Instant::now();
            let (mel_feats, t_mel) = self.mel.compute(chunk, Some(pool));
            mel_ms += tm0.elapsed().as_secs_f64() * 1e3;

            arena.ensure_capacity(t_mel);

            let ts0 = Instant::now();
            let t_enc = run_subsampling(&self.sub, &mel_feats, t_mel, arena, pool);
            sub_ms += ts0.elapsed().as_secs_f64() * 1e3;

            let te0 = Instant::now();
            let tm = self.enc.forward(t_enc, arena, pool, profile);
            enc_ms += te0.elapsed().as_secs_f64() * 1e3;
            enc_tm.ffn_ns += tm.ffn_ns;
            enc_tm.attn_gemm_ns += tm.attn_gemm_ns;
            enc_tm.attn_flash_ns += tm.attn_flash_ns;
            enc_tm.conv_ns += tm.conv_ns;
            enc_tm.norm_quant_ns += tm.norm_quant_ns;

            let td0 = Instant::now();
            let dec =
                self.tdt
                    .greedy_decode(&arena.x[..t_enc * 1024], t_enc, &self.weights.vocab, pool);
            let (_, chunk_words) =
                tokens_to_text_and_words(&dec.tokens, &dec.frames, &self.weights.vocab, offset_ms);
            tdt_ms += td0.elapsed().as_secs_f64() * 1e3;

            if !dec.text.is_empty() {
                if !all_text.is_empty() {
                    all_text.push(' ');
                }
                all_text.push_str(&dec.text);
            }
            all_words.extend(chunk_words);
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
        let rtfx = if total_ms > 0.0 {
            (audio_secs * 1000.0) / total_ms
        } else {
            0.0
        };

        Ok(TranscriptionResult {
            text: all_text,
            words: all_words,
            duration_secs: audio_secs,
            stats: TranscribeStats {
                audio_secs,
                decode_ms: 0.0,
                mel_ms,
                subsampling_ms: sub_ms,
                encoder_ms: enc_ms,
                tdt_ms,
                total_ms,
                rtfx,
                enc_ffn_ms: enc_tm.ffn_ns as f64 / 1e6,
                enc_attn_gemm_ms: enc_tm.attn_gemm_ns as f64 / 1e6,
                enc_attn_flash_ms: enc_tm.attn_flash_ns as f64 / 1e6,
                enc_conv_ms: enc_tm.conv_ns as f64 / 1e6,
                enc_norm_quant_ms: enc_tm.norm_quant_ns as f64 / 1e6,
            },
        })
    }

    /// Exposes raw `[t_enc, 1024]` encoder output for golden ONNX comparison tests.
    pub fn run_encoder_only(
        &self,
        samples: &[f32],
        arena: &mut InferenceArena,
        pool: &CcdPool,
    ) -> usize {
        let (mel_feats, t_mel) = self.mel.compute(samples, Some(pool));
        arena.ensure_capacity(t_mel);
        let t_enc = run_subsampling(&self.sub, &mel_feats, t_mel, arena, pool);
        self.enc.forward(t_enc, arena, pool, false);
        t_enc
    }
}

/// Splits long audio at low-energy boundaries near `max_chunk` samples.
fn split_audio_chunks(samples: &[f32], max_chunk: usize) -> Vec<(usize, usize)> {
    if samples.len() <= max_chunk {
        return vec![(0, samples.len())];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let search_win = 3 * TARGET_SAMPLE_RATE as usize; // look back up to 3s for quietest 20ms frame
    let win = 320usize; // 20ms

    while start < samples.len() {
        let hard_end = (start + max_chunk).min(samples.len());
        if hard_end == samples.len() {
            chunks.push((start, hard_end));
            break;
        }
        let search_lo = hard_end
            .saturating_sub(search_win)
            .max(start + max_chunk / 2);
        let mut best_pos = hard_end;
        let mut best_energy = f32::MAX;
        let mut pos = search_lo;
        while pos + win <= hard_end {
            let mut e = 0.0f32;
            for &s in &samples[pos..pos + win] {
                e += s * s;
            }
            if e < best_energy {
                best_energy = e;
                best_pos = pos + win / 2;
            }
            pos += win;
        }
        chunks.push((start, best_pos));
        start = best_pos;
    }
    chunks
}
