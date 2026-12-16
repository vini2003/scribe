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

/// Target samples per encoder chunk (~30s at 16 kHz -> ~375 frames, peak Zen 5 efficiency).
pub const CHUNK_SAMPLES: usize = 30 * TARGET_SAMPLE_RATE as usize;
/// Max audio length kept as a single chunk before splitting (~35s at 16 kHz).
pub const SINGLE_CHUNK_MAX: usize = 35 * TARGET_SAMPLE_RATE as usize;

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

        // Split long audio into balanced ~30s chunks (quiet energy valley near boundary when > 35s).
        let chunks = split_audio_chunks_balanced(samples, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 1);
        for (start_sample, end_sample) in chunks {
            let chunk = &samples[start_sample..end_sample];
            let offset_ms = ((start_sample as f64 / TARGET_SAMPLE_RATE as f64) * 1000.0) as u64;
            let res = self.transcribe_chunk_samples(chunk, offset_ms, arena, pool, profile)?;
            mel_ms += res.stats.mel_ms;
            sub_ms += res.stats.subsampling_ms;
            enc_ms += res.stats.encoder_ms;
            tdt_ms += res.stats.tdt_ms;
            enc_tm.ffn_ns += (res.stats.enc_ffn_ms * 1e6) as u64;
            enc_tm.attn_gemm_ns += (res.stats.enc_attn_gemm_ms * 1e6) as u64;
            enc_tm.attn_flash_ns += (res.stats.enc_attn_flash_ms * 1e6) as u64;
            enc_tm.conv_ns += (res.stats.enc_conv_ms * 1e6) as u64;
            enc_tm.norm_quant_ns += (res.stats.enc_norm_quant_ms * 1e6) as u64;

            if !res.text.is_empty() {
                if !all_text.is_empty() {
                    all_text.push(' ');
                }
                all_text.push_str(&res.text);
            }
            all_words.extend(res.words);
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

    /// Runs transcription on a single pre-sliced 16 kHz mono chunk (`<= ~35s` recommended).
    pub fn transcribe_chunk_samples(
        &self,
        chunk: &[f32],
        offset_ms: u64,
        arena: &mut InferenceArena,
        pool: &CcdPool,
        profile: bool,
    ) -> Result<TranscriptionResult> {
        let t_start = Instant::now();
        let audio_secs = chunk.len() as f64 / TARGET_SAMPLE_RATE as f64;
        if chunk.is_empty() {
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

        let tm0 = Instant::now();
        let (mel_feats, t_mel) = self.mel.compute(chunk, Some(pool));
        let mel_ms = tm0.elapsed().as_secs_f64() * 1e3;

        arena.ensure_capacity(t_mel);

        let ts0 = Instant::now();
        let t_enc = run_subsampling(&self.sub, &mel_feats, t_mel, arena, pool);
        let sub_ms = ts0.elapsed().as_secs_f64() * 1e3;

        let te0 = Instant::now();
        let enc_tm = self.enc.forward(t_enc, arena, pool, profile);
        let enc_ms = te0.elapsed().as_secs_f64() * 1e3;

        let td0 = Instant::now();
        let dec = self
            .tdt
            .greedy_decode(t_enc, arena, &self.weights.vocab, pool);
        let (_, chunk_words) =
            tokens_to_text_and_words(&dec.tokens, &dec.frames, &self.weights.vocab, offset_ms);
        let tdt_ms = td0.elapsed().as_secs_f64() * 1e3;

        let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
        let rtfx = if total_ms > 0.0 {
            (audio_secs * 1000.0) / total_ms
        } else {
            0.0
        };

        Ok(TranscriptionResult {
            text: dec.text,
            words: chunk_words,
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

/// Splits long audio into balanced chunks near `target_chunk` samples, finding quiet
/// 20 ms energy valleys near interior split boundaries when `samples.len() > single_max`.
pub fn split_audio_chunks_balanced(
    samples: &[f32],
    target_chunk: usize,
    single_max: usize,
    num_workers: usize,
) -> Vec<(usize, usize)> {
    if samples.is_empty() {
        return Vec::new();
    }
    if samples.len() <= single_max {
        return vec![(0, samples.len())];
    }

    let mut n_chunks = samples.len().div_ceil(target_chunk).max(2);
    if num_workers >= 2 && n_chunks > 1 && !n_chunks.is_multiple_of(num_workers) {
        let rounded = n_chunks.div_ceil(num_workers) * num_workers;
        if samples.len() / rounded >= 15 * TARGET_SAMPLE_RATE as usize {
            n_chunks = rounded;
        }
    }

    let mut chunks = Vec::with_capacity(n_chunks);
    let mut start = 0usize;
    let search_radius = 4 * TARGET_SAMPLE_RATE as usize;
    let win = 320usize; // 20 ms
    let min_chunk = (8 * TARGET_SAMPLE_RATE as usize).min(samples.len() / (n_chunks * 2));

    for k in 1..n_chunks {
        let ideal = (k * samples.len()) / n_chunks;
        let lo_bound = start + min_chunk;
        let hi_bound = samples.len().saturating_sub(min_chunk * (n_chunks - k));
        let search_lo = ideal.saturating_sub(search_radius).max(lo_bound);
        let search_hi = (ideal + search_radius).min(hi_bound);

        let mut best_pos = ideal.clamp(lo_bound, hi_bound.max(lo_bound));
        if search_lo + win <= search_hi {
            let mut best_energy = f32::MAX;
            let mut pos = search_lo;
            while pos + win <= search_hi {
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
        }
        chunks.push((start, best_pos));
        start = best_pos;
    }
    chunks.push((start, samples.len()));
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_audio_chunks_balanced() {
        assert!(split_audio_chunks_balanced(&[], CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2).is_empty());

        let s30 = vec![0.1f32; 30 * 16_000];
        assert_eq!(
            split_audio_chunks_balanced(&s30, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2),
            vec![(0, s30.len())]
        );

        let s35 = vec![0.1f32; 35 * 16_000];
        assert_eq!(
            split_audio_chunks_balanced(&s35, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2),
            vec![(0, s35.len())]
        );

        let mut s60 = vec![0.5f32; 60 * 16_000];
        // Carve a silent valley right at 29.0s (within ±4s of 30.0s ideal split)
        let valley_start = 29 * 16_000;
        s60[valley_start..valley_start + 640].fill(0.0);
        let c60 = split_audio_chunks_balanced(&s60, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2);
        assert_eq!(c60.len(), 2);
        assert_eq!(c60[0].0, 0);
        assert_eq!(c60[0].1, c60[1].0);
        assert_eq!(c60[1].1, s60.len());
        assert!(
            c60[0].1 >= valley_start && c60[0].1 <= valley_start + 640,
            "expected split inside silent valley, got {}",
            c60[0].1
        );

        let s75 = vec![0.1f32; 75 * 16_000];
        let c75 = split_audio_chunks_balanced(&s75, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2);
        assert_eq!(c75.len(), 4);
        assert_eq!(c75.first().unwrap().0, 0);
        assert_eq!(c75.last().unwrap().1, s75.len());
        for w in c75.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }

        let s300 = vec![0.1f32; 300 * 16_000];
        let c300 = split_audio_chunks_balanced(&s300, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2);
        assert_eq!(c300.len(), 10);
        assert_eq!(c300.first().unwrap().0, 0);
        assert_eq!(c300.last().unwrap().1, s300.len());
        for w in c300.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
    }
}
