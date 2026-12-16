//! Zero-subprocess in-process audio decoding, resampling, and NeMo-128 Log-Mel extraction.
//!
//! Matches `nemo128.onnx` bit-accurately (< 1e-4 max error):
//!   - 16 kHz mono float32
//!   - Pre-emphasis: 0.97 (`y[0] = x[0]`, `y[i] = x[i] - 0.97 * x[i-1]`)
//!   - Reflect pad: 256 samples left & right
//!   - 512-point Hann-windowed STFT, hop=160, power = re^2 + im^2
//!   - 128-bin Mel filterbank + `ln(mel + 5.960464477539063e-08)`
//!   - Per-feature Bessel normalization (`var / (T - 1)`, `std + 1e-5`)

use std::io::Cursor;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::pool::CcdPool;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 512;
const HOP_LENGTH: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1; // 257
const N_MELS: usize = 128;
const PREEMPH: f32 = 0.97;
const LOG_EPS: f32 = 5.960_464_5e-8;
const NORM_EPS: f32 = 1e-5;

pub struct MelExtractor {
    fft: Arc<dyn Fft<f32>>,
    hann_window: Vec<f32>,
    /// Mel filterbank `[128, 257]` padded to `272` floats per row (17 * 16) for clean AVX-512 dot products.
    mel_fb_padded: Vec<f32>,
}

impl MelExtractor {
    pub fn new(hann_window: &[f32], mel_fb_128x257: &[f32]) -> Result<Self> {
        if hann_window.len() != N_FFT {
            bail!("expected 512-elem hann window, got {}", hann_window.len());
        }
        if mel_fb_128x257.len() != N_MELS * N_BINS {
            bail!(
                "expected 128x257 mel filterbank, got {}",
                mel_fb_128x257.len()
            );
        }
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);

        // Pad 257 -> 272 (multiple of 16) with zeros.
        let padded_k = 272usize;
        let mut mel_fb_padded = vec![0.0f32; N_MELS * padded_k];
        for m in 0..N_MELS {
            mel_fb_padded[m * padded_k..m * padded_k + N_BINS]
                .copy_from_slice(&mel_fb_128x257[m * N_BINS..(m + 1) * N_BINS]);
        }

        Ok(Self {
            fft,
            hann_window: hann_window.to_vec(),
            mel_fb_padded,
        })
    }

    /// Computes `[128, T]` normalized log-mel features where `T = samples.len() / 160 + 1`.
    pub fn compute(&self, samples: &[f32], pool: Option<&CcdPool>) -> (Vec<f32>, usize) {
        let n = samples.len();
        if n == 0 {
            return (vec![0.0f32; N_MELS], 1);
        }
        let t_frames = n / HOP_LENGTH + 1;
        let pad = N_FFT / 2; // 256

        // Step 1: Pre-emphasis + Reflect padding directly into a single contiguous buffer of length `n + 512`.
        let mut padded = vec![0.0f32; n + 2 * pad];
        padded[pad] = samples[0];
        for i in 1..n {
            padded[pad + i] = samples[i] - PREEMPH * samples[i - 1];
        }
        for i in 0..pad {
            let src = reflect_idx(pad as isize - i as isize, n);
            padded[i] = padded[pad + src];
        }
        for i in 0..pad {
            let src = reflect_idx((n as isize) - 2 - (i as isize), n);
            padded[pad + n + i] = padded[pad + src];
        }

        // Step 2: Frame STFT + power + Mel + Log in parallel across frames.
        // Output stored temporarily frame-major `[t_frames, 128]`, then transposed & normalized to `[128, t_frames]`.
        let mut log_mel_tm = vec![0.0f32; t_frames * N_MELS];
        let mel_fb = &self.mel_fb_padded;
        let win = &self.hann_window;
        let fft = &self.fft;

        let process_chunk = |start_t: usize, out_slice: &mut [f32]| {
            let mut fft_buf = vec![Complex32::new(0.0, 0.0); N_FFT];
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
            let mut pow = [0.0f32; 272];

            for (local_t, dst_frame) in out_slice.as_chunks_mut::<N_MELS>().0.iter_mut().enumerate()
            {
                let t = start_t + local_t;
                let off = t * HOP_LENGTH;
                for i in 0..N_FFT {
                    fft_buf[i] = Complex32::new(padded[off + i] * win[i], 0.0);
                }
                fft.process_with_scratch(&mut fft_buf, &mut scratch);
                for k in 0..N_BINS {
                    let c = fft_buf[k];
                    pow[k] = c.re * c.re + c.im * c.im;
                }
                for m in 0..N_MELS {
                    let row = &mel_fb[m * 272..(m + 1) * 272];
                    let acc = dot_272(&pow, row);
                    dst_frame[m] = (acc + LOG_EPS).ln();
                }
            }
        };

        if let Some(pool) = pool {
            if t_frames >= 64 {
                let n_workers = pool.num_threads().min(t_frames / 16).max(1);
                let chunk_t = t_frames.div_ceil(n_workers);
                let base_ptr = log_mel_tm.as_mut_ptr() as usize;
                pool.parallel_for(n_workers, |_, s, e| {
                    for w in s..e {
                        let t0 = w * chunk_t;
                        let t1 = (t0 + chunk_t).min(t_frames);
                        if t0 < t1 {
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut f32).add(t0 * N_MELS),
                                    (t1 - t0) * N_MELS,
                                )
                            };
                            process_chunk(t0, slice);
                        }
                    }
                });
            } else {
                process_chunk(0, &mut log_mel_tm);
            }
        } else {
            process_chunk(0, &mut log_mel_tm);
        }

        // Step 3: Transpose to [128, t_frames] + Bessel-corrected per-feature normalization.
        let mut out = vec![0.0f32; N_MELS * t_frames];
        if t_frames <= 1 {
            return (out, t_frames);
        }
        let inv_n = 1.0f64 / (t_frames as f64);
        let denom_var = (t_frames - 1) as f64;
        let src_addr = log_mel_tm.as_ptr() as usize;
        let dst_addr = out.as_mut_ptr() as usize;

        let norm_bins = |m0: usize, m1: usize| unsafe {
            let src = src_addr as *const f32;
            let dst_base = dst_addr as *mut f32;
            for m in m0..m1 {
                let mut sum = 0.0f64;
                for t in 0..t_frames {
                    sum += *src.add(t * N_MELS + m) as f64;
                }
                let mean = (sum * inv_n) as f32;
                let mut sq_sum = 0.0f64;
                for t in 0..t_frames {
                    let d = (*src.add(t * N_MELS + m) - mean) as f64;
                    sq_sum += d * d;
                }
                let std = ((sq_sum / denom_var).sqrt() as f32) + NORM_EPS;
                let inv_std = 1.0f32 / std;
                let dst = dst_base.add(m * t_frames);
                for t in 0..t_frames {
                    *dst.add(t) = (*src.add(t * N_MELS + m) - mean) * inv_std;
                }
            }
        };

        if let Some(pool) = pool {
            if t_frames >= 64 {
                pool.parallel_for(N_MELS, |_, m0, m1| norm_bins(m0, m1));
            } else {
                norm_bins(0, N_MELS);
            }
        } else {
            norm_bins(0, N_MELS);
        }

        (out, t_frames)
    }
}

#[inline]
fn reflect_idx(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        }
        if idx > last {
            idx = 2 * last - idx;
        }
    }
    idx as usize
}

#[inline]
fn dot_272(a: &[f32; 272], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { dot_272_avx512(a.as_ptr(), b.as_ptr()) };
        }
    }
    let mut s = 0.0f32;
    for i in 0..272 {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_272_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < 256 {
        let va0 = _mm512_loadu_ps(a.add(i));
        let vb0 = _mm512_loadu_ps(b.add(i));
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm512_loadu_ps(a.add(i + 16));
        let vb1 = _mm512_loadu_ps(b.add(i + 16));
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
        i += 32;
    }
    let va_tail = _mm512_loadu_ps(a.add(256));
    let vb_tail = _mm512_loadu_ps(b.add(256));
    acc0 = _mm512_fmadd_ps(va_tail, vb_tail, acc0);
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}

/// Decodes arbitrary compressed or uncompressed audio bytes (WAV, MP3, FLAC, OGG, M4A/AAC)
/// in-process to 16 kHz mono `f32` PCM.
pub fn decode_audio_bytes(bytes: &[u8], hint_ext: Option<&str>) -> Result<Vec<f32>> {
    // Fast-path: uncompressed 16-bit PCM WAV (avoid symphonia container overhead on hot WAV requests).
    if let Some(pcm) = try_fast_wav_s16(bytes) {
        return Ok(pcm);
    }

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = hint_ext {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("unsupported or unreadable audio container")?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .context("no audio track found in media")?;
    let track_id = track.id;
    let src_rate = track.codec_params.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("unsupported audio codec")?;

    let mut mono = Vec::<f32>::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let frames = decoded.frames();
        if sample_buf
            .as_ref()
            .map(|b| b.capacity() < frames * ch)
            .unwrap_or(true)
        {
            sample_buf = Some(SampleBuffer::<f32>::new(frames as u64, spec));
        }
        let buf = sample_buf.as_mut().unwrap();
        buf.copy_interleaved_ref(decoded);
        let samples = buf.samples();
        if ch == 1 {
            mono.extend_from_slice(samples);
        } else {
            let inv_ch = 1.0f32 / (ch as f32);
            mono.reserve(frames);
            for frame in samples.chunks_exact(ch) {
                let sum: f32 = frame.iter().sum();
                mono.push(sum * inv_ch);
            }
        }
    }

    if mono.is_empty() {
        bail!("decoded audio contained 0 samples");
    }

    if src_rate == TARGET_SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, src_rate, TARGET_SAMPLE_RATE))
    }
}

/// Converts raw little-endian signed 16-bit PCM bytes (`i16`) to normalized `f32` samples.
pub fn pcm16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = vec![0.0f32; n];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
        {
            unsafe { pcm16le_to_f32_avx512(bytes.as_ptr(), out.as_mut_ptr(), n) };
            return out;
        }
    }
    let scale = 1.0f32 / 32768.0f32;
    for (ch, dst) in bytes.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *dst = i16::from_le_bytes(*ch) as f32 * scale;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pcm16le_to_f32_avx512(src: *const u8, dst: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let scale = _mm512_set1_ps(1.0f32 / 32768.0f32);
    let mut i = 0usize;
    while i + 16 <= n {
        let raw = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
        let fv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(raw)), scale);
        _mm512_storeu_ps(dst.add(i), fv);
        i += 16;
    }
    while i < n {
        let b0 = *src.add(i * 2);
        let b1 = *src.add(i * 2 + 1);
        *dst.add(i) = i16::from_le_bytes([b0, b1]) as f32 * (1.0f32 / 32768.0f32);
        i += 1;
    }
}

fn try_fast_wav_s16(bytes: &[u8]) -> Option<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(sz)?.min(bytes.len());
        if id == b"fmt " && payload_end - payload_start >= 16 {
            let fmt = &bytes[payload_start..payload_end];
            audio_fmt = u16::from_le_bytes(fmt[0..2].try_into().ok()?);
            channels = u16::from_le_bytes(fmt[2..4].try_into().ok()?);
            sample_rate = u32::from_le_bytes(fmt[4..8].try_into().ok()?);
            bits_per_sample = u16::from_le_bytes(fmt[14..16].try_into().ok()?);
        } else if id == b"data" {
            data_slice = Some(&bytes[payload_start..payload_end]);
            break;
        }
        pos = payload_start + sz + (sz & 1);
    }

    if audio_fmt != 1 || bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
        return None;
    }
    let data = data_slice?;
    let ch = channels as usize;
    let scale = 1.0f32 / 32768.0f32;
    let mono = if ch == 1 {
        pcm16le_to_f32(data)
    } else {
        let n_frames = data.len() / (2 * ch);
        let mut mono = Vec::with_capacity(n_frames);
        let inv_ch = scale / (ch as f32);
        for frame in data.chunks_exact(2 * ch) {
            let mut acc = 0.0f32;
            for c in 0..ch {
                acc += i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]) as f32;
            }
            mono.push(acc * inv_ch);
        }
        mono
    };

    if sample_rate == TARGET_SAMPLE_RATE {
        Some(mono)
    } else {
        Some(resample_linear(&mono, sample_rate, TARGET_SAMPLE_RATE))
    }
}

/// Fast linear/windowed resampler for non-16kHz audio.
pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let max_idx = input.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos as usize).min(max_idx);
        let frac = (pos - idx as f64) as f32;
        let s0 = input[idx];
        let s1 = input[(idx + 1).min(max_idx)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}
