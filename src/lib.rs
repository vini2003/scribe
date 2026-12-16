#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::missing_transmute_annotations
)]

pub mod affinity;
pub mod arena;
pub mod audio;
pub mod kernels;
pub mod model;
pub mod pool;
pub mod weights;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    fn pack_f32_nr64_test(w_nk: &[f32], n: usize, k: usize) -> Vec<f32> {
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

    fn f32_to_bf16_scalar(x: f32) -> u16 {
        let u = x.to_bits();
        let rb = 0x7FFFu32 + ((u >> 16) & 1);
        ((u.wrapping_add(rb)) >> 16) as u16
    }

    fn pack_bf16_k2_nr64_test(w_nk: &[f32], n: usize, k: usize) -> Vec<u16> {
        let mut out = vec![0u16; n * k];
        for nt in 0..(n / 64) {
            for kp in 0..(k / 2) {
                for r in 0..64 {
                    let row = nt * 64 + r;
                    out[nt * k * 64 + kp * 128 + r * 2] =
                        f32_to_bf16_scalar(w_nk[row * k + kp * 2]);
                    out[nt * k * 64 + kp * 128 + r * 2 + 1] =
                        f32_to_bf16_scalar(w_nk[row * k + kp * 2 + 1]);
                }
            }
        }
        out
    }

    fn make_ccd1_pool() -> pool::CcdPool {
        let ccds = affinity::discover_ccds();
        let ccd1 = affinity::select_ccd(&ccds, None, true);
        let pool = pool::CcdPool::new(ccd1.physical_cpus);
        pool.pin_caller();
        pool
    }

    #[test]
    fn test_ccd_topology() {
        let ccds = affinity::discover_ccds();
        assert!(!ccds.is_empty());
        let ccd1 = affinity::select_ccd(&ccds, None, true);
        println!("Selected CCD: {:?}", ccd1);
        assert!(!ccd1.physical_cpus.is_empty());
    }

    #[test]
    fn test_linux_sysfs_parsers() {
        assert_eq!(
            affinity::parse_cpu_list("0-3,16-19"),
            vec![0, 1, 2, 3, 16, 17, 18, 19]
        );
        assert_eq!(
            affinity::parse_cpu_list("8, 10, 12-13\n"),
            vec![8, 10, 12, 13]
        );
        assert_eq!(affinity::parse_cache_size_mb("32768K\n"), 32);
        assert_eq!(affinity::parse_cache_size_mb("96M"), 96);
    }

    #[test]
    #[ignore = "requires local models/ and bench_audio/"]
    fn test_mel_matches_nemo128_onnx_golden() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let zen_path = root.join("models/parakeet-v3-int8.zen");
        let wav_path = root.join("bench_audio/clip_short.wav");
        let golden_mel_path = root.join("models/golden/mel.f32.bin");

        let weights = weights::ZenWeights::open(&zen_path).unwrap();
        let hann = weights.slice_f32("mel.hann_window").unwrap();
        let fb = weights.slice_f32("mel.filterbank").unwrap();
        let mel_ext = audio::MelExtractor::new(hann, fb).unwrap();

        let wav_bytes = std::fs::read(&wav_path).unwrap();
        let samples = audio::decode_audio_bytes(&wav_bytes, Some("wav")).unwrap();

        let pool = make_ccd1_pool();
        let (mel, t_frames) = mel_ext.compute(&samples, Some(&pool));

        let golden_bytes = std::fs::read(&golden_mel_path).unwrap();
        let golden: &[f32] = unsafe {
            std::slice::from_raw_parts(golden_bytes.as_ptr() as *const f32, golden_bytes.len() / 4)
        };
        assert_eq!(mel.len(), golden.len(), "t_frames={t_frames}");
        let max_err = mel
            .iter()
            .zip(golden.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("MelExtractor max_abs_err vs nemo128.onnx = {max_err:.6e}");
        assert!(max_err < 1e-4, "max_err too high: {max_err}");
    }

    #[test]
    #[ignore = "requires local bench_audio/"]
    fn test_mp3_decode() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mp3_bytes = std::fs::read(root.join("bench_audio/clip_60s.mp3")).unwrap();
        let samples = audio::decode_audio_bytes(&mp3_bytes, Some("mp3")).unwrap();
        assert!(samples.len() > 16000 * 30);
    }

    #[test]
    fn test_gemm_kernels_accuracy_and_speed() {
        if !(is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bf16"))
        {
            println!("Skipping AVX-512 BF16/VNNI kernel test on non-AVX512 CPU");
            return;
        }

        let pool = make_ccd1_pool();

        for &(m, k, n) in &[
            (1, 64, 64),
            (5, 128, 128),
            (6, 256, 128),
            (7, 512, 256),
            (13, 1024, 1024),
        ] {
            let mut a = vec![0.0f32; m * k];
            let mut b = vec![0.0f32; n * k];
            let mut bias = vec![0.0f32; n];
            for (idx, v) in a.iter_mut().enumerate() {
                *v = ((idx * 37 % 101) as f32 - 50.0) * 0.02;
            }
            for (idx, v) in b.iter_mut().enumerate() {
                *v = ((idx * 53 % 97) as f32 - 48.0) * 0.02;
            }
            for (idx, v) in bias.iter_mut().enumerate() {
                *v = ((idx % 19) as f32 - 9.0) * 0.05;
            }

            let mut ref_out = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = bias[c];
                    for kk in 0..k {
                        acc += a[r * k + kk] * b[c * k + kk];
                    }
                    ref_out[r * n + c] = acc;
                }
            }

            let bp_f32 = pack_f32_nr64_test(&b, n, k);
            let mut out_f32 = vec![0.0f32; m * n];
            kernels::gemm_f32::gemm_f32(
                m,
                k,
                n,
                &a,
                &bp_f32,
                Some(&bias),
                None,
                &mut out_f32,
                &pool,
            );
            let err_f32 = out_f32
                .iter()
                .zip(ref_out.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(err_f32 < 1e-4, "F32 err {err_f32} on {m}x{k}x{n}");

            let mut a_bf16 = vec![0u16; m * k];
            kernels::gemm_bf16::quantize_f32_to_bf16(&a, &mut a_bf16);
            let bp_bf16 = pack_bf16_k2_nr64_test(&b, n, k);
            let mut out_bf16 = vec![0.0f32; m * n];
            kernels::gemm_bf16::gemm_bf16(
                m,
                k,
                n,
                &a_bf16,
                &bp_bf16,
                Some(&bias),
                None,
                &mut out_bf16,
                &pool,
            );
            let err_bf16 = out_bf16
                .iter()
                .zip(ref_out.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(err_bf16 < 0.25, "BF16 err {err_bf16} on {m}x{k}x{n}");

            let mut a_i8 = vec![0i8; m * k];
            let mut a_sc = vec![0.0f32; m];
            let mut a_rs = vec![0.0f32; m];
            kernels::gemm_vnni::quantize_rows_i8(m, k, &a, &mut a_i8, &mut a_sc, &mut a_rs, &pool);

            let mut b_i8 = vec![0i8; n * k];
            let mut w_sc = vec![0.01f32; n];
            for (idx, v) in b_i8.iter_mut().enumerate() {
                *v = ((idx * 17 % 255) as i32 - 127) as i8;
            }
            for (idx, v) in w_sc.iter_mut().enumerate() {
                *v = 0.005 + (idx % 7) as f32 * 0.001;
            }
            let mut bp_vnni = vec![0u8; n * k];
            for nt in 0..(n / 64) {
                for kq in 0..(k / 4) {
                    for r in 0..64 {
                        for b4 in 0..4 {
                            let row = nt * 64 + r;
                            let col = kq * 4 + b4;
                            bp_vnni[nt * k * 64 + kq * 256 + r * 4 + b4] =
                                (b_i8[row * k + col] as i32 + 128) as u8;
                        }
                    }
                }
            }
            let mut out_vnni = vec![0.0f32; m * n];
            kernels::gemm_vnni::gemm_vnni(
                m,
                k,
                n,
                &a_i8,
                &a_sc,
                &a_rs,
                &bp_vnni,
                &w_sc,
                Some(&bias),
                None,
                &mut out_vnni,
                &pool,
            );
            let mut max_vnni_err = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut sum_i32 = 0i32;
                    for kk in 0..k {
                        sum_i32 += (a_i8[r * k + kk] as i32) * (b_i8[c * k + kk] as i32);
                    }
                    let exact = (sum_i32 as f32) * (a_sc[r] * w_sc[c]) + bias[c];
                    let e = (out_vnni[r * n + c] - exact).abs();
                    if e > max_vnni_err {
                        max_vnni_err = e;
                    }
                }
            }
            assert!(
                max_vnni_err < 1e-4,
                "VNNI err {max_vnni_err} on {m}x{k}x{n}"
            );
        }

        let (m, k, n) = (750usize, 1024usize, 4096usize);
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let a = vec![0.1f32; m * k];
        let mut out = vec![0.0f32; m * n];
        let bias = vec![0.0f32; n];

        let mut a_i8 = vec![0i8; m * k];
        let mut a_sc = vec![1.0f32; m];
        let mut a_rs = vec![0.0f32; m];
        let bp_vnni = vec![128u8; n * k];
        let w_sc = vec![1.0f32; n];
        for _ in 0..2 {
            kernels::gemm_vnni::quantize_rows_i8(m, k, &a, &mut a_i8, &mut a_sc, &mut a_rs, &pool);
            kernels::gemm_vnni::gemm_vnni(
                m,
                k,
                n,
                &a_i8,
                &a_sc,
                &a_rs,
                &bp_vnni,
                &w_sc,
                Some(&bias),
                None,
                &mut out,
                &pool,
            );
        }
        let t2 = Instant::now();
        for _ in 0..5 {
            kernels::gemm_vnni::quantize_rows_i8(m, k, &a, &mut a_i8, &mut a_sc, &mut a_rs, &pool);
            kernels::gemm_vnni::gemm_vnni(
                m,
                k,
                n,
                &a_i8,
                &a_sc,
                &a_rs,
                &bp_vnni,
                &w_sc,
                Some(&bias),
                None,
                &mut out,
                &pool,
            );
        }
        let vnni_s = t2.elapsed().as_secs_f64() / 5.0;
        println!(
            "CCD1 VNNI (750x1024x4096): {:.2}ms ({:.0} GOPS)",
            vnni_s * 1e3,
            flops / vnni_s / 1e9,
        );
    }

    #[test]
    #[ignore = "requires local models/ and bench_audio/"]
    fn test_end_to_end_f32_bf16_int8_golden() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let wav_bytes = std::fs::read(root.join("bench_audio/clip_short.wav")).unwrap();
        let samples = audio::decode_audio_bytes(&wav_bytes, Some("wav")).unwrap();
        let golden_text = std::fs::read_to_string(root.join("models/golden/transcript.txt"))
            .unwrap()
            .trim()
            .to_string();
        let golden_enc_bytes = std::fs::read(root.join("models/golden/enc_out.f32.bin")).unwrap();
        let golden_enc: &[f32] = unsafe {
            std::slice::from_raw_parts(
                golden_enc_bytes.as_ptr() as *const f32,
                golden_enc_bytes.len() / 4,
            )
        };

        let pool = make_ccd1_pool();
        let mut arena = arena::InferenceArena::new(6500);

        let w_f32 = weights::ZenWeights::open(root.join("models/parakeet-v3-f32.zen")).unwrap();
        let eng_f32 = model::ParakeetEngine::new(&w_f32).unwrap();
        let t_enc = eng_f32.run_encoder_only(&samples, &mut arena, &pool);
        assert_eq!(t_enc * 1024, golden_enc.len());

        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for t in 0..t_enc {
            for c in 0..1024 {
                let a = arena.x[t * 1024 + c];
                let b = golden_enc[c * t_enc + t];
                let e = (a - b).abs();
                if e > max_abs {
                    max_abs = e;
                }
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
            }
        }
        let cos_sim = dot / (na.sqrt() * nb.sqrt());
        println!("F32 encoder vs ONNX: max_abs={max_abs:.6e}, cos_sim={cos_sim:.8}");
        assert!(max_abs < 1e-2 && cos_sim > 0.99999, "F32 encoder mismatch!");

        let res_f32 = eng_f32
            .transcribe_samples(&samples, &mut arena, &pool, false)
            .unwrap();
        assert_eq!(res_f32.text, golden_text);

        let w_bf16 = weights::ZenWeights::open(root.join("models/parakeet-v3-bf16.zen")).unwrap();
        let eng_bf16 = model::ParakeetEngine::new(&w_bf16).unwrap();
        let res_bf16 = eng_bf16
            .transcribe_samples(&samples, &mut arena, &pool, false)
            .unwrap();
        assert_eq!(res_bf16.text, golden_text);

        let w_i8 = weights::ZenWeights::open(root.join("models/parakeet-v3-int8.zen")).unwrap();
        let eng_i8 = model::ParakeetEngine::new(&w_i8).unwrap();
        let res_i8 = eng_i8
            .transcribe_samples(&samples, &mut arena, &pool, true)
            .unwrap();
        assert_eq!(res_i8.text, golden_text);
    }
}
