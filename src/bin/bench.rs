//! CCD1 & Dual-CCD benchmark harness for `parakeet-zen`.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use scribe::affinity::{discover_ccds, select_ccd};
use scribe::arena::InferenceArena;
use scribe::audio::decode_audio_bytes;
use scribe::model::{split_audio_chunks_balanced, ParakeetEngine, CHUNK_SAMPLES, SINGLE_CHUNK_MAX};
use scribe::pool::CcdPool;
use scribe::weights::ZenWeights;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

fn bench_model(
    label: &str,
    model_path: &Path,
    audio_dir: &Path,
    pool: &CcdPool,
    runs: usize,
) -> Result<()> {
    let t_load = Instant::now();
    let weights = ZenWeights::open(model_path)?;
    weights.prefault();
    let engine = ParakeetEngine::new(&weights)?;
    let mut arena = InferenceArena::new(6500);
    println!(
        "\n=== {label} (load+prefault {:.1} ms, CPUs {:?}) ===",
        t_load.elapsed().as_secs_f64() * 1e3,
        pool.cpus()
    );

    for (name, ext) in [
        ("clip_short.wav", "wav"),
        ("clip_30s.wav", "wav"),
        ("clip_60s.wav", "wav"),
        ("clip_60s.mp3", "mp3"),
    ] {
        let raw_bytes = std::fs::read(audio_dir.join(name))?;
        let pcm = decode_audio_bytes(&raw_bytes, Some(ext))?;

        // Warmup
        let warm = engine.transcribe_samples(&pcm, &mut arena, pool, true)?;

        let mut tots = Vec::with_capacity(runs);
        let mut last_res = warm;
        for _ in 0..runs {
            last_res = engine.transcribe_bytes(&raw_bytes, Some(ext), &mut arena, pool, true)?;
            tots.push(last_res.stats.total_ms);
        }
        let med_ms = median(tots);
        let rtfx = (last_res.duration_secs * 1000.0) / med_ms;
        let s = &last_res.stats;
        println!(
            "  {name:15} ({:5.2}s) | total={med_ms:6.2}ms | RTFx={rtfx:6.2}x | dec={:4.2} mel={:4.2} sub={:4.2} enc={:5.2} tdt={:4.2}ms",
            last_res.duration_secs, s.decode_ms, s.mel_ms, s.subsampling_ms, s.encoder_ms, s.tdt_ms
        );
        if name == "clip_60s.wav" {
            println!(
                "    encoder breakdown: ffn={:.2}ms  attn_gemm={:.2}ms  flash_attn={:.2}ms  conv={:.2}ms  norm_q={:.2}ms",
                s.enc_ffn_ms, s.enc_attn_gemm_ms, s.enc_attn_flash_ms, s.enc_conv_ms, s.enc_norm_quant_ms
            );
        }
        if name == "clip_short.wav" || name == "clip_60s.wav" {
            println!("    text: {}", last_res.text);
        }
    }
    Ok(())
}

fn bench_dual_ccd_throughput(model_path: &Path, audio_dir: &Path) -> Result<()> {
    let ccds = discover_ccds();
    if ccds.len() < 2 {
        return Ok(());
    }
    let weights = ZenWeights::open(model_path)?;
    weights.prefault();
    let raw_bytes = std::fs::read(audio_dir.join("clip_60s.wav"))?;
    let pcm = decode_audio_bytes(&raw_bytes, Some("wav"))?;
    let dur_s = pcm.len() as f64 / 16000.0;

    // 2 concurrent CCD pools (CCD0 + CCD1), each processing 4 streams back-to-back
    let streams_per_ccd = 4usize;
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        let mut joins = Vec::new();
        for ccd in &ccds[..2] {
            let cpus = ccd.physical_cpus.clone();
            let w_ref = &weights;
            let pcm_ref = &pcm;
            joins.push(sc.spawn(move || {
                let pool = CcdPool::new(cpus);
                pool.pin_caller();
                let eng = ParakeetEngine::new(w_ref).unwrap();
                let mut arena = InferenceArena::new(6500);
                // warmup
                let _ = eng
                    .transcribe_samples(pcm_ref, &mut arena, &pool, false)
                    .unwrap();
                let ts = Instant::now();
                for _ in 0..streams_per_ccd {
                    let _ = eng
                        .transcribe_samples(pcm_ref, &mut arena, &pool, false)
                        .unwrap();
                }
                ts.elapsed().as_secs_f64()
            }));
        }
        let max_s = joins
            .into_iter()
            .map(|j| j.join().unwrap())
            .fold(0.0f64, f64::max);
        let total_audio = dur_s * (streams_per_ccd * 2) as f64;
        println!(
            "\n=== Dual-CCD Throughput ({}x {:.2}s streams across CCD0+CCD1 = {:.1}s audio) ===",
            streams_per_ccd * 2,
            dur_s,
            total_audio
        );
        println!(
            "  Wall={:.2}ms | Aggregate RTFx = {:.2}x",
            max_s * 1e3,
            total_audio / max_s
        );
    });
    let _ = t0;
    Ok(())
}

fn bench_single_file_dual_ccd(model_path: &Path, audio_dir: &Path) -> Result<()> {
    let ccds = discover_ccds();
    if ccds.len() < 2 {
        return Ok(());
    }
    let weights = Arc::new(ZenWeights::open(model_path)?);
    weights.prefault();

    struct ChunkTask {
        pcm: Arc<Vec<f32>>,
        start: usize,
        end: usize,
        offset_ms: u64,
        idx: usize,
        reply: mpsc::Sender<(usize, String)>,
    }

    let (tx, rx) = mpsc::channel::<ChunkTask>();
    let shared_rx = Arc::new(Mutex::new(rx));
    let mut workers = Vec::new();
    for ccd in &ccds[..2] {
        let cpus = ccd.physical_cpus.clone();
        let w = weights.clone();
        let rx_c = shared_rx.clone();
        workers.push(std::thread::spawn(move || {
            let pool = CcdPool::new(cpus);
            pool.pin_caller();
            let eng = ParakeetEngine::new(&w).unwrap();
            let mut arena = InferenceArena::new(6500);
            loop {
                let task = {
                    let g = rx_c.lock().unwrap();
                    g.recv()
                };
                let Ok(task) = task else { break };
                let r = eng
                    .transcribe_chunk_samples(
                        &task.pcm[task.start..task.end],
                        task.offset_ms,
                        &mut arena,
                        &pool,
                        false,
                    )
                    .unwrap();
                let _ = task.reply.send((task.idx, r.text));
            }
        }));
    }

    for name in ["clip_60s.wav", "clip_5m.wav"] {
        let p = audio_dir.join(name);
        if !p.exists() {
            continue;
        }
        let raw_bytes = std::fs::read(&p)?;
        let pcm = Arc::new(decode_audio_bytes(&raw_bytes, Some("wav"))?);
        let dur_s = pcm.len() as f64 / 16000.0;
        let chunks = split_audio_chunks_balanced(&pcm, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, 2);

        let runs = 5usize;
        let mut wall_times = Vec::with_capacity(runs);
        let mut sample_text = String::new();

        for run_idx in 0..=runs {
            let t0 = Instant::now();
            let (rtx, rrx) = mpsc::channel();
            for (idx, &(s, e)) in chunks.iter().enumerate() {
                let off_ms = ((s as f64 / 16000.0) * 1000.0) as u64;
                tx.send(ChunkTask {
                    pcm: pcm.clone(),
                    start: s,
                    end: e,
                    offset_ms: off_ms,
                    idx,
                    reply: rtx.clone(),
                })
                .unwrap();
            }
            drop(rtx);

            let mut texts = vec![String::new(); chunks.len()];
            for (idx, txt) in rrx {
                texts[idx] = txt;
            }
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            if run_idx > 0 {
                wall_times.push(dt_ms);
            } else {
                sample_text = texts
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
            }
        }

        let med_ms = median(wall_times);
        let rtfx = (dur_s * 1000.0) / med_ms;
        println!(
            "\n=== Single-File Dual-CCD INT8 VNNI: {name} ({dur_s:.2}s, {} chunks) ===",
            chunks.len()
        );
        println!("  Wall={med_ms:.2}ms | RTFx={rtfx:.2}x");
        if name == "clip_60s.wav" {
            println!("  text: {sample_text}");
        }
    }

    drop(tx);
    for w in workers {
        let _ = w.join();
    }
    Ok(())
}

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let models = root.join("models");
    let audio = root.join("bench_audio");

    let ccds = discover_ccds();
    let ccd1 = select_ccd(&ccds, None, true);
    let pool = CcdPool::new(ccd1.physical_cpus.clone());
    pool.pin_caller();

    bench_model(
        "parakeet-zen FP32 (CCD1 8 cores)",
        &models.join("parakeet-v3-f32.zen"),
        &audio,
        &pool,
        5,
    )?;
    bench_model(
        "parakeet-zen BF16 (CCD1 8 cores)",
        &models.join("parakeet-v3-bf16.zen"),
        &audio,
        &pool,
        5,
    )?;
    bench_model(
        "parakeet-zen INT8 VNNI (CCD1 8 cores)",
        &models.join("parakeet-v3-int8.zen"),
        &audio,
        &pool,
        7,
    )?;
    bench_dual_ccd_throughput(&models.join("parakeet-v3-int8.zen"), &audio)?;
    bench_single_file_dual_ccd(&models.join("parakeet-v3-int8.zen"), &audio)?;

    Ok(())
}
