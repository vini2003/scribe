//! `scribe`: zero-overhead Zen 5 HTTP + WebSocket transcription service.
//!
//! Endpoints:
//!   - `POST /v1/audio/transcriptions` (OpenAI-compatible multipart: json | verbose_json | text | srt | vtt)
//!   - `POST /v1/transcribe`           (raw audio body: wav/mp3/flac/ogg/pcm16)
//!   - `WS   /v1/stream`               (live 16 kHz i16 LE PCM frames -> partial/final JSON)
//!   - `GET  /health` / `GET /healthz`
//!   - `GET  /metrics`

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Multipart, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{stream, SinkExt, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use scribe::affinity::{discover_ccds, select_ccd, CcdTopology};
use scribe::arena::InferenceArena;
use scribe::audio::{decode_audio_bytes, pcm16le_to_f32, TARGET_SAMPLE_RATE};
use scribe::model::{
    split_audio_chunks_balanced, ParakeetEngine, TranscribeStats, TranscriptionResult,
    CHUNK_SAMPLES, SINGLE_CHUNK_MAX,
};
use scribe::pool::CcdPool;
use scribe::weights::ZenWeights;

struct Job {
    pcm: Arc<Vec<f32>>,
    start: usize,
    end: usize,
    offset_ms: u64,
    reply: oneshot::Sender<Result<TranscriptionResult>>,
}

struct AppState {
    tx: mpsc::Sender<Job>,
    precision: String,
    ccd_info: Vec<CcdTopology>,
    api_key: Option<String>,
    total_requests: AtomicU64,
    total_audio_ms: AtomicU64,
    total_proc_us: AtomicU64,
}

#[derive(Deserialize, Default)]
struct TranscribeQuery {
    format: Option<String>,
    response_format: Option<String>,
}

#[derive(Serialize)]
struct OpenAiVerboseWord {
    word: String,
    start: f64,
    end: f64,
}

fn spawn_ccd_worker(
    weights: Arc<ZenWeights>,
    ccd: CcdTopology,
    rx: Arc<tokio::sync::Mutex<mpsc::Receiver<Job>>>,
) {
    std::thread::Builder::new()
        .name(format!("scribe-ccd{}", ccd.ccd_index))
        .spawn(move || {
            let pool = CcdPool::new(ccd.physical_cpus);
            pool.pin_caller();
            let engine = ParakeetEngine::new(&weights).expect("failed to init ParakeetEngine");
            let mut arena = InferenceArena::new(6500);

            loop {
                let job_opt = {
                    let mut guard = rx.blocking_lock();
                    guard.blocking_recv()
                };
                let Some(job) = job_opt else { break };
                let res = engine.transcribe_chunk_samples(
                    &job.pcm[job.start..job.end],
                    job.offset_ms,
                    &mut arena,
                    &pool,
                    false,
                );
                let _ = job.reply.send(res);
            }
        })
        .expect("failed to spawn CCD worker thread");
}

async fn require_bearer_auth(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = state.api_key.as_deref() else {
        return next.run(req).await;
    };
    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .map(str::trim);

    if provided == Some(expected) {
        next.run(req).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": "unauthorized" })),
        )
            .into_response()
    }
}

fn empty_transcription_result(decode_ms: f64) -> TranscriptionResult {
    TranscriptionResult {
        text: String::new(),
        words: Vec::new(),
        duration_secs: 0.0,
        stats: TranscribeStats {
            audio_secs: 0.0,
            decode_ms,
            mel_ms: 0.0,
            subsampling_ms: 0.0,
            encoder_ms: 0.0,
            tdt_ms: 0.0,
            total_ms: decode_ms,
            rtfx: 0.0,
            enc_ffn_ms: 0.0,
            enc_attn_gemm_ms: 0.0,
            enc_attn_flash_ms: 0.0,
            enc_conv_ms: 0.0,
            enc_norm_quant_ms: 0.0,
        },
    }
}

async fn submit_chunk_job(
    state: Arc<AppState>,
    pcm: Arc<Vec<f32>>,
    start: usize,
    end: usize,
) -> Result<TranscriptionResult, (StatusCode, String)> {
    let offset_ms = ((start as f64 / TARGET_SAMPLE_RATE as f64) * 1000.0) as u64;
    let (reply_tx, reply_rx) = oneshot::channel();
    state
        .tx
        .send(Job {
            pcm,
            start,
            end,
            offset_ms,
            reply: reply_tx,
        })
        .await
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "worker queue closed".to_string(),
            )
        })?;

    reply_rx
        .await
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "worker dropped request".to_string(),
            )
        })?
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))
}

async fn dispatch_pcm(
    state: &Arc<AppState>,
    pcm: Vec<f32>,
    decode_ms: f64,
) -> Result<TranscriptionResult, (StatusCode, String)> {
    if pcm.is_empty() {
        state.total_requests.fetch_add(1, Ordering::Relaxed);
        return Ok(empty_transcription_result(decode_ms));
    }

    let total_samples = pcm.len();
    let audio_secs = total_samples as f64 / TARGET_SAMPLE_RATE as f64;
    let chunks =
        split_audio_chunks_balanced(&pcm, CHUNK_SAMPLES, SINGLE_CHUNK_MAX, state.ccd_info.len());
    let pcm = Arc::new(pcm);

    let t_infer = std::time::Instant::now();
    let res = if chunks.len() == 1 {
        let (start, end) = chunks[0];
        let mut r = submit_chunk_job(state.clone(), pcm, start, end).await?;
        let wall_infer_ms = t_infer.elapsed().as_secs_f64() * 1e3;
        let total_ms = wall_infer_ms + decode_ms;
        r.duration_secs = audio_secs;
        r.stats.audio_secs = audio_secs;
        r.stats.decode_ms = decode_ms;
        r.stats.total_ms = total_ms;
        r.stats.rtfx = if total_ms > 0.0 {
            (audio_secs * 1000.0) / total_ms
        } else {
            0.0
        };
        r
    } else {
        let max_in_flight = (state.ccd_info.len() * 4).max(4);
        let chunk_results: Vec<TranscriptionResult> = stream::iter(chunks)
            .map(|(start, end)| submit_chunk_job(state.clone(), pcm.clone(), start, end))
            .buffered(max_in_flight)
            .try_collect()
            .await?;

        let wall_infer_ms = t_infer.elapsed().as_secs_f64() * 1e3;
        let total_ms = wall_infer_ms + decode_ms;
        let rtfx = if total_ms > 0.0 {
            (audio_secs * 1000.0) / total_ms
        } else {
            0.0
        };

        let mut all_text = String::new();
        let mut all_words = Vec::new();
        let mut stats = TranscribeStats {
            audio_secs,
            decode_ms,
            mel_ms: 0.0,
            subsampling_ms: 0.0,
            encoder_ms: 0.0,
            tdt_ms: 0.0,
            total_ms,
            rtfx,
            enc_ffn_ms: 0.0,
            enc_attn_gemm_ms: 0.0,
            enc_attn_flash_ms: 0.0,
            enc_conv_ms: 0.0,
            enc_norm_quant_ms: 0.0,
        };
        for r in chunk_results {
            if !r.text.is_empty() {
                if !all_text.is_empty() {
                    all_text.push(' ');
                }
                all_text.push_str(&r.text);
            }
            all_words.extend(r.words);
            stats.mel_ms += r.stats.mel_ms;
            stats.subsampling_ms += r.stats.subsampling_ms;
            stats.encoder_ms += r.stats.encoder_ms;
            stats.tdt_ms += r.stats.tdt_ms;
            stats.enc_ffn_ms += r.stats.enc_ffn_ms;
            stats.enc_attn_gemm_ms += r.stats.enc_attn_gemm_ms;
            stats.enc_attn_flash_ms += r.stats.enc_attn_flash_ms;
            stats.enc_conv_ms += r.stats.enc_conv_ms;
            stats.enc_norm_quant_ms += r.stats.enc_norm_quant_ms;
        }
        TranscriptionResult {
            text: all_text,
            words: all_words,
            duration_secs: audio_secs,
            stats,
        }
    };

    state.total_requests.fetch_add(1, Ordering::Relaxed);
    state
        .total_audio_ms
        .fetch_add((res.duration_secs * 1000.0) as u64, Ordering::Relaxed);
    state
        .total_proc_us
        .fetch_add((res.stats.total_ms * 1000.0) as u64, Ordering::Relaxed);
    Ok(res)
}

async fn dispatch_encoded(
    state: &Arc<AppState>,
    bytes: Vec<u8>,
    ext: Option<String>,
) -> Result<TranscriptionResult, (StatusCode, String)> {
    let t_dec = std::time::Instant::now();
    let pcm = tokio::task::spawn_blocking(move || decode_audio_bytes(&bytes, ext.as_deref()))
        .await
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "decode task failed".to_string(),
            )
        })?
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    dispatch_pcm(state, pcm, decode_ms).await
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "service": "scribe",
        "model": "nvidia/parakeet-tdt-0.6b-v3",
        "precision": state.precision,
        "workers": state.ccd_info.len(),
        "ccds": state.ccd_info.iter().map(|c| serde_json::json!({
            "ccd": c.ccd_index,
            "l3_mb": c.l3_mb,
            "cpus": c.physical_cpus,
        })).collect::<Vec<_>>(),
    }))
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let reqs = state.total_requests.load(Ordering::Relaxed);
    let audio_ms = state.total_audio_ms.load(Ordering::Relaxed);
    let proc_us = state.total_proc_us.load(Ordering::Relaxed);
    let avg_rtfx = if proc_us > 0 {
        (audio_ms as f64 * 1000.0) / (proc_us as f64)
    } else {
        0.0
    };
    Json(serde_json::json!({
        "requests": reqs,
        "audio_secs": audio_ms as f64 / 1000.0,
        "processing_secs": proc_us as f64 / 1_000_000.0,
        "avg_rtfx": avg_rtfx,
        "workers": state.ccd_info.len(),
    }))
}

fn format_srt_time(ms: u64, vtt: bool) -> String {
    let hrs = ms / 3_600_000;
    let mins = (ms % 3_600_000) / 60_000;
    let secs = (ms % 60_000) / 1000;
    let rem = ms % 1000;
    if vtt {
        format!("{hrs:02}:{mins:02}:{secs:02}.{rem:03}")
    } else {
        format!("{hrs:02}:{mins:02}:{secs:02},{rem:03}")
    }
}

fn format_subtitles(res: &TranscriptionResult, vtt: bool) -> String {
    let mut out = if vtt {
        String::from("WEBVTT\n\n")
    } else {
        String::new()
    };
    if res.words.is_empty() {
        return out;
    }
    for (idx, chunk) in (1usize..).zip(res.words.chunks(10)) {
        let start = chunk.first().unwrap().start_ms;
        let end = chunk.last().unwrap().end_ms;
        let line: String = chunk
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        if !vtt {
            out.push_str(&format!("{idx}\n"));
        }
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            format_srt_time(start, vtt),
            format_srt_time(end, vtt),
            line
        ));
    }
    out
}

fn into_openai_response(res: TranscriptionResult, fmt: &str) -> Response {
    match fmt {
        "text" => (StatusCode::OK, res.text).into_response(),
        "srt" => (StatusCode::OK, format_subtitles(&res, false)).into_response(),
        "vtt" => (StatusCode::OK, format_subtitles(&res, true)).into_response(),
        "verbose_json" => {
            let words: Vec<OpenAiVerboseWord> = res
                .words
                .iter()
                .map(|w| OpenAiVerboseWord {
                    word: w.word.clone(),
                    start: w.start_ms as f64 / 1000.0,
                    end: w.end_ms as f64 / 1000.0,
                })
                .collect();
            Json(serde_json::json!({
                "task": "transcribe",
                "duration": res.duration_secs,
                "text": res.text,
                "words": words,
                "stats": res.stats,
            }))
            .into_response()
        }
        _ => Json(serde_json::json!({
            "text": res.text,
            "duration_secs": res.duration_secs,
            "rtfx": res.stats.rtfx,
        }))
        .into_response(),
    }
}

async fn openai_transcriptions(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Response, (StatusCode, String)> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename_ext: Option<String> = None;
    let mut response_format = String::from("json");

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("multipart error: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            if let Some(fname) = field.file_name() {
                if let Some(ext) = PathBuf::from(fname).extension().and_then(|s| s.to_str()) {
                    filename_ext = Some(ext.to_ascii_lowercase());
                }
            }
            let data = field
                .bytes()
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("file read error: {e}")))?;
            audio_bytes = Some(data.to_vec());
        } else if name == "response_format" {
            if let Ok(txt) = field.text().await {
                response_format = txt.trim().to_string();
            }
        }
    }

    let bytes = audio_bytes.ok_or((StatusCode::BAD_REQUEST, "missing 'file' field".to_string()))?;
    let res = dispatch_encoded(&state, bytes, filename_ext).await?;
    Ok(into_openai_response(res, &response_format))
}

async fn raw_transcribe(
    State(state): State<Arc<AppState>>,
    Query(q): Query<TranscribeQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, (StatusCode, String)> {
    if body.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty request body".to_string()));
    }
    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let hint = q.format.as_deref().or_else(|| {
        if ct.contains("mpeg") || ct.contains("mp3") {
            Some("mp3")
        } else if ct.contains("wav") {
            Some("wav")
        } else if ct.contains("flac") {
            Some("flac")
        } else if ct.contains("ogg") || ct.contains("opus") {
            Some("ogg")
        } else if ct.contains("mp4") || ct.contains("m4a") || ct.contains("aac") {
            Some("m4a")
        } else {
            None
        }
    });

    let res = if hint == Some("pcm16") || ct.contains("audio/pcm") {
        let t_dec = std::time::Instant::now();
        let pcm = if body.len() > 512 * 1024 {
            tokio::task::spawn_blocking(move || pcm16le_to_f32(&body))
                .await
                .map_err(|_| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "pcm conversion failed".to_string(),
                    )
                })?
        } else {
            pcm16le_to_f32(&body)
        };
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        dispatch_pcm(&state, pcm, decode_ms).await?
    } else {
        dispatch_encoded(&state, body.to_vec(), hint.map(|s| s.to_string())).await?
    };

    let fmt = q.response_format.as_deref().unwrap_or("verbose_json");
    Ok(into_openai_response(res, fmt))
}

async fn ws_stream(State(state): State<Arc<AppState>>, ws: WebSocketUpgrade) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(state, socket))
}

async fn handle_ws(state: Arc<AppState>, socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();
    let mut pcm_buf: Vec<f32> = Vec::with_capacity(16000 * 15);
    let mut samples_since_infer = 0usize;
    let mut silence_samples = 0usize;
    let scale = 1.0f32 / 32768.0f32;

    while let Some(Ok(msg)) = receiver.next().await {
        match msg {
            Message::Binary(bin) => {
                let mut energy = 0.0f32;
                let n = bin.len() / 2;
                for ch in bin.as_chunks::<2>().0 {
                    let s = i16::from_le_bytes(*ch) as f32 * scale;
                    energy += s * s;
                    pcm_buf.push(s);
                }
                samples_since_infer += n;
                let rms = if n > 0 {
                    (energy / n as f32).sqrt()
                } else {
                    0.0
                };
                if rms < 0.008 {
                    silence_samples += n;
                } else {
                    silence_samples = 0;
                }

                let is_final = silence_samples >= 11_200 && pcm_buf.len() >= 16_000;
                let emit_partial =
                    !is_final && samples_since_infer >= 7_680 && pcm_buf.len() >= 4_800;

                if is_final || emit_partial {
                    samples_since_infer = 0;
                    let snapshot = pcm_buf.clone();
                    if let Ok(res) = dispatch_pcm(&state, snapshot, 0.0).await {
                        let ev = serde_json::json!({
                            "type": if is_final { "final" } else { "partial" },
                            "text": res.text,
                            "words": res.words,
                            "latency_ms": res.stats.total_ms,
                            "rtfx": res.stats.rtfx,
                        });
                        if sender
                            .send(Message::Text(ev.to_string().into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    if is_final {
                        pcm_buf.clear();
                        silence_samples = 0;
                    }
                }
            }
            Message::Text(txt) => {
                if txt.contains("flush") && !pcm_buf.is_empty() {
                    let snapshot = std::mem::take(&mut pcm_buf);
                    samples_since_infer = 0;
                    silence_samples = 0;
                    if let Ok(res) = dispatch_pcm(&state, snapshot, 0.0).await {
                        let ev = serde_json::json!({
                            "type": "final",
                            "text": res.text,
                            "words": res.words,
                            "latency_ms": res.stats.total_ms,
                            "rtfx": res.stats.rtfx,
                        });
                        if sender
                            .send(Message::Text(ev.to_string().into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                } else if txt.contains("reset") {
                    pcm_buf.clear();
                    samples_since_infer = 0;
                    silence_samples = 0;
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
}

fn default_model_path() -> PathBuf {
    let container_path = Path::new("/var/lib/scribe/models/parakeet-v3-int8.zen");
    if container_path.exists() {
        return container_path.to_path_buf();
    }
    PathBuf::from("models/parakeet-v3-int8.zen")
}

fn run_healthcheck(target: Option<&str>, listen_addr: &str) -> i32 {
    let url = target.map(|s| s.to_string()).unwrap_or_else(|| {
        let port = listen_addr
            .rsplit(':')
            .next()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(8787);
        format!("http://127.0.0.1:{port}/healthz")
    });

    let rest = url.strip_prefix("http://").unwrap_or(&url);
    let (host_port, path) = match rest.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (rest, "/healthz".to_string()),
    };

    let Ok(addr) = host_port.parse::<SocketAddr>() else {
        return 1;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_secs(2)) else {
        return 1;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return 1;
    }
    let mut buf = [0u8; 64];
    let Ok(n) = stream.read(&mut buf) else {
        return 1;
    };
    let head = std::str::from_utf8(&buf[..n]).unwrap_or("");
    if head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200") {
        0
    } else {
        1
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    let mut listen_str =
        std::env::var("SCRIBE_LISTEN").unwrap_or_else(|_| "0.0.0.0:8787".to_string());
    let mut model_path = std::env::var("SCRIBE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default_model_path());
    let mut ccd_mode = std::env::var("SCRIBE_CCD").unwrap_or_else(|_| "all".to_string());
    let api_key = std::env::var("SCRIBE_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let max_body_mb: usize = std::env::var("SCRIBE_MAX_BODY_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let io_threads: usize = std::env::var("SCRIBE_IO_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .max(1);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--healthcheck" => {
                let target = args.get(i + 1).map(String::as_str);
                std::process::exit(run_healthcheck(target, &listen_str));
            }
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--listen" if i + 1 < args.len() => {
                listen_str = args[i + 1].clone();
                i += 2;
            }
            "--ccd" if i + 1 < args.len() => {
                ccd_mode = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(io_threads)
        .max_blocking_threads(io_threads.max(4))
        .thread_name("scribe-io")
        .enable_all()
        .build()
        .context("failed to build Tokio runtime")?;

    rt.block_on(run_server(
        listen_str,
        model_path,
        ccd_mode,
        api_key,
        max_body_mb,
    ))
}

async fn run_server(
    listen_str: String,
    model_path: PathBuf,
    ccd_mode: String,
    api_key: Option<String>,
    max_body_mb: usize,
) -> Result<()> {
    let addr: SocketAddr = listen_str
        .parse()
        .with_context(|| format!("invalid listen address '{listen_str}'"))?;

    let weights = Arc::new(ZenWeights::open(&model_path)?);
    weights.prefault();
    let precision = format!("{:?}", weights.precision);

    let all_ccds = discover_ccds();
    let selected_ccds = if ccd_mode == "all" {
        all_ccds
    } else if let Ok(idx) = ccd_mode.parse::<usize>() {
        vec![select_ccd(&all_ccds, Some(idx), true)]
    } else {
        vec![select_ccd(&all_ccds, None, true)]
    };

    let (tx, rx) = mpsc::channel::<Job>(256);
    let shared_rx = Arc::new(tokio::sync::Mutex::new(rx));
    for ccd in &selected_ccds {
        spawn_ccd_worker(weights.clone(), ccd.clone(), shared_rx.clone());
    }

    let state = Arc::new(AppState {
        tx,
        precision,
        ccd_info: selected_ccds,
        api_key,
        total_requests: AtomicU64::new(0),
        total_audio_ms: AtomicU64::new(0),
        total_proc_us: AtomicU64::new(0),
    });

    let api_routes = Router::new()
        .route("/v1/audio/transcriptions", post(openai_transcriptions))
        .route("/v1/transcribe", post(raw_transcribe))
        .route("/v1/stream", get(ws_stream))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_bearer_auth,
        ));

    let app = Router::new()
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/metrics", get(metrics))
        .merge(api_routes)
        .layer(DefaultBodyLimit::max(max_body_mb * 1024 * 1024))
        .with_state(state);

    println!("scribe listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
