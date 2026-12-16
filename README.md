# Scribe

Hyper-optimized **Zen 5 (`-C target-cpu=znver5`)** Rust speech-to-text service powered by **NVIDIA Parakeet TDT 0.6B v3** (25 European languages, punctuation, and word timestamps), built to be shared by **Tuesday** and **Listen**.

## Highlights

- **Pure Rust + Zen 5 AVX-512 kernels:** custom `MR=6, NR=64` `vpdpbusd` (INT8 VNNI) and `vdpbf16ps` (BF16) GEMMs, fused LayerNorm/SiLU+quantization, 1-head-per-core BF16 relative-position attention, and L2-resident parallel VNNI TDT decoding.
- **CCD-aware topology:** automatically discovers L3 cache domains (Windows `GetLogicalProcessorInformationEx` / Linux `/sys/devices/system/cpu`) and pins one spin-wait worker pool per CCD so dual-CCD Ryzen 9950X servers scale without Infinity Fabric thrashing.
- **Zero-subprocess audio frontend:** decodes WAV, MP3, FLAC, OGG/Vorbis, and AAC/M4A in-process via `symphonia` and computes NeMo-128 Log-Mel features in AVX-512.
- **Measured on Ryzen 9 9950X3D CCD1 (8 non-3D physical cores, 32 MB L3):**
  - `clip_30s.wav` (19.23s): **65.21 ms (`294.84x` real-time)**
  - `clip_60s.wav` (38.45s): **136.89 ms (`280.89x` real-time)**
  - `clip_60s.mp3` (38.56s, incl. MP3 decode): **140.29 ms (`274.84x` real-time)**
  - Dual-CCD aggregate (16 cores): **`393x`–`434x` real-time** (vs ONNX Runtime INT8 ~`51–55x` on CCD1)

## API

| Route | Method | Description |
| :--- | :--- | :--- |
| `/v1/audio/transcriptions` | `POST` | OpenAI-compatible `multipart/form-data` (`file`, `response_format=json\|verbose_json\|text\|srt\|vtt`) |
| `/v1/transcribe` | `POST` | Raw audio body (`audio/wav`, `audio/mpeg`, `audio/flac`, `audio/ogg`, `audio/pcm`) |
| `/v1/stream` | `WS` | Live 16 kHz `i16` LE PCM frames emitting `{ "type": "partial" \| "final", "text", "words", "latency_ms", "rtfx" }` |
| `/health`, `/healthz` | `GET` | Service status & CCD topology |
| `/metrics` | `GET` | Request counts, audio seconds processed, average RTFx |

If `SCRIBE_API_KEY` is set, `/v1/*` routes require `Authorization: Bearer <key>`.

## Model Weights (`.zen`)

Download `istupakov/parakeet-tdt-0.6b-v3-onnx` into `models/parakeet-tdt-0.6b-v3/` and export pre-packed 64-byte-aligned weights:

```bash
python scripts/export_zen.py --precision int8
```

## Local Run & Benchmark

```bash
cargo build --release --bin scribe --bin scribe-bench
./target/release/scribe --ccd all --listen 0.0.0.0:8787
./target/release/scribe-bench
```

## Docker & `k0` GitOps

Build the Zen 5 image:

```bash
docker build -t ghcr.io/vini2003/scribe:v0.1.0 .
```

The Helm chart lives at [`deploy/helm/scribe/`](deploy/helm/scribe/Chart.yaml):
- Mounts a `local-persistent` PVC at `/var/lib/scribe/models` (or set `models.initDownload.enabled=true` + `models.initDownload.url` to auto-fetch `parakeet-v3-int8.zen` on first boot).
- Isolates ingress via `NetworkPolicy` to `tuesday` and `listen` namespaces by default.
- Uses `/usr/local/bin/scribe --healthcheck` `exec` probes (Cilium-safe).

Example ArgoCD `Application` when ready to deploy on `k0`:

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: scribe
  namespace: argocd
spec:
  project: default
  source:
    repoURL: https://github.com/vini2003/scribe.git
    targetRevision: v0.1.0
    path: deploy/helm/scribe
    helm:
      valuesObject:
        nodeSelector:
          kubernetes.io/hostname: k0
  destination:
    server: https://kubernetes.default.svc
    namespace: scribe
  syncPolicy:
    automated:
      prune: true
      selfHeal: true
    syncOptions:
      - CreateNamespace=true
```
