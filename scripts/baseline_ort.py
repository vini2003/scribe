import ctypes
import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "parakeet-tdt-0.6b-v3"
AUDIO_DIR = ROOT / "bench_audio"
GOLDEN_DIR = ROOT / "models" / "golden"
GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

DURATIONS = [0, 1, 2, 3, 4]
BLANK_ID = 8192


def set_ccd1_affinity(mask: int = 0x55550000):
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = ctypes.c_int
    proc = k32.GetCurrentProcess()
    ok = k32.SetProcessAffinityMask(proc, mask)
    if not ok:
        raise RuntimeError(f"SetProcessAffinityMask({hex(mask)}) failed: {ctypes.GetLastError()}")


def load_vocab(path: Path):
    vocab = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").rsplit(" ", 1)
            if len(parts) == 2:
                tok, idx = parts[0], int(parts[1])
                vocab[idx] = tok
    return vocab


def decode_tokens(tokens, vocab):
    pieces = [vocab.get(t, "") for t in tokens]
    text = "".join(pieces).replace("\u2581", " ").strip()
    return text


def make_session(path: Path, threads: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def greedy_tdt_decode(dec_sess, enc_out: np.ndarray, enc_len: int):
    # enc_out: [1, 1024, T]
    T = enc_len
    h = np.zeros((2, 1, 640), dtype=np.float32)
    c = np.zeros((2, 1, 640), dtype=np.float32)
    last_token = BLANK_ID

    tokens = []
    frames = []
    t = 0
    max_symbols_per_step = 10

    # Cache prediction net output for (last_token, h, c)
    def run_pred(tok, h_in, c_in, enc_frame):
        # enc_frame: [1, 1024, 1]
        outputs, _, h_out, c_out = dec_sess.run(
            None,
            {
                "encoder_outputs": enc_frame,
                "targets": np.array([[tok]], dtype=np.int32),
                "target_length": np.array([1], dtype=np.int32),
                "input_states_1": h_in,
                "input_states_2": c_in,
            },
        )
        return outputs[0, 0, 0, :], h_out, c_out

    # Wait: run pred once per emission by keeping cached pred state?
    # Note decoder_joint fuses pred + joint in one ONNX graph, so calling it evaluates both.
    while t < T:
        sym_count = 0
        while sym_count < max_symbols_per_step and t < T:
            enc_frame = enc_out[:, :, t : t + 1]
            logits, h_new, c_new = run_pred(last_token, h, c, enc_frame)
            vocab_logits = logits[:8193]
            dur_logits = logits[8193:]
            tok = int(np.argmax(vocab_logits))
            dur_idx = int(np.argmax(dur_logits))
            step = DURATIONS[dur_idx]

            if tok != BLANK_ID:
                tokens.append(tok)
                frames.append(t)
                last_token = tok
                h, c = h_new, c_new
                sym_count += 1

            if step > 0:
                t += step
                break
            elif tok == BLANK_ID:
                t += 1
                break
        else:
            t += 1

    return tokens, frames


def run_bench(label: str, mask: int, threads: int, enc_path: Path, dec_path: Path, save_golden: bool = False):
    set_ccd1_affinity(mask)
    vocab = load_vocab(MODEL_DIR / "vocab.txt")
    mel_sess = make_session(MODEL_DIR / "nemo128.onnx", threads)
    enc_sess = make_session(enc_path, threads)
    dec_sess = make_session(dec_path, threads)

    print(f"\n=== ORT Baseline: {label} (mask={hex(mask)}, threads={threads}) ===")
    for wav_name, runs in [("clip_short.wav", 3), ("clip_30s.wav", 5), ("clip_60s.wav", 5)]:
        wav_path = AUDIO_DIR / wav_name
        audio, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == 16000
        dur_s = len(audio) / sr
        wf = audio[None, :]
        wl = np.array([len(audio)], dtype=np.int64)

        # Warmup
        mel, mel_len = mel_sess.run(None, {"waveforms": wf, "waveforms_lens": wl})
        enc_out, enc_len = enc_sess.run(None, {"audio_signal": mel, "length": mel_len})
        tokens, frames = greedy_tdt_decode(dec_sess, enc_out, int(enc_len[0]))
        text = decode_tokens(tokens, vocab)

        if save_golden and wav_name == "clip_short.wav":
            mel[:, :, : int(mel_len[0])].astype("<f4").tofile(GOLDEN_DIR / "mel.f32.bin")
            enc_out[:, :, : int(enc_len[0])].astype("<f4").tofile(GOLDEN_DIR / "enc_out.f32.bin")
            (GOLDEN_DIR / "transcript.txt").write_text(text, encoding="utf-8")
            (GOLDEN_DIR / "tokens.json").write_text(
                json.dumps(
                    {
                        "samples": len(audio),
                        "mel_shape": list(mel.shape),
                        "mel_len": int(mel_len[0]),
                        "enc_shape": list(enc_out.shape),
                        "enc_len": int(enc_len[0]),
                        "tokens": tokens,
                        "frames": frames,
                        "text": text,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        t_mels, t_encs, t_decs, t_tots = [], [], [], []
        for _ in range(runs):
            t0 = time.perf_counter()
            mel, mel_len = mel_sess.run(None, {"waveforms": wf, "waveforms_lens": wl})
            t1 = time.perf_counter()
            enc_out, enc_len = enc_sess.run(None, {"audio_signal": mel, "length": mel_len})
            t2 = time.perf_counter()
            tokens, frames = greedy_tdt_decode(dec_sess, enc_out, int(enc_len[0]))
            t3 = time.perf_counter()
            t_mels.append((t1 - t0) * 1000)
            t_encs.append((t2 - t1) * 1000)
            t_decs.append((t3 - t2) * 1000)
            t_tots.append((t3 - t0) * 1000)

        med_tot = float(np.median(t_tots))
        rtfx = (dur_s * 1000.0) / med_tot
        print(
            f"  {wav_name:15s} ({dur_s:5.2f}s) | total={med_tot:7.2f} ms "
            f"(mel={np.median(t_mels):5.2f}, enc={np.median(t_encs):7.2f}, dec={np.median(t_decs):6.2f}) "
            f"| RTFx = {rtfx:6.2f}x"
        )
        if wav_name == "clip_short.wav":
            print(f"    transcript: {text}")


if __name__ == "__main__":
    run_bench(
        "ORT FP32 (8 physical CCD1 cores)",
        0x55550000,
        8,
        MODEL_DIR / "encoder-model.onnx",
        MODEL_DIR / "decoder_joint-model.onnx",
        save_golden=True,
    )
    run_bench(
        "ORT INT8 (8 physical CCD1 cores)",
        0x55550000,
        8,
        MODEL_DIR / "encoder-model.int8.onnx",
        MODEL_DIR / "decoder_joint-model.int8.onnx",
        save_golden=False,
    )
    run_bench(
        "ORT INT8 (16 threads CCD1 SMT)",
        0xFFFF0000,
        16,
        MODEL_DIR / "encoder-model.int8.onnx",
        MODEL_DIR / "decoder_joint-model.int8.onnx",
        save_golden=False,
    )
