import argparse
import json
import struct
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "parakeet-tdt-0.6b-v3"
DEFAULT_OUT_DIR = ROOT / "models"
MAX_REL = 1024  # supports up to T=1025 frames (~82s single chunk)


def align64(x: int) -> int:
    return (x + 63) & ~63


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 bfloat16."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    # Handle NaN or round-to-nearest-even
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    bf16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return bf16


def pack_f32_nr64(w_nk: np.ndarray) -> np.ndarray:
    """Pack [N, K] f32 into [N/64, K, 64] f32."""
    n, k = w_nk.shape
    assert n % 64 == 0, f"N={n} not divisible by 64"
    # [N/64, 64, K] -> transpose(0, 2, 1) -> [N/64, K, 64]
    return np.ascontiguousarray(w_nk.reshape(n // 64, 64, k).transpose(0, 2, 1), dtype=np.float32)


def pack_bf16_k2_nr64(w_nk: np.ndarray) -> np.ndarray:
    """Pack [N, K] f32 into [N/64, K/2, 64, 2] u16 (bfloat16)."""
    n, k = w_nk.shape
    assert n % 64 == 0 and k % 2 == 0, f"shape {(n, k)} not compatible with NR=64, K2"
    bf = f32_to_bf16_u16(w_nk)
    # [N/64, 64, K/2, 2] -> [N/64, K/2, 64, 2]
    return np.ascontiguousarray(bf.reshape(n // 64, 64, k // 2, 2).transpose(0, 2, 1, 3))


def quantize_pack_vnni_k4_nr64(w_nk: np.ndarray):
    """Per-output-channel symmetric int8 -> u8 (w+128) packed [N/64, K/4, 64, 4], plus scale[N]."""
    n, k = w_nk.shape
    assert n % 64 == 0 and k % 4 == 0, f"shape {(n, k)} not compatible with NR=64, K4"
    max_abs = np.max(np.abs(w_nk), axis=1)
    scale = np.maximum(max_abs / 127.0, 1e-12).astype(np.float32)
    q = np.clip(np.rint(w_nk / scale[:, None]), -127, 127).astype(np.int32)
    u = (q + 128).astype(np.uint8)
    packed = np.ascontiguousarray(u.reshape(n // 64, 64, k // 4, 4).transpose(0, 2, 1, 3))
    return packed, scale


def load_vocab(path: Path):
    vocab = [""] * 8193
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").rsplit(" ", 1)
            if len(parts) == 2:
                tok, idx = parts[0], int(parts[1])
                if 0 <= idx < len(vocab):
                    vocab[idx] = tok
    return vocab


def write_zen_file(out_path: Path, precision: str, vocab: list, tensors: list):
    # tensors: list of (name, dtype_str, np_array)
    # Compute 64-byte aligned offsets relative to data_start, after header.
    # Two-pass header sizing so offsets are absolute from file start!
    meta = []
    rel_off = 0
    for name, dtype_str, arr in tensors:
        arr_c = np.ascontiguousarray(arr)
        nbytes = arr_c.nbytes
        rel_off = align64(rel_off)
        meta.append({
            "name": name,
            "dtype": dtype_str,
            "shape": list(arr_c.shape),
            "offset": rel_off,
            "byte_len": nbytes,
        })
        rel_off += nbytes

    header_obj = {
        "version": 1,
        "precision": precision,
        "hyperparams": {
            "feat_in": 128,
            "n_fft": 512,
            "hop_length": 160,
            "preemph": 0.97,
            "log_eps": 5.960464477539063e-08,
            "norm_eps": 1e-5,
            "d_model": 1024,
            "d_ff": 4096,
            "n_heads": 8,
            "head_dim": 128,
            "n_layers": 24,
            "conv_kernel": 9,
            "max_rel": MAX_REL,
            "pred_hidden": 640,
            "joint_hidden": 640,
            "vocab_size": 8193,
            "blank_id": 8192,
            "durations": [0, 1, 2, 3, 4],
        },
        "vocab": vocab,
        "tensors": meta,
    }

    # Dummy pass to measure exact header size, then fix offsets to absolute file offsets
    raw_hdr = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    data_start = align64(16 + len(raw_hdr))
    # Updating offsets to absolute file offsets can increase digit count slightly, so iterate until stable
    for _ in range(4):
        for m, base_m in zip(header_obj["tensors"], meta):
            m["offset"] = base_m["offset"] + data_start
        raw_hdr = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        new_data_start = align64(16 + len(raw_hdr))
        if new_data_start == data_start:
            break
        data_start = new_data_start
        # reset meta offsets before retry
        for m, base_m in zip(header_obj["tensors"], meta):
            m["offset"] = base_m["offset"]
    else:
        for m, base_m in zip(header_obj["tensors"], meta):
            m["offset"] = base_m["offset"] + data_start
        raw_hdr = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    with open(out_path, "wb") as f:
        f.write(b"ZENPKT01")
        f.write(struct.pack("<Q", len(raw_hdr)))
        f.write(raw_hdr)
        cur = 16 + len(raw_hdr)
        if cur < data_start:
            f.write(b"\x00" * (data_start - cur))
            cur = data_start
        for (name, dtype_str, arr), m in zip(tensors, header_obj["tensors"]):
            target = m["offset"]
            if cur < target:
                f.write(b"\x00" * (target - cur))
                cur = target
            assert cur == target
            b = np.ascontiguousarray(arr).tobytes()
            f.write(b)
            cur += len(b)

    print(f"Wrote {out_path.name}: {out_path.stat().st_size / (1024*1024):.2f} MB ({len(tensors)} tensors)")


def main():
    parser = argparse.ArgumentParser(description="Export Parakeet TDT 0.6B v3 ONNX weights to pre-packed .zen files")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory with ONNX files and vocab.txt")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for .zen files")
    parser.add_argument("--precision", choices=["int8", "bf16", "f32", "all"], default="all", help="Which precision(s) to export")
    args = parser.parse_args()

    model_dir: Path = args.model_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab(model_dir / "vocab.txt")

    print("Loading nemo128.onnx...")
    m_mel = onnx.load(str(model_dir / "nemo128.onnx"), load_external_data=True)
    mel_inits = {i.name: numpy_helper.to_array(i) for i in m_mel.graph.initializer}
    mel_fb = np.ascontiguousarray(mel_inits["tmp"].T, dtype=np.float32)  # [128, 257]
    hann_win = np.ascontiguousarray(mel_inits["hann_window"].astype(np.float32))  # [512]

    print("Loading decoder_joint-model.onnx...")
    m_dec = onnx.load(str(model_dir / "decoder_joint-model.onnx"), load_external_data=True)
    dec_inits = {i.name: numpy_helper.to_array(i) for i in m_dec.graph.initializer}

    # Reorder ONNX LSTM [I, O, F, C] -> clean [I, F, C, O] or keep [I, O, F, C] explicitly named.
    # Let's keep [I, O, F, C] (4*640 = 2560) and combine Wb + Rb into single bias[2560]!
    # Note: ONNX LSTM has B shape [1, 8*H] = [Wb_iofc, Rb_iofc], so total bias = Wb + Rb.
    def prep_lstm(w_name, r_name, b_name):
        w = dec_inits[w_name][0]  # [2560, 640]
        r = dec_inits[r_name][0]  # [2560, 640]
        b = dec_inits[b_name][0]  # [5120]
        b_tot = (b[:2560] + b[2560:]).astype(np.float32)
        return np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(r, dtype=np.float32), b_tot

    l0_w, l0_r, l0_b = prep_lstm("onnx::LSTM_205", "onnx::LSTM_206", "onnx::LSTM_207")
    l1_w, l1_r, l1_b = prep_lstm("onnx::LSTM_225", "onnx::LSTM_226", "onnx::LSTM_227")

    dec_tensors = [
        ("mel.hann_window", "f32", hann_win),
        ("mel.filterbank", "f32", mel_fb),
        ("dec.embed", "f32", np.ascontiguousarray(dec_inits["decoder.prediction.embed.weight"], dtype=np.float32)),
        ("dec.lstm0.w", "f32", l0_w),
        ("dec.lstm0.r", "f32", l0_r),
        ("dec.lstm0.b", "f32", l0_b),
        ("dec.lstm1.w", "f32", l1_w),
        ("dec.lstm1.r", "f32", l1_r),
        ("dec.lstm1.b", "f32", l1_b),
        ("joint.enc.w", "f32", np.ascontiguousarray(dec_inits["onnx::MatMul_228"].T, dtype=np.float32)),  # [640, 1024]
        ("joint.enc.b", "f32", np.ascontiguousarray(dec_inits["joint.enc.bias"], dtype=np.float32)),
        ("joint.pred.w", "f32", np.ascontiguousarray(dec_inits["onnx::MatMul_229"].T, dtype=np.float32)),  # [640, 640]
        ("joint.pred.b", "f32", np.ascontiguousarray(dec_inits["joint.pred.bias"], dtype=np.float32)),
        ("joint.out.w", "f32", np.ascontiguousarray(dec_inits["onnx::MatMul_230"].T, dtype=np.float32)),  # [8198, 640]
        ("joint.out.b", "f32", np.ascontiguousarray(dec_inits["joint.joint_net.2.bias"], dtype=np.float32)),
    ]

    print("Loading encoder-model.onnx (2.47 GB external data)...")
    m_enc = onnx.load(str(model_dir / "encoder-model.onnx"), load_external_data=True)
    enc_inits = {i.name: numpy_helper.to_array(i) for i in m_enc.graph.initializer}

    # Find MatMul nodes by order: node_MatMul_120 is pre_encode.out, then 9 per layer!
    matmul_nodes = [n for n in m_enc.graph.node if n.op_type == "MatMul"]
    linear_nodes = [n for n in matmul_nodes if n.input[1] in enc_inits]
    print(f"Found {len(linear_nodes)} linear MatMul nodes (expected 1 + 24*9 = 217)")
    assert len(linear_nodes) == 217

    # pre_encode
    pe_full = enc_inits["encoder.pos_enc.pe"][0]  # [9999, 1024]
    center = 4999
    pe_slice = np.ascontiguousarray(pe_full[center - MAX_REL : center + MAX_REL + 1, :], dtype=np.float32)  # [2049, 1024]

    shared_enc = [
        ("enc.pre.conv0.w", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.0.weight"], dtype=np.float32)),
        ("enc.pre.conv0.b", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.0.bias"], dtype=np.float32)),
        ("enc.pre.conv2.w", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.2.weight"], dtype=np.float32)),
        ("enc.pre.conv2.b", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.2.bias"], dtype=np.float32)),
        ("enc.pre.conv3.w", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.3.weight"], dtype=np.float32)),
        ("enc.pre.conv3.b", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.3.bias"], dtype=np.float32)),
        ("enc.pre.conv5.w", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.5.weight"], dtype=np.float32)),
        ("enc.pre.conv5.b", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.5.bias"], dtype=np.float32)),
        ("enc.pre.conv6.w", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.6.weight"], dtype=np.float32)),
        ("enc.pre.conv6.b", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.conv.6.bias"], dtype=np.float32)),
        ("enc.pre.out.b", "f32", np.ascontiguousarray(enc_inits["encoder.pre_encode.out.bias"], dtype=np.float32)),
    ]

    pre_out_w_nk = np.ascontiguousarray(enc_inits[linear_nodes[0].input[1]].T, dtype=np.float32)  # [1024, 4096]

    # Collect per-layer raw weights [N, K]
    layer_linears = []  # list of dict per layer
    layer_misc = []
    for l in range(24):
        base = 1 + l * 9
        names = ["ff1.w1", "ff1.w2", "attn.wq", "attn.wk", "attn.wv", "attn.wpos", "attn.wo", "ff2.w1", "ff2.w2"]
        d = {}
        for j, nm in enumerate(names):
            w_kn = enc_inits[linear_nodes[base + j].input[1]]
            d[nm] = np.ascontiguousarray(w_kn.T, dtype=np.float32)  # [N, K]
        layer_linears.append(d)

        # Precompute static P_pos = pe_slice @ wpos_kn -> [2*MAX_REL+1, 8, 128] -> [2*MAX_REL+1, 1024]
        wpos_kn = enc_inits[linear_nodes[base + 5].input[1]]
        p_pos = np.ascontiguousarray(pe_slice @ wpos_kn, dtype=np.float32)

        pfx = f"encoder.layers.{l}"
        misc = [
            (f"l{l}.norm_ff1.w", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_feed_forward1.weight"], dtype=np.float32)),
            (f"l{l}.norm_ff1.b", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_feed_forward1.bias"], dtype=np.float32)),
            (f"l{l}.norm_sa.w", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_self_att.weight"], dtype=np.float32)),
            (f"l{l}.norm_sa.b", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_self_att.bias"], dtype=np.float32)),
            (f"l{l}.attn.pos_u", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.self_attn.pos_bias_u"], dtype=np.float32)),
            (f"l{l}.attn.pos_v", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.self_attn.pos_bias_v"], dtype=np.float32)),
            (f"l{l}.attn.p_pos", "f32", p_pos),
            (f"l{l}.norm_conv.w", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_conv.weight"], dtype=np.float32)),
            (f"l{l}.norm_conv.b", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_conv.bias"], dtype=np.float32)),
            (f"l{l}.conv.dw.w", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.conv.depthwise_conv.weight"][:, 0, :], dtype=np.float32)),  # [1024, 9]
            (f"l{l}.conv.dw.b", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.conv.depthwise_conv.weight_bias"], dtype=np.float32)),
            (f"l{l}.norm_ff2.w", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_feed_forward2.weight"], dtype=np.float32)),
            (f"l{l}.norm_ff2.b", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_feed_forward2.bias"], dtype=np.float32)),
            (f"l{l}.norm_out.w", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_out.weight"], dtype=np.float32)),
            (f"l{l}.norm_out.b", "f32", np.ascontiguousarray(enc_inits[f"{pfx}.norm_out.bias"], dtype=np.float32)),
        ]
        # Add conv pw1 and pw2 raw matrices to d for precision packing
        d["conv.pw1"] = np.ascontiguousarray(enc_inits[f"{pfx}.conv.pointwise_conv1.weight"][:, :, 0], dtype=np.float32)  # [2048, 1024]
        d["conv.pw2"] = np.ascontiguousarray(enc_inits[f"{pfx}.conv.pointwise_conv2.weight"][:, :, 0], dtype=np.float32)  # [1024, 1024]
        layer_misc.append(misc)

    def build_precision_tensors(prec: str):
        out = list(dec_tensors) + list(shared_enc)

        def add_mat(name: str, w_nk: np.ndarray):
            if prec == "f32":
                out.append((name, "f32_nr64", pack_f32_nr64(w_nk)))
            elif prec == "bf16":
                out.append((name, "bf16_k2", pack_bf16_k2_nr64(w_nk)))
            elif prec == "int8":
                packed, scale = quantize_pack_vnni_k4_nr64(w_nk)
                out.append((name, "u8_vnni_k4", packed))
                out.append((f"{name}.scale", "f32", scale))

        add_mat("enc.pre.out.w", pre_out_w_nk)
        for l in range(24):
            out.extend(layer_misc[l])
            d = layer_linears[l]
            for nm in ["ff1.w1", "ff1.w2", "attn.wq", "attn.wk", "attn.wv", "attn.wo", "conv.pw1", "conv.pw2", "ff2.w1", "ff2.w2"]:
                add_mat(f"l{l}.{nm}", d[nm])
        return out

    precs = ["f32", "bf16", "int8"] if args.precision == "all" else [args.precision]
    for prec in precs:
        write_zen_file(out_dir / f"parakeet-v3-{prec}.zen", prec, vocab, build_precision_tensors(prec))


if __name__ == "__main__":
    main()
