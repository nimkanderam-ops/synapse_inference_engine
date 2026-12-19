#!/usr/bin/env python3
"""Compare raw GGUF Layer 0 + embedding tensors against Hugging Face PyTorch weights."""

import argparse
import struct
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

GGUF_TYPES = {
    0: ("F32", np.float32, 4),
    1: ("F16", np.float16, 2),
    30: ("BF16", np.uint16, 2),
}


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def skip_val(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        raw = f.read(sizes[t])
        if t == 4:
            return struct.unpack("<I", raw)[0]
        if t == 6:
            return struct.unpack("<f", raw)[0]
        return raw
    if t == 8:
        return read_str(f)
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in sizes:
            f.seek(cnt * sizes[et], 1)
        elif et == 8:
            for _ in range(cnt):
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
        else:
            raise ValueError(f"Unsupported array elem type {et}")
        return f"<array type={et} len={cnt}>"
    raise ValueError(f"Unsupported meta type {t}")


def parse_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", magic
        ver, tc, kvc = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(kvc):
            k = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            meta[k] = skip_val(f, t)
        align = int(meta.get("general.alignment", 32))
        tensors = {}
        for _ in range(tc):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            (gt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors[name] = (ne, gt, off)
        pos = f.tell()
        data_off = (pos + align - 1) & ~(align - 1)
    return ver, meta, tensors, data_off


def load_gguf_tensor(path, info, data_off):
    ne, gt, off = info
    if gt not in GGUF_TYPES:
        raise ValueError(f"Unsupported gt={gt}")
    name, dt, item_sz = GGUF_TYPES[gt]
    elems = 1
    for d in ne:
        elems *= d
    with open(path, "rb") as f:
        f.seek(data_off + off)
        arr = np.frombuffer(f.read(elems * item_sz), dtype=dt).copy()
    if name == "BF16":
        u32 = arr.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    else:
        arr = arr.astype(np.float32)
    return name, arr.reshape(tuple(reversed(ne)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf", required=True)
    args = ap.parse_args()

    ver, meta, tensors, data_off = parse_gguf(args.gguf)
    print(f"GGUF v{ver} name={meta.get('general.name')} file_type={meta.get('general.file_type')} align={meta.get('general.alignment')}")
    for k in ("qwen2.rope.freq_base", "qwen2.attention.layer_norm_rms_epsilon", "qwen2.attention.head_count", "qwen2.attention.head_count_kv"):
        print(f"  meta[{k}] = {meta.get(k)}")

    m = AutoModelForCausalLM.from_pretrained(args.hf, dtype=torch.float32, local_files_only=True).eval()
    sd = m.state_dict()
    mapping = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "blk.0.attn_norm.weight": "model.layers.0.input_layernorm.weight",
        "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight",
        "blk.0.attn_k.weight": "model.layers.0.self_attn.k_proj.weight",
        "blk.0.attn_v.weight": "model.layers.0.self_attn.v_proj.weight",
        "blk.0.attn_output.weight": "model.layers.0.self_attn.o_proj.weight",
        "blk.0.attn_q.bias": "model.layers.0.self_attn.q_proj.bias",
        "blk.0.attn_k.bias": "model.layers.0.self_attn.k_proj.bias",
        "blk.0.attn_v.bias": "model.layers.0.self_attn.v_proj.bias",
        "blk.0.ffn_norm.weight": "model.layers.0.post_attention_layernorm.weight",
        "blk.0.ffn_gate.weight": "model.layers.0.mlp.gate_proj.weight",
        "blk.0.ffn_up.weight": "model.layers.0.mlp.up_proj.weight",
        "blk.0.ffn_down.weight": "model.layers.0.mlp.down_proj.weight",
    }
    for gname, hname in mapping.items():
        if gname not in tensors:
            print(f"  {gname}: MISSING in GGUF")
            continue
        tname, garr = load_gguf_tensor(args.gguf, tensors[gname], data_off)
        harr = sd[hname].numpy()
        diff = garr - harr
        rel = np.linalg.norm(diff) / max(np.linalg.norm(harr), 1e-12)
        print(f"  {gname:26s} {tname:4s} shape={garr.shape} max_abs={np.abs(diff).max():.6g} rel_L2={rel:.6g}")

    # Compare all tensor dtypes in GGUF
    counts = {}
    for _, gt, _ in tensors.values():
        counts[gt] = counts.get(gt, 0) + 1
    print("  GGUF dtype counts:", counts)
    # Also check Qwen2.5 config.rope_theta and rms_norm_eps in HF
    print("  HF config rms_norm_eps:", m.config.rms_norm_eps, "rope_theta:", getattr(m.config, "rope_theta", None))
    # Print Layer 0 pos 0 token=1 check directly from GGUF weights
    if "output.weight" in tensors:
        tname, out_g = load_gguf_tensor(args.gguf, tensors["output.weight"], data_off)
        harr = sd["model.embed_tokens.weight"].numpy()
        diff = out_g - harr
        rel = np.linalg.norm(diff) / max(np.linalg.norm(harr), 1e-12)
        print(f"  output.weight vs embd      {tname:4s} max_abs={np.abs(diff).max():.6g} rel_L2={rel:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
