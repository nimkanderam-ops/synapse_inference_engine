#!/usr/bin/env python3
"""
Export PyTorch FP32 per-layer hidden states and logits for Project Synapse
Tier 1 parity testing (Step M1.5).

Offline dev tool only — never linked or required at Synapse runtime.

Use --from-gguf <model.gguf> to load exact FP32/FP16/BF16 weights directly from
the GGUF file into the PyTorch architecture (eliminating HF checkpoint revision
drift when verifying C++ math against PyTorch FP32).

Binary fixture format (.synref, little-endian):
  char[4]  magic = "SYNR"
  uint32   version = 1
  int64    n_layers
  int64    seq_len
  int64    d_model
  int64    vocab_size
  int32    tokens[seq_len]
  float32  layer_hidden[n_layers][seq_len][d_model]
  float32  logits[seq_len][vocab_size]
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path


def permute_qk_for_gguf(weight, n_heads: int):
    """Match convert_hf_to_gguf Q/K permutation for classic Llama interleaved RoPE."""
    out_dim, in_dim = weight.shape
    head_dim = out_dim // n_heads
    return (
        weight.view(n_heads, 2, head_dim // 2, in_dim)
        .transpose(1, 2)
        .contiguous()
        .view(out_dim, in_dim)
    )


def unpermute_qk_from_gguf(weight, n_heads: int):
    """Inverse of permute_qk_for_gguf for loading Llama GGUF weights into HF PyTorch."""
    out_dim, in_dim = weight.shape
    head_dim = out_dim // n_heads
    return (
        weight.view(n_heads, head_dim // 2, 2, in_dim)
        .transpose(1, 2)
        .contiguous()
        .view(out_dim, in_dim)
    )


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_val(f, t: int):
    fmt = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }
    if t in fmt:
        fstr, sz = fmt[t]
        return struct.unpack(fstr, f.read(sz))[0]
    if t == 8:
        return _read_str(f)
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in fmt:
            _, sz = fmt[et]
            f.seek(cnt * sz, 1)
        elif et == 8:
            for _ in range(cnt):
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
        else:
            raise ValueError(f"Unsupported GGUF array element type {et}")
        return None
    raise ValueError(f"Unsupported GGUF metadata type {t}")


def load_weights_from_gguf(model, gguf_path: str, arch: str):
    import numpy as np
    import torch

    gguf_types = {
        0: ("F32", np.float32, 4),
        1: ("F16", np.float16, 2),
        30: ("BF16", np.uint16, 2),
    }

    with open(gguf_path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {gguf_path}")
        _ver, tc, kvc = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(kvc):
            k = _read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            meta[k] = _read_val(f, t)
        align = int(meta.get("general.alignment", 32))
        tensors = {}
        for _ in range(tc):
            name = _read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            (gt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors[name] = (ne, gt, off)
        data_off = (f.tell() + align - 1) & ~(align - 1)

        def read_tensor(gname: str):
            ne, gt, off = tensors[gname]
            if gt not in gguf_types:
                raise ValueError(
                    f"GGUF tensor '{gname}' has unsupported type {gt} for Tier 1 "
                    "(expected F32/F16/BF16)"
                )
            tname, dt, item_sz = gguf_types[gt]
            elems = 1
            for d in ne:
                elems *= d
            f.seek(data_off + off)
            arr = np.frombuffer(f.read(elems * item_sz), dtype=dt).copy()
            if tname == "BF16":
                arr = (arr.astype(np.uint32) << 16).view(np.float32)
            else:
                arr = arr.astype(np.float32)
            return torch.from_numpy(arr.reshape(tuple(reversed(ne))))

        n_heads = int(model.config.num_attention_heads)
        n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_heads))
        interleaved = arch in ("llama", "mistral", "smollm")

        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(read_tensor("token_embd.weight"))
            model.model.norm.weight.copy_(read_tensor("output_norm.weight"))
            if "output.weight" in tensors:
                out_w = read_tensor("output.weight")
                if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
                    model.lm_head.weight = torch.nn.Parameter(out_w)
                else:
                    model.lm_head.weight.copy_(out_w)
            else:
                model.lm_head.weight.copy_(read_tensor("token_embd.weight"))

            for i, layer in enumerate(model.model.layers):
                p = f"blk.{i}."
                layer.input_layernorm.weight.copy_(read_tensor(p + "attn_norm.weight"))
                wq = read_tensor(p + "attn_q.weight")
                wk = read_tensor(p + "attn_k.weight")
                if interleaved:
                    wq = unpermute_qk_from_gguf(wq, n_heads)
                    wk = unpermute_qk_from_gguf(wk, n_kv_heads)
                layer.self_attn.q_proj.weight.copy_(wq)
                layer.self_attn.k_proj.weight.copy_(wk)
                layer.self_attn.v_proj.weight.copy_(read_tensor(p + "attn_v.weight"))
                layer.self_attn.o_proj.weight.copy_(read_tensor(p + "attn_output.weight"))

                if p + "attn_q.bias" in tensors and layer.self_attn.q_proj.bias is not None:
                    layer.self_attn.q_proj.bias.copy_(read_tensor(p + "attn_q.bias"))
                if p + "attn_k.bias" in tensors and layer.self_attn.k_proj.bias is not None:
                    layer.self_attn.k_proj.bias.copy_(read_tensor(p + "attn_k.bias"))
                if p + "attn_v.bias" in tensors and layer.self_attn.v_proj.bias is not None:
                    layer.self_attn.v_proj.bias.copy_(read_tensor(p + "attn_v.bias"))

                layer.post_attention_layernorm.weight.copy_(read_tensor(p + "ffn_norm.weight"))
                layer.mlp.gate_proj.weight.copy_(read_tensor(p + "ffn_gate.weight"))
                layer.mlp.up_proj.weight.copy_(read_tensor(p + "ffn_up.weight"))
                layer.mlp.down_proj.weight.copy_(read_tensor(p + "ffn_down.weight"))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Dump PyTorch FP32 Tier 1 reference fixture (.synref) for Synapse."
    )
    parser.add_argument("--model", required=True, help="Local HF model directory or repo ID.")
    parser.add_argument("--from-gguf", default=None,
                        help="Optional F32/F16/BF16 GGUF whose exact weights are loaded into PyTorch.")
    parser.add_argument("--out", required=True, help="Output .synref binary path.")
    parser.add_argument(
        "--tokens",
        default="1,15043,29892,319,1799,9047,13566",
        help="Comma-separated input token IDs.",
    )
    parser.add_argument(
        "--rope-convention",
        choices=("gguf", "hf"),
        default="gguf",
        help="Align Llama Q/K weights to GGUF interleaved RoPE convention (default: gguf).",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Force offline loading from local cache only.",
    )
    args = parser.parse_args(argv)

    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(
            f"[dump_pytorch_ref] Missing offline dev dependency: {exc}. "
            "Install via: pip install torch transformers",
            file=sys.stderr,
        )
        return 2

    token_ids = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    if not token_ids:
        print("[dump_pytorch_ref] ERROR: --tokens cannot be empty", file=sys.stderr)
        return 1

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float32,
            local_files_only=args.local_only,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float32,
            local_files_only=args.local_only,
        )
    model.eval()

    arch = getattr(model.config, "model_type", "").lower()
    if args.from_gguf:
        load_weights_from_gguf(model, args.from_gguf, arch)
        print(f"[dump_pytorch_ref] Loaded exact weights from GGUF: {args.from_gguf}")
    elif args.rope_convention == "gguf" and arch in ("llama", "mistral", "smollm"):
        # Note: Qwen2/2.5 uses NeoX half-split RoPE, so Q/K weights are NOT permuted.
        n_heads = int(model.config.num_attention_heads)
        n_kv_heads = int(getattr(model.config, "num_key_value_heads", n_heads))
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.q_proj.weight.copy_(
                    permute_qk_for_gguf(layer.self_attn.q_proj.weight, n_heads)
                )
                layer.self_attn.k_proj.weight.copy_(
                    permute_qk_for_gguf(layer.self_attn.k_proj.weight, n_kv_heads)
                )

    # Capture raw post-block outputs via forward hooks because HF's
    # outputs.hidden_states[-1] has model.norm applied, whereas Synapse's
    # trace_cb fires right after each Transformer block (before output_norm).
    layer_states = []
    hooks = []

    def make_hook():
        def _hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if hidden.ndim == 3:
                hidden = hidden[0]
            layer_states.append(hidden.detach().to(torch.float32).contiguous())
        return _hook

    for layer in model.model.layers:
        hooks.append(layer.register_forward_hook(make_hook()))

    inp = torch.tensor([token_ids], dtype=torch.long)
    try:
        with torch.no_grad():
            outputs = model(inp, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    n_layers = len(layer_states)
    seq_len = len(token_ids)
    d_model = int(layer_states[0].shape[-1])
    logits = outputs.logits[0].to(torch.float32).contiguous()
    vocab_size = int(logits.shape[-1])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"SYNR")
        f.write(struct.pack("<Iqqqq", 1, n_layers, seq_len, d_model, vocab_size))
        f.write(struct.pack(f"<{seq_len}i", *token_ids))
        for h in layer_states:
            f.write(h.cpu().numpy().tobytes())
        f.write(logits.cpu().numpy().tobytes())

    print(
        f"[dump_pytorch_ref] Wrote {out_path} "
        f"(arch={arch}, layers={n_layers}, seq={seq_len}, d_model={d_model}, vocab={vocab_size})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
