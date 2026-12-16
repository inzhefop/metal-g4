#!/usr/bin/env python3
"""Round-trip check of a .g4v vision file against the HF checkpoint it was converted from: every
tensor is read back (q8 affine dequantized as the kernels do: w = scale * q + bias) and compared.
f32 tensors must be exact, quantized ones within ~0.5% relative RMS, and the gate_up padding rows zero.

  python3 tools/check_g4v.py models/gemma-4-31B-it.g4v cache/hf/google/gemma-4-31B-it
"""
import json
import struct
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from reference import Checkpoint  # noqa: E402

DATA_OFFSET = 1 << 20


def main():
    g4v, model = sys.argv[1], sys.argv[2]
    raw = np.memmap(g4v, dtype=np.uint8, mode="r")
    assert bytes(raw[:8]) == b"G4VISN\0\0", "not a .g4v file"
    mlen = struct.unpack("<Q", bytes(raw[16:24]))[0]
    meta = json.loads(bytes(raw[24:24 + mlen]))
    vc = meta["vision_config"]
    data = raw[DATA_OFFSET:]
    T = {t["name"]: t for t in meta["tensors"]}
    ck = Checkpoint(model)
    V = "model.vision_tower."

    def load(name):
        t = T[name]
        r, c = t["rows"], t["cols"]
        if "bits" not in t:
            return np.frombuffer(data[t["off_q"]:t["off_q"] + r * c * 4], dtype=np.float32).reshape(r, c)
        assert t["bits"] == 8 and not t["sym"], t
        g = t["group"]
        q = np.frombuffer(data[t["off_q"]:t["off_q"] + r * c], dtype=np.uint8).reshape(r, c // g, g)
        s = np.frombuffer(data[t["off_s"]:t["off_s"] + r * (c // g) * 2], dtype=np.float16).reshape(r, c // g, 1)
        b = np.frombuffer(data[t["off_b"]:t["off_b"] + r * (c // g) * 2], dtype=np.float16).reshape(r, c // g, 1)
        return (s.astype(np.float32) * q + b.astype(np.float32)).reshape(r, c)

    worst_q, bad = 0.0, []

    def cmp(name, ref, quant):
        nonlocal worst_q
        got = load(name)
        ref = ref.reshape(got.shape) if not quant else ref
        if not quant:
            if not np.array_equal(got, ref):
                bad.append(name)
            return
        rel = float(np.sqrt(np.mean((got - ref) ** 2) / np.mean(ref ** 2)))
        worst_q = max(worst_q, rel)
        if rel > 0.006:
            bad.append(f"{name} rel {rel:.4f}")

    ffn, pad = vc["ffn"], vc["ffn_pad"]
    cmp("V.patch_embed", ck.get_abs(V + "patch_embedder.input_proj.weight"), True)
    cmp("V.pos_table", ck.get_abs(V + "patch_embedder.position_embedding_table"), False)
    for l in range(vc["n_layers"]):
        L = V + f"encoder.layers.{l}."
        g = lambda n: ck.get_abs(L + n)
        for mine, src in (("attn_norm", "input_layernorm"), ("post_attn_norm", "post_attention_layernorm"),
                          ("pre_ffn_norm", "pre_feedforward_layernorm"),
                          ("post_ffn_norm", "post_feedforward_layernorm"),
                          ("q_norm", "self_attn.q_norm"), ("k_norm", "self_attn.k_norm")):
            cmp(f"V{l}.{mine}", g(src + ".weight"), False)
        cmp(f"V{l}.qkv", np.concatenate([g(f"self_attn.{p}_proj.linear.weight") for p in "qkv"]), True)
        cmp(f"V{l}.o", g("self_attn.o_proj.linear.weight"), True)
        gu = load(f"V{l}.gate_up")
        if np.any(gu[ffn:pad]) or np.any(gu[pad + ffn:]):
            bad.append(f"V{l}.gate_up padding not zero")
        ref = np.zeros((2 * pad, vc["hidden"]), dtype=np.float32)
        ref[:ffn], ref[pad:pad + ffn] = g("mlp.gate_proj.linear.weight"), g("mlp.up_proj.linear.weight")
        cmp(f"V{l}.gate_up", ref, True)
        # down's padding columns may dequantize to small non-zero values where a 32-value group
        # straddles column ffn; they only ever meet activations that are exactly 0 (zero gate/up rows).
        ref = np.zeros((vc["hidden"], pad), dtype=np.float32)
        ref[:, :ffn] = g("mlp.down_proj.linear.weight")
        cmp(f"V{l}.down", ref, True)
    cmp("V.std_bias", ck.get_abs(V + "std_bias"), False)
    cmp("V.std_scale", ck.get_abs(V + "std_scale"), False)
    cmp("V.proj", ck.get_abs("model.embed_vision.embedding_projection.weight"), True)
    print(f"{len(T)} tensors; quantized worst rel RMS {worst_q:.4f}; f32 exact; gate_up padding zero")
    if bad:
        print("PROBLEMS:", *bad, sep="\n  ")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
