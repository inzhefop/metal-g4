#!/usr/bin/env python3
"""Verify tools/reference.py against Hugging Face transformers' own Gemma 4 implementation,
layer by layer, on the first N layers of the real checkpoint (fp32, fits in RAM).

Needs a venv with torch + transformers main (Gemma 4 support), e.g.:
  uv venv -p 3.13 /tmp/hfenv && VIRTUAL_ENV=/tmp/hfenv uv pip install torch \
      "transformers @ git+https://github.com/huggingface/transformers.git" safetensors numpy
  /tmp/hfenv/bin/python tools/hf_layer_check.py --model cache/hf/google/gemma-4-31B-it \
      --ids "2 105 2364 107 ..." --layers 6

N must keep the checkpoint's layer pattern valid (HF forces the last layer to full attention), so
use N = 6, 12, ... Each sub-module output is compared after re-syncing the residual stream to HF,
so every layer is checked in isolation. Expect relative differences ~1e-6.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from reference import Checkpoint, gelu_tanh, rmsnorm, rope  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--layers", type=int, default=6)
    a = ap.parse_args()
    d, N = os.path.expanduser(a.model), a.layers
    ids = [int(x) for x in a.ids.split()]
    T = len(ids)

    tc = json.load(open(f"{d}/config.json"))["text_config"]
    tc["num_hidden_layers"] = N
    tc["layer_types"] = tc["layer_types"][:N]
    cfg = Gemma4TextConfig(**{k: v for k, v in tc.items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Gemma4ForCausalLM(cfg)
    wm = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
    sd = {}
    for name, shard in wm.items():
        if not name.startswith("model.language_model."):
            continue
        short = "model." + name[len("model.language_model."):]
        p = short.split(".")
        if p[1] == "layers" and int(p[2]) >= N:
            continue
        with safe_open(f"{d}/{shard}", "pt") as f:
            sd[short] = f.get_tensor(name).float()
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=False, assign=True)
    model = model.float().eval()
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    model.model.embed_tokens.embed_scale = torch.tensor(73.5)  # bf16(sqrt(5376)), as in bf16 inference

    cap = {}

    def hook(name):
        def f(m, i, o):
            cap[name] = (o[0] if isinstance(o, tuple) else o).detach().float().numpy()[0].astype(np.float64)
        return f

    for li, L in enumerate(model.model.layers):
        L.register_forward_hook(hook(f"L{li}"))
        for n in ("self_attn", "post_attention_layernorm", "mlp", "post_feedforward_layernorm"):
            getattr(L, n).register_forward_hook(hook(f"L{li}.{n}"))
    with torch.no_grad():
        model(torch.tensor([ids]))

    ck = Checkpoint(d)
    pos = np.arange(T)
    worst = 0.0

    def cmp(name, mine):
        nonlocal worst
        h = cap[name].reshape(mine.shape)
        rel = np.abs(h - mine).max() / np.abs(h).max()
        worst = max(worst, rel)
        print(f"{name:32s} rel max diff {rel:.1e}")

    x = np.stack([ck.get("embed_tokens.weight", rows=(i, i + 1))[0] for i in ids]) * 73.5
    for l in range(N):
        L = f"layers.{l}."
        full = tc["layer_types"][l] == "full_attention"
        hd = tc["global_head_dim"] if full else tc["head_dim"]
        kvh = tc["num_global_key_value_heads"] if full else tc["num_key_value_heads"]
        pairs = int(0.25 * hd // 2) if full else hd // 2
        theta = 1e6 if full else 1e4
        xn = rmsnorm(x, ck.get(L + "input_layernorm.weight"))
        q = rope(rmsnorm((xn @ ck.get(L + "self_attn.q_proj.weight").T).reshape(T, 32, hd),
                         ck.get(L + "self_attn.q_norm.weight")), pos, theta, pairs)
        kr = (xn @ ck.get(L + "self_attn.k_proj.weight").T).reshape(T, kvh, hd)
        k = rope(rmsnorm(kr, ck.get(L + "self_attn.k_norm.weight")), pos, theta, pairs)
        v = rmsnorm(kr if full else (xn @ ck.get(L + "self_attn.v_proj.weight").T).reshape(T, kvh, hd))
        G = 32 // kvh
        s = np.einsum("thd,shd->hts", q, np.repeat(k, G, 1))
        m = np.arange(T)[None, :] <= np.arange(T)[:, None]
        if not full:
            m &= np.arange(T)[None, :] > np.arange(T)[:, None] - tc["sliding_window"]
        s = np.where(m[None], s, -np.inf)
        s -= s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", p, np.repeat(v, G, 1)).reshape(T, -1) @ ck.get(L + "self_attn.o_proj.weight").T
        cmp(f"L{l}.self_attn", o)
        pa = rmsnorm(o, ck.get(L + "post_attention_layernorm.weight"))
        cmp(f"L{l}.post_attention_layernorm", pa)
        x = x + pa
        xn2 = rmsnorm(x, ck.get(L + "pre_feedforward_layernorm.weight"))
        mo = (gelu_tanh(xn2 @ ck.get(L + "mlp.gate_proj.weight").T) * (xn2 @ ck.get(L + "mlp.up_proj.weight").T)) \
            @ ck.get(L + "mlp.down_proj.weight").T
        cmp(f"L{l}.mlp", mo)
        x = (x + rmsnorm(mo, ck.get(L + "post_feedforward_layernorm.weight"))) * ck.get(L + "layer_scalar").reshape(())
        cmp(f"L{l}", x)
        x = cap[f"L{l}"]  # re-sync so the next layer is compared in isolation
    print(f"worst relative difference {worst:.1e}  ->  {'OK' if worst < 1e-4 else 'MISMATCH'}")


if __name__ == "__main__":
    main()
