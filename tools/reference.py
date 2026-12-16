#!/usr/bin/env python3
"""Independent fp32 numpy reference forward pass for Gemma 4 31B (text), straight from the HF
bf16 safetensors checkpoint. Mirrors transformers' modeling_gemma4.py semantics.

Used to validate the Metal engine:  logits for every position of a short token sequence.

  python3 tools/reference.py --model cache/hf/google/gemma-4-31B-it \
      --ids "2 105 2364 107 ..." --out ref.npy [--layers N]

Memory: streams one layer at a time (~1 GB fp32); the tied embedding (5.6 GB fp32) is converted
in row chunks for the LM head. Slow but exact enough to catch any kernel/semantics bug.
"""
import argparse
import json
import math
import os
import struct

import numpy as np


class Checkpoint:
    def __init__(self, d):
        self.t = {}
        for f in sorted(os.listdir(d)):
            if not f.endswith(".safetensors"):
                continue
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            base = 8 + n
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                b, e = v["data_offsets"]
                self.t[k] = (mm, base + b, base + e, v["dtype"], v["shape"])
        for pre in ("model.language_model.", "model.", ""):
            if pre + "embed_tokens.weight" in self.t:
                self.pre = pre
                break

    def get(self, name, rows=None):
        mm, b, e, dt, shape = self.t[self.pre + name]
        raw = mm[b:e]
        if dt == "BF16":
            u = raw.view(np.uint16)
            if rows is not None:
                cols = shape[1]
                u = u[rows[0] * cols:rows[1] * cols]
                shape = [rows[1] - rows[0], cols]
            return (u.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dt == "F32":
            a = raw.view(np.float32).reshape(shape)
        elif dt == "F16":
            a = raw.view(np.float16).astype(np.float32).reshape(shape)
        else:
            raise ValueError(dt)
        return a if rows is None else a[rows[0]:rows[1]]

    def has(self, name):
        return self.pre + name in self.t

    def get_abs(self, name):
        """Tensor by its full checkpoint name (vision tower / projector live outside the text prefix)."""
        pre, self.pre = self.pre, ""
        try:
            return self.get(name)
        finally:
            self.pre = pre


def rmsnorm(x, w=None, eps=1e-6):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * w if w is not None else y


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def rope(x, pos, theta, rotated_pairs):
    # x: [T, H, D]; rotate_half convention; pairs >= rotated_pairs are identity.
    D = x.shape[-1]
    half = D // 2
    j = np.arange(half)
    inv = np.where(j < rotated_pairs, 1.0 / (theta ** (2.0 * j.astype(np.float32) / D)), 0.0).astype(np.float32)
    ang = (pos[:, None].astype(np.float32) * inv[None, :]).astype(np.float32)  # [T, half]
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


# ---------------------------------------------------------------------------------------------
# Vision (image input). Mirrors transformers' Gemma4ImageProcessor + Gemma4VisionModel +
# Gemma4MultimodalEmbedder; tools/hf_vision_check.py checks each stage against HF.

IMAGE_TOKEN, BOI_TOKEN, EOI_TOKEN = 258880, 255999, 258882


def load_rgb(path):
    """Decode to uint8 [H, W, 3] like transformers' load_image + convert_to_rgb: EXIF orientation
    applied, transparency composited onto white."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path))
    if "A" in im.getbands() or im.info.get("transparency") is not None:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def target_size(h, w, patch=16, max_soft_tokens=280, pool=3):
    """get_aspect_ratio_preserving_size: largest multiple-of-48 sides within max_soft_tokens * 9 patches."""
    max_patches = max_soft_tokens * pool * pool
    target_px = max_patches * patch * patch
    factor = math.sqrt(target_px / (h * w))
    side = pool * patch
    th = int(math.floor(factor * h / side)) * side
    tw = int(math.floor(factor * w / side)) * side
    if th == 0 and tw == 0:
        raise ValueError("image too small")
    max_side = (max_patches // (pool * pool)) * side
    if th == 0:
        th, tw = side, min(int(math.floor(w / h)) * side, max_side)
    elif tw == 0:
        tw, th = side, min(int(math.floor(h / w)) * side, max_side)
    return th, tw


def _bicubic_aa_coeffs(n_in, n_out):
    """Antialiased bicubic (a = -0.5) taps per output pixel in fixed point, as torchvision computes
    them for uint8 images (ATen upsample_bicubic2d_aa: PIL's filter, int16 weights)."""
    scale = n_in / n_out
    fs = max(scale, 1.0)
    support = 2.0 * fs

    def f(x):
        x = abs(x)
        a = -0.5
        if x < 1.0:
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        if x < 2.0:
            return (((x - 5.0) * x + 8.0) * x - 4.0) * a
        return 0.0

    taps = []
    for i in range(n_out):
        center = (i + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), n_in)
        w = [f((j + lo - center + 0.5) / fs) for j in range(hi - lo)]
        s = sum(w)
        w = [x / s for x in w] if s != 0 else w
        taps.append((lo, w))
    # int16 weights at the largest precision that keeps every weight below 2^15 (ATen's uint8 path)
    wmax = max(max(w) for _, w in taps)
    prec = 0
    while prec < 22 and int(0.5 + wmax * (1 << (prec + 1))) < (1 << 15):
        prec += 1
    return [(lo, np.array([int(x * (1 << prec) + (0.5 if x >= 0 else -0.5)) for x in w], dtype=np.int64))
            for lo, w in taps], prec


def _resample_axis(img, n_out, axis):
    img = np.moveaxis(img, axis, 0).astype(np.int64)
    out = np.empty((n_out,) + img.shape[1:], dtype=np.int64)
    taps, prec = _bicubic_aa_coeffs(img.shape[0], n_out)
    for i, (lo, k) in enumerate(taps):
        acc = np.tensordot(k, img[lo:lo + len(k)], axes=(0, 0)) + (1 << (prec - 1))
        out[i] = np.clip(acc >> prec, 0, 255)
    return np.moveaxis(out.astype(np.uint8), 0, axis)


def resize_bicubic_aa(img, th, tw):
    """uint8 [H, W, C] -> uint8 [th, tw, C]: horizontal pass, then vertical, rounding to uint8 between."""
    if img.shape[1] != tw:
        img = _resample_axis(img, tw, 1)
    if img.shape[0] != th:
        img = _resample_axis(img, th, 0)
    return img


def image_patches(img, max_soft_tokens=280, patch=16):
    """uint8 [H, W, 3] -> (patches [N, 768] float32 in [0, 1], positions [N, 2] (x, y), soft tokens N / 9).
    Patch values are ordered (row, col, channel) within the patch; patches row-major over the grid."""
    th, tw = target_size(img.shape[0], img.shape[1], patch, max_soft_tokens)
    if (th, tw) != img.shape[:2]:
        img = resize_bicubic_aa(img, th, tw)
    x = img.astype(np.float32) * np.float32(1.0 / 255.0)
    ph, pw = th // patch, tw // patch
    p = x.reshape(ph, patch, pw, patch, 3).transpose(0, 2, 1, 3, 4).reshape(ph * pw, patch * patch * 3)
    yy, xx = np.meshgrid(np.arange(ph), np.arange(pw), indexing="ij")
    pos = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)
    return p, pos, (ph * pw) // 9


def rope_axial(x, pos, theta):
    """x: [N, H, D]; first D/2 dims rotated by the x coordinate, last D/2 by y (rotate_half in each)."""
    D = x.shape[-1]
    half = D // 2  # channels per axis
    inv = (1.0 / (theta ** (np.arange(0, half, 2, dtype=np.float32) / half))).astype(np.float32)
    parts = []
    for c in range(2):
        xp = x[..., c * half:(c + 1) * half]
        ang = (pos[:, c].astype(np.float32)[:, None] * inv[None, :]).astype(np.float32)
        cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        a, b = xp[..., :half // 2], xp[..., half // 2:]
        parts += [a * cs - b * sn, b * cs + a * sn]
    return np.concatenate(parts, axis=-1)


def vision_features(ck, vc, patches, pos):
    """Soft tokens [N / 9, text hidden] for one image (Gemma4VisionModel + embed_vision), fp32."""
    W = lambda n: ck.get_abs("model.vision_tower." + n)
    eps = vc["rms_norm_eps"]
    nh, hd = vc["num_attention_heads"], vc["head_dim"]
    theta = vc["rope_parameters"]["rope_theta"]
    N = patches.shape[0]
    x = (2.0 * (patches - 0.5)) @ W("patch_embedder.input_proj.weight").T
    pt = W("patch_embedder.position_embedding_table")
    x = x + pt[0][pos[:, 0]] + pt[1][pos[:, 1]]
    for l in range(vc["num_hidden_layers"]):
        L = f"encoder.layers.{l}."
        h = rmsnorm(x, W(L + "input_layernorm.weight"), eps)
        q = (h @ W(L + "self_attn.q_proj.linear.weight").T).reshape(N, nh, hd)
        k = (h @ W(L + "self_attn.k_proj.linear.weight").T).reshape(N, nh, hd)
        v = (h @ W(L + "self_attn.v_proj.linear.weight").T).reshape(N, nh, hd)
        q = rope_axial(rmsnorm(q, W(L + "self_attn.q_norm.weight"), eps), pos, theta)
        k = rope_axial(rmsnorm(k, W(L + "self_attn.k_norm.weight"), eps), pos, theta)
        v = rmsnorm(v, None, eps)
        att = np.empty((N, nh, hd), dtype=np.float32)
        for hh in range(nh):  # scaling 1.0, bidirectional
            s = q[:, hh] @ k[:, hh].T
            s -= s.max(-1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(-1, keepdims=True)
            att[:, hh] = p @ v[:, hh]
        o = att.reshape(N, nh * hd) @ W(L + "self_attn.o_proj.linear.weight").T
        x = x + rmsnorm(o, W(L + "post_attention_layernorm.weight"), eps)
        h = rmsnorm(x, W(L + "pre_feedforward_layernorm.weight"), eps)
        g = h @ W(L + "mlp.gate_proj.linear.weight").T
        u = h @ W(L + "mlp.up_proj.linear.weight").T
        d = (gelu_tanh(g) * u) @ W(L + "mlp.down_proj.linear.weight").T
        x = x + rmsnorm(d, W(L + "post_feedforward_layernorm.weight"), eps)
    # 3x3 average pooling by patch position, row-major over the pooled grid
    k = vc["pooling_kernel_size"]
    pw = int(pos[:, 0].max()) + 1
    idx = pos[:, 0] // k + (pw // k) * (pos[:, 1] // k)
    pooled = np.zeros((N // (k * k), x.shape[1]), dtype=np.float32)
    np.add.at(pooled, idx, x)
    pooled = pooled / np.float32(k * k) * np.float32(vc["hidden_size"] ** 0.5)
    if vc.get("standardize", False):
        pooled = (pooled - W("std_bias")) * W("std_scale")
    return rmsnorm(pooled, None, eps) @ ck.get_abs("model.embed_vision.embedding_projection.weight").T


def expand_images(ids, n_soft):
    """Each IMAGE_TOKEN placeholder (as the chat template emits it) -> BOI, n_soft[i] x IMAGE_TOKEN, EOI."""
    out, k = [], 0
    for t in ids:
        if t == IMAGE_TOKEN:
            out += [BOI_TOKEN] + [IMAGE_TOKEN] * n_soft[k] + [EOI_TOKEN]
            k += 1
        else:
            out.append(int(t))
    assert k == len(n_soft), f"{k} image placeholders in --ids for {len(n_soft)} images"
    return np.array(out, dtype=np.int64)


def image_blocks(ids):
    """Block id per position: contiguous runs of IMAGE_TOKEN get 0, 1, ...; text -1."""
    b = np.full(len(ids), -1, dtype=np.int64)
    g, prev = -1, False
    for i, t in enumerate(ids):
        img = t == IMAGE_TOKEN
        if img and not prev:
            g += 1
        if img:
            b[i] = g
        prev = img
    return b


def hadamard(d):
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def kv_sim(x, mode):
    """Quantise-dequantise the last dim of x as the engine's cache would."""
    if mode == "none":
        return x
    d = x.shape[-1]
    bits = 4 if mode.startswith("q4") else 8
    qmax = (1 << (bits - 1)) - 1
    g = 32 if "g32" in mode else d
    H = hadamard(d) if "had" in mode else None
    y = x @ H if H is not None else x
    sh = y.shape
    yy = y.reshape(*sh[:-1], -1, g)
    s = (np.abs(yy).max(-1, keepdims=True) / qmax).astype(np.float16).astype(np.float32)
    s[s == 0] = 1
    yy = np.clip(np.round(yy / s), -qmax, qmax) * s
    y = yy.reshape(sh)
    return y @ H.T if H is not None else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=0, help="debug: run only the first N layers")
    ap.add_argument("--image", action="append", default=[],
                    help="image file for the next IMAGE_TOKEN (258880) placeholder in --ids (repeatable); "
                         "each placeholder expands to BOI + soft tokens + EOI (ids saved as <out>_ids.npy)")
    ap.add_argument("--image-tokens", type=int, default=280, help="max soft tokens per image (70..1120)")
    ap.add_argument("--kv-sim", default="none",
                    help="simulate KV-cache quantisation: none | q8vec | q8g32 | q8had | q4had-g32 ... "
                         "(prefix k:/v: to apply to one side only, e.g. k:q8vec)")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.model, "config.json")))
    tc = cfg.get("text_config", cfg)
    ck = Checkpoint(a.model)
    ids = np.array([int(t) for t in a.ids.split()], dtype=np.int64)
    feats = []
    for path in a.image:
        p, ppos, n = image_patches(load_rgb(path), a.image_tokens)
        f = vision_features(ck, cfg["vision_config"], p, ppos)
        print(f"image {path}: {p.shape[0]} patches -> {n} soft tokens, |f| rms {np.sqrt(np.mean(f ** 2)):.4f}",
              flush=True)
        feats.append(f)
    if a.image:
        ids = expand_images(ids, [f.shape[0] for f in feats])
        np.save(a.out.replace(".npy", "_ids.npy"), ids)
        np.save(a.out.replace(".npy", "_feat.npy"), np.concatenate(feats))
    block = image_blocks(ids)
    T = len(ids)
    pos = np.arange(T)
    H = tc["hidden_size"]
    eps = tc["rms_norm_eps"]
    nh = tc["num_attention_heads"]
    window = tc["sliding_window"]
    rp = tc["rope_parameters"]
    n_layers = a.layers or tc["num_hidden_layers"]

    emb_scale = np.float32(np.array(math.sqrt(H), dtype=np.float32).astype(np.float32))
    # bf16 rounding of sqrt(H), as HF does
    emb_scale = (np.array([emb_scale], dtype=np.float32).view(np.uint32) + 0x7FFF + ((np.array([emb_scale], dtype=np.float32).view(np.uint32) >> 16) & 1)) >> 16 << 16
    emb_scale = emb_scale.view(np.float32)[0]
    x = np.stack([ck.get("embed_tokens.weight", rows=(int(i), int(i) + 1))[0] for i in ids]) * emb_scale
    if feats:  # soft tokens replace the placeholders, unscaled
        x[ids == IMAGE_TOKEN] = np.concatenate(feats)

    for l in range(n_layers):
        L = f"layers.{l}."
        full = tc["layer_types"][l] == "full_attention"
        hd = tc["global_head_dim"] if full else tc["head_dim"]
        kvh = tc["num_global_key_value_heads"] if full else tc["num_key_value_heads"]
        xn = rmsnorm(x, ck.get(L + "input_layernorm.weight"), eps)
        q = (xn @ ck.get(L + "self_attn.q_proj.weight").T).reshape(T, nh, hd)
        k_raw = (xn @ ck.get(L + "self_attn.k_proj.weight").T).reshape(T, kvh, hd)
        v_raw = k_raw if full else (xn @ ck.get(L + "self_attn.v_proj.weight").T).reshape(T, kvh, hd)
        q = rmsnorm(q, ck.get(L + "self_attn.q_norm.weight"), eps)
        k = rmsnorm(k_raw, ck.get(L + "self_attn.k_norm.weight"), eps)
        v = rmsnorm(v_raw, None, eps)
        if full:
            r = rp["full_attention"]
            pairs = int(r.get("partial_rotary_factor", 1.0) * hd // 2)
            theta = r["rope_theta"]
        else:
            pairs = hd // 2
            theta = rp["sliding_attention"]["rope_theta"]
        q = rope(q, pos, theta, pairs)
        k = rope(k, pos, theta, pairs)
        km = vm = a.kv_sim
        if a.kv_sim.startswith("k:"):
            km, vm = a.kv_sim[2:], "none"
        elif a.kv_sim.startswith("v:"):
            km, vm = "none", a.kv_sim[2:]
        if full:
            # engine caches only V (= unit-RMS k_proj); K is derived from the dequantised V
            vq = kv_sim(v, km if km != "none" else vm)
            k = rope(vq * ck.get(L + "self_attn.k_norm.weight"), pos, theta, pairs) if km != "none" else k
            v = vq if vm != "none" else v
        else:
            k = kv_sim(k, km)
            v = kv_sim(v, vm)
        G = nh // kvh
        k = np.repeat(k, G, axis=1)
        v = np.repeat(v, G, axis=1)
        scores = np.einsum("thd,shd->hts", q, k)  # scaling = 1.0
        qi, ki = np.arange(T)[:, None], np.arange(T)[None, :]
        mask = ki <= qi
        if not full:  # sliding: AND(window, OR(causal, same image block))
            mask |= (block[:, None] == block[None, :]) & (block[:, None] >= 0)
            mask &= ki > qi - window
        scores = np.where(mask[None], scores, -np.inf)
        scores -= scores.max(-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(-1, keepdims=True)
        att = np.einsum("hts,shd->thd", p, v).reshape(T, nh * hd)
        o = att @ ck.get(L + "self_attn.o_proj.weight").T
        x = x + rmsnorm(o, ck.get(L + "post_attention_layernorm.weight"), eps)
        xn = rmsnorm(x, ck.get(L + "pre_feedforward_layernorm.weight"), eps)
        g = xn @ ck.get(L + "mlp.gate_proj.weight").T
        u = xn @ ck.get(L + "mlp.up_proj.weight").T
        d = (gelu_tanh(g) * u) @ ck.get(L + "mlp.down_proj.weight").T
        x = x + rmsnorm(d, ck.get(L + "post_feedforward_layernorm.weight"), eps)
        if ck.has(L + "layer_scalar"):
            x = x * ck.get(L + "layer_scalar").reshape(())
        if a.layers:
            print(f"layer {l:2d} {'F' if full else 'S'}  |x| rms {np.sqrt(np.mean(x[-1] ** 2)):.3f}", flush=True)

    xn = rmsnorm(x, ck.get("norm.weight"), eps)
    V = tc["vocab_size"]
    logits = np.empty((T, V), dtype=np.float32)
    for r0 in range(0, V, 16384):
        logits[:, r0:r0 + 16384] = xn @ ck.get("embed_tokens.weight", rows=(r0, min(V, r0 + 16384))).T
    cap = tc.get("final_logit_softcapping")
    if cap:
        logits = np.tanh(logits / cap) * cap
    np.save(a.out, logits)
    np.save(a.out.replace(".npy", "_hidden.npy"), xn)
    for t in range(T if a.layers else 0):
        top = np.argsort(-logits[t])[:5]
        print(t, ids[t], "->", list(zip(top.tolist(), np.round(logits[t][top], 2).tolist())))


if __name__ == "__main__":
    main()
