#!/usr/bin/env python3
"""Verify tools/reference.py's image path against Hugging Face transformers, stage by stage:

  1. preprocessing: Gemma4ImageProcessor pixel_values / positions vs reference image_patches()
     (expected bit-identical: the uint8 bicubic resize mirrors ATen's int16 fixed point);
  2. soft tokens: Gemma4Model.get_image_features (vision tower + embed_vision) vs vision_features();
  3. language model with images: HF Gemma4Model truncated to the first N text layers, run with
     mm_token_type_ids (bidirectional image blocks on sliding layers), vs `reference.py --layers N`.

Needs the venv from hf_layer_check.py (torch + torchvision + transformers main):
  /tmp/hfenv/bin/python tools/hf_vision_check.py --model cache/hf/google/gemma-4-31B-it \\
      --image a.jpg --image b.png [--layers 6] [--image-tokens 280]

Everything runs in fp32. N must keep the layer pattern valid (6, 12, ...).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import Gemma4Config, Gemma4ImageProcessor
from transformers.models.gemma4.modeling_gemma4 import Gemma4Model

sys.path.insert(0, os.path.dirname(__file__))
from reference import (IMAGE_TOKEN, Checkpoint, expand_images, image_patches, load_rgb,  # noqa: E402
                       vision_features)


def rel(a, b):
    return float(np.abs(a.astype(np.float64) - b).max() / np.abs(b).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", action="append", required=True)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--image-tokens", type=int, default=280)
    a = ap.parse_args()
    d, N = os.path.expanduser(a.model), a.layers
    ok = True

    # ---- 1. preprocessing ----
    pc = json.load(open(f"{d}/processor_config.json"))["image_processor"]
    pc = {k: v for k, v in pc.items() if k not in ("image_processor_type", "image_seq_length")}
    pc["max_soft_tokens"] = a.image_tokens
    proc = Gemma4ImageProcessor(**pc)
    hf_in = proc([Image.open(p) for p in a.image], return_tensors="pt")
    mine = []
    for i, p in enumerate(a.image):
        px, pos, n = image_patches(load_rgb(p), a.image_tokens)
        hp = hf_in["pixel_values"][i].numpy()
        hpos = hf_in["image_position_ids"][i].numpy()
        k = px.shape[0]
        same = np.array_equal(hp[:k], px) and np.array_equal(hpos[:k], pos) and (hpos[k:] == -1).all() \
            and n == int(hf_in["num_soft_tokens_per_image"][i])
        ok &= same
        print(f"preprocess {os.path.basename(p)}: {k} patches, {n} soft tokens, "
              f"{'identical' if same else 'DIFFERENT (max %.3g)' % np.abs(hp[:k] - px).max()}")
        mine.append((px, pos, n))

    # ---- HF model: vision tower + projector + first N text layers, fp32 ----
    cfg = Gemma4Config.from_pretrained(d)
    tc = cfg.text_config
    tc.num_hidden_layers = N
    tc.layer_types = tc.layer_types[:N]
    cfg._attn_implementation = "eager"
    tc._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Gemma4Model(cfg)
    wm = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
    sd = {}
    for name, shard in wm.items():
        if not name.startswith("model."):
            continue
        short = name[len("model."):]
        p = short.split(".")
        if p[0] == "language_model" and p[1] == "layers" and int(p[2]) >= N:
            continue
        if p[0] not in ("language_model", "vision_tower", "embed_vision"):
            continue
        with safe_open(f"{d}/{shard}", "pt") as f:
            sd[short] = f.get_tensor(name).float()
    missing, _ = model.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "rotary" not in m and "inv_freq" not in m]
    assert not missing, missing
    model = model.float().eval()
    # non-persistent buffers were created on the meta device: rebuild the rotary embeddings
    lm = model.language_model
    lm.rotary_emb = type(lm.rotary_emb)(tc)
    enc = model.vision_tower.encoder
    enc.rotary_emb = type(enc.rotary_emb)(cfg.vision_config)
    lm.embed_tokens.embed_scale = torch.tensor(73.5)  # bf16(sqrt(5376)), as in bf16 inference

    # ---- 2. soft tokens ----
    ck = Checkpoint(d)
    vc = json.load(open(f"{d}/config.json"))["vision_config"]
    with torch.no_grad():
        hf_feat = model.get_image_features(hf_in["pixel_values"], hf_in["image_position_ids"],
                                           return_dict=True).pooler_output
    feats = []
    for i, (px, pos, n) in enumerate(mine):
        f = vision_features(ck, vc, px, pos)
        h = hf_feat[i].numpy()
        r = rel(f, h)
        ok &= r < 1e-4 and f.shape == h.shape
        print(f"soft tokens {os.path.basename(a.image[i])}: {f.shape}, rel max diff {r:.1e}, "
              f"rms {np.sqrt(np.mean(h ** 2)):.4f}")
        feats.append(f)

    # ---- 3. language model with images ----
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{d}/tokenizer.json")
    enc_ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    ids = [2] + enc_ids("<|turn>user\n")
    for _ in a.image:
        ids += [IMAGE_TOKEN] + enc_ids("\n")
    ids += enc_ids("Describe these images.<turn|>\n<|turn>model\n")
    assert enc_ids("<|image|>") == [IMAGE_TOKEN], enc_ids("<|image|>")
    full = expand_images(ids, [n for _, _, n in mine])
    T = len(full)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([full]), pixel_values=hf_in["pixel_values"],
                    image_position_ids=hf_in["image_position_ids"],
                    mm_token_type_ids=torch.tensor([(full == IMAGE_TOKEN).astype(np.int64)]))
    h_hf = out.last_hidden_state[0].numpy()

    with tempfile.TemporaryDirectory() as tmp:
        ref_out = os.path.join(tmp, "ref.npy")
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "reference.py"), "--model", d,
               "--ids", " ".join(map(str, ids)), "--out", ref_out, "--layers", str(N),
               "--image-tokens", str(a.image_tokens)]
        for p in a.image:
            cmd += ["--image", p]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        h_ref = np.load(ref_out.replace(".npy", "_hidden.npy"))
        assert np.array_equal(np.load(ref_out.replace(".npy", "_ids.npy")), full)
    img = full == IMAGE_TOKEN
    r_img, r_txt = rel(h_ref[img], h_hf[img]), rel(h_ref[~img], h_hf[~img])
    ok &= r_img < 1e-4 and r_txt < 1e-4
    print(f"text model, {N} layers, {T} positions ({img.sum()} image): rel max diff image {r_img:.1e}, "
          f"text {r_txt:.1e}")

    # The bidirectional block must matter, else the check above proves nothing about the mask:
    # an image token's state differs from the causal-only result.
    with torch.no_grad():
        causal = model(input_ids=torch.tensor([full]), pixel_values=hf_in["pixel_values"],
                       image_position_ids=hf_in["image_position_ids"]).last_hidden_state[0].numpy()
    print(f"  (causal-only mask would differ by rel {rel(causal[img], h_hf[img]):.1e} on image positions)")
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
