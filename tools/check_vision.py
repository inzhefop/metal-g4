#!/usr/bin/env python3
"""Compare the engine's vision tower (metal-g4 vision-features) with tools/reference.py's fp32 one.

  python3 tools/check_vision.py --vision models/gemma-4-31B-it.g4v --model cache/hf/google/gemma-4-31B-it \
      --image a.png [--image b.jpg ...] [--image-tokens 280]

Both sides start from the same pixels (the reference decodes with PIL; use PNGs for an exact
comparison, see check_preprocess.py). Reports per image the relative RMS error of the soft tokens,
the mean / minimum cosine similarity per token and the rel max diff. The engine differs by design:
q8 weights, bf16 GEMM activations, fp16 K/V/P in attention — the end-to-end effect is judged on the
text model's logits (compare_logits.py), this check catches kernel bugs.

Typical with q8 weights on PNGs: rel RMS 0.03-0.04, cosine mean 0.9993-0.9996, min 0.98-0.99 at 280
tokens (0.95 at 1120). The minimum comes from tokens of flat image areas (sky, single-colour
backgrounds): the tower itself is unstable there — the fp32 reference fed with ImageIO-decoded instead
of PIL-decoded pixels of a JPEG (<= 2 levels apart) moves those tokens to cosine -0.1..0.3 while
textured areas stay at 1.000. So compare JPEGs only via the engine's own pixels
(`metal-g4 preprocess -o` -> PNG).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious Accelerate matmul warnings

sys.path.insert(0, os.path.dirname(__file__))
from reference import Checkpoint, image_patches, load_rgb, vision_features  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", required=True)
    ap.add_argument("--model", required=True, help="HF checkpoint dir (reference weights)")
    ap.add_argument("--image", action="append", required=True)
    ap.add_argument("--image-tokens", type=int, default=280)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "metal-g4"))
    a = ap.parse_args()
    vc = json.load(open(os.path.join(a.model, "config.json")))["vision_config"]
    ck = Checkpoint(a.model)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for p in a.image:
            out = os.path.join(tmp, "f.bin")
            r = subprocess.run([a.bin, "vision-features", "--vision", a.vision, "--image", p, "--image-tokens",
                                str(a.image_tokens), "-o", out, "--runs", "3"], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"{os.path.basename(p)}: engine failed: {r.stderr.strip()}")
                ok = False
                continue
            raw = np.fromfile(out, dtype=np.uint8)
            n, hid = np.frombuffer(raw[:8].tobytes(), dtype=np.int32)
            eng = np.frombuffer(raw[8:].tobytes(), dtype=np.float32).reshape(n, hid)
            px, pos, n_ref = image_patches(load_rgb(p), a.image_tokens)
            ref = vision_features(ck, vc, px, pos)
            if ref.shape != eng.shape:
                print(f"{os.path.basename(p)}: shape {eng.shape} vs reference {ref.shape}")
                ok = False
                continue
            rel_rms = float(np.sqrt(np.mean((eng - ref) ** 2) / np.mean(ref ** 2)))
            cos = np.sum(eng * ref, -1) / (np.linalg.norm(eng, axis=-1) * np.linalg.norm(ref, axis=-1))
            rel_max = float(np.abs(eng - ref).max() / np.abs(ref).max())
            ok &= bool(np.isfinite(eng).all()) and cos.mean() > 0.995 and cos.min() > 0.9
            print(f"{os.path.basename(p)}: {n} tokens  rel RMS {rel_rms:.4f}  cos mean {cos.mean():.5f} "
                  f"min {cos.min():.5f}  rel max {rel_max:.4f}   [{r.stdout.strip().split('; ', 1)[1]}]")
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
