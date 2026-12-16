#!/usr/bin/env python3
"""Compare the engine's image preprocessing (metal-g4 preprocess) with tools/reference.py
(which matches transformers bit for bit, see hf_vision_check.py).

  python3 tools/check_preprocess.py [--bin build/metal-g4] [IMAGE ...]

Without images it generates a set covering the decoder paths: RGB / RGBA / gray / gray+alpha /
palette+transparency / 16-bit PNG, all 8 EXIF orientations, JPEG, plus extreme aspect ratios and every
token budget. Lossless formats must be bit-identical. Reported, not failed:
  - JPEG: ImageIO's decoder is not libjpeg. Real photos differ by <= 2 levels; synthetic images with
    sharp colour edges and 4:2:0 chroma by much more (different chroma upsampling; 4:4:4: <= 4).
  - 16-bit PNG: PIL saturates 16-bit gray to 255 when converting to RGB (transformers inherits that);
    the engine scales it to 8 bits instead.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from reference import image_patches, load_rgb, resize_bicubic_aa, target_size  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_images(d):
    rng = np.random.default_rng(1)
    h, w = 300, 451
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 // w), (yy * 255 // h), ((xx + yy) * 7) % 256], -1).astype(np.uint8)
    base = np.clip(base.astype(int) + rng.integers(-20, 21, base.shape), 0, 255).astype(np.uint8)
    alpha = ((xx * 3 + yy) % 256).astype(np.uint8)
    out = []

    def save(name, im, **kw):
        p = os.path.join(d, name)
        im.save(p, **kw)
        out.append(p)

    save("rgb.png", Image.fromarray(base))
    save("rgba.png", Image.fromarray(np.dstack([base, alpha]), "RGBA"))
    save("gray.png", Image.fromarray(base[..., 0]))
    save("gray_alpha.png", Image.fromarray(np.dstack([base[..., 1], alpha]), "LA"))
    pal = Image.fromarray(base).quantize(64)
    pal.info["transparency"] = 3
    save("palette_trns.png", pal, transparency=3)
    save("rgb16.png", Image.fromarray((base[..., 0].astype(np.uint16) * 257), "I;16"))
    for o in range(1, 9):
        ex = Image.Exif()
        ex[0x0112] = o
        save(f"exif{o}.png", Image.fromarray(base), exif=ex.tobytes())
    ex = Image.Exif()
    ex[0x0112] = 6
    save("exif6.jpg", Image.fromarray(base), quality=95, exif=ex.tobytes())
    save("photo.jpg", Image.fromarray(base), quality=90)
    save("tall.png", Image.fromarray(np.ascontiguousarray(np.repeat(base[:, :40], 9, axis=0))))
    save("tiny.png", Image.fromarray(base[:30, :50]))
    return out


def engine(binary, path, toks, tmp):
    out = os.path.join(tmp, "pp.bin")
    r = subprocess.run([binary, "preprocess", path, "--image-tokens", str(toks), "-o", out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip()
    raw = np.fromfile(out, dtype=np.uint8)
    ph, pw, n, th, tw = np.frombuffer(raw[:20].tobytes(), dtype=np.int32)
    return (int(ph), int(pw), int(n), raw[20:].reshape(th, tw, 3)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "metal-g4"))
    ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        imgs = a.images or make_images(tmp)
        for p in imgs:
            lossy = p.lower().endswith((".jpg", ".jpeg", ".heic", ".webp")) or os.path.basename(p) == "rgb16.png"
            src = load_rgb(p)
            for toks in (70, 280, 1120) if not a.images or p == imgs[0] else (280,):
                try:
                    th, tw = target_size(*src.shape[:2], max_soft_tokens=toks)
                    ref = src if (th, tw) == src.shape[:2] else resize_bicubic_aa(src, th, tw)
                    n_ref = image_patches(src, toks)[2]
                except ValueError as e:
                    ref, n_ref = None, str(e)
                got, err = engine(a.bin, p, toks, tmp)
                name = f"{os.path.basename(p)} @{toks}"
                if ref is None or got is None:
                    same = ref is None and got is None
                    print(f"  {name:28s} {'both reject' if same else 'MISMATCH'}: ref {n_ref!r} / engine {err!r}")
                    ok &= same
                    continue
                ph, pw, n, img = got
                if img.shape != ref.shape or n != n_ref:
                    print(f"  {name:28s} MISMATCH shape {img.shape} vs {ref.shape}, tokens {n} vs {n_ref}")
                    ok = False
                    continue
                d = np.abs(img.astype(int) - ref.astype(int))
                status = "identical" if d.max() == 0 else f"max diff {d.max()}, {100 * (d > 0).mean():.2f}% px"
                if d.max() and not lossy:
                    ok = False
                    status = "MISMATCH " + status
                print(f"  {name:28s} {pw}x{ph} patches, {n} tokens: {status}")
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
