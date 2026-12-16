#!/usr/bin/env python3
"""Compare engine logits (metal-g4 logits) against tools/reference.py output.

  python3 tools/compare_logits.py ref.npy eng_decode.bin [--last]

--last: the engine file holds only the final position (metal-g4 logits without --decode).
--summary: only the aggregate line. The first file may also be a raw .bin dump (engine vs engine).
Reports per position: top-1 agreement, KL(ref||eng), Pearson r of logits, top-5 overlap.
"""
import sys

import numpy as np


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def main():
    V = 262144
    ref = np.load(sys.argv[1]) if sys.argv[1].endswith(".npy") else np.fromfile(sys.argv[1], np.float32).reshape(-1, V)
    eng = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, V)
    if "--last" in sys.argv:
        ref = ref[-1:]
    assert eng.shape == ref.shape, (eng.shape, ref.shape)
    pr, pe = softmax(ref.astype(np.float64)), softmax(eng.astype(np.float64))
    kl = (pr * (np.log(pr + 1e-30) - np.log(pe + 1e-30))).sum(-1)
    top1 = ref.argmax(-1) == eng.argmax(-1)
    quiet = "--summary" in sys.argv
    if not quiet:
        print(" pos  top1   KL       r      top5-overlap  ref-top  eng-top")
    for t in range(0 if quiet else ref.shape[0]):
        r = np.corrcoef(ref[t], eng[t])[0, 1]
        t5 = len(set(np.argsort(-ref[t])[:5]) & set(np.argsort(-eng[t])[:5]))
        print(f"{t:4d}  {'ok ' if top1[t] else 'MIS'}  {kl[t]:.4f}  {r:.4f}  {t5}/5           "
              f"{ref[t].argmax():7d}  {eng[t].argmax():7d}")
    print(f"top-1 agreement {top1.mean() * 100:.1f}%   mean KL {kl.mean():.4f}   median KL {np.median(kl):.4f}"
          f"   p95 KL {np.percentile(kl, 95):.4f}   max KL {kl.max():.4f}   (n={len(kl)})")


if __name__ == "__main__":
    main()
