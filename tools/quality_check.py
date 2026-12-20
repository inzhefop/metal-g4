#!/usr/bin/env python3
"""Quantization quality check (~14 minutes at full power, ~4 more with images).

Part 1 - quality vs a reference quantization on chat text: for 10 varied prompts the
reference model (q8) writes a greedy answer; the tested model is scored on exactly those answer
tokens: KL(reference || tested), top-token agreement, worst scenario.

Part 2 - long-context consistency: deep in a ~14K-token chat, the tested model writes an answer;
its logits are computed once token by token (decode kernels) and once in one pass (prefill
kernels). The two are independent implementations; agreement within rounding at that depth rules
out long-context bugs in either.

Part 3 - images: four prompts with drawn images in the user turn (a note,
a damage report, a map, a portrait; one turn has two images), scored like part 1 with --vision. Both
models get the same soft tokens (same tower), so this measures the language model on image context.
Last, the tested model's answer to the two-image turn is recomputed with decode kernels after the
images (expected KL < 1e-3). The images are drawn with Pillow (deterministic) into --out.

usage: python3 tools/quality_check.py --ref gemma-4-31B-it-q8 --model gemma-4-31B-it-q4k [--out DIR] [--parts 1,2,3]
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

G4 = "./build/metal-g4"
V = 262144

SYSTEM = "You are a helpful assistant. Answer in two or three paragraphs."
SCENARIOS = [  # (short name, user message)
    ("sky", "Why is the sky blue, and why are sunsets red?"),
    ("code", "Write a Python function that merges overlapping intervals, and explain how it works."),
    ("email", "Draft a polite email asking my landlord to repair a broken heater."),
    ("story", "Tell me a short story about a lighthouse keeper who finds a message in a bottle."),
    ("math", "A train travels 180 km in 1.5 hours. How long does it need for 420 km? Show your steps."),
    ("german", "Erkläre mir auf Deutsch, wie ein Kühlschrank funktioniert."),
    ("plan", "Plan a three-day hiking trip for two beginners, including what to pack."),
    ("history", "What caused the fall of the Western Roman Empire?"),
    ("advice", "I keep putting off an important task. How can I get started?"),
    ("compare", "Compare TCP and UDP and say when you would use each."),
]


IMAGE = "<|image|>"


def draw_images(out):
    """Props as PNGs: a handwritten note, a starship damage report, a map, a portrait."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    rng = np.random.default_rng(7)

    def canvas(w, h, rgb, grain):  # flat colour + grain (real images have no perfectly flat areas)
        a = np.array(rgb, np.float32) + rng.normal(0, grain, (h, w, 1)) + rng.normal(0, grain / 3, (h, w, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    def font(size):
        return ImageFont.load_default(size=size)

    paths = {}
    # 1. A note on parchment.
    im = canvas(768, 576, (222, 201, 160), 10)
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 747, 555], outline=(120, 85, 50), width=4)
    lines = ["Meet me beneath the old mill", "at midnight. Come alone.", "", "Bring the brass key,",
             "or the girl pays for it.", "", "                      - R."]
    for i, line in enumerate(lines):
        d.text((70, 60 + 62 * i), line, font=font(44), fill=(60, 35, 20))
    d.ellipse([560, 420, 690, 530], fill=(150, 20, 25))  # wax seal
    paths["note"] = im
    # 2. A starship damage report.
    im = canvas(864, 576, (12, 18, 30), 6)
    d = ImageDraw.Draw(im)
    d.text((40, 30), "USS KESTREL - DAMAGE REPORT", font=font(40), fill=(120, 200, 255))
    for i, (name, v, col) in enumerate([("SHIELDS", 12, (255, 80, 60)), ("HULL", 64, (255, 200, 60)),
                                        ("REACTOR", 91, (255, 60, 60)), ("LIFE SUPPORT", 78, (90, 220, 120))]):
        y = 120 + 95 * i
        d.text((40, y), name, font=font(32), fill=(200, 220, 240))
        d.rectangle([340, y, 340 + 400, y + 40], outline=(120, 140, 170), width=2)
        d.rectangle([342, y + 2, 342 + 396 * v // 100, y + 38], fill=col)
        d.text((760, y), f"{v}%", font=font(32), fill=col)
    d.text((40, 510), "! REACTOR TEMPERATURE CRITICAL - VENTING PLASMA", font=font(30), fill=(255, 70, 70))
    paths["report"] = im
    # 3. A hand-drawn map.
    im = canvas(864, 672, (70, 110, 170), 8)  # sea
    d = ImageDraw.Draw(im)
    d.polygon([(150, 80), (700, 60), (800, 300), (690, 600), (300, 620), (90, 380)], fill=(120, 160, 90))
    for x, y in [(300, 160), (360, 140), (420, 170), (480, 150)]:  # mountains
        d.polygon([(x - 40, y + 50), (x, y - 20), (x + 40, y + 50)], fill=(110, 100, 90), outline=(50, 40, 30))
    d.line([(420, 210), (440, 320), (400, 420), (430, 560), (450, 640)], fill=(70, 110, 170), width=8)  # river
    for name, (x, y) in {"Northmarch": (520, 110), "Varn": (230, 400), "Calder": (600, 520)}.items():
        d.rectangle([x - 10, y - 10, x + 10, y + 10], fill=(40, 30, 30))
        d.text((x + 16, y - 20), name, font=font(34), fill=(30, 20, 20))
    d.line([(330, 470), (370, 510)], fill=(200, 20, 20), width=8)  # an X
    d.line([(370, 470), (330, 510)], fill=(200, 20, 20), width=8)
    d.text((40, 20), "THE BORDERLANDS", font=font(40), fill=(240, 235, 210))
    paths["map"] = im.filter(ImageFilter.SMOOTH)
    # 4. A painted portrait: a pale woman with dark hair in a red dress, framed in gold.
    im = canvas(576, 768, (40, 30, 35), 8)
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 565, 757], outline=(200, 160, 60), width=18)
    d.ellipse([170, 110, 410, 470], fill=(25, 15, 15))  # hair
    d.polygon([(150, 768), (180, 520), (290, 470), (400, 520), (430, 768)], fill=(150, 20, 30))  # dress
    d.rectangle([265, 420, 315, 500], fill=(235, 215, 200))  # neck
    d.ellipse([205, 170, 375, 440], fill=(240, 222, 210))  # face
    for x in (250, 330):
        d.ellipse([x - 14, 280, x + 14, 296], fill=(60, 90, 60))  # green eyes
    d.arc([255, 360, 325, 395], 20, 160, fill=(150, 40, 50), width=5)
    d.ellipse([275, 500, 305, 530], fill=(40, 80, 200))  # pendant
    paths["portrait"] = im.filter(ImageFilter.GaussianBlur(1.2))
    files = {}
    for k, im in paths.items():
        files[k] = f"{out}/{k}.png"
        im.save(files[k])
    return files


IMAGE_SCENARIOS = [  # (short name, user text, images in order)
    ("note", IMAGE + "What does this note say, and what is the writer asking for?", ["note"]),
    ("report", IMAGE + "Summarise this report. What needs attention first?", ["report"]),
    ("portrait", IMAGE + "Describe this painting in detail.", ["portrait"]),
    ("map+note", IMAGE + IMAGE + "Here are a map and a note. Where could the meeting place be?", ["map", "note"]),
]

def soft_tokens(path):  # image tokens per image at the default budget (from metal-g4 preprocess)
    p = subprocess.run([G4, "preprocess", path, "-o", os.devnull], capture_output=True, text=True, check=True)
    return int((p.stdout + p.stderr).split(" soft tokens")[0].split()[-1])


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, check=True, **kw).stdout


def tokens(model, text):
    return [2] + [int(x) for x in run([G4, "tokenize", "-m", model, text]).split()]


def chat(system, user):
    return (f"<|turn>system\n{system.replace('{user}', 'the user')}<turn|>\n<|turn>user\n{user}<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>")


def vision_args(images):
    return ["--vision", "--image", ",".join(images)] if images else []


def answer(model, prompt, n, images=()):
    return run([G4, "run", "-m", model, "--raw", "-p", prompt, "--temp", "0", "-n", str(n), "--cache-size", "0",
                "--quiet", "--ctx", "32768"] + vision_args(images)).strip()


def logits(model, ids, start, out, mode, images=()):
    run([G4, "logits", "-m", model, "--ctx", "32768", "--quiet", mode, "--from", str(start),
         "--ids", " ".join(map(str, ids)), "-o", out] + vision_args(images))
    return np.fromfile(out, np.float32).reshape(-1, V)


def logsm(x):
    x = x.astype(np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl(a, b):  # rows: KL(softmax a || softmax b)
    la, lb = logsm(a), logsm(b)
    return (np.exp(la) * (la - lb)).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=tempfile.mkdtemp())
    ap.add_argument("--parts", default="1,2,3", help="which parts to run (3 = images)")
    a = ap.parse_args()
    t0 = time.time()
    parts = set(a.parts.split(","))
    if "1" in parts:
        part1(a, t0)
    if "2" in parts:
        part2(a, t0)
    if "3" in parts:
        part3(a, t0)
    print(f"done in {time.time() - t0:.0f}s")


def part1(a, t0):
    print("Part 1: quality vs reference (answers written by the reference, greedy)")
    all_kl, all_top = [], []
    for name, user in SCENARIOS:
        prompt = chat(SYSTEM, user)
        ans = answer(a.ref, prompt, 160)
        p_ids = tokens(a.model, prompt)
        ids = tokens(a.model, prompt + ans)
        start = len(p_ids) - 1  # logits at position p predict token p+1: score the answer tokens
        ref = logits(a.ref, ids, start, f"{a.out}/r.bin", "--all")[:-1]
        tst = logits(a.model, ids, start, f"{a.out}/t.bin", "--all")[:-1]
        k = kl(ref, tst)
        top = ref.argmax(-1) == tst.argmax(-1)
        all_kl += list(k)
        all_top += list(top)
        print(f"  {name:18s} {len(k):3d} tokens  mean KL {k.mean():.4f}  p95 {np.percentile(k, 95):.4f}  "
              f"top-1 {top.mean() * 100:5.1f}%  | {ans[:60]!r}", flush=True)
    all_kl = np.array(all_kl)
    print(f"  ALL {len(all_kl)} tokens: mean KL {all_kl.mean():.4f}  median {np.median(all_kl):.4f}  "
          f"p95 {np.percentile(all_kl, 95):.4f}  max {all_kl.max():.3f}  top-1 {np.mean(all_top) * 100:.1f}%  "
          f"({time.time() - t0:.0f}s)")



def part2(a, t0):
    print("Part 2: long context, decode kernels vs prefill kernels (same model)")
    docs = "\n".join(open(f).read() for f in ("README.md", "ADVANCED.md", "CLAUDE.md"))
    system = SYSTEM + "\n\nThe following project documentation is background; refer to it when it matters.\n\n" + docs
    prompt = chat(system, "Which part of this documentation matters most for decode speed, and why?")
    ans = answer(a.model, prompt, 64)
    p_ids = tokens(a.model, prompt)
    ids = tokens(a.model, prompt + ans)
    start = len(p_ids) - 1
    dec = logits(a.model, ids, start, f"{a.out}/d.bin", "--decode")[:-1]
    pre = logits(a.model, ids, start, f"{a.out}/p.bin", "--all")[:-1]
    k = kl(dec, pre)
    top = dec.argmax(-1) == pre.argmax(-1)
    print(f"  depth {start} tokens, {len(k)} answer tokens: mean KL {k.mean():.5f}  max {k.max():.4f}  "
          f"top-1 {top.mean() * 100:.1f}%  | {ans[:60]!r}")


def part3(a, t0):
    print("Part 3: images (answers written by the reference, greedy; --vision)")
    files = draw_images(a.out)
    n_soft = {k: soft_tokens(f) for k, f in files.items()}
    all_kl, all_top = [], []
    for name, user, names in IMAGE_SCENARIOS:
        imgs = [files[k] for k in names]
        prompt = chat(SYSTEM, user)
        ans = answer(a.ref, prompt, 160, imgs)
        p_ids = tokens(a.model, prompt)
        ids = tokens(a.model, prompt + ans)
        # each <|image|> id becomes BOI + n_soft image tokens + EOI in the engine
        start = len(p_ids) - 1 + sum(n_soft[k] + 1 for k in names)
        ref = logits(a.ref, ids, start, f"{a.out}/r.bin", "--all", imgs)[:-1]
        tst = logits(a.model, ids, start, f"{a.out}/t.bin", "--all", imgs)[:-1]
        k = kl(ref, tst)
        top = ref.argmax(-1) == tst.argmax(-1)
        all_kl += list(k)
        all_top += list(top)
        print(f"  {name:26s} {len(k):3d} tokens  mean KL {k.mean():.4f}  p95 {np.percentile(k, 95):.4f}  "
              f"top-1 {top.mean() * 100:5.1f}%  | {ans[:60]!r}", flush=True)
    all_kl = np.array(all_kl)
    print(f"  ALL {len(all_kl)} tokens: mean KL {all_kl.mean():.4f}  median {np.median(all_kl):.4f}  "
          f"p95 {np.percentile(all_kl, 95):.4f}  max {all_kl.max():.3f}  top-1 {np.mean(all_top) * 100:.1f}%  "
          f"({time.time() - t0:.0f}s)")
    # Decode kernels after images: the tested model's own answer to the last (two-image) turn.
    ans = answer(a.model, prompt, 64, imgs)
    ids = tokens(a.model, prompt + ans)
    dec = logits(a.model, ids, start, f"{a.out}/d.bin", "--decode", imgs)[:-1]
    pre = logits(a.model, ids, start, f"{a.out}/p.bin", "--all", imgs)[:-1]
    k = kl(dec, pre)
    top = dec.argmax(-1) == pre.argmax(-1)
    print(f"  decode vs prefill after {len(imgs)} images ({start} positions), {len(k)} answer tokens: "
          f"mean KL {k.mean():.5f}  max {k.max():.4f}  top-1 {top.mean() * 100:.1f}%  | {ans[:60]!r}")


if __name__ == "__main__":
    sys.exit(main())
