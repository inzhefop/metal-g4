#!/usr/bin/env python3
"""Builds guide.pdf (repo root): the engine explained from the ground up.

Standard library only. The page is HTML with inline SVG, printed by headless Google Chrome.
Performance numbers are copied from README.md / CLAUDE.md; the small worked examples are computed
here. Usage: python3 tools/engine_guide.py [-o OUT.pdf] [--html OUT.html]
"""
import argparse
import html
import math
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

# Dark theme: page surface, text inks, and the dark steps of the chart palette.
SURFACE = "#161618"
INK, INK2, MUTE, GRID = "#ececec", "#b4b4b8", "#85858b", "#333338"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#338ced", "#e76624", "#00a888", "#d28e05", "#9887ef", "#eb6263"
FILL = {BLUE: "#172a42", ORANGE: "#3a2218", AQUA: "#10322d", YELLOW: "#372b11", VIOLET: "#2a2644",
        RED: "#3b1f21", MUTE: "#252529"}


# ------------------------------------------------------------------ SVG helpers
class Svg:
    def __init__(self, h, w=672):
        self.w, self.h, self.e = w, h, []

    def rect(self, x, y, w, h, c=BLUE, fill=None, r=4, sw=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        f = fill if fill is not None else FILL.get(c, "none")
        self.e.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{c}" '
                      f'stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=11, c=INK, a="middle", bold=False, mono=False):
        fam = "Menlo, monospace" if mono else "-apple-system, Helvetica, Arial, sans-serif"
        wt = ' font-weight="600"' if bold else ""
        self.e.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{a}" '
                      f'font-family="{fam}"{wt} xml:space="preserve">{html.escape(s)}</text>')

    def box(self, x, y, w, h, title, sub=(), c=BLUE, size=11, dash=None):
        self.rect(x, y, w, h, c, dash=dash)
        lines = [sub] if isinstance(sub, str) else list(sub)
        total = size + 12.5 * len(lines)
        ty = y + (h - total) / 2 + size - 1
        self.text(x + w / 2, ty, title, size, bold=True)
        for i, s in enumerate(lines):
            self.text(x + w / 2, ty + 13 + 12.5 * i, s, 9.5, INK2)

    def line(self, x1, y1, x2, y2, c=INK2, sw=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.e.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, c=INK2, sw=1.3, dash=None):
        self.line(x1, y1, x2, y2, c, sw, dash)
        a = math.atan2(y2 - y1, x2 - x1)
        p = [(x2, y2)] + [(x2 - 7 * math.cos(a + s), y2 - 7 * math.sin(a + s)) for s in (0.42, -0.42)]
        self.e.append('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in p) + f'" fill="{c}"/>')

    def path(self, d, c=INK2, sw=1.3, fill="none", dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.e.append(f'<path d="{d}" stroke="{c}" stroke-width="{sw}" fill="{fill}"{ds}/>')

    def circle(self, x, y, r, c=BLUE, fill=None):
        self.e.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill or c}" stroke="{SURFACE}" stroke-width="2"/>')

    def __str__(self):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" width="100%" xmlns="http://www.w3.org/2000/svg">'
                + "".join(self.e) + "</svg>")


def fig(svg, caption, width=100):
    return f'<figure><div style="width:{width}%;margin:0 auto">{svg}</div><figcaption>{caption}</figcaption></figure>'


def hbars(rows, unit="", fmt="{:g}", color=BLUE, label_w=220, vmax=None):
    """rows: (label, value[, note])"""
    s = Svg(len(rows) * 26 + 8)
    vmax = vmax or max(r[1] for r in rows)
    span = s.w - label_w - 150
    for i, r in enumerate(rows):
        y = 4 + i * 26
        w = max(2, span * r[1] / vmax)
        s.text(label_w - 8, y + 14, r[0], 11, INK, "end")
        s.path(f"M{label_w},{y + 3} h{w - min(4, w)} q4,0 4,4 v8 q0,4 -4,4 h{-(w - min(4, w))} z", color, 0, color)
        note = fmt.format(r[1]) + unit + (("  " + r[2]) if len(r) > 2 else "")
        s.text(label_w + w + 7, y + 15, note, 10.5, INK2, "start")
    s.line(label_w, 2, label_w, s.h - 4, MUTE, 1)
    return str(s)


def linechart(s, x0, y0, w, h, xs, ys, ymax, ystep, title, color, labels, vfmt="{:g}"):
    s.text(x0, y0 - 12, title, 11.5, INK, "start", True)
    for k in range(0, int(ymax / ystep) + 1):
        y = y0 + h - h * k * ystep / ymax
        s.line(x0 + 30, y, x0 + w, y, GRID, 1)
        s.text(x0 + 25, y + 3.5, f"{k * ystep:g}", 9.5, MUTE, "end")
    n = len(xs)
    pts = [(x0 + 52 + (w - 74) * i / (n - 1), y0 + h - h * v / ymax) for i, v in enumerate(ys)]
    s.path("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts), color, 2)
    for (x, y), xl, lab, v in zip(pts, xs, labels, ys):
        s.circle(x, y, 4.5, color)
        s.text(x, y - 10, lab or vfmt.format(v), 10, INK)
        s.text(x, y0 + h + 15, xl, 10, INK2)


def table(head, rows, cls=""):
    out = [f'<table class="{cls}"><thead><tr>'] + [f"<th>{c}</th>" for c in head] + ["</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return "".join(out) + "</tbody></table>"


def note(kind, title, body):
    return f'<div class="note {kind}"><b>{title}</b> {body}</div>'


def example(title, body):
    return f'<div class="ex"><div class="exh">Example · {title}</div>{body}</div>'


SECTIONS = []


def section(num, title, body):
    SECTIONS.append((num, title, body))


# ------------------------------------------------------------------ worked examples (computed)
def f16(v):
    return struct.unpack("<e", struct.pack("<e", v))[0]


def quant_affine(x, w, search):
    lo, hi = min(x), max(x)

    def ev(s, b):
        q = [min(15, max(0, round((v - b) / s))) for v in x]
        d = [s * a + b for a in q]
        return sum(wi * (a - v) ** 2 for wi, a, v in zip(w, d, x)), q, d, s, b

    best = ev(f16((hi - lo) / 15), f16(lo))
    if search:
        for i in range(17):
            sc = (14 + 0.125 * i) / (hi - lo)
            q = [min(15, max(0, round(sc * (v - lo)))) for v in x]
            for _ in range(2):
                sw = sum(w)
                sq = sum(a * b for a, b in zip(w, q))
                sqq = sum(a * b * b for a, b in zip(w, q))
                sx = sum(a * b for a, b in zip(w, x))
                sqx = sum(a * b * c for a, b, c in zip(w, q, x))
                D = sw * sqq - sq * sq
                if D <= 0:
                    break
                s, b = f16((sw * sqx - sq * sx) / D), f16((sqq * sx - sq * sqx) / D)
                if s <= 0:
                    break
                c = ev(s, b)
                if c[0] < best[0]:
                    best = c
                q = c[1]
    return best


EX_W = [-0.31, 0.12, 0.047, -0.08, 0.27, -0.19, 0.003, 0.41]
EX_IMP = [1, 1, 400, 1, 1, 1, 1, 1]  # channel 2 carries huge activations


# ------------------------------------------------------------------ content
def build_sections():
    # 1 ------------------------------------------------------------
    s = Svg(150)
    s.box(0, 45, 105, 52, "Chat text", ['"The door creaks…"'], MUTE)
    s.arrow(105, 71, 132, 71)
    s.box(132, 45, 100, 52, "Tokenizer", "text → ids", AQUA)
    s.arrow(232, 71, 259, 71)
    s.box(259, 30, 150, 82, "Gemma 4 31B", ["60 layers", "30.7 billion weights"], BLUE, 13)
    s.arrow(409, 71, 436, 71)
    s.box(436, 45, 105, 52, "Logits", "262,144 scores", VIOLET)
    s.arrow(541, 71, 568, 71)
    s.box(568, 45, 103, 52, "Sampler", "picks 1 token", ORANGE)
    s.path("M619,97 V132 H334 V114", ORANGE, 1.5)
    s.arrow(334, 120, 334, 112, ORANGE)
    s.text(478, 146, "the new token is fed back in; repeat until end of turn", 10, INK2)
    loop = str(s)

    s = Svg(122)
    s.text(0, 14, "Prefill: read the prompt", 11.5, INK, "start", True)
    for i in range(12):
        s.rect(i * 24, 24, 20, 22, BLUE)
    s.text(0, 63, "all prompt tokens are known, so up to 512 are processed at once", 10, INK2, "start")
    s.text(0, 77, "limit: arithmetic (compute-bound)", 10, INK2, "start")
    s.text(380, 14, "Decode: write the reply", 11.5, INK, "start", True)
    for i in range(6):
        s.rect(380 + i * 46, 24, 20, 22, ORANGE)
        if i < 5:
            s.arrow(402 + i * 46, 35, 424 + i * 46, 35)
    s.text(380, 63, "each token depends on the previous one: one at a time", 10, INK2, "start")
    s.text(380, 77, "limit: memory bandwidth", 10, INK2, "start")
    s.line(335, 4, 335, 82, GRID)
    s.text(336, 110, "These two phases have different bottlenecks, so the engine has different kernels for each.",
           10.5, INK)
    phases = str(s)

    section(1, "What the engine has to do", f"""
<p>A large language model is a function: give it a sequence of <b>tokens</b> (word pieces, numbered
0 to 262,143) and it returns one score per possible next token. An <b>inference engine</b> is the
program that evaluates that function. metal-g4 is such a program, written for exactly one model
shape (Gemma 4 31B dense, with optional image input), one kind of machine (Apple M5, tuned on the M5 Max) and one
use: a single person in a long chat.</p>
{fig(loop, "The generation loop. Everything inside the blue box runs on the GPU; the sampler runs on the CPU.")}
<p>Generating a reply has two phases:</p>
{fig(phases, "Prefill and decode.")}
<h3>Goals, in priority order</h3>
<ol><li><b>No memory surprises.</b> Everything is allocated at startup.</li>
<li><b>Low memory footprint.</b> The model must leave room on a 48 GB laptop.</li>
<li><b>Maximum single-stream throughput.</b> No batching, no multi-user scheduling.</li></ol>
<p>Narrow scope is itself the first optimisation. Because shapes are fixed, kernels are compiled for
exactly these sizes; because there is one stream, the whole GPU and all bandwidth serve it; because
chats grow and change only at the end, most of each prompt never has to be recomputed.</p>""")

    # 2 ------------------------------------------------------------
    s = Svg(375)
    x = 235
    steps = [("token ids → embedding lookup (×73.5)", MUTE), ("RMSNorm", MUTE),
             ("qkv: one matrix 5376 → Q, K, V", BLUE), ("per head: normalise, rotate (RoPE), cache K/V", AQUA),
             ("attention over cached keys", VIOLET), ("o: output projection → 5376", BLUE),
             ("add to residual, normalise", MUTE), ("gate_up: 5376 → 2 × 21504, then GeGLU", BLUE),
             ("down: 21504 → 5376", BLUE), ("add to residual, layer scalar, normalise", MUTE)]
    y = 0
    ys = []
    for t, c in steps:
        s.rect(x, y, 300, 25, c)
        s.text(x + 150, y + 16.5, t, 10.5)
        ys.append(y)
        y += 36
        if y < 355:
            s.arrow(x + 150, y - 11, x + 150, y)
    s.rect(x - 14, ys[2] - 7, 328, ys[9] + 32 - ys[2] + 12, INK2, "none", 6, 1, "4 3")
    s.text(x + 330, ys[5], "repeated for", 11, INK, "start", True)
    s.text(x + 330, ys[5] + 15, "each of the 60 layers", 11, INK, "start")
    s.text(x + 330, ys[9] + 55 - 40, "then: LM head", 10, INK2, "start")
    s.text(x + 330, ys[9] + 55 - 27, "(5376 → 262144)", 10, INK2, "start")
    s.path(f"M{x - 14},{ys[2] - 7} H190 V{ys[6] + 12} H{x}", ORANGE, 1.5)
    s.arrow(x - 12, ys[6] + 12, x, ys[6] + 12, ORANGE)
    s.text(182, ys[4], "residual stream", 10.5, INK, "end", True)
    s.text(182, ys[4] + 14, "5376 fp32 numbers", 10, INK2, "end")
    s.text(182, ys[4] + 27, "per token", 10, INK2, "end")
    layer = str(s)

    s = Svg(122)
    for i in range(18):
        full = i % 6 == 5
        s.rect(4 + i * 37, 8, 32, 40, VIOLET if full else AQUA)
        s.text(20 + i * 37, 33, "F" if full else "S", 13, bold=True)
        s.text(20 + i * 37, 62, str(i), 9, MUTE)
    s.text(668, 33, "…", 14, a="end")
    s.rect(4, 82, 14, 14, AQUA)
    s.text(25, 93, "S = sliding layer (50): sees only the last 1,024 tokens", 10.5, a="start")
    s.rect(362, 82, 14, 14, VIOLET)
    s.text(383, 93, "F = full layer (10): sees the whole chat", 10.5, a="start")
    s.text(336, 116, "Pattern: 5 sliding, 1 full, ten times over. Full layers are layers 5, 11, …, 59.", 10, INK2)
    pattern = str(s)

    section(2, "The model: Gemma 4 31B", f"""
<p>The model is a stack of 60 identical-looking <b>layers</b>. A vector of 5,376 numbers per token
(the <b>residual stream</b>) flows through them; each layer reads it, computes a correction and adds
it back.</p>
{fig(layer, "One layer. Blue boxes are the large weight matrices: almost all of the 30.7 billion weights, and almost all the time.", 76)}
<h3>Attention in one paragraph</h3>
<p>Attention lets a token look at earlier ones. Each token produces a <b>query</b> (what am I looking
for?), a <b>key</b> (what do I offer?) and a <b>value</b> (my content). The query is multiplied with
every earlier key, the scores go through <b>softmax</b> (turned into weights that sum to 1), and the
result is the weighted average of the values. Keys and values of past tokens are kept in the
<b>KV cache</b> so they are computed once. Several independent <b>heads</b> do this in parallel.
<b>RoPE</b> rotates pairs of numbers in Q and K by an angle proportional to the token's position, so
the dot product depends on how far apart two tokens are.</p>
{fig(pattern, "Gemma 4's two kinds of attention layer.", 80)}
{table(["", "Sliding layers (50)", "Full layers (10)"], [
        ["Heads", "32 query, 16 KV, 256 numbers each", "32 query, 4 KV, 512 numbers each"],
        ["Sees", "last 1,024 tokens", "whole context"],
        ["RoPE", "θ = 10,000, all dimensions", "θ = 1,000,000, only 64 of 256 pairs rotate"],
        ["V projection", "own matrix", "none: K and V both derive from one projection"],
    ])}
<p>Three quirks shape the engine. Matrix inputs have <b>extreme outlier channels</b> (some are up to
about 2,000 times the typical size). The values in the residual stream reach the thousands, so
reduced-precision formats overflow or lose detail easily. And the full layers have no V projection,
which turns out to be a large memory saving (section 6).</p>""")

    # 3 ------------------------------------------------------------
    s = Svg(215)
    s.box(0, 10, 150, 80, "CPU", ["tokenizer, sampler,", "server, prompt cache"], ORANGE, 13)
    s.box(522, 10, 150, 80, "GPU (40 cores)", ["all model maths", "hand-written kernels"], BLUE, 13)
    s.box(160, 125, 352, 50, "Unified memory · 48 GB", "weights · KV cache · activations · logits", MUTE, 12.5)
    s.arrow(75, 90, 190, 125)
    s.arrow(597, 90, 482, 125, BLUE, 5)
    s.text(612, 118, "~566 GB/s", 11, INK, "start", True)
    s.text(336, 44, "No copies between CPU and GPU:", 11)
    s.text(336, 59, "both see the same buffers", 11, INK2)
    s.box(280, 192, 112, 22, "SSD: saved chats", (), AQUA, 9.5)
    s.arrow(336, 175, 336, 192)
    hw = str(s)

    s = Svg(150)
    s.text(0, 14, "A GPU dispatch is a grid of threadgroups", 11.5, a="start", bold=True)
    for g in range(4):
        s.rect(g * 52, 26, 44, 44, BLUE)
        s.text(g * 52 + 22, 52, "TG", 10)
    s.text(215, 52, "…", 14)
    s.arrow(22, 70, 22, 92)
    s.rect(0, 92, 270, 52, BLUE, "none")
    for i in range(4):
        s.rect(8 + i * 65, 100, 59, 26, AQUA)
        s.text(37 + i * 65, 117, "SIMD", 10)
    s.text(135, 139, "threadgroup: shares 32 KB fast memory", 9.5, INK2)
    s.rect(330, 92, 342, 52, AQUA, "none")
    for i in range(32):
        s.rect(338 + i * 10.2, 100, 7.5, 26, AQUA, r=1)
    s.text(501, 139, "SIMD group: 32 threads (“lanes”) running in lock-step", 9.5, INK2)
    s.arrow(267, 113, 330, 113)
    gpu = str(s)

    section(3, "The machine, and the speed limit it sets", f"""
<p>The target is an M5 Max with a 40-core GPU and 48 GB of <b>unified memory</b>, shared by CPU and
GPU. The measured peak GPU read bandwidth is about 566 GB/s.</p>
{fig(hw, "The data paths.")}
{fig(gpu, "GPU vocabulary used below. A “kernel” is the function every thread runs.")}
{example("why decode cannot exceed about 31 tokens per second", '''
<p>To produce one token, every weight must be read from memory once. The reference conversion is
18.15 GB:</p>
<pre>18.15 GB ÷ 566 GB/s  ≈  0.032 s per token  →  at most ~31 tokens/s</pre>
<p>metal-g4 measures about 28 tokens/s at short context. So decode optimisation has two levers:
<b>make the weights smaller</b> (quantisation, section 5) and <b>get every other cost out of the way
</b> of that read (sections 7 to 9).</p>''')}
<p>Prefill is different. With 512 tokens processed together, each weight is read once and used 512
times, so arithmetic becomes the limit, and the M5's matrix units (section 10) are what matter.</p>""")

    # 4 ------------------------------------------------------------
    s = Svg(205)
    s.box(0, 20, 118, 55, "Hugging Face", ["repo of fp32 /", "bf16 weights"], MUTE)
    s.arrow(118, 47, 150, 47)
    s.box(150, 20, 150, 55, "convert", ["fuse + quantize,", "once, offline"], AQUA)
    s.arrow(300, 47, 332, 47)
    s.box(332, 20, 110, 55, ".g4m file", "single file, ~18 GB", YELLOW)
    s.arrow(442, 47, 474, 47)
    s.box(474, 20, 198, 55, "Engine (startup)", ["allocate everything,", "read weights, warm up"], BLUE)
    s.arrow(573, 75, 573, 108)
    s.box(474, 108, 198, 42, "forward()", "never allocates", BLUE)
    s.box(260, 108, 178, 42, "PromptCache", "reuse / shift / SSD", VIOLET)
    s.box(60, 108, 164, 42, "serve · run", "OpenAI API, SSE, CLI", ORANGE)
    s.arrow(224, 129, 260, 129)
    s.arrow(438, 129, 474, 129)
    s.box(474, 167, 198, 34, "Sampler (CPU)", (), ORANGE)
    s.arrow(573, 150, 573, 167)
    s.path("M474,184 H142 V152", ORANGE)
    s.arrow(142, 160, 142, 150, ORANGE)
    s.text(300, 179, "token → reply stream", 10, INK2)
    pipe = str(s)

    section(4, "Architecture of the program", f"""
{fig(pipe, "From a downloaded checkpoint to a streamed reply.")}
{table(["Folder", "Contents"], [
        ["<code>src/convert/</code>", "download, safetensors reader, converter, format evaluation"],
        ["<code>src/model/</code>", "config validation, <code>.g4m</code> format, quantizer, tokenizer, calibration statistics"],
        ["<code>src/runtime/</code>", "GPU wrapper, engine (memory plan, forward pass), prompt cache, sampler"],
        ["<code>src/kernels/</code>", "Metal kernels: matrix-vector, matrix-matrix, attention, norms"],
        ["<code>src/server/</code>", "HTTP and streaming, chat template, OpenAI endpoints, dashboard"],
        ["<code>src/vision/</code>", "image decoding, Gemma 4's resize and patching (the vision tower runs in <code>src/runtime/</code>, section 13)"],
    ])}
<h3>Work done once, ahead of time</h3>
<ul>
<li><b>Fused matrices.</b> The converter glues Q, K and V weights into one <code>qkv</code> matrix (Q and K only
in full layers), and the two halves of the feed-forward gate into one <code>gate_up</code>. One large GPU
dispatch replaces several small ones that would all read the same input.</li>
<li><b>Upload without translation.</b> The data section of <code>.g4m</code> is laid out exactly as the kernels
read it and goes into GPU buffers byte for byte, in parallel 64 MB reads that bypass the file cache
(so the weights are not held in RAM twice).</li>
<li><b>Validation of the architecture.</b> Any Gemma 4 31B checkpoint or finetune works; anything else is
rejected with the exact mismatch, which is what allows the kernels to assume fixed shapes.</li>
<li><b>Warm-up.</b> Every pipeline is created and both paths run once at startup, so the first real request pays
no one-off costs.</li></ul>""")

    # 5 quantisation -----------------------------------------------
    s = Svg(150)
    s.text(0, 13, "A matrix row is cut into groups; each group stores its own scale and offset", 11.5, a="start", bold=True)
    for i in range(8):
        s.rect(i * 84, 24, 80, 28, BLUE if i < 2 else MUTE)
        s.text(i * 84 + 40, 42, "64 weights" if i < 7 else "…", 10)
    s.arrow(40, 52, 40, 76)
    s.rect(0, 76, 330, 30, BLUE)
    s.text(165, 95, "q: 64 × 4-bit codes (0…15), packed in blocks of 32", 10.5)
    s.rect(340, 76, 90, 30, ORANGE)
    s.text(385, 95, "scale (fp16)", 10.5)
    s.rect(440, 76, 90, 30, ORANGE)
    s.text(485, 95, "bias (fp16)", 10.5)
    s.text(0, 130, "weight ≈ scale × code + bias          cost: 4 + 32/64 = 4.5 bits per weight instead of 16",
           11, a="start", mono=False)
    s.text(0, 146, "“symmetric” variant: weight = scale × (code − 8), no bias stored", 10, INK2, "start")
    block = str(s)

    plain = quant_affine(EX_W, [1] * 8, False)
    weighted = quant_affine(EX_W, EX_IMP, True)

    def werr(d):
        return sum(w * (a - v) ** 2 for w, a, v in zip(EX_IMP, d, EX_W))

    qrows = [["original weight"] + [f"{v:+.3f}" for v in EX_W] + [""],
             ["channel importance"] + [str(v) for v in EX_IMP] + [""],
             ["plain: 4-bit code"] + [str(v) for v in plain[1]] + [""],
             ["plain: reconstructed"] + [f"{v:+.3f}" for v in plain[2]] + [f"<b>{werr(plain[2]):.2e}</b>"],
             ["weighted fit: code"] + [str(v) for v in weighted[1]] + [""],
             ["weighted fit: reconstructed"] + [f"{v:+.3f}" for v in weighted[2]] + [f"<b>{werr(weighted[2]):.2e}</b>"]]
    qtab = table([""] + [f"ch {i}" for i in range(8)] + ["weighted error"], qrows, "num small")
    ratio = werr(plain[2]) / max(werr(weighted[2]), 1e-30)

    s = Svg(150)
    s.text(0, 13, "The bits of the fp16 number 1024 + q", 11.5, a="start", bold=True)
    bits = format(0x6400 | 11, "016b")
    for i, b in enumerate(bits):
        c = RED if i == 0 else VIOLET if i < 6 else (BLUE if i >= 12 else MUTE)
        s.rect(10 + i * 30, 26, 28, 30, c, r=2)
        s.text(24 + i * 30, 46, b, 13, mono=True)
    s.text(24, 72, "sign", 9.5, INK2)
    s.text(100, 72, "exponent = 2^10", 9.5, INK2)
    s.text(280, 72, "mantissa (high part: zero)", 9.5, INK2)
    s.text(430, 72, "q = 11 (1011)", 10, INK, bold=True)
    s.text(0, 100, "0x6400 is the fp16 value 1024.0. At that size one mantissa step is exactly 1, so OR-ing a 4-bit code", 11, a="start")
    s.text(0, 116, "into the low bits gives exactly 1024 + q. Subtracting 1024 gives q as a float, with no int→float step.", 11, a="start")
    s.text(0, 140, "0x6400 | 0x000B = 0x640B = 1035.0      1035.0 − 1024.0 = 11.0", 11, INK, "start", mono=True)
    magic = str(s)

    s = Svg(135)
    s.text(0, 13, "q4k super-block: 256 weights", 11.5, a="start", bold=True)
    s.rect(0, 24, 76, 30, ORANGE)
    s.text(38, 43, "d (fp16)", 10)
    s.rect(80, 24, 76, 30, ORANGE)
    s.text(118, 43, "dmin (fp16)", 10)
    for j in range(8):
        s.rect(165 + j * 63.5, 24, 59, 30, BLUE)
        s.text(194.5 + j * 63.5, 43, f"32 codes", 9.5)
        s.rect(165 + j * 63.5, 58, 59, 30, AQUA)
        s.text(194.5 + j * 63.5, 71, f"sc{j}: 6 bit", 9)
        s.text(194.5 + j * 63.5, 83, f"m{j}: 6 bit", 9)
    s.text(0, 108, "weight = d × sc × code − dmin × m       (sc, m belong to the 32-weight block)", 11, a="start")
    s.text(0, 126, "cost: (256×4 + 8×12 + 32) ÷ 256 = 4.5 bits per weight: same size, but a scale every 32 instead of 64", 10.5, INK2, "start")
    q4k = str(s)

    qual = hbars([("q4, plain rounding (17.62 GB)", 0.084), ("q4 + better scale search", 0.075),
                  ("q4 + calibration (imatrix)", 0.045), ("q4k + calibration (17.62 GB)", 0.036),
                  ("+ bit allocation (18.15 GB)", 0.030), ("q5 plain (21.3 GB)", 0.022),
                  ("q6 plain (25.0 GB)", 0.006)], fmt="{:.3f}")

    section(5, "Quantisation: making the weights small", f"""
<p><b>Quantisation</b> stores each weight in fewer bits. Smaller weights mean less memory and,
because decode is bandwidth-bound, proportionally faster generation. The cost is rounding error. This
section is about spending as few bits as possible while keeping the model's behaviour.</p>
{fig(block, "The basic block format. The converter supports 4, 5, 6 and 8 bits and groups of 32, 64 or 128.")}
<p>Quality is measured as <b>KL divergence</b>: how far the next-token probabilities move from those of
the high-precision 8-bit model (0 = identical).</p>

<h3>5.1 Unpacking 4-bit values for free: the “magic 1024”</h3>
{fig(magic, "Two codes are handled per 32-bit half2 operation. The subtraction happens before scaling: folding −1024×scale into the bias would cancel two large numbers and destroy precision (a unit test catches this).")}
<p>At kernel level this made the sliding-layer QKV product drop from 89–142 µs to about 74 µs. The gain in
whole-model decode at full power was only about 2 %, because other matrices are limited by memory reads.</p>

<h3>5.2 Activation-aware quantisation</h3>
<p>The error that matters is not the weight error but the <b>output</b> error: each weight's rounding
error is multiplied by whatever flows through its input channel. <code>metal-g4 calib</code> runs sample
text through the model and records the mean square of every input channel (channels differ by up to
15,000× the mean). The converter then minimises
<code>Σ importance<sub>k</sub> · (w<sub>k</sub> − ŵ<sub>k</sub>)²</code>: it tries 17 candidate scales per group,
solves a weighted least-squares fit for scale and bias at each, and keeps the best.</p>
{example("one group of 8 weights, with channel 2 carrying large activations (computed by this document's build script)", qtab + f'''
<p>Plain rounding uses the group's minimum and maximum. The weighted fit shifts the grid so that channel 2 is
reproduced almost exactly, accepting slightly more error elsewhere. Weighted error is about
<b>{ratio:.0f}× lower</b> at identical size. (Real groups hold 32 or more weights, so gains are smaller.)</p>''')}

<h3>5.3 The q4k format: finer scales at the same size</h3>
{fig(q4k, "q4k follows llama.cpp's Q4_K layout. The scales are themselves quantised to 6 bits, which pays for having twice as many.")}

<h3>5.4 Spending extra bits where they matter</h3>
<p><code>metal-g4 quant-alloc</code> measures every matrix's weighted error at q4k, q5 and q6, then repeatedly upgrades
the matrix with the biggest error reduction per extra byte until a size budget is used up. Kernels are compiled
for every format, so one model can mix them. With +3 % size it mostly upgrades attention outputs and later QKV
matrices: 61 matrices to q5, 8 to q6.</p>
{fig(qual, "Mean KL divergence from the q8 model (lower is better), a community finetune, 4 prompts, about 590 answer tokens. From the first bar to the fifth, the 4-bit loss falls by 64 % for 3 % more memory.")}
<p><b>QAT checkpoints</b> (Google's quantisation-aware-trained weights) already lie on a 4-bit symmetric grid.
The converter detects this and stores them without any loss.</p>""")

    # 6 KV cache ----------------------------------------------------
    s = Svg(172)
    s.text(0, 13, "int8 values with one fp16 scale per 32", 11.5, a="start", bold=True)
    for i in range(8):
        s.rect(i * 84, 24, 80, 28, BLUE)
        s.text(i * 84 + 40, 42, "32 × int8", 10)
        s.rect(i * 84 + 22, 60, 36, 22, ORANGE)
        s.text(i * 84 + 40, 75, f"s{i}", 10)
    s.text(0, 102, "One key or value vector of 256 numbers. An outlier only coarsens its own group of 32.", 10.5, INK2, "start")
    s.text(0, 132, "End-to-end error in simulation (KL):", 11, a="start", bold=True)
    s.text(0, 150, "one scale per whole vector: 0.053        one per 32: 0.004        4-bit cache, even with rotation: ~0.26 (unusable)", 10.5, a="start")
    s.text(0, 167, "Extra cost of the finer scales: 0.5 bit per number.", 10, INK2, "start")
    kvq = str(s)

    s = Svg(190)
    s.text(0, 13, "Usual design", 11.5, a="start", bold=True)
    s.box(0, 24, 80, 32, "projection K", (), BLUE, 10)
    s.box(0, 66, 80, 32, "projection V", (), BLUE, 10)
    s.box(120, 24, 90, 32, "cache K", (), VIOLET, 10)
    s.box(120, 66, 90, 32, "cache V", (), VIOLET, 10)
    s.arrow(80, 40, 120, 40)
    s.arrow(80, 82, 120, 82)
    s.line(250, 8, 250, 180, GRID)
    s.text(275, 13, "Gemma 4 full layers in metal-g4", 11.5, a="start", bold=True)
    s.box(275, 45, 80, 36, "one", "projection x", BLUE, 10)
    s.arrow(355, 63, 385, 63)
    s.box(385, 45, 105, 36, "V = norm(x)", "cached (int8)", VIOLET, 10)
    s.arrow(490, 63, 530, 63, AQUA, 1.5, "4 3")
    s.box(530, 45, 142, 36, "K = rope(V × w)", "recomputed in kernel", AQUA, 10)
    s.text(473, 112, "K is never stored. The cost is a little arithmetic per key;", 10.5)
    s.text(473, 127, "the rotation angles come from a precomputed fp16 table.", 10.5)
    s.text(473, 155, "Long-context cache memory is halved.", 11, bold=True)
    vonly = str(s)

    s = Svg(150)
    s.text(0, 13, "Sliding-layer cache: a ring of 1,536 slots (window 1,024 + prefill chunk 512)", 11.5, a="start", bold=True)
    for i in range(24):
        c = ORANGE if i < 5 else BLUE if i < 21 else MUTE
        s.rect(i * 28, 26, 26, 34, c, r=2)
    s.text(16, 78, "newest tokens (overwrote the oldest)", 10, INK2, "start")
    s.text(390, 78, "older tokens, then free slots", 10, INK2)
    s.path("M668,60 V94 H5 V70", INK2, 1.2, "none", "4 3")
    s.arrow(5, 74, 5, 62)
    s.text(336, 122, "slot = position % 1536", 11.5, mono=True)
    s.text(336, 142, "The extra 512 slots guarantee a prefill chunk never overwrites a key it still needs.", 10.5, INK2)
    ring = str(s)

    section(6, "The KV cache: the memory of the chat", f"""
<p>Every token leaves keys and values behind in all 60 layers. For long chats this cache would be large, so
three things shrink it.</p>
{fig(kvq, "Compressing cached values.")}
{fig(vonly, "Storing only V in the full layers.")}
{fig(ring, "Sliding layers never look back more than 1,024 tokens, so their cache does not grow with the chat.")}
{example("memory per token of context", '''
<pre>full layers:  10 layers × 4 heads × (512 int8 + 16 fp16 scales) = 21,760 bytes ≈ 22 KB
   if K were stored too:                                            ≈ 43 KB

sliding layers (fixed):  50 × 16 heads × 1536 slots × 2 (K and V) × (256 + 16) bytes ≈ 0.67 GB</pre>
<p>Going from a 32K to a 64K context therefore costs only about 0.7 GB more.</p>''')}""")

    # 7 memory -----------------------------------------------------
    mem = hbars([("weights (3 segments)", 18.15), ("KV, full layers (32K, V only)", 0.71),
                 ("KV, sliding layers (ring)", 0.67), ("sliding checkpoint (optional)", 0.67),
                 ("activations, scratch, logits", 0.5)], unit=" GB", fmt="{:.2f}")
    s = Svg(105)
    s.box(0, 10, 150, 55, "fp32", ["residual stream and", "all activations"], BLUE)
    s.arrow(150, 37, 230, 37)
    s.text(190, 28, "also writes", 9.5, INK2)
    s.box(230, 10, 150, 55, "bf16 copy", ["input of the prefill", "matrix multiply"], AQUA)
    s.box(430, 10, 242, 55, "not fp16", ["fp16 tops out at 65,504 and activations", "reach the thousands; bf16 keeps fp32's range"], RED, dash="4 3")
    s.text(336, 90, "The norm and GeGLU kernels write the bf16 copy as they go: no separate conversion pass.", 10.5, INK2)
    prec = str(s)

    section(7, "Memory: everything allocated once", f"""
<p>Every GPU buffer is created through one function that records it in a ledger, checks the total against the
GPU's working-set budget, and adds it to a <b>residency set</b> (so macOS keeps it mapped). Scratch space is sized
for the worst case. After startup nothing is allocated, so a chat cannot fail halfway for lack of memory.</p>
{fig(mem, "Memory at the default 32K context with the 18.15 GB model: about 20.7 GB of a 45.1 GB GPU budget.")}
<ul><li><b>Weights are split into segments</b> of at most 8 GB, cut between tensors. Metal limits a single buffer
(about 30 GB), and an 8-bit model is 33 GB. Kernels address weights as (buffer, offset).</li>
<li><b>No second copy in the page cache</b> while loading, and the SSD staging buffer (32 MB) is the only host-side
buffer, created on first use.</li></ul>
{fig(prec, "Precision choices for activations.")}""")

    # 8 decode matvec ----------------------------------------------
    s = Svg(205)
    s.text(0, 13, "Standard layout: one SIMD group owns 4 rows; its 32 lanes stride along them", 11.5, a="start", bold=True)
    for r in range(4):
        for b in range(8):
            s.rect(60 + b * 62, 24 + r * 20, 60, 17, [BLUE, AQUA, ORANGE, VIOLET][b % 4], r=2)
            s.text(90 + b * 62, 36 + r * 20, f"lane {b}" if r == 0 else "", 9)
        s.text(52, 36 + r * 20, f"row {r}", 9.5, INK2, "end")
    s.text(570, 60, "… lanes 8–31", 10, INK2, "start")
    s.text(60, 120, "Together the lanes read one long contiguous stretch of each row: ideal for the memory system.", 10.5, INK2, "start")
    s.text(60, 135, "The input block x is loaded once and reused for all 4 rows.", 10.5, INK2, "start")
    s.text(0, 160, "qmv1 layout (gate_up, down): one row per threadgroup, 8 SIMD groups split it", 11.5, a="start", bold=True)
    for g in range(8):
        s.rect(60 + g * 62, 170, 60, 20, [BLUE, AQUA][g % 2], r=2)
        s.text(90 + g * 62, 184, f"SIMD {g}", 9)
    s.arrow(556, 180, 590, 180)
    s.text(596, 184, "sum", 11, a="start", bold=True)
    s.text(52, 184, "row n", 9.5, INK2, "end")
    layout = str(s)

    s = Svg(170)
    s.text(0, 13, "Before: two dependent dispatches", 11.5, a="start", bold=True)
    s.box(0, 24, 230, 34, "QKV matrix-vector product", (), BLUE)
    s.rect(238, 24, 60, 34, RED, dash="4 3")
    s.text(268, 45, "barrier", 10)
    s.box(306, 24, 200, 34, "per-head prep (norm, RoPE, store)", (), AQUA, 10)
    s.text(0, 84, "After: one dispatch; whoever finishes a head's rows last prepares that head", 11.5, a="start", bold=True)
    for i in range(4):
        y = 94 + i * 18
        s.rect(0, y, 190 + [30, 0, 55, 15][i], 14, BLUE, r=2)
        s.text(6, y + 11, f"threadgroup {i}: 16 rows, then counter += 1", 9, a="start")
    s.rect(249, 130, 150, 14, AQUA, r=2)
    s.text(255, 141, "last arrival runs the prep", 9, a="start")
    s.text(420, 115, "an atomic counter per head slot;", 10, INK2, "start")
    s.text(420, 129, "other heads’ work keeps running", 10, INK2, "start")
    s.text(420, 143, "saves about 0.3 ms per token", 10, INK, "start", True)
    fused = str(s)

    bw = Svg(150)
    shapes = [("gate_up", 537, 594), ("qkv", 509, 582), ("down", 539, 579), ("o", 511, 568), ("lm_head", 586, 605)]
    for i, (n, a, b) in enumerate(shapes):
        y = 22 + i * 25
        bw.text(80, y + 4, n, 11, a="end", mono=True)
        X = lambda v: 100 + (v - 480) / 140 * 480
        bw.line(X(a), y, X(b), y, GRID, 4)
        bw.circle(X(a), y, 6, MUTE)
        bw.circle(X(b), y, 6, BLUE)
        bw.text(X(a) - 11, y + 4, str(a), 10, INK2, "end")
        bw.text(X(b) + 11, y + 4, str(b), 10, INK, "start", True)
    bw.circle(460, 142, 5, MUTE)
    bw.text(470, 146, "4 rows × 4 SIMD groups", 10, a="start")
    bw.circle(610, 142, 5, BLUE)
    bw.text(620, 146, "qmv1", 10, a="start")
    bw.text(0, 146, "GB/s, kernel in isolation (axis starts at 480)", 10, INK2, "start")

    section(8, "Decode I: matrix-vector products", f"""
<p>Over 90 % of decode time is <code>y = W · x</code> with the big quantised matrices: each output number is the dot product
of one weight row with the input vector. The goal is simply to stream the weights from memory as fast as it can go.</p>
{fig(layout, "How threads divide a matrix.")}
<h3>Variants and fused epilogues</h3>
{table(["Kernel", "Used for", "Idea"], [
        ["<code>qmv</code>", "qkv, LM head", "4 rows per SIMD group, coalesced reads"],
        ["<code>qmv_ks</code>", "o (outputs ≤ 8192)", "split the long input dimension across 4 SIMD groups: 4× more threadgroups in flight to hide memory latency"],
        ["<code>qmv1</code>", "gate_up, down", "one row per threadgroup, 8 SIMD groups split it"],
        ["<code>qmv_geglu</code>", "gate_up", "applies the activation <code>gelu(gate) × up</code> before writing, so 43,008 intermediate numbers never touch memory"],
        ["<code>qmv_softcap</code>", "LM head", "applies Gemma's logit cap <code>30·tanh(v/30)</code> in the same pass"],
        ["<code>qmv_prep</code>", "qkv in decode", "fuses the per-head preparation (below)"],
    ])}
{fig(str(bw), "qmv1 wins on every shape alone, but in the full decode chain it only helps gate_up (−1.6 ms) and down (−0.6 ms). On o it cost +1.2 ms and on the fused qkv +7.6 ms, so it is used only where the whole model got faster.")}
{fig(fused, "Fusing the per-head preparation into the QKV product.")}
{note("key", "Method:", "every kernel change is judged in the whole decode, not just in a microbenchmark. Several kernel-level wins turned into losses in the real chain.")}""")

    # 9 decode attention -------------------------------------------
    s = Svg(220)
    s.text(0, 13, "Split-K: cut the keys into ranges, process ranges in parallel, merge", 11.5, a="start", bold=True)
    for i in range(6):
        x = i * 100
        s.rect(x, 24, 96, 24, VIOLET)
        s.text(x + 48, 40, f"keys {i * 128}–{i * 128 + 127}", 9.5)
        s.arrow(x + 48, 48, x + 48, 68)
        s.box(x + 3, 68, 90, 44, f"split {i}", "(m, l, partial)", BLUE, 10)
        s.arrow(x + 48, 112, 300 + (i - 2.5) * 22, 142)
    s.text(630, 40, "…", 16)
    s.box(190, 142, 220, 40, "attn_reduce", "rescale to a common max, divide", AQUA)
    s.text(0, 202, "Each split keeps its own largest score m, weight sum l and weighted value sum; merging needs only these.", 10.5, INK2, "start")
    s.text(0, 216, "Split length grows with context: (keys ÷ 48) rounded up to 128, kept within 128–512.", 10.5, INK2, "start")
    split = str(s)

    # online softmax example
    blocks = [([2.0, 1.0], [10.0, 20.0]), ([4.0, 0.0], [30.0, 40.0])]
    m, l, acc, orows = -1e30, 0.0, 0.0, []
    for bi, (sc, v) in enumerate(blocks):
        mn = max(m, max(sc))
        corr = math.exp(m - mn)
        p = [math.exp(a - mn) for a in sc]
        l = l * corr + sum(p)
        acc = acc * corr + sum(a * b for a, b in zip(p, v))
        m = mn
        orows.append([f"{bi + 1}", f"{sc}", f"{v}", f"{m:g}", f"{corr:.3f}", f"{l:.3f}", f"{acc:.3f}"])
    otab = table(["block", "scores", "values", "max m", "rescale", "weight sum l", "value sum"], orows, "num")
    allsc = [a for b in blocks for a in b[0]]
    allv = [a for b in blocks for a in b[1]]
    direct = sum(math.exp(a) * b for a, b in zip(allsc, allv)) / sum(math.exp(a) for a in allsc)
    assert abs(direct - acc / l) < 1e-9

    s = Svg(158)
    s.text(0, 13, "One block of 32 keys inside one SIMD group (attn2, sliding layers)", 11.5, a="start", bold=True)
    s.box(0, 28, 190, 62, "1 · scores", ["lane i takes key i:", "computes q · k for its heads"], BLUE)
    s.arrow(190, 59, 240, 59)
    s.box(240, 28, 190, 62, "2 · softmax", ["SIMD max and sum;", "rescale the running total"], VIOLET)
    s.arrow(430, 59, 482, 59)
    s.box(482, 28, 190, 62, "3 · P · V", ["lane i takes dimensions", "8i…8i+7 of the result"], AQUA)
    s.path("M577,90 V112 H95 V92", INK2)
    s.arrow(95, 102, 95, 90)
    s.text(336, 128, "next block", 10, INK2)
    s.text(336, 150, "Totals live in registers and probabilities move lane-to-lane (simd_shuffle): no barriers inside the loop.", 10.5)
    a2 = str(s)

    attn_t = Svg(190)
    linechart(attn_t, 0, 30, 320, 120, ["8K", "16K", "32K"], [157, 297, 503], 600, 200,
              "fixed split → µs per full layer", MUTE, [None] * 3)
    linechart(attn_t, 350, 30, 320, 120, ["8K", "16K", "32K"], [144, 252, 476], 600, 200,
              "split length by context → µs", BLUE, [None] * 3)

    section(9, "Decode II: attention", f"""
<p>In decode there is one query token and up to 32,768 cached keys. The work is spread over many threadgroups in the
style of <b>flash decoding</b>.</p>
{fig(split, "Split-K attention with a reduce step.")}
<h3>Online softmax: no need to see all scores first</h3>
<p>Softmax divides by the sum over <i>all</i> keys. Instead of storing every score, the kernel keeps a running
maximum <code>m</code> and sum <code>l</code>; when a later block has a bigger score, earlier totals are multiplied by
<code>exp(m<sub>old</sub> − m<sub>new</sub>)</code>.</p>
{example("two blocks of two keys", otab + f'''
<p>Final output = value sum ÷ weight sum = {acc:.3f} ÷ {l:.3f} = <b>{acc / l:.3f}</b>, identical to computing the softmax
over all four scores at once.</p>''')}
{fig(a2, "The sliding-layer kernel. At a full window it cut one layer from 68 µs to 29 µs.")}
<h3>Full layers need a different kernel</h3>
<p>With 8 query heads of 512 numbers per key head, full layers are limited by arithmetic and the register-only design is
slower. Their kernel (<code>attn</code>) works in 128-key blocks with 4 SIMD groups, and uses these tricks:</p>
<ul><li><b>Re-derive K once, use it 8 times.</b> One lane turns V into K and scores it against all 8 heads that share it.</li>
<li><b>Fold a weight into the query.</b> <code>q · (w × v) = (q × w) · v</code>. On the dimensions RoPE leaves alone (most of them),
<code>w</code> is multiplied into q once, so those key numbers need no per-key multiply.</li>
<li><b>Split P·V by dimension.</b> Each SIMD group handles 128 dimensions of all 8 heads, so every V number is decoded once per
key instead of 4 times: −8 % (556 → 513 µs per layer at 32K), with bit-identical output.</li>
<li><b>Read q four numbers at a time and unroll the P·V loop ×4.</b> Together with the folding: 682 → 543 µs at 32K.</li></ul>
{fig(str(attn_t), "Fewer, longer splits win at long context (full-attention layer; up to 4K nothing changes).")}""")

    # 10 prefill ---------------------------------------------------
    s = Svg(215)
    s.text(0, 13, "Tensor-op matrix multiply: 128 tokens × 64 rows per tile", 11.5, a="start", bold=True)
    s.box(0, 30, 150, 52, "weights, 4-bit", "device memory", MUTE)
    s.arrow(150, 56, 200, 56)
    s.text(175, 48, "unpack", 9.5, INK2)
    s.box(200, 30, 150, 52, "64 × 64 tile, fp16", ["threadgroup memory (8 KB)"], ORANGE, 10.5)
    s.box(200, 110, 150, 52, "activations, bf16", "read in place", AQUA)
    s.box(420, 62, 120, 68, "matmul2d", ["M5 matrix units", "(Metal 4)"], VIOLET, 13)
    s.arrow(350, 56, 420, 82)
    s.arrow(350, 136, 420, 110)
    s.arrow(540, 96, 572, 96)
    s.box(572, 70, 100, 52, "output", "fp32 sum", BLUE)
    s.text(0, 190, "Only the weights are staged. Staging both inputs reached ~27 TFLOPS; this reaches 45–54", 10.5, INK2, "start")
    s.text(0, 205, "(about 64 is the ceiling with unquantised inputs). Fallback for ≤ 8 tokens: the decode kernel, one grid row per token.", 10.5, INK2, "start")
    gemm = str(s)

    s = Svg(172)
    boxes = [("pack Q", "fp32", BLUE), ("unpack K, V", "block of 1024 keys", AQUA), ("S = Q · Kᵀ", "matmul2d", VIOLET),
             ("softmax", "mask, running max", ORANGE), ("O += P · V", "matmul2d", VIOLET)]
    for i, (a, b, c) in enumerate(boxes):
        x = i * 137
        s.box(x, 35, 116, 52, a, b, c)
        if i < 4:
            s.arrow(x + 116, 61, x + 137, 61)
    s.path("M606,87 V112 H195 V89", INK2)
    s.arrow(195, 100, 195, 87)
    s.text(400, 128, "for each key block", 10, INK2)
    s.text(0, 18, "Prefill attention is a chain of small kernels with matrix multiplies in the middle", 11.5, a="start", bold=True)
    s.text(0, 153, "A single fused kernel does not fit: 512-wide heads need more than the 32 KB of threadgroup memory.", 10.5, INK2, "start")
    s.text(0, 168, "Afterwards: divide by the weight sum, and write fp32 plus a bf16 copy for the next matrix.", 10.5, INK2, "start")
    pa = str(s)

    sp = Svg(185)
    linechart(sp, 0, 30, 320, 115, ["512", "2K", "8K", "30K"], [730, 650, 500, 415], 800, 200,
              "prefill, tokens/s", BLUE, ["730", "620–675", "480–520", "415"])
    linechart(sp, 350, 30, 320, 115, ["512", "2K", "8K", "30K"], [25.6, 24.1, 22.4, 20.8], 30, 10,
              "decode, tokens/s", ORANGE, [None] * 4, "{:.1f}")

    section(10, "Prefill: using the matrix units", f"""
<p>Prefill processes a <b>chunk</b> of up to 512 tokens at once, turning matrix-vector into matrix-matrix products. The M5
has dedicated matrix hardware, reached through Metal 4 <b>tensor operations</b>.</p>
{fig(gemm, "The prefill multiply.")}
{fig(pa, "Prefill attention.")}
{table(["Operand", "Precision", "Why"], [
        ["Q in attention", "fp32", "fp16 flipped a sensitive token (KL 0.98): big dot products amplify query rounding"],
        ["K, V, probabilities", "fp16", "measured harmless"],
        ["activations into matmul", "bf16", "same range as fp32"],
        ["accumulation", "fp32", "keeps long sums accurate"],
    ])}
{fig(str(sp), "Measured on the M5 Max at full power, 18.15 GB model (README figures; the latest matrix-vector change raised short-context decode to about 28 tokens/s).")}""")

    # 11 pipeline & sampler ----------------------------------------
    s = Svg(150)
    s.text(0, 13, "Without pre-encoding", 11.5, a="start", bold=True)
    x = 0
    for i in range(3):
        s.box(x, 22, 62, 24, "encode", (), ORANGE, 9.5)
        s.box(x + 64, 22, 130, 24, f"GPU: token {i + 1}", (), BLUE, 9.5)
        s.box(x + 196, 22, 22, 24, "S", (), VIOLET, 9.5)
        x += 224
    s.text(0, 76, "With pre-encoding: the CPU builds step n+1 while the GPU runs step n", 11.5, a="start", bold=True)
    s.text(0, 98, "GPU", 10, INK2, "start")
    s.text(0, 128, "CPU", 10, INK2, "start")
    x = 40
    for i in range(3):
        s.box(x, 84, 180, 24, f"token {i + 1}", (), BLUE, 9.5)
        s.box(x + 10, 114, 80, 24, f"encode {i + 2}", (), ORANGE, 9.5)
        s.box(x + 182, 114, 22, 24, "S", (), VIOLET, 9.5)
        x += 207
    s.text(672, 148, "S = sample (not to scale)", 9.5, INK2, "end")
    pre = str(s)

    s = Svg(112)
    chain = [("262,144", "logits"), ("penalties", "+ DRY"), ("temper-", "ature"), ("top-k", "64"), ("top-p", "0.95"),
             ("min-p", "e.g. 0.05"), ("XTC", "optional"), ("draw", "1 token")]
    for i, (a, b) in enumerate(chain):
        x = i * 85
        s.box(x, 12, 70, 48, a, b, ORANGE if i not in (0, 7) else BLUE, 10)
        if i < 7:
            s.arrow(x + 70, 36, x + 85, 36)
    s.text(336, 86, "First, tokens more than e^-20 times less likely than the best are dropped (about 40,000 survive on real output).", 10.5)
    s.text(336, 104, "Then only the candidates that could actually be kept get sorted.", 10.5, INK2)
    samp = str(s)

    section(11, "Between tokens: hiding the CPU", f"""
<h3>11.1 Pre-encoded command buffers</h3>
<p>The CPU must describe each GPU step in a <b>command buffer</b>. The step for the next position differs only in which
token enters it, and the kernels read that token from a GPU buffer. So the next buffer is built while the current one
runs, and the token id is written just before it is submitted. The gap between tokens is about 0.2 ms.</p>
{fig(pre, "While the sampler runs the GPU is idle, so both encoding and sampling must be tiny.")}
<h3>11.2 A sampler that does not sort everything</h3>
{fig(samp, "The sampling chain.")}
<ul><li><b>Min-p gives a hard bound</b> on the logit, so everything below it is skipped without sorting.</li>
<li><b>Top-k and top-p search widening bands</b> (within 4, 8, 12, 16 temperatures of the best) and stop at the first band that
is large enough.</li>
<li><b>Lazy sorting:</b> order 64 candidates, and only extend if the walk needs more.</li>
<li><b>Vectorised scans</b> (NEON, 16 values at a time; Apple's vector <code>exp</code>).</li></ul>
<p>Result: 15–150 µs per token instead of 0.66 ms with default settings or 2.3 ms with min-p and no top-k. It draws exactly the
same tokens as the straightforward implementation for the same random seed (a unit test checks this).</p>
{example("DRY, the anti-repetition sampler", '''
<p>If the text ends in a sequence that appeared before, the token that followed it then is penalised by
<code>multiplier × base<sup>(match − allowed)</sup></code>. With 0.8, 1.75 and 2: a 2-token echo costs 0.8, a 4-token echo 2.45,
an 8-token echo about 23, which effectively forbids it. Newlines, quotes, colons and asterisks break a match, so dialogue
punctuation is not punished.</p>''')}""")

    # 12 prompt cache ----------------------------------------------
    s = Svg(150)

    def strip(y, label, segs, tail):
        s.text(0, y + 15, label, 11, a="start", bold=True)
        x = 120
        for w, t, c in segs:
            s.rect(x, y, w, 22, c, r=3)
            s.text(x + w / 2, y + 15, t, 9.5)
            x += w + 2
        s.text(x + 8, y + 15, tail, 10, INK2, "start")

    strip(8, "first request", [(70, "system", ORANGE), (240, "chat history", ORANGE), (60, "your msg", ORANGE)], "2,974 computed · 4.66 s")
    strip(42, "regenerate", [(70, "system", AQUA), (240, "chat history", AQUA), (58, "msg", AQUA), (3, "", ORANGE)], "1 computed · 0.04 s")
    strip(76, "next turn", [(70, "system", AQUA), (240, "chat history", AQUA), (38, "msg", AQUA), (22, "new", ORANGE)], "91 computed · 0.22 s")
    s.rect(120, 118, 14, 14, AQUA)
    s.text(141, 129, "reused from the cache", 10.5, a="start")
    s.rect(300, 118, 14, 14, ORANGE)
    s.text(321, 129, "run through the model", 10.5, a="start")
    reuse = str(s)

    s = Svg(185)
    s.text(0, 13, "Why regenerating needs a checkpoint", 11.5, a="start", bold=True)
    s.rect(0, 40, 400, 24, AQUA, r=3)
    s.text(200, 56, "prompt", 10.5)
    s.rect(402, 40, 220, 24, ORANGE, r=3)
    s.text(512, 56, "long reply (900 tokens)", 10.5)
    s.line(401, 28, 401, 76, INK, 1.5, "4 3")
    s.text(401, 24, "rewind to here", 10, bold=True)
    s.line(190, 90, 400, 90, RED, 2)
    s.text(295, 106, "window of keys needed at the rewind point", 10, INK2)
    s.line(300, 122, 622, 122, BLUE, 2)
    s.text(461, 138, "all the ring still holds after the reply (1,536 slots)", 10, INK2)
    s.text(0, 163, "The reply has overwritten part of the needed window. So right after each prompt the sliding ring is copied", 10.5, a="start")
    s.text(0, 178, "(0.67 GB, a GPU blit). A regenerate restores the copy. Full layers never overwrite, so they rewind for free.", 10.5, a="start")
    ck = str(s)

    s = Svg(262)
    s.box(236, 0, 200, 34, "new prompt arrives", (), MUTE)
    s.arrow(336, 34, 336, 52)
    s.box(186, 52, 300, 40, "longest shared prefix in memory", "(ring or checkpoint must cover the window)", BLUE)
    s.arrow(260, 92, 108, 128)
    s.arrow(336, 92, 336, 128)
    s.arrow(412, 92, 564, 128)
    s.box(0, 128, 216, 56, "context shift", ["old messages removed from the", "middle? gain ≥ 128 tokens"], VIOLET)
    s.box(228, 128, 216, 56, "load from SSD", ["a saved chat beats memory", "by ≥ 256 tokens"], AQUA)
    s.box(456, 128, 216, 56, "plain rewind", ["otherwise (switching chats:", "save the old one first)"], ORANGE)
    for x in (108, 336, 564):
        s.arrow(x, 184, 336 + (x - 336) * 0.4, 214)
    s.box(186, 214, 300, 42, "prefill only what is left", "in chunks of 512, cancellable between chunks", BLUE)
    decide = str(s)

    s = Svg(180)

    def cells(y, items):
        x = 130
        for w, t, c in items:
            s.rect(x, y, w, 24, c, r=3)
            s.text(x + w / 2, y + 16, t, 10)
            x += w + 2

    s.text(0, 24, "cache", 11, a="start", bold=True)
    cells(8, [(100, "system + card", AQUA), (130, "oldest messages", RED), (260, "recent messages", BLUE)])
    s.text(0, 78, "new prompt", 11, a="start", bold=True)
    cells(62, [(100, "system + card", AQUA), (260, "recent messages", BLUE), (60, "new", ORANGE)])
    s.arrow(500, 36, 370, 60, BLUE)
    s.text(0, 112, "Full layers:", 10.5, a="start", bold=True)
    s.text(130, 112, "V records move down; K is derived from the new position automatically.", 10.5, a="start")
    s.text(0, 132, "Sliding layers:", 10.5, a="start", bold=True)
    s.text(130, 132, "the ring is rotated by n slots, and every cached K is rotated back by −n positions.", 10.5, a="start")
    s.text(0, 158, "RoPE angles add, so rotating a stored key by −n × frequency gives exactly the key it would have had at position p − n.", 10.5, INK2, "start")
    s.text(0, 174, "Takes 20–110 ms instead of ~70 s of prefill on a 30K chat.", 11, a="start", bold=True)
    shift = str(s)

    s = Svg(112)
    s.box(0, 10, 190, 66, ".g4kv", ["header, token ids,", "sliding K/V (rewritten)"], VIOLET, 12)
    s.box(205, 10, 190, 66, ".g4kvf", ["full-layer V, one record", "per position (append-only)"], BLUE, 12)
    s.text(415, 24, "≈ 0.7 GB + 22 KB per token", 11, a="start", bold=True)
    s.text(415, 41, "24K-token chat: save 0.35 s,", 10.5, a="start")
    s.text(415, 56, "load 0.20 s (vs ~40 s prefill)", 10.5, a="start")
    s.text(415, 71, "oldest-used deleted over budget", 10.5, a="start")
    s.text(0, 102, "Saved when switching chats, after 30 s idle and on exit, never per token. Written to a temp file, then renamed.", 10.5, INK2, "start")
    disk = str(s)

    section(12, "The prompt cache: not doing work at all", f"""
<p>A chat frontend sends the <b>whole conversation</b> with every request. For long chats, recognising what has not
changed matters more than any kernel.</p>
{fig(reuse, "Real server log figures from the README: the same chat, a regenerate, then the next message.")}
{fig(ck, "The sliding-window checkpoint.")}
{fig(decide, "How each request is served.")}
<h3>12.1 Context shifting</h3>
<p>When a chat outgrows the context, the frontend drops the oldest messages from the middle. Everything after the cut now
sits at a different position, which would normally force a full recompute.</p>
{fig(shift, "Cutting a block out of the cache.")}
{note("warn", "An approximation:", "the kept messages were processed while the dropped ones were visible, so the model keeps a faint memory of them. In tests the next-token distribution stayed close to a fresh run (KL about 0.1–0.6 at a sensitive token, against 4–5 if the keys were not re-rotated).")}
<h3>12.2 Surviving restarts: the SSD cache</h3>
{fig(disk, "The two files per saved chat. Clear them with metal-g4 rm --cache [model].")}
<h3>12.3 Server behaviour that protects the cache</h3>
<ul><li><b>Disconnect = cancel</b>, also in the middle of prefill (checked between chunks). Finished chunks stay cached, so resending
continues where it stopped.</li>
<li><b>Exact chat template.</b> A C++ port of Gemma 4's template, checked byte for byte against the original: one different
token early in the prompt would spoil the reuse and the model's behaviour.</li>
<li><b>One generation at a time</b>; a trailing assistant message is continued rather than closed.</li></ul>""")

    # 13 images ----------------------------------------------------
    s = Svg(178)
    s.box(0, 20, 104, 58, "image file", ["PNG, JPEG, HEIC…", "any size"], MUTE)
    s.arrow(104, 49, 124, 49)
    s.box(124, 20, 120, 58, "resize", ["fit the token budget,", "sides × 48, keep aspect"], AQUA)
    s.arrow(244, 49, 264, 49)
    s.box(264, 20, 120, 58, "16×16 patches", ["768 numbers each", "+ x, y position"], AQUA)
    s.arrow(384, 49, 404, 49)
    s.box(404, 10, 134, 78, "vision tower", ["27 layers, 1152 wide,", "every patch sees", "every other one"], BLUE, 12)
    s.arrow(538, 49, 558, 49)
    s.box(558, 20, 114, 58, "pool 3×3, project", ["→ 5376 numbers", "per soft token"], VIOLET)
    s.text(336, 112, "2,520 patches (a 280-token image) → 280 soft tokens, each the size of one text token's embedding", 10.5)
    s.text(336, 130, "The tower is a separate ~0.6-billion-weight encoder: 0.67 GB at 8 bits, in its own .g4v file.", 10.5, INK2)
    s.text(336, 150, "It runs once per new image, between two forward passes of the language model,", 10.5, INK2)
    s.text(336, 165, "and borrows the language model's scratch buffers instead of allocating its own.", 10.5, INK2)
    vpipe = str(s)

    s = Svg(226)
    s.text(0, 13, "In the prompt, an image is a run of tokens", 11.5, a="start", bold=True)
    run = ([("…text", MUTE, 70), ("BOI", ORANGE, 40)] + [("img", BLUE, 34)] * 5
           + [("…", BLUE, 30), ("EOI", ORANGE, 40), ("text…", MUTE, 70)])
    x = 0
    for t, c, w in run:
        s.rect(x, 24, w, 24, c, r=3)
        s.text(x + w / 2, 40, t, 9.5)
        x += w + 3
    s.text(x + 6, 40, "up to 280 soft tokens", 10, INK2, "start")
    lab = ["t", "B", "i", "i", "i", "i", "E", "t"]  # 8 tokens: text, BOI, 4 image, EOI, text
    for k, (title, bidir) in enumerate([("sliding layers", True), ("full layers", False)]):
        x0 = 40 + k * 330
        s.text(x0 + 64, 72, title, 11, bold=True)
        for r in range(8):
            s.text(x0 - 6, 94 + r * 14, lab[r], 9, INK2, "end")
            for c in range(8):
                img = 2 <= r <= 5 and 2 <= c <= 5
                on = c <= r or (bidir and img)
                col = (BLUE if img else AQUA) if on else MUTE
                s.rect(x0 + c * 16, 84 + r * 14, 14, 12, col, col if on else FILL[MUTE], 2, 0.8)
        s.text(x0 + 140, 128, "rows: queries", 9.5, INK2, "start")
        s.text(x0 + 140, 141, "columns: keys", 9.5, INK2, "start")
    s.text(0, 220, "Image tokens see each other in both directions on sliding layers (a per-query key limit); everything else stays causal.",
           10.5, INK2, "start")
    vmask = str(s)

    vt = hbars([("70 tokens", 26), ("140 tokens", 51), ("280 tokens (default)", 132), ("560 tokens", 442),
                ("1120 tokens", 1500)], unit=" ms", fmt="{:g}", color=BLUE, label_w=170)

    section(13, "Images: the vision tower", f"""
<p>Gemma 4 can read pictures. The language model never sees pixels: a separate <b>vision tower</b> turns the picture into
<b>soft tokens</b>, vectors of the same size as a text token's embedding, which take the place of placeholder tokens in the
prompt. From there on an image is just a stretch of context. Vision is off unless the engine starts with
<code>--vision</code>; without it nothing of the tower is loaded and text output is bit-identical.</p>
{fig(vpipe, "From a picture to soft tokens.")}
<h3>13.1 Preprocessing, exactly as in training</h3>
<p>The resize must match what the model was trained on to the last pixel level: the tower is sensitive, and flat areas
(sky, a blank wall) change noticeably with ±2 levels of noise. The engine re-implements torchvision's antialiased bicubic
resize with its 16-bit fixed-point weights and rounding between the two passes, and its output matches the Python
reference bit for bit on PNGs. JPEG decoders differ slightly between systems, which is accepted.</p>
<h3>13.2 The tower on the GPU</h3>
<p>27 encoder layers with 16 heads of 72 numbers, 2-D rotary positions (one half of each head rotates by column, the other
by row) and attention in both directions. Matrices are 8-bit and go through the same tensor-op multiply as prefill
(section 10). Attention is one fused <b>flash-attention</b> kernel built on Metal 4 cooperative tensors: each SIMD group owns
32 queries and walks the keys in blocks of 64, keeping scores, running maximum and output in registers. That beat the
chain of prefill-attention kernels by 12 % (151 → 132 ms at 280 tokens).</p>
{fig(vt, "GPU time per image by token budget (--image-tokens). Attention dominates at large budgets: its cost grows with the square of the patch count.")}
<h3>13.3 In the language model</h3>
{fig(vmask, "Placement and attention mask of one image. BOI and EOI mark its start and end.")}
<ul><li><b>The mask matters.</b> With a causal-only mask the next-token distribution after an image moved by KL 0.34 and the top
token changed at 13 % of text positions. With the per-query limit the engine matches the reference within KL 0.01 (same top
token everywhere) at the text positions after two images.</li>
<li><b>An image run is computed whole</b>, in one forward pass. Prefill chunks end before a run that would not fit and grow
to at least the image budget.</li>
<li><b>Images have identities.</b> Each image token gets an id that is a hash of the preprocessed pixels, not a vocabulary
id. So the prompt cache needs no special case: a resent picture matches the cached one, regenerates and follow-up messages do
not run the tower again, and saved chats keep their images. Wherever the cache would cut a prompt inside an image, the cut
moves to the image's start.</li>
<li><b>Memory:</b> 0.67 GB of tower weights plus about 0.05 GB at 280 tokens (0.4 GB at 1,120). Without borrowing the text
model's scratch buffers it would need 0.34 / 1.32 GB more.</li></ul>
{example("what a picture costs in a chat", '''
<pre>280-token image:  tower 0.13 s  +  prefill of 282 tokens (~0.45 s)  ≈  0.6 s, once
context:          282 tokens of the 32K window, about as much as 200 words of text
later turns:      nothing (cached)</pre>''')}""")

    # 14 validation ------------------------------------------------
    s = Svg(110)
    s.box(0, 20, 180, 56, "HF transformers", "the official model code", MUTE)
    s.box(246, 20, 180, 56, "reference.py", ["plain NumPy, fp32"], AQUA)
    s.box(492, 20, 180, 56, "metal-g4 logits", "the engine", BLUE)
    for x in (180, 426):
        s.arrow(x, 48, x + 66, 48)
        s.arrow(x + 66, 48, x, 48)
    s.text(213, 40, "~1e-6", 10, bold=True)
    s.text(459, 40, "KL", 10, bold=True)
    s.text(336, 100, "Expected with an 8-bit model: mean KL ≈ 0.002 (fp16 cache) or 0.004–0.006 (int8 cache), same top token.", 10.5, INK2)
    val = str(s)

    section(14, "Knowing it is still correct", f"""
<p>A fast engine that is subtly wrong looks like a slightly worse model. So every kernel change is checked against a chain of
references.</p>
{fig(val, "Chain of trust.")}
<ul><li>Decode and prefill use <b>different kernels</b> and are compared with each other deep inside a long chat.</li>
<li>When only the order of floating-point sums changes, compare with an fp16 cache: with the int8 cache, tiny differences
flip roundings and grow to KL about 0.001.</li>
<li>Unit tests use synthetic data (formats, GPU kernels against CPU, sampler, RoPE re-rotation, attention).</li>
<li><b>Images</b> have their own chain: the Python reference's preprocessing and tower against Hugging Face, the engine's
resize against the reference (bit-identical), the GPU tower against the reference (cosine ≥ 0.999 on average), and whole
prompts with images end to end.</li>
<li>A <b>quality check</b> scores a quantised model against the 8-bit one on answers the 8-bit model wrote: ten text
prompts and four with drawn images (a note, a damage report, a portrait, a map).</li>
<li><b>Benchmarking discipline:</b> Low Power Mode off (it throttles the GPU about 2.5–3×), variants measured interleaved and
repeated, single numbers distrusted.</li></ul>""")

    # 15 rejected --------------------------------------------------
    section(15, "Measured and rejected", f"""
<p>These ideas were implemented or simulated, measured, and dropped. They are part of the design: they show where the limits are.</p>
{table(["Idea", "Result"], [
        ["4-bit KV cache (even with Hadamard rotation)", "quality collapses, KL about 0.26"],
        ["One KV scale per whole vector", "10× more error than one per 32"],
        ["Matrix-unit (MMA) decode attention for full layers", "correct, but 1.4–1.7× slower: staging and barriers cost more than the units save at 8 query rows"],
        ["Tensor-op decode attention", "correct, 1.7× slower"],
        ["Fused score + softmax kernel in prefill", "slower: the score multiply is compute-bound"],
        ["Skipping barriers and spin-waiting between dispatches", "5–10 % slower than plain barriers"],
        ["Prefetching weights into the system cache", "slower: the streaming reads evict what was prefetched"],
        ["Fusing attention with its reduce, or the o / down products with the following norm", "+1 and +4.7 ms per token: the single-threadgroup tail sits on the critical path"],
        ["qmv1 layout for every matrix", "slower in the full chain for qkv and o"],
        ["Vision attention on linear-layout cooperative tensors, or with larger tiles (128 queries; 64 × 64)", "slower than the old unfused kernels, or than 32 queries × 64 keys"],
        ["Speculative decoding with prompt lookup", "at most 1.05× on chat text: checking 4 tokens costs about 2× one token, and drafts rarely match"],
    ])}""")

    # 16 recap -----------------------------------------------------
    section(16, "Recap and glossary", f"""
<h3>Every optimisation on one page</h3>
{table(["Area", "Optimisation", "Mainly buys"], [
        ["Conversion", "fused qkv and gate_up; GPU-ready file layout", "speed, load time"],
        ["Weights", "4–8 bit block formats; q4k; activation-aware fit; per-matrix bit allocation; lossless QAT", "memory, speed, quality"],
        ["Unpacking", "magic-1024 nibble decoding", "speed"],
        ["KV cache", "int8 with scale per 32; V only in full layers; sliding ring", "memory"],
        ["Memory", "allocate once; ledger and residency set; 8 GB segments", "reliability"],
        ["Decode matrices", "coalesced layouts; K-split and qmv1; fused GeGLU, softcap and QKV prep", "decode speed"],
        ["Decode attention", "split-K; online softmax in registers; K re-derivation; k_norm folding; split P·V; split length by context", "long-chat speed"],
        ["Prefill", "tensor-op multiply and attention; bf16 activations; fp32 queries", "prompt speed"],
        ["CPU", "pre-encoded command buffers; partial-sort sampler", "speed"],
        ["Chat", "prefix reuse; checkpoint; context shift; SSD cache with LRU; cancellable prefill", "waiting time"],
        ["Images", "exact preprocessing; fused tower attention; borrowed scratch; hashed image ids in the cache", "image input at little cost"],
    ])}
<h3>Glossary</h3>
{table(["Term", "Meaning"], [
        ["token", "a word piece; the unit the model reads and writes"],
        ["logits", "raw scores for every possible next token"],
        ["prefill / decode", "processing the prompt / generating one token at a time"],
        ["KV cache", "stored keys and values of past tokens"],
        ["quantisation", "storing numbers in fewer bits"],
        ["fp32, fp16, bf16", "32-bit float; 16-bit float with more precision; 16-bit float with fp32's range"],
        ["KL divergence", "distance between two probability distributions; 0 means identical"],
        ["kernel / dispatch", "a GPU function / one launch of it over a grid of threads"],
        ["barrier", "a point where threads (or dispatches) wait for each other"],
        ["regenerate", "asking the frontend for a different reply to the same prompt"],
        ["vision tower, soft token", "the image encoder; one of its output vectors, used in place of a token embedding"],
    ], "small")}""")


# ------------------------------------------------------------------ page
CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm; background: #161618;
  @bottom-right { content: counter(page); font: 9px -apple-system, Helvetica; color: #85858b; }
  @bottom-left { content: "metal-g4, explained"; font: 9px -apple-system, Helvetica; color: #85858b; } }
@page :first { @bottom-right { content: none; } @bottom-left { content: none; } }
html { background: #161618; color-scheme: dark; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; box-sizing: border-box; }
body { margin: 0; font: 10.5pt/1.5 -apple-system, Helvetica, Arial, sans-serif; color: #ececec; }
.cover { height: 255mm; display: flex; flex-direction: column; justify-content: center; break-after: page; }
.cover h1 { font-size: 44pt; margin: 0; letter-spacing: -1px; }
.cover .sub { font-size: 16pt; color: #b4b4b8; margin: 6px 0 28px; line-height: 1.35; }
.cover .rule { width: 80px; height: 5px; background: #338ced; margin-bottom: 22px; }
.stats { display: flex; gap: 12px; margin: 26px 0 36px; }
.stat { flex: 1; border: 1px solid #38383e; border-radius: 8px; padding: 10px 12px; }
.stat b { display: block; font-size: 19pt; }
.stat span { font-size: 9pt; color: #b4b4b8; line-height: 1.3; display: block; }
.toc { break-after: page; }
.toc a { display: flex; gap: 12px; padding: 7px 0; border-bottom: 1px solid #2e2e33; color: #ececec; text-decoration: none; font-size: 12pt; }
.toc a i { font-style: normal; color: #338ced; width: 26px; font-weight: 600; }
section { break-before: page; }
section.first { break-before: auto; }
h2 { font-size: 19pt; margin: 0 0 12px; padding-bottom: 7px; border-bottom: 2px solid #338ced; line-height: 1.2; }
h2 i { font-style: normal; color: #338ced; margin-right: 10px; }
h3 { font-size: 12.5pt; margin: 18px 0 6px; break-after: avoid; }
p { margin: 7px 0; } ul, ol { margin: 7px 0; padding-left: 20px; } li { margin: 3px 0; }
figure { margin: 13px 0; break-inside: avoid; }
figure svg { display: block; }
figcaption { font-size: 8.8pt; color: #a0a0a6; margin-top: 7px; border-left: 3px solid #44444a; padding-left: 8px; line-height: 1.4; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.3pt; break-inside: avoid; }
th, td { text-align: left; padding: 4.5px 8px; border-bottom: 1px solid #333338; vertical-align: top; }
th { border-bottom: 1.5px solid #6a6a70; font-weight: 600; }
table.num td, table.num th { text-align: right; font-variant-numeric: tabular-nums; }
table.num td:first-child, table.num th:first-child { text-align: left; }
table.small { font-size: 8.4pt; } table.small td, table.small th { padding: 3px 5px; }
code { font: 8.8pt Menlo, monospace; background: #2a2a2f; padding: 0 3px; border-radius: 3px; }
pre { font: 8.6pt/1.5 Menlo, monospace; background: #121214; border: 1px solid #333338; border-radius: 5px; padding: 8px 10px; white-space: pre-wrap; margin: 6px 0; }
.ex { background: #1b2029; border: 1px solid #2c3c55; border-radius: 8px; padding: 9px 13px; margin: 12px 0; break-inside: avoid; }
.exh { font-size: 8.8pt; font-weight: 700; color: #7ab6f5; margin-bottom: 3px; }
.note { border-radius: 8px; padding: 8px 12px; margin: 12px 0; font-size: 9.8pt; break-inside: avoid; }
.note.key { background: #10322d; } .note.warn { background: #372b11; }
"""


def page():
    SECTIONS.clear()
    build_sections()
    cover = """<div class="cover"><div class="rule"></div><h1>metal-g4, explained</h1>
<div class="sub">An inference engine for single-user chat on Gemma 4 31B,<br>from the ground up: what it does,
how it is built, and every optimisation in it.</div>
<div class="stats">
<div class="stat"><b>~28</b><span>tokens per second decode at short context (~31 is the bandwidth limit)</span></div>
<div class="stat"><b>~20.7 GB</b><span>total GPU memory at 32K context, all allocated at startup</span></div>
<div class="stat"><b>0.04 s</b><span>to start a regenerate, from the prompt cache</span></div></div>
<p style="color:#a0a0a6;font-size:9.5pt">Reference machine: Apple M5 Max, 40-core GPU, 48 GB. Performance and quality figures are the
project's own measurements as recorded in README.md and CLAUDE.md; they were not re-measured for this document and
come from different stages of development. Quality figures use a community finetune where noted. The small
worked examples are computed when the document is built.</p></div>"""
    toc = '<div class="toc"><h2>Contents</h2>' + "".join(
        f'<a href="#s{n}"><i>{n}</i>{html.escape(t)}</a>' for n, t, _ in SECTIONS) + "</div>"
    body = "".join(f'<section id="s{n}" class="{"first" if n == 1 else ""}"><h2><i>{n}</i>{html.escape(t)}</h2>{b}</section>'
                   for n, t, b in SECTIONS)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>metal-g4, explained</title>'
            f"<style>{CSS}</style></head><body>{cover}{toc}{body}</body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "guide.pdf"))
    ap.add_argument("--html", help="also keep the intermediate HTML here")
    a = ap.parse_args()
    doc = page()
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "build") if os.path.isdir(os.path.join(ROOT, "build")) else None) as d:
        src = a.html or os.path.join(d, "guide.html")
        with open(src, "w") as f:
            f.write(doc)
        if not os.path.exists(CHROME):
            sys.exit(f"Google Chrome not found at {CHROME} (set $CHROME)")
        r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--user-data-dir={os.path.join(d, 'profile')}",
                            f"--print-to-pdf={os.path.abspath(a.out)}", "file://" + os.path.abspath(src)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(a.out):
            sys.exit("Chrome failed:\n" + r.stderr)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
