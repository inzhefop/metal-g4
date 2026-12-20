# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`metal-g4`: a custom inference engine for **single-user chat** on **Gemma 4
31B dense** (text only), specialised for an Apple M5 Max (40-core GPU, 48 GB unified memory,
~566 GB/s measured peak GPU read bandwidth). C++20 core, Objective-C++ Metal host code,
hand-written `.metal` kernels (prefill GEMM uses Metal 4 tensor ops / MetalPerformancePrimitives
`matmul2d`). Goals in priority order: no memory surprises (everything allocated at init), low
memory footprint, maximum single-stream throughput.

**Single-user chat is the product scope:** one person, one chat at a time, driven by
an OpenAI-compatible frontend. Optimise for that (long chats,
regenerates / edits at the end, modern samplers, activation-aware quantization); don't add batching,
multi-tenant scheduling or auth unless asked. Binary and project are `metal-g4`; the file formats
(`.g4m`, `.g4kv`, `.g4im`), `G4_*` env vars and internal names (`g4core`, namespace `g4`) keep `g4`.

**Generic by design:** metal-g4 runs any Gemma 4 31B dense checkpoint — Google's `google/gemma-4-31B-it`
or any finetune with the same architecture. Nothing defaults to a particular model (no default
`-m`, not in `defaults.conf` either); docs and examples use the official checkpoint. Several measurements
below were made with a community finetune (called "the finetune" below) and
say so; they are data, not a recommendation.

**All program data stays inside the repo** (user requirement; both folders git-ignored): `models/`
(converted .g4m) and `cache/` (`cache/hf` downloads, `cache/kv` prompt-cache states). The binary
finds them via `G4_ROOT_DIR` (= CMake source dir, compiled in; `data_path()` in util/common.h).
Never write program data to `~/.cache` or other system locations.

## Commands

```sh
cmake -S . -B build && cmake --build build -j 12        # builds metal-g4, metal-g4-tests, build/metal-g4.metallib
./start.sh <metal-g4 args>                               # same as build/metal-g4, but checks tools + builds first;
                                                         # prepends defaults from defaults.conf ([all], [<command>]);
                                                         # defaults.conf is local (git-ignored), created as a template if missing
./build/metal-g4-tests [json|quant|sampler|vision|gpu|kv_rope|attn] # unit tests (synthetic data, no model needed)
./build/metal-g4-tests perf | perf_prefill | perf_attn   # kernel throughput at real shapes (not pass/fail)

./build/metal-g4 convert google/gemma-4-31B-it --quant q4k # -> models/gemma-4-31B-it-q4k.g4m (-o overrides)
      # [--group 32|64|128] [--embed-quant qN] [--override down=q6,qkv@0-5=q8] [--no-qat]
      # [--imatrix cache/<model>.g4im] [--legacy-quant]
./build/metal-g4 calib -m <q8 model> -f a.txt[,b.txt] -o cache/<name>.g4im # activation stats for --imatrix
      # text files of your own (~15K tokens of chat-formatted text is enough, <bos> separates documents)
./build/metal-g4 quant-eval <repo> --imatrix cache/<name>.g4im [--layers 0,30,59] [--rows 512] # compare 4-bit formats
./build/metal-g4 quant-alloc <repo> --imatrix cache/<name>.g4im --budget 0.495G # per-tensor bits; prints convert flags
./build/metal-g4 convert-vision google/gemma-4-31B-it    # -> models/gemma-4-31B-it.g4v (vision tower, q8,
      # 0.67 GB; convert writes it too unless --no-vision); tools/check_g4v.py checks it against the checkpoint
./build/metal-g4 preprocess img.png [--image-tokens 280] [-o out.bin] # image -> patch grid (dev; see Validation)
./build/metal-g4 vision-features --vision gemma-4-31B-it --image img.png [--image-tokens 280] [-o f.bin] [--runs N]
      # GPU vision tower -> soft tokens (dev); with -m MODEL it runs inside the Engine on lent buffers
      # run/serve/bench/logits: --vision [FILE] loads the tower at startup (bare: <model stem>.g4v or
      # models/<source repo>.g4v, else Google's base tower, noted at startup), --image-tokens N = max per image
      # run ... --vision --image a.jpg[,b.png] -p "..."   (images lead the first user message)
      # logits ... --vision --image a.png --ids "... 258880 ..."   (each 258880 -> BOI + soft tokens + EOI)
./build/metal-g4 help [command]                           # overview / per-command options (util/term: logo, colors)
./build/metal-g4 info  <model.g4m>
./build/metal-g4 models                                  # converted models, downloads, saved-chat sizes
./build/metal-g4 rm <model | org/repo> [--yes]           # delete a model + its cache/kv states, or a download
./build/metal-g4 rm --cache [model] [--yes]             # delete only saved chats (cache/kv) of one / all models
./build/metal-g4 run   -m <model.g4m> -p "prompt" [--temp 0] [-n 256] [--ctx 32768] [--kv q8|f16] [-i] [--think]
      # prompt cache: [--cache-size 16G (0 = no disk cache)] [--cache-dir cache/kv] [--cache-min 1024] [--no-checkpoint]
./build/metal-g4 serve -m <model.g4m> [--host 127.0.0.1] [--port 8080] [--think] [--idle-save 30] [--unload-after 10] [--vision]
      # [--temp --top-k --top-p --min-p --rep-pen]: sampler defaults for parameters a request omits
      # OpenAI-compatible API (+ the same --ctx/--kv/--cache-* flags); any client: URL http://127.0.0.1:8080/v1,
      # context size ≤ --ctx
      # run/serve: --drafter REPO|DIR [--spec-nodes 15] [--no-spec]: speculative decoding (runtime/spec.h);
      # run -i: /spec toggles it
./build/metal-g4 convert-drafter NeuR0mancR/Scotoma-2-31B-MTP   # -> models/Scotoma-2-31B-MTP.g4d (q4, 0.25 GB);
      # --drafter then takes the name, the repo id (finds the .g4d) or a path
./build/metal-g4 spec-check -m <model.g4m> --drafter REPO|DIR --ids "..." --kv f16  # tree verify / accept /
      # GPU drafter vs plain paths + CPU drafter (expect KL ≤ ~3e-4 for the tree, ≤ ~0.03 for the q4 drafter)
./build/metal-g4 chat-template --messages msgs.json [--think]    # debug: print the Gemma 4 rendering
./build/metal-g4 bench -m <model.g4m> [--prompt 512] [--gen 128] # prints wall and GPU ms/token
      # [--verify 16]: GPU time of 1..N-token forwards at depth --prompt (verification cost)
./build/metal-g4 logits -m <model.g4m> --ids "2 105 ..." -o out.bin [--decode | --all | --verify N]
      # --verify N: chunks of N tokens with every row's logits (Engine::forward_rows, tensor-op matvec)
      # prompt-cache check: [--warm IDS [--reply IDS] [--via-disk --cache-dir DIR]] (see Validation)
./build/metal-g4 ppl   -m <model.g4m> -f text.txt                # see caveat below
./build/metal-g4 tokenize (-m <model.g4m> | --tokenizer tokenizer.json) "text"
```

Unknown options are an error: `cmd_options()` in main.cpp lists what each command accepts — add a
new flag there too (and to its help text). `start.sh` passes `[all]` defaults between `--defaults-all` /
`--defaults-end`; a command drops those it doesn't take (`Args::soft`).

`convert` takes any HF repo id (`org/name[@rev]`, `$HF_TOKEN` for gated) or local dir. Downloads
resume into `cache/hf/<org>/<repo>`; a `.g4-manifest` there makes later runs offline. `-m` and
`info` accept a path or a bare name from `models/` (e.g. `-m gemma-4-31B-it-q4k`). Finetunes work if the architecture matches — `ModelConfig::from_hf` rejects
anything else with the exact mismatch. QAT checkpoints (`google/gemma-4-31B-it-qat-q4_0-unquantized`)
are auto-detected and stored losslessly as q4 sym/g32.

Debug env vars: `G4_NO_MPP=1` (fp32 simdgroup GEMM instead of tensor-op GEMM for prefill),
`G4_SKIP=prep,attn,norm,qkv,o,gu,down,lm` (drop dispatches; for GPU-time profiling only),
`G4_NO_TC_ATTN=1` (scalar prefill attention instead of tensor ops), `G4_AP_PREC=f16` (fp16 Q in tensor-op prefill
attention: ~20% faster at 32K but less accurate at sensitive tokens; default f32),
`G4_SPLIT=N` (keys per full-layer decode-attention split; default by context, `decode_split_len`), `G4_SPLIT_SWA=N` (keys per
sliding-layer attn2 split, multiple of 32, default 32), `G4_ATTN1=1` (old attn kernel for sliding
layers too), `G4_NO_FUSE=1` (separate QKV-projection and prep dispatches), `G4_KSPLIT_N=N` (use K-split
matvec for outputs ≤ N rows, default 8192, 0 disables), `G4_QMV1=0` (decode gate_up / down on
`qmv` / `qmv_ks` instead of `qmv1_*`), `G4_NO_TC_MV=1` (2..16-token chunks on `qmv` / GEMM instead of
`qmv_tc`), `G4_METALLIB=path`, `G4_NO_KEEP_RESIDENT=1` (no residency keeper, see below).

**GPU residency after idle** (measured 2026-12-20): ~2 s after the last command buffer macOS evicts the
residency set; the next commit then waits ~10 ms per GB before the GPU starts (19 GB: 200–300 ms;
a swipe after reading the reply took 0.4 s instead of 0.04). `requestResidency` on demand blocks
just as long. `Gpu::make_resident` therefore starts a thread that re-requests residency every
second (~0 ms per call while resident, no GPU work): swipe after 3–60 s idle 0.40 → 0.05 s, decode
speed unchanged. Intervals ≤ 2 s keep it resident, 3 s does not; an empty command buffer does not help.

## Validation (do this after any kernel / forward-pass change)

Chain of trust: HF transformers ⟷ `tools/reference.py` (fp32 numpy, verified layer-by-layer to
~1e-6 with `tools/hf_layer_check.py`) ⟷ engine (`metal-g4 logits` + `tools/compare_logits.py`).
Images: `tools/hf_vision_check.py --image a.jpg [--image b.png] [--image-tokens N]` checks the
reference's preprocessing (bit-identical), soft tokens (rel 1e-5) and the first 6 text layers with
images and the bidirectional block mask (rel ~3e-5; it also prints how far a causal-only mask is off,
~0.1) against HF; needs the hf_layer_check venv plus torchvision. `tools/check_preprocess.py` compares the
engine's decode + resize (`metal-g4 preprocess`) with the reference on generated PNGs (all EXIF
orientations, alpha, gray, palette, extreme aspect ratios, every budget): bit-identical. Known,
accepted differences: JPEG (ImageIO ≠ libjpeg: real photos ≤ 2 levels, 4:2:0 sharp synthetic edges
much more) and 16-bit PNG (PIL saturates 16-bit gray to 255; the engine scales).
`tools/check_vision.py --vision <g4v> --model cache/hf/google/gemma-4-31B-it --image a.png [--image-tokens N]`
compares the GPU tower (`vision-features`) with the reference on the same pixels: expect cos mean ≥ 0.999,
min ≥ 0.98 at 280 (rel RMS ~0.03; q8 weights + bf16 GEMM inputs). The tower is unstable on flat areas:
±2-level pixel noise moves sky / blank-wall tokens to cosine −0.1…0.3 *in the fp32 reference itself*,
so test with PNGs (a JPEG decoded by ImageIO vs PIL fails for that reason, not because of the kernels).
`--vision` must leave text output bit-identical (`cmp` of `logits` with and without it).
End to end (after touching image tokens / masks): `reference.py --ids "$IDS" --image a.png --image b.png`
with IDS holding one 258880 per image, vs `metal-g4 logits --vision --image a.png,b.png --ids "$IDS"`
(`--all --chunk 1024` for every position; `--chunk 384` makes a chunk end before an image). Measured
(q8, folder.png + wide.png, 524 tokens): last position KL 0.0000; text positions mean KL 0.011, 100%
top-1; image positions KL ~0.65 (their logits are never sampled; they amplify the tower's q8 error);
`--from <after last EOI> --decode` KL 0.003. A causal-only mask gives text KL 0.34 / 87% top-1.

```sh
S=/tmp/g4val; mkdir -p $S; M=<model.g4m>
IDS="2 $(./build/metal-g4 tokenize -m $M '<|turn>user
Explain why the sky is blue, briefly.<turn|>
<|turn>model
')"
./build/metal-g4 logits -m $M --ctx 4096 --quiet --decode --ids "$IDS" -o $S/dec.bin # decode path
./build/metal-g4 logits -m $M --ctx 4096 --quiet --ids "$IDS" -o $S/pre.bin      # prefill (last pos)
python3 tools/reference.py --model cache/hf/google/gemma-4-31B-it --ids "$IDS" --out $S/ref.npy
python3 tools/compare_logits.py $S/ref.npy $S/dec.bin
python3 tools/compare_logits.py $S/ref.npy $S/pre.bin --last
```

Expected with a **q8** model: decode mean KL ≈ 0.002 (`--kv f16`) / 0.006 (`--kv q8`), 100% top-1
(finetune q8: 0.0017 / 0.0042). Lower quants are far off on the prompt positions of this check
(finetune q5: mean KL 0.13) — judge them with the answer-position KL below, not with this.
**Comparing two engine variants** (kernel / split / reduction-order changes): use `--kv f16` deep
in a long context (`logits --from K --decode`). With the Q8 KV cache any change in fp32 summation
order flips int8 roundings of newly written K/V and the difference grows to mean KL ~1e-3 (max
logit diff ~4, 1–2% top-1 flips at 14.7K) even for pure reordering (128- vs 129-key splits); with
f16 KV the same change is KL ~5e-7. Bit-identical output (`cmp`) is the strongest check when the
arithmetic order is unchanged.
`reference.py --kv-sim ...` simulates KV-cache quantisation schemes end-to-end before implementing
them. System `python3` needs user site-packages (numpy, tokenizers) — don't run it with `-I`.

**Prompt cache check** (after touching rewind / checkpoint / save / load): compare a fresh prefill
of IDS with the same IDS reached through the cache; expect KL ≤ ~1e-3 and the `reused` count shown.
Use > 1,536 tokens so the sliding ring wraps. `P` = prompt ids, `R` = ~900 "reply" ids:
`metal-g4 logits --ids "$P"` (fresh) vs `--warm "$P_minus_300" --ids "$P"` (append),
`--warm "$P" --reply "$R" --ids "$P"` (regenerate via checkpoint; with `--no-checkpoint` it must fall
back to reused 0), and the same two with `--via-disk --cache-dir <tmp>` (reload from SSD).
With images (`--vision --image a.png,b.png`; in id lists `@N` = image N, `@N/` = without its EOI):
the same five checks on P = image, ~1.4K text tokens, image, question gave KL 0.0000 each. Snapping:
`--warm X --ids X` with X ending in `@1/` must reuse up to the image start and recompute the whole run,
bit-identical to `--warm <X up to BOI> --ids X`; context shifts that drop or keep an image reuse.

**Quality check** (`tools/quality_check.py --ref <q8 model> --model <tested model>`, ~14 min at full
power incl. model loads; needs a q8 conversion): part 1 scores the tested model on 10 varied
prompts against answers the q8 model wrote (2026-12-01, the finetune q4k + imatrix + 3% allocation: mean KL 0.0286, p95 0.125,
top-1 93.4%, per-scenario 0.016–0.044); part 2 compares decode vs prefill kernels on the model's
own answer ~17.5K tokens deep (`metal-g4 logits --from K --decode|--all`; expected KL < 1e-3, top-1 100%;
measured 0.00006 / 100%). Part 3 (`--parts 3` alone; ~8 more min with a q8 reference): four scenarios with
images drawn by Pillow (note, damage report, portrait, map + note), scored like part 1 with `--vision`
(both models get the same soft tokens), then decode vs prefill after two images. 2026-12-16, Google's
model, plain q4k (no imatrix) vs q8: text 0.0779 / top-1 92.5%, images 0.0902 / 90.8% (per-scenario
0.074–0.107), decode vs prefill 0.00009 / 100% — image context is about as sensitive as text. q8 vs q8 gives
exactly 0 (checks the position offsets). `run --raw` places images at `<|image|>` in the text.

**Server / chat template** (after touching `src/server/`): `python3 tools/check_chat_template.py`
compares `metal-g4 chat-template` with the model's `chat_template.jinja` byte for byte (needs jinja2).
Then start `metal-g4 serve` and check a cold request, a regenerate (same messages → `cache_n` = prompt − 1),
a follow-up turn, a stop string, a client abort during prefill (the resend reuses the computed part)
and Ctrl-C (saves, exit 0). With `--vision` repeat the first three with image_url parts (each image is
decoded once: one "image N:" log line per new image) and check the 400s (web URL, bad base64, not an
image, literal `<|image|>`; any image without `--vision`).

**Quality evaluation caveat:** the instruction-tuned checkpoint is degenerate on teacher-forced
text it didn't write (raw or chat-wrapped prose gets PPL in the millions — this is genuine HF
behaviour, verified, not an engine bug). `metal-g4 ppl` is therefore only meaningful for base models.
Compare quantisations by KL vs a q8 model on answers the model generated itself
(`metal-g4 logits --all` over prompt+answer, score answer positions). Reference numbers (6 prompts,
896 tokens): q6 KL 0.0036, q5 0.0077, q4 (PTQ affine g64) 0.034, QAT-q4 0.022. the finetune quantises
worse (4 prompts, 584 answer tokens): q6 0.0063, q5 0.0215, q4 0.083 (top-1 91%); decode 19.0 /
21.7 / 24.6 tok/s.

**Activation-aware quantization** (`model/imatrix.h`, `quant.cpp` `quant_group`): `metal-g4 calib`
records mean x² per input channel of every quantized matmul (engine `act_stats` mode, `accum_sq`
kernel after each producer); the converter weights each group's rounding error by it and picks
scale/bias by a weighted least-squares fit over 17 candidate scales plus the old min/max shrinks
(default `lsq` search; `--legacy-quant` = old). Channel importance spreads up to 15000× the mean
(down_proj inputs), which is why it matters. the finetune q4 (same 17.62 GB): legacy 0.0836, lsq
0.0749, lsq + imatrix 0.0445 (calibrated on q8 with 15K tokens: 3 generated replies + README +
CLAUDE.md in chat format; eval prompts are different characters).
QAT exact-grid tensors ignore the imatrix (they are stored losslessly).
`q4k` (`--quant q4k`, same 4.5 bpw): 0.0358 KL (top-1 94.2%) vs 0.0445 for imatrix q4a_g64;
decode ~7% slower in Low Power Mode (extra 6-bit unpack per 32 weights), prefill equal.
`metal-g4 quant-eval` (convert/quant_eval.cpp) ranks formats by activation-weighted error without
kernels: q4k beat non-uniform IQ4_NL/IQ4_XS-style codebooks in every class (−29…−40% vs q4a_g64).
Per-tensor allocation (`metal-g4 quant-alloc`, greedy on activation-weighted relative error per byte,
q4k → q5 → q6, embed q6 → q8): +3% (0.53 GB) mostly upgrades `o` and late-layer `qkv`; KL
0.0358 → 0.0304, p95 0.198 → 0.145 (18.15 GB). Pass the printed flags through bash
(`bash -c "... $(cat cache/<model>-alloc.txt)"`): zsh does not word-split `$VAR`.

## Architecture facts that drive the design (verified against HF modeling_gemma4.py)

- 60 layers, hidden 5376, FFN 21504 (GeGLU, gelu_tanh), vocab 262144, tied embedding, final logit
  softcap 30, embed scale = bf16(sqrt(5376)) = 73.5 (matters: the residual stream keeps it).
- Layer pattern 5 × sliding + 1 × full (layers 5, 11, …, 59 are full).
  - Sliding: 32 Q heads / 16 KV heads, head_dim 256, window 1024 (keys with `kp > qp - 1024`),
    RoPE θ=10k on all dims.
  - Full: 32 Q heads / 4 KV heads, head_dim 512, "proportional" RoPE θ=1M on only the first 64
    of 256 frequency pairs (inv_freq denominator is the full 512).
- `attention_k_eq_v`: full layers have **no v_proj**. V = rmsnorm(k_proj x) without weight;
  K = rope(V * k_norm.w). The engine caches only V for full layers and re-derives K inside the
  attention kernel (halves long-context KV memory; RoPE from a fp16 cos/sin table).
- RMSNorm weights are used as-is (`x̂ * w`, not Gemma 3's `1 + w`); q_norm/k_norm weights are
  constants per layer (k_norm ≈ 0.12 / 0.06 acts as the attention scale). Attention scale is 1.0.
  No attention softcap. Each layer ends with `x *= layer_scalar`.
- Matmul inputs have extreme outlier channels (max/rms up to ~2000 at BOS); this is why 4-bit PTQ
  is lossy and why per-vector int8 KV failed (see kvcache.h).
- Chat format: `<bos><|turn>user\n…<turn|>\n<|turn>model\n`; EOS ids {1, 106, 50}. The model emits
  a `<|channel>…<channel|>` thinking block (empty unless a system turn contains `<|think|>`); the
  CLI hides it (`--think` shows it on stderr).
- Vision (image input: `run --image` / `/image` in `run -i`, `serve --vision` image_url parts, prompt
  cache — `tools/reference.py --image` is the reference). Every
  Gemma 4 31B checkpoint seen so far ships the same tower (the finetune's is byte-identical to Google's).
  - Preprocessing: RGB (alpha composited onto white), aspect-preserving resize so that at most
    `max_soft_tokens` × 9 16×16 patches fit, sides floored to multiples of 48; `max_soft_tokens`
    ∈ {70, 140, 280 (default), 560, 1120}. Resize = torchvision uint8 antialiased bicubic (a = −0.5,
    horizontal then vertical pass, int16 fixed-point weights at the largest precision with
    max weight · 2^(p+1) < 2^15, round to uint8 between passes) — not PIL's 22-bit variant (±2 off).
    Pixels /255, then 2(x − 0.5). Patch values ordered (row, col, channel); positions (x, y).
  - Encoder: 27 layers, hidden 1152, MLP 4304 GeGLU (gelu_tanh), 16 heads × 72, no GQA, scale 1.0,
    bidirectional; Gemma-style norms (input / post_attention / pre_ff / post_ff), q_norm and
    k_norm with weights, v_norm without. Axial 2D RoPE θ=100: dims [0, 36) rotated by x, [36, 72) by y
    (rotate_half within each 36-dim part, 18 frequencies). Patch embed: Linear 768→1152 + learned
    x and y tables (2 × 10240 × 1152). Weights are `*.linear.weight` (ClippableLinear, unclipped).
  - Soft tokens: 3×3 average pool by position (row-major over the pooled grid), × √1152, then
    (h − std_bias) · std_scale, RMSNorm without weight, Linear 1152→5376 (`embed_vision`). They
    replace the placeholder embeddings **unscaled** (no ×73.5).
  - Prompt: the template emits `<|image|>` (258880) per image part; it expands to
    BOI 255999 + N × 258880 + EOI 258882. Only the 258880 run is an image block: on **sliding layers**
    its tokens see each other bidirectionally (still within the 1024 window); full layers stay
    causal; BOI/EOI are causal text. Positions are plain 1D.

## Code map

- `src/convert/` — HF download (libcurl), mmap safetensors reader, converter. Converter fuses
  `[q;k;v]` (sliding) / `[q;k]` (full) into one `qkv` matrix and `[gate;up]` into `gate_up`.
- `src/model/` — `ModelConfig` (validated shapes), `.g4m` format (`format.h` documents layout),
  quantizer (`quant.h` documents the block format), tokenizer (BPE + byte fallback, matches HF).
- `src/model/vision.*` — `VisionConfig`, `.g4v` format (layout documented there; `G4vHeader::validate`
  checks every tensor shape), `find_vision_file` (`<model stem>.g4v`, then `models/<source repo>.g4v`).
  `src/vision/image.*` — ImageIO decode (raw 8-bit pixels without colour management like PIL, else drawn
  on white; EXIF orientation; PIL's alpha-composite formula) and Gemma 4 preprocessing (torchvision-exact
  resize, patches).
- `src/runtime/vision_tower.*` + `kernels/vision.metal` — `VisionTower`: q8 weights in one buffer,
  patch embed on the fp32 `qmm` (exact pixels), other GEMMs on `qmm_mpp`, attention fused in
  `kernels/vision_flash.metal` (`vis_flash`: flash attention on Metal 4 cooperative tensors, one
  simdgroup per 32 queries, 64-key blocks, fp16 Q/K/V/P, fp32 softmax and O; head_dim 72 padded to 80;
  `G4_VIS_FLASH=0` = old unfused path on `ap_bgemm_*` + `ap_softmax_f16`), `vis_prep` (q/k/v norms +
  axial RoPE), `vis_pool`. 280 tokens: 132 ms GPU (unfused 151), 1120: ~1.5 s (1.57). MPP lessons:
  linear-layout cooperative tensors convert on every run() (slower than unfused); `reduce_rows` and
  input cooperative tensors need `execution_simdgroup` (no multi-simdgroup tiles); a destination →
  left-input handoff (`get_left_input_cooperative_tensor`) works for half but gave wrong results with
  fp32 Q; larger tiles (128 queries, 64×64) were slower. Accuracy vs unfused: folder.png 280 cos mean
  0.99956 / min 0.989; LM text KL 0.0094 vs 0.0112. Inside the Engine (`--vision`) it borrows the text activation / prefill-attention buffers
  (sized to the max of both; `VisionTower::shareable_scratch`), so it costs 0.67 GB weights + ~0.05 GB
  (280) / ~0.4 GB (1120) instead of +0.34 / +1.32 GB scratch. It must only run between forward passes.
- Image tokens in the Engine (`add_image`, `prepare_images`, `stage_chunk`): an image is BOI +
  n_soft × id + EOI, id = `kImageIdBase` | hash(preprocessed pixels, tower key) — never a vocab id, so
  hist / prompt cache / saved states treat it as content. The tower runs lazily in the forward() that
  computes the run; soft tokens are kept on the host (~6 MB per 280-token image) while the image is in
  the cache. Per chunk: image tokens are written as `0x80000000` and `embed` copies `image_soft_tokens`
  row t instead (unscaled); `qlim[t]` = last key a query sees, read by `ap_softmax` on sliding layers
  only (`APParams::lim`). A chunk with image tokens always takes the GEMM / tensor-op path, never
  `qmv` or the decode buffers. A run is computed whole in one forward() (chunks end before a run that
  would cross them; the chunk is raised to ≥ --image-tokens); continuing one from the cache is an error.
- `src/runtime/` — `Gpu` (device, pipeline cache, allocation ledger, residency set) and `Engine`
  (memory plan, segmented weight load, forward-pass encoding, debug switches). `main.cpp` = CLI.
- `src/kernels/` — `shared.h` holds param structs shared by host and Metal (keep layouts in sync).
  `qmv.metal` decode matvec (+ fused GeGLU / softcap epilogues, K-split variant), `qmv_tc.metal`
  2..16-token matvec on the matrix units (verification, short prompt tails), `qmm_mpp.metal`
  prefill GEMM on tensor ops (bf16 activations read from device × fp16-dequantized weight tile in
  threadgroup memory → fp32), `qmm.metal` fp32 fallback GEMM (`G4_NO_MPP`), `norm.metal`
  embed/rmsnorm/add_norm/qkv_prep/geglu/softcap/to_bf16, `attn.metal` attention + split-K reduce.
- Speculative decoding (`--drafter`; drafter weights: `model/drafter.*` layout + `.g4d` file from
  `metal-g4 convert-drafter`, or a checkpoint folder quantised at init): `runtime/spec.*` `Decoder` (run's `generate`, the server loop;
  `next()` / `finish(keep_last)` replace sample + forward) drafts a static rank tree (`kTreePaths`,
  fitted with `mtp-eval --k 7`) level by level with `Engine::draft` (Gemma 4 assistant on the GPU:
  `load_drafter` quantises it to q4a_g64 at init, `encode_draft` runs it on the target's kernels
  and reads the target's last sliding / full layer K/V), verifies it with `Engine::verify_tree`
  (tree mode: `AttnParams::tree` + `TreeInfo` — per-node RoPE position and ancestor mask in `attn` /
  `qkv_prep`) and walks it with the normal sampler (lossless in distribution; greedy matches plain decoding up to near-ties ~0.01 apart, since
  verify rows run on `qmv_tc`, not `qmv`), then
  `accept_tree` moves the path's K/V into place on the CPU. Falls back to plain steps near --ctx.
- `src/runtime/prompt_cache.*` — `PromptCache`: chooses memory vs. disk reuse per prompt, decides
  when to save (switching conversations, `save()` on exit / idle — never per token), append vs.
  replace vs. new entry, LRU eviction under `--cache-size` (budget covers all models under the dir),
  context shift detection (`find_shift`: prompt = cache with a middle block removed).
  Engine side (`engine.mm`): `reusable_prefix` / `rewind` / `checkpoint`, `save_state` / `load_state`,
  `shift_reusable` / `shift` (CPU work on the shared KV buffers; K re-rotation in `kv_rope.h`). A shift
  may start from the checkpoint ring instead of the live one (`shift(at, n, reuse)` goes back to it
  first): a summary request sent after the chat leaves its prompt and output after the kept messages.
- `src/server/` — `metal-g4 serve`: `http.*` (minimal HTTP/1.1, one thread per connection, SSE,
  disconnect detection), `chat_template.*` (port of Gemma 4's Jinja template; a trailing assistant
  message is continued, not closed), `server.*` (OpenAI endpoints; one generation at a time under a
  mutex, abort = client disconnect, also between prefill chunks; idle / shutdown save of the prompt
  cache; thinking channel → `reasoning_content`). Resource saver (`--unload-after MIN`, default 10,
  0 = off): after MIN idle minutes the server saves and destroys Engine + PromptCache + Sampler
  (all GPU memory; footprint 19 GB → ~9 MB) and rebuilds them under the request mutex on the next
  generation request (2–6 s; the chat resumes from SSD). Requests are therefore parsed under the
  mutex (tokenizing needs the engine); `/v1/models` uses a stored n_ctx. `serve` re-execs itself
  once with `MallocLargeCache=0`, else libmalloc keeps ~90 MB of freed large blocks.
  Never call `log_info` while holding `ServeStats::mu` (the dashboard log sink locks it). Sampler (`runtime/sampler.h`): penalties + DRY →
  temperature → top-k → top-p → min-p → XTC; penalties over the last `penalty_last_n` non-special
  tokens. DRY breakers are per-token flags (token text contains a breaker string, or special);
  XTC never removes newline / special tokens. `metal-g4-tests sampler` checks both on a tiny vocab,
  and checks that `sample()` draws the same tokens as the old sort-everything sampler for the same seed.
  The sampler runs on the CPU between tokens (the GPU idles meanwhile): ~40K tokens survive the e^-20
  cut on real logits, so it only sorts what can be kept (min-p bound, widening logit bands for top-k /
  top-p, lazy partial sort) — 15–150 µs per token instead of 0.66 ms (defaults) / 2.3 ms (min-p, no top-k).
- Server images (`--vision`): `chat_messages_from_json` keeps image parts (`ChatPart::image`, url),
  the renderer emits `<|image|>` where the Jinja does and lists the urls (`ChatRender::images`);
  `Server::image_runs` accepts base64 `data:` URLs only, keeps the preprocessed images of the last
  request by URL hash (a chat resends all of them every time) and expands each 258880 token into
  the engine's run. 400 for images without `--vision`, undecodable images, web URLs, a literal
  `<|image|>` in text, audio / video parts.
- `src/server/dashboard.*`, `stats.h` — `metal-g4 serve --dashboard`: the server updates `ServeStats`
  (queue, prefill progress via the prefill cancel callback, every token, finish, SSD saves);
  a render thread draws it 8×/s on the alternate screen (orange / black theme on a black background;
  24-bit color if `COLORTERM` / `TERM_PROGRAM` says so, else xterm-256 with hand-picked palette indices); `log_info` is redirected into its log
  panel (`set_log_sink`). Test without a TTY via Python `pty.fork` (frames > pty buffer: read the
  last complete `ESC[H` … `ESC[J` frame).
- `tools/` — reference.py, check_chat_template.py, compare_logits.py, hf_layer_check.py, hf_vision_check.py,
  check_preprocess.py, check_g4v.py, check_vision.py;
  engine_guide.py builds `guide.pdf` (stdlib + headless Chrome; numbers are hand-copied).

## Performance state (q4)

Decode: 28.1 tok/s at short context (35.5 ms/token), ~26 at 8K (bandwidth floor ≈ 30 ms/token);
before `qmv1_*` (2026-12-04): 26.5 / ~24. Host gap between tokens ≈ 0.2 ms (next step's command
buffer pre-encoded, sampler 15–150 µs).
Matvecs run at ~490–550 GB/s (~33.5 ms/token total); attention 2.2 ms (short) → 5.4 ms (8K);
norm/prep/reduce dispatches ~1.3 ms (each is a single small dependent dispatch, ~5 µs latency).
Prefill (q4): ~620–670 tok/s at 512–2K, ~450 tok/s at 8K. Tensor-op GEMM runs at 45–54 TFLOPS
(ceiling with unquantized operands ≈ 64). Prefill attention runs on tensor ops too
(`attn_prefill.metal`, per 1024-key block: unpack K/V to fp16 → S = Q·Kᵀ (fp32 Q × fp16 K) →
masked online softmax → O += P·V, all GEMMs on device tensors). Q must be fp32: fp16 Q flipped a
sensitive token (KL 0.98); fp16 K/V/P are fine. Rejected after measuring: split-Q fp16 pairs
(same cost), a fused Q·Kᵀ+softmax kernel (slower — the score GEMM is compute-bound), and a full
flash kernel (head_dim 512 does not fit 32 KB threadgroup memory).
**Benchmark only with Low Power Mode off** (`pmset -g` → `powermode 0`); it throttles the GPU ~2.5×. Profile with `G4_SKIP`
deltas + `metal-g4 bench` (GPU ms/token).

**Benchmarking on this machine:** the charger cannot sustain full GPU load (battery drains while
"charging"), so whole-model and even kernel timings swing by 10–400 %. Compare variants
interleaved and repeated (min of several runs), and distrust single numbers.

4-bit decode unpacking (`qmv.metal`): nibbles are ORed into the mantissa of 1024.0h (two per
`half2`, no int→float conversion, exact after subtracting 1024). Kernel level: q4k sliding-layer QKV
89–142 → ~74 µs, `o`/`down` −5–10%; real decode at full power only ~2% faster (38.3 vs 39.0 ms at
512, 40.6 vs 41.2 at 2K) because gate_up and the LM head are bandwidth-bound. Folding the 1024 into
the block sum instead (skipping the subtraction) was not faster.

Decode attention: sliding layers use `attn2` (one simdgroup per 32-key split, online softmax in
registers, no barriers in the key loop; 68 → 29 µs per layer at a full window). Full layers use
`attn` (they are compute-bound: 8 heads × 512 dims per key; `attn2` was slower there); k_norm is
folded into q on unrotated dims, q is read as float4 and the P·V loop is unrolled ×4
(32K: 682 → 543 µs per layer). Full-layer P·V splits dims across simdgroups (`PVS`: each takes 128
dims of all 8 heads, so every V element is unpacked once per key instead of 4×): −8% at 2K–32K
(32K: 556 → 513 µs per layer; decode logits bit-identical). Measured and rejected:
- simdgroup-matrix (8×8 fp32 MMA) full-layer decode attention (K derived into threadgroup memory
  in 64- or 128-dim chunks, P·V on MMA): correct but 1.4–1.7× slower than `attn` (staging +
  barriers cost more than the matrix units save at 8 query rows).
- Metal 4 tensor-op (matmul2d) full-layer decode attention (2026-12-03): 16-key blocks staged once
  as fp16 `[K_rot | V_unrot | V_rot]` (640 cols, 20 KB), S = Q'·Kᵀ with permuted, k_norm-folded
  fp32 Q' from device, O in a cooperative tensor. Correct but 1.7× slower (32K: 920 vs 555 µs;
  4 simdgroups 2.0 ms). matmul2d needs M or N and K to be multiples of 16, so a block is ≥ 16 keys,
  and 32 KB of threadgroup memory caps it at ~20; each block then pays 4 barriers + a softmax round
  trip through threadgroup memory at 1 threadgroup per core. Per phase at 32K: S GEMM ~475 µs
  (fp32 Q operand; fp16 Q in threadgroup memory: 646 µs total, too imprecise anyway), softmax ~220,
  P·V ~195, unpack ~84 alone. Transposed S (keys as M) and register prefetch of the next block did
  not help. MPP's int8 × block-scale operands need fp8 ue8m0 scales along K — not the KV format.
- Decode matvec shape (2026-12-04, `qmv1_*`): one row per threadgroup with 8 simdgroups splitting
  K runs 7–10% faster than 4 rows × 4 simdgroups on *every* shape in isolation (gate_up 537 → 594
  GB/s, qkv 509 → 582, down 539 → 579, o 511 → 568, lm_head 586 → 605; random weights, distinct
  copies so nothing stays in the SLC). In the full decode it only pays for gate_up (−1.6 ms) and
  down (−0.6 ms): o got slower (+1.2 ms), the fused qkv + prep much slower (+7.6 ms; every head
  then has 256 threadgroups arriving at its atomic counter), lm_head neutral. Likely cause: each
  row-threadgroup re-reads all of x (4× the L2 traffic of R = 4). R = 2 was worse than R = 1.
  Always confirm kernel-level wins in the whole decode (`G4_SKIP` single-class runs also misled).
- Overlapping dispatches: with no barriers at all a matvec chain reaches 590 vs 528 GB/s (upper
  bound), but consumer threadgroups spin-waiting on a producer's completion counter (concurrent
  encoder, no barriers, optional weight preload / backoff / lookahead 1) were 5–10% *slower*
  than barriers; signalling alone is cheap (585 GB/s). Weight prefetch into the SLC during
  attention (concurrent encoder, prefetch dispatch beside attn) lost too: sliding attention reads
  ~8 MB of KV itself, so DRAM is not idle; a serial encoder does not overlap the prefetch at all.
  A concurrent encoder with a barrier after every dispatch costs ~0.2 ms per token vs serial.
- attn2 with the block's V slice preloaded into registers before q·k: +0.4–0.8 ms per token.
- K-split matvec for all shapes at 4 rows per simdgroup (no gain); fusing add_norm into the following matvec (each of
  ~1000 threadgroups would redo two 5376-wide norms); fusing attention + split reduce and
  o/down + add_norm via a "last threadgroup" epilogue (+1 ms / +4.7 ms per token: the tail on
  one core is on the critical path). Kept: QKV projection + per-head prep (`qmv_prep`,
  `kernels/fused.h`, −0.3 ms; `G4_NO_FUSE=1` disables). Consecutive dispatches already overlap
  well on this GPU, so dispatch count is not a major cost.
Attention (`attn.metal`) is flash-decoding style: lanes own keys for q·k (K re-derived once per
key for all GQA heads), lanes own dims for P·V, 128-key blocks, split-K + `attn_reduce` for decode.
Split length (`decode_split_len`): nkeys/48 rounded up to 128, clamped to [128, 512] — fewer, longer
splits win at long context (full layer: 8K 157 → 144 µs, 16K 297 → 252, 32K 503 → 476; ≤ 4K
unchanged). Two keys per lane in the score phase (halving q loads from threadgroup memory) was
slower (32K: 604 vs 506 µs).
`qmv_ks_*` (K split across simdgroups) is used for outputs ≤ 8192 rows (`o`, `down`).

Speculative decoding (measured 2026-12-04; implemented 2026-12-20 with the MTP drafter, see below):
- Verification cost: a forward of T tokens through `qmv` (one grid row per token) costs 1.35× /
  2.2× / 4.3× a single token at T = 2 / 4 / 8. Multi-token matvecs tried: unpack once per token
  with shared x (T=4: 2.0×), weights pre-unpacked to half2 or floats (worse: spills), simdgroup
  fp32 MMA with tokens as columns (flat in T but 2.4×: the 8 columns cost 8 FMAs per weight on
  the ALUs), tensor-op `qmm_mpp` with a 16-token tile (flat to T = 16 but ~2×; `down` 3×: staging
  + barriers). The limit is load instructions for x (32 floats per block per token, shared by
  only 4 rows) or ALU — every variant lands near 2× at T = 4.
- Prompt-lookup drafting on chat text is weak: on 13 sample chats (model turns, 1.7K
  positions) a ≥ 3-token n-gram match exists at 10% of positions, ≥ 1 at 76%; expected accepted
  tokens per step ≤ 1.30 even with free verification, ≤ 1.05× speedup at the costs above (greedy
  and temperature 1 + min-p alike). Not worth it without a draft model sharing the tokenizer.
- MTP drafter (2026-12-20, `metal-g4 mtp-eval`, prototype: `runtime/mtp_cpu.*` runs a Gemma 4 assistant
  drafter on the CPU in fp32, teacher-forced on the target's own reply, reading the engine's KV via
  `Engine::draft_view`). NeuR0mancR/Scotoma-2-31B-MTP on the finetune q4k, 6 RP prompts × 300 tokens,
  ~1.5K positions: per-depth acceptance 0.67 / 0.60 / 0.56 / 0.53 / 0.51 (greedy; temp 1 + min-p 0.05
  + DRY 0.8 with sampled drafts is the same: 0.68 / 0.60 / 0.56), i.e. 1.67 / 2.07 / 2.30 tokens per
  verify step with 1 / 2 / 3 drafts. With today's verify cost (c(2..4) = 1.36 / 1.79 / 2.25) the best
  is 1 draft ≈ 1.2× (2 drafts 1.12×, 3+ slower); a verify that costs ~1.1× at T ≤ 4 would give ~1.9×
  at 3 drafts. So the multi-token matvec (see above), not the drafter, is what limits it.
  Draft trees (2026-12-20, `mtp-eval --k 7`: rank of the actual token at each depth; a tree = the N
  most frequent rank prefixes, fitted on half the prompts, scored on the other; the target samples
  and continues while its token is a child): tokens per verify step with 4 / 8 / 15 nodes, greedy
  2.43 / 2.79 / 3.11, RP sampling (temp 1, min-p 0.05, DRY 0.8) 2.32 / 2.62 / 2.90 (chains top out at
  2.5 / 2.4). With `qmv_tc` verify costs (~2.0–2.13×) and a drafter pass per level at 0.03: best
  ~1.33× greedy, ~1.27× sampled (15 nodes, depth 5–6). Best trees are mostly the top-1 chain plus
  rank-1/2 side branches near the root.
- Verification kernel (2026-12-20, `qmv_tc.metal`): weights unpacked once into the matrix unit's
  left operand (cooperative tensor, automatic layout, no threadgroup staging), activations bf16 in
  `tc_perm` order. Whole forward at 512 deep: 1.96× a decode step at T = 2, 2.13× at T = 16 (old:
  2.64× at 4, 5.2× at 8); at 4K / 12K 2.1 / 2.2× at T = 4 after giving T > 1 attention K-splits
  (partials capped at T × splits ≤ 128). Kernel level 1.4–1.9× a decode matvec, flat in T. Limits:
  the matrix unit computes ≥ 16 token columns (4 or 8 cost the same), ~0.6–0.8× the weights' memory
  time by itself, and it does not overlap well with the loads + unpack (down: matmul alone 90 µs,
  + unpack 117, full 189, memory floor 115). Tried without gain: fp32 right operand (4× slower,
  converted per run), linear-layout left operand (3×), prefetch 2–3 steps ahead (worse: registers),
  8-way K split, 16-row tiles, double-buffered left operand, loading only T activation rows, a 2 KB
  instead of 8–16 KB reduction buffer. The cooperative-tensor layout is implementation defined:
  `Engine::Impl::tc_layout_ok` checks it at load. With the MTP numbers above this projects only
  ~1.15× for a chain of drafts; the 16-column floor makes a 16-node draft tree as cheap as a chain.
- Implemented (2026-12-20, `--drafter`, see the code map): tree of 15 drafts from the rank paths
  above, q4 drafter (q4 vs q8: 3.19 vs 3.12 tokens per step on 6 RP prompts, drafting 8.6 vs 11.4 ms
  per step), verify ~74 ms (2.07× a decode step) at short context. Measured (lunelight q4k +
  Scotoma drafter, full power): RP temp 1 + min-p 0.05 + DRY 0.8: 26–27 → 33–35 tok/s (2.9–3.3 tokens
  per step); greedy prose 27.5 → 44.4 tok/s (3.6 per step), output byte-identical with the q8
  drafter, diverging after 412 chars at a 0.008-logit tie with the q4 one; 4.7K-token
  prompt, throttled machine: 20 → 22–24 tok/s. Drafting = 5 drafter passes (one per tree level,
  each a command buffer + CPU top-k over penalty-adjusted logits). Ideas not tried: GPU top-k to
  chain the drafter passes in one command buffer, trees fitted per sampler setting.
- Fixed with it: `attn` / `attn2` computed the split end as `min(hi_end, s0 + split_len)` in 32 bits
  with `split_len = ~0u` for unsplit chunks, which wrapped once the sliding window started
  (`lo_start > 0`): 2..8-token chunks past 1,024 tokens of context had sliding layers attend to
  nothing (e.g. a short follow-up deep in a chat).
- SLC prefetch of the next matrix's weights during the current matvec hurts (the streaming matvec
  evicts the prefetched lines; L2 ≈ 8 MB / 1.96 TB/s, SLC ≈ 48 MB / 0.96 TB/s, DRAM 577 GB/s).
  A realistic serial matvec chain reaches 530 GB/s (92% of DRAM).

## Invariants — don't break these

- **No allocation after `Engine` construction.** All buffers go through `Gpu::alloc` (ledger +
  budget check vs `recommendedMaxWorkingSetSize` + residency set). New scratch must be sized for
  the worst case (prefill chunk / max context) at init. Weights are split into ≤ 8 GB segments at
  tensor boundaries (Metal's maxBufferLength is ~30 GB; a q8 model is 33 GB) — address weights
  via `WRef` (buffer + offset), never a single base buffer.
- Weight format: 32-value packed blocks, per-group fp16 scale (+ fp16 bias if affine); `sym`
  means `w = s * (q - 2^(b-1))` (q4 sym/g32 == llama.cpp q4_0 == Gemma QAT). `group == 256` is
  `q4k` (super-blocks: (d, dmin) fp16 in the scales array, 3 uint32 of packed 6-bit sc/m in the
  biases array; `w = d·sc_j·q − dmin·m_j`; see model/quant.h). Kernels are template-instantiated
  per `(bits, group, sym)` and read scale/bias only through `block_sb` (kernels/quant.h); the host
  picks them by name `q{bits}{s|a}_g{group}` / `q4k`. Adding a spec needs instantiations in qmv,
  qmm, qmm_mpp, norm(embed) and an entry in `metal-g4-tests gpu`.
- KV cache Q8 = int8 + one fp16 scale **per 32 elements** (per-vector scales cost 10× more KL).
  4-bit KV is not viable for this model (KL ~0.26 even with Hadamard rotation).
- Residual stream and all activations are fp32. The prefill GEMM reads **bf16** copies
  (`act_*_bf16`, not fp16 — activations reach the thousands) written by rmsnorm/add_norm/geglu when
  `NormParams::bf16_out` is set and by `to_bf16` for the attention output.
- Weight dequant to fp16 must subtract the 1024 magic offset *before* applying scale/bias (folding
  it into the bias cancels catastrophically; caught by `metal-g4-tests gpu`).
- Sliding KV is a ring of `window + prefill_chunk` slots (`slot = pos % cap`), so a prefill chunk
  never overwrites keys it still needs. Full-layer cache is linear up to `--ctx`.
- `qmm_mpp` tiles 128 tokens × 64 rows: matrix row counts must be multiples of 128 (checked at load)
  and the prefill chunk a multiple of 128 (T is padded; buffers are sized for the chunk).
  `2 <= T <= 16` uses `qmv_tc` (else `T <= 8` `qmv` with grid.y = T): it reads the bf16 activation
  copies in `tc_perm` order (shared.h), written by producers with `NormParams::bf16_out == 2`, and
  reads 16 rows of them (rows >= T must be finite — they only feed discarded columns). The `logits`
  buffer holds 16 rows; `forward_rows` returns all of them.
- Prompt cache bookkeeping: `Impl::hist` mirrors the KV cache (size == pos); every path that
  advances `pos` goes through `after_forward`. Sliding K/V is valid for `[swa_lo, pos)` only (the
  ring keeps `window + chunk` positions), so rewinding to k needs `swa_lo <= k - window + 1`, else
  the checkpoint (sliding ring copied after each prompt) must cover it — otherwise reprocess from 0.
  Full-layer V is linear and always rewindable.
- Side requests (`"side_request": true`, `PromptCache::prefill(..., side)`): `save()` first, then the state
  is `scratch_` (never saved) until a normal request's prefill decides what to keep; its next request
  finds the chat on disk if memory can't rewind that far.
- Context shift (`Engine::shift`): full-layer V records memmove down; each sliding ring array is
  rotated left by n slots (slot = pos % cap stays the addressing rule); kept sliding K is
  re-rotated by -n with `kv_rope.h`, which must mirror `qkv_prep`'s RoPE (pairs (j, j+D/2),
  fp32 inv_freq) and Q8 quantisation — `metal-g4-tests kv_rope` checks this against the GPU kernel.
  After a shift sliding K/V is valid from max(swa_lo, at+n)-n and the checkpoint is invalid;
  the next disk save rewrites the conversation's entry (`replace_cur_`). A shifted cache is an
  approximation (kept tokens saw the deleted ones): vs. a fresh prefill expect KL ~0.1–0.6 at a
  sensitive mid-answer token; without the re-rotation it is ~4–5 (wrong top-1).
- Saved KV states (`.g4kv` header + tokens + sliding K/V, rewritten; `.g4kvf` position-major
  full-layer records, append-only) are keyed by `Engine::model_key()` (hash of file size, KV type,
  header and weight samples) and validated against the KV layout; bump `KvFileHeader::version` on
  any layout change. The only host-side staging is a 32 MB buffer allocated on first save/load.
- Decode command buffers are pre-encoded: `forward(&tok, 1)` encodes the next step's buffer (for
  pos + 1) while the GPU runs the current one and reuses it if the next call is at that position.
  So `encode_chunk` for T = 1 may depend only on `pos` and fixed options — anything else it reads
  must come from GPU buffers at run time (the token id is written to `tokens` just before commit).
- Tree verification (`verify_tree`) writes the tree's K/V at chunk slots pos..pos+n-1 without
  committing; `accept_tree` must follow (it moves the path to pos..pos+len-1, sets `last_T` so that
  xn row `path[len-1]` is the drafter's next hidden state, and raises `swa_lo` as if n tokens were
  forwarded — the ring slots up to pos+n-1 were overwritten). The `Decoder` keeps the cache equal
  to its context minus the last returned token; `finish` rewinds accepted-but-unreturned drafts.
- Image runs are computed whole: every cache cut (reusable_prefix, checkpoint, disk `usable`,
  shift_reusable, rewind) goes through `Engine::image_boundary`, and anything that feeds a prompt in
  steps uses `Engine::chunk_len` (never `chunk()` slices). Text-only behaviour is unchanged by both.
- The `.g4m` data section is read into GPU buffers verbatim; tensor offsets are relative to
  `kDataOffset`. Bump `kG4mVersion` on any layout change.
