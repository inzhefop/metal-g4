<p align="center">
  <img src="assets/icon.png" width="128" height="128" alt="metal-g4 icon">
</p>

<h1 align="center">metal-g4</h1>

<p align="center">
  <b>A local roleplay engine for Gemma 4 31B on Apple M5.</b><br>
  Long stories, instant swipes, modern samplers, fully private.
</p>

<p align="center">
  <img alt="Apple M5" src="https://img.shields.io/badge/Apple-M5-ff8c1a?style=flat-square&logo=apple&logoColor=white">
  <img alt="Metal 4" src="https://img.shields.io/badge/Metal-4-ff8c1a?style=flat-square">
  <img alt="Gemma 4 31B" src="https://img.shields.io/badge/model-Gemma%204%2031B-1a1a1a?style=flat-square">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-1a1a1a?style=flat-square">
  <img alt="OpenAI-compatible API" src="https://img.shields.io/badge/API-OpenAI--compatible-1a1a1a?style=flat-square">
</p>

<p align="center">
  <a href="#-why-roleplay">Why roleplay</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-connect-your-frontend">Connect your frontend</a> ·
  <a href="#-requirements">Requirements</a> ·
  <a href="ADVANCED.md">Advanced guide</a>
</p>

---

**metal-g4** is a from-scratch inference engine built for **roleplay and long-form collaborative
fiction**: one person, one story at a time, with **Gemma 4 31B dense** or any of its finetunes
running entirely on your own Mac. Point your RP frontend at it, and the engine treats the session
like a story you keep coming back to, not like a stream of unrelated API calls.

It is not a general-purpose server, and doesn't try to be. There is no batching, no multi-user
scheduling and no tool calling. The whole GPU serves the one story you are writing, so every design
decision is about the things an RP session does all evening:

```
$ ./start.sh serve -m gemma-4-31b-it-q4k --min-p 0.05 --dry 0.8
serving gemma-4-31b-it-q4k on http://127.0.0.1:8080/v1 (OpenAI-compatible; context 32768 tokens)
[chat] prompt 2980 tok (6 cached, 2974 computed in 4.66s, 638 tok/s) | gen 69 tok 25.25 tok/s | stop | ctx 3049/32768
[chat] prompt 2980 tok (2979 cached, 1 computed in 0.04s, 25 tok/s) | gen 70 tok 25.35 tok/s | stop | ctx 3050/32768   ← swipe
[chat] prompt 3067 tok (2976 cached, 91 computed in 0.22s, 414 tok/s) | gen 78 tok 24.90 tok/s | stop | ctx 3145/32768   ← your next message
```

<p align="center">
  <img src="assets/dashboard.png" width="900" alt="metal-g4 serve --dashboard during a roleplay session: 27 tok/s decode, a throughput chart, cache and memory gauges, recent requests including swipes">
  <br><sub><code>serve --dashboard</code> during a roleplay session: three replies and two swipes, each swipe reusing all but one token</sub>
</p>

## 🎭 Why roleplay

Roleplay is the hardest everyday workload for a local model. The prompt is huge: character card,
lorebook entries, a long chat history. And it changes only at the very end: you swipe, edit your
last message, hit continue, or write the next turn. metal-g4 is built around exactly that pattern.

| In your session | What metal-g4 does |
|---|---|
| **Swipe / regenerate** | Reuses the whole prompt from cache: first token in **~0.05 s**, no matter how long the reply was or how long you paused |
| **Next message** | Processes only your message plus the previous reply: **~0.2–1 s** |
| **Continue** a cut-off reply | Picks up the open turn and processes only the few new tokens |
| **Story outgrows the context** | **Context shifting**: when your frontend drops old messages, the cache drops the same block and moves the rest down, instead of reprocessing ~30K tokens (~70 s) |
| **Summaries, lorebook or memory requests** | Mark them `side_request` and the story's cache is saved first, so the next swipe loads it back in a fraction of a second |
| **Coming back tomorrow** | Stories are saved to SSD on exit and when idle; a 24K-token chat loads in **0.2 s** instead of ~40 s |
| **Leaving it running** | The resource saver frees all GPU memory after 10 idle minutes and reloads in a few seconds on your next message |
| **Repetitive prose** | **DRY** and **XTC** samplers built in, alongside min-p, top-k, top-p and repetition penalties |
| **Showing a scene or character art** | Optional image input (`--vision`): a picture costs ~0.6 s, then stays cached like text |

And underneath:

- ⚡ **~25 tok/s** generation at short context, ~21 at 30K, close to what the memory bandwidth
  allows for a 31B model. Prompt processing runs at 415–730 tok/s on the M5's tensor units.
- ⏩ **Speculative decoding** (optional, `--drafter`): a small Gemma 4 assistant ("MTP") model
  drafts a tree of up to 15 next tokens, the big model checks them all in one pass. Same output
  distribution, ~1.25–1.3× faster roleplay at temperature 1, ~1.6× greedy, +0.3 GB.
  [Details](ADVANCED.md#speculative-decoding).
- 🧠 **4-bit quantization that keeps the voice.** Calibrate on *your own* RP chats, and the
  converter puts the rounding error where your kind of text doesn't notice it. Together with the
  `q4k` format and a small bit budget for the most sensitive layers, this cut a finetune's
  quantization loss by 64% for 3% more size.
- 🎨 **Any Gemma 4 31B finetune.** Give the converter a Hugging Face repo id and it checks the
  architecture, downloads and quantizes. RP finetunes work exactly like Google's checkpoint.
- 🔒 **Private by construction.** Models, downloads and saved stories stay inside this folder. Nothing
  leaves your machine.
- 📟 **Live dashboard** (`--dashboard`): generation speed, cache hits, context fill and the story's
  SSD saves, in an orange-on-black terminal view.
- 🧱 **No memory surprises.** Everything is allocated at startup. A long session never grows.

## 🚀 Quick start

```sh
# 1. Download and convert a model (writes models/gemma-4-31b-it-q4k.g4m)
./start.sh convert google/gemma-4-31B-it --quant q4k

# 2. Start the server for your frontend
./start.sh serve -m gemma-4-31b-it-q4k --min-p 0.05 --dry 0.8

# …or play directly in the terminal (empty line or Ctrl-D quits; the story is saved)
./start.sh run -m gemma-4-31b-it-q4k -i
```

`start.sh` checks your tools, builds on first use and then runs `metal-g4`. Any Gemma 4 31B
finetune converts the same way: `./start.sh convert <org>/<repo> --quant q4k`. Gated repos need
`HF_TOKEN`. For the best 4-bit quality, see the calibration recipe in
[Choosing a quantization](ADVANCED.md#choosing-a-quantization).

Put the flags you always use in `defaults.conf` (created on first run, git-ignored), and
`./start.sh serve` is all you type from then on:

```ini
[serve]
-m gemma-4-31b-it-q4k
--min-p 0.05
--dry 0.8
--dashboard
```

## 🔌 Connect your frontend

metal-g4 speaks the OpenAI Chat Completions API, so any RP frontend with an OpenAI-compatible or
custom endpoint works.

1. **Endpoint:** `http://127.0.0.1:8080/v1`. The model list shows the loaded model. No API key needed.
2. **Context size:** set it to the server's `--ctx` or less (default 32768; `--ctx 65536` costs
   ~0.7 GB more). A prompt that doesn't fit is rejected with both numbers in the error.
3. **Streaming on.** The stop button cancels instantly, even while the prompt is still being
   processed, and the part already done stays cached.
4. **Samplers:** anything your frontend sends (`min_p`, `top_k`, DRY, XTC, …) is used for that
   request; anything it doesn't send falls back to the server's flags. A good starting point for
   creative writing is `--min-p 0.05 --dry 0.8`, plus `--xtc 0.5` if replies feel predictable.
5. **Thinking** is off by default, which suits RP. `--think` turns it on; the thoughts arrive as
   `reasoning_content`, separate from the reply.

Messages are rendered byte for byte like the model's own Gemma 4 chat template, and a trailing assistant
message is continued, not closed, so *Continue* and reply prefills behave as expected.

## 🖥️ Requirements

| | |
|---|---|
| **Mac** | Any Apple **M5** chip (M5, M5 Pro, M5 Max, M5 Ultra). Tuned for and tested on the **M5 Max, 40-core GPU, 48 GB**; other chips are untested. A 4-bit model (~18 GB) needs 32 GB at minimum (tight, small context); 48 GB or more is comfortable. |
| **macOS** | 26 or newer (Metal 4) |
| **Tools** | Xcode command line tools with the Metal compiler, CMake ≥ 3.24 (`start.sh` tells you what's missing) |
| **Disk** | ~58 GB for the Hugging Face download (deletable after converting), ~18 GB per 4-bit model, plus saved stories (`--cache-size`, default 16 GB) |

> [!TIP]
> Turn **Low Power Mode off** and use a charger that can keep up (65 W does). Low Power Mode
> throttles the GPU about 3×.

Prefer building by hand? `cmake -S . -B build && cmake --build build -j 12`, then use
`./build/metal-g4` wherever this README says `./start.sh`.

## ⚠️ Limitations

- **One story at a time.** Requests run one after another; there is no batching and no
  authentication. Keep it on `127.0.0.1` or a network you trust.
- **No tool calling, audio or video.** Images must be sent as base64 data, not web links.
- **Context shifting is an approximation**, the same one llama.cpp and KoboldCpp make: the kept
  messages still carry a faint memory of the dropped ones. Editing an early message or restarting
  the server gives a fresh state. `run -i` stops at the context limit instead of shifting.
- Speeds above need full power; other M5 chips will be slower or faster in proportion to their
  memory bandwidth.

---

<p align="center">
  <b><a href="ADVANCED.md">→ Advanced guide</a></b><br>
  every command and option · HTTP API · samplers in depth · prompt cache · images ·
  quantization recipes · memory · performance · internals · development
</p>
