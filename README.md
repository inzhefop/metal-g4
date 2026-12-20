<p align="center">
  <img src="assets/icon.png" width="128" height="128" alt="metal-g4 icon">
</p>

# metal-g4 — single-user inference engine for Gemma 4 31B on Apple M5

**metal-g4** is a from-scratch inference engine made for one thing: **one person having long chats
with Gemma 4 31B dense** (or one of its finetunes) on their own Mac, in the terminal, in the browser
or through any OpenAI-compatible frontend. It handles text and, optionally, image input. Long-form chat such as roleplay is a good fit. It should run on every Apple M5 chip (M5, M5 Pro,
M5 Max, M5 Ultra) with enough memory, and is tuned for and tested on an **M5 Max with the 40-core GPU
and 48 GB** of unified memory. It is written in C++20 with
Objective-C++ Metal host code and hand-written Metal kernels. It has no runtime dependencies beyond
macOS frameworks and libcurl.

It is not a general-purpose server. Every design decision follows from that single use case:

- **One user, one chat at a time.** There is no batching and no multi-tenant scheduling; the whole
  GPU goes to a single stream, which is what makes ~25 tok/s possible from a 31B model.
- **Chats are long and change at the end.** Regenerates, edits of the last message and new
  turns are what a chat frontend sends all day. A prompt cache in memory and on SSD (with a
  sliding-window checkpoint and context shifting) turns each of them into milliseconds of work
  instead of reprocessing the whole chat.
- **Modern samplers built in.** Min-p, DRY and XTC run on the server.
- **Activation-aware quantization.** Calibration statistics from your own sample text decide where
  the 4-bit rounding error goes.

```
$ ./build/metal-g4 serve -m gemma-4-31B-it-q4k --min-p 0.05
serving gemma-4-31B-it-q4k on http://127.0.0.1:8080/v1 (OpenAI-compatible; context 32768 tokens)
[chat] prompt 2980 tok (6 cached, 2974 computed in 4.66s, 638 tok/s) | gen 69 tok 25.25 tok/s | stop | ctx 3049/32768
[chat] prompt 2980 tok (2979 cached, 1 computed in 0.04s, 25 tok/s) | gen 70 tok 25.35 tok/s | stop | ctx 3050/32768   ← regenerate
[chat] prompt 3067 tok (2976 cached, 91 computed in 0.22s, 414 tok/s) | gen 78 tok 24.90 tok/s | stop | ctx 3145/32768   ← next message
```

**→ [ADVANCED.md](ADVANCED.md)** has everything else: all commands and options, the HTTP API,
samplers, the prompt cache, images, quantization recipes, memory, performance, internals and
development.

## Features

- **Fast single-stream decoding:** ~25 tok/s at short context, ~21 at 30K, close to the
  memory-bandwidth limit. Prefill runs at 415–730 tok/s on the M5's tensor units.
- **Prompt cache** in memory and on SSD: regenerates take ~0.04 s, new messages well under a
  second, saved chats survive restarts, and context shifting keeps long chats fast.
- **OpenAI-compatible server** with streaming, cancel on disconnect, Gemma 4's exact chat template,
  thinking as `reasoning_content`, and min-p, DRY and XTC sampling. Optional browser UI (`--web`)
  and live dashboard (`--dashboard`).
- **High-quality 4-bit quantization:** calibration, a `q4k` format and per-tensor bit allocation
  cut quantization loss by 64% for 3% more size.
- **Image input** (optional, `--vision`): ~0.13 s per image on the GPU, ~0.7 GB extra.
- **Predictable memory:** everything is allocated at startup. Nothing is allocated while generating.
- **Self-contained:** models, downloads and caches stay inside this directory (git-ignored).

## Requirements

| | |
|---|---|
| Hardware | Any Apple **M5** chip (M5, M5 Pro, M5 Max, M5 Ultra). Tested on the **M5 Max, 40-core GPU, 48 GB** only; other chips are untested. A 4-bit model (~18 GB) needs at least 32 GB (tight, small `--ctx`); 48 GB or more is comfortable. Decode speed scales with memory bandwidth, prefill with GPU cores. |
| OS | macOS 26 or newer (Metal 4). Developed on macOS 27.2. |
| Toolchain | Xcode command line tools with the Metal compiler (`xcrun metal`), CMake ≥ 3.24 |
| Disk | ~58 GB for a model's Hugging Face download (can be deleted after converting), 17–33 GB per converted model, plus the prompt cache (`--cache-size`, default 16 GB) |
| Optional | Python 3 with `numpy` and `tokenizers` (reference checks) and `jinja2` (chat-template check) |

Turn **Low Power Mode off** (`pmset -g` should show `powermode` other than 1). It throttles the
GPU about 3× (one token: 106 ms instead of 36–39 ms). The charger also has to keep up with full
GPU load: 65 W does; with 20 W the battery drains and speed fluctuates.

## Build

```sh
cmake -S . -B build && cmake --build build -j 12
```

This builds `build/metal-g4` (the metal-g4 CLI), `build/metal-g4-tests` and `build/metal-g4.metallib`. The binary finds its
data folders through the source directory recorded at build time, so after moving the repo, run the
`cmake` step again.

Or use **`./start.sh`**, which behaves like `./build/metal-g4` but builds first when needed. It checks for macOS 26+ on Apple Silicon, the Xcode command line tools,
the Metal compiler and CMake ≥ 3.24, and explains how to install whatever is missing. Then it
configures (again, if the repo was moved), builds incrementally (silent unless something fails, in
which case it shows the end of the build log) and hands over to `metal-g4`:

```sh
./start.sh serve -m gemma-4-31B-it-q4k --min-p 0.05
```

Flags you always use can go in a local `defaults.conf`; see
[Defaults file](ADVANCED.md#defaults-file).

## Quick start

```sh
# 1. Download and convert a model (writes models/gemma-4-31B-it-q4k.g4m)
./build/metal-g4 convert google/gemma-4-31B-it --quant q4k

# 2. Chat in the terminal (empty line, Ctrl-D or Ctrl-C quits; the chat is saved to the prompt cache)
./build/metal-g4 run -m gemma-4-31B-it-q4k -i

# 3. Or serve it to any OpenAI-compatible client
./build/metal-g4 serve -m gemma-4-31B-it-q4k --min-p 0.05
```

`-m` takes either a path or the name of a file in `models/`, with or without `.g4m`. Gated repos
need `HF_TOKEN` in the environment. A finished download leaves a manifest, so converting again
(for example to another quantization) works offline and takes a few minutes.

Any Gemma 4 31B checkpoint works the same way, including finetunes (`org/name`). For the best
quality at this size, calibrate and allocate bits as described in
[Choosing a quantization](ADVANCED.md#choosing-a-quantization).

## Using it with a chat frontend

1. Start the server: `./build/metal-g4 serve -m <model> --min-p 0.05`. Add `--think` to enable the
   thinking block by default, `--vision` to accept images (see [Images](ADVANCED.md#images)).
2. Point any OpenAI-compatible chat client at `http://127.0.0.1:8080/v1`. The model list shows the
   loaded model. Or start with `--web` and open `http://127.0.0.1:8080/` in a browser.
3. Set the client's context size to the server's context or less (default 32768). A prompt that
   does not fit is rejected with an error that names both numbers.
4. Keep streaming on; disconnecting (the stop button) cancels generation immediately.

Sampler parameters a client does not send (min-p, top-k, DRY, XTC, …) can be set on the server
(`--min-p`, `--top-k`, `--rep-pen`, `--dry`, `--xtc`, …; see [Samplers](ADVANCED.md#samplers)).
`metal-g4 help <command>` lists every option.

## Limitations

- Single user by design: one conversation is processed at a time (others wait in line), there is
  no batching and no authentication. Don't expose it to untrusted networks.
- No audio or video input, no tool calling. Images are sent as base64 data, not web links.
- Runs on any M5 chip, but tuned for and tested on the M5 Max 40c / 48 GB only. The speeds above need full power: Low Power Mode or
  a charger that can't sustain the load makes decoding up to ~3× slower.
- Context shifting is an approximation (see [Prompt cache](ADVANCED.md#prompt-cache)). `metal-g4 run -i` stops at
  the context limit instead of shifting; only the server sees trimmed prompts.
