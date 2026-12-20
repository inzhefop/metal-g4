# metal-g4 — advanced guide

Everything beyond the [README](README.md): every command and option, the HTTP API, samplers, the
prompt cache, images, quantization, memory, performance, internals and development.

## Contents

- [Defaults file](#defaults-file)
- [Command reference](#command-reference)
- [HTTP API](#http-api)
- [Samplers](#samplers)
- [Prompt cache](#prompt-cache)
- [Images](#images)
- [Speculative decoding](#speculative-decoding)
- [Choosing a quantization](#choosing-a-quantization)
- [Memory use](#memory-use)
- [Performance](#performance)
- [Where data is stored](#where-data-is-stored)
- [How it works](#how-it-works)
- [Development](#development)

## Defaults file

`start.sh` reads `defaults.conf` next to it and puts those flags before your
own arguments. The file is local (git-ignored). `start.sh` creates it as a commented template when
it is missing and never overwrites it. An `[all]` section applies to every command; a `[serve]`, `[run]`, … section
applies only to that command. metal-g4 uses the last occurrence of a flag, so anything on the command
line overrides the file. `help` and `version` ignore it, and `start.sh` prints the defaults it
applied as one dimmed line.

metal-g4 rejects options a command doesn't take (`unknown option '--min_p' for 'metal-g4 run' (did you
mean --min-p?)`). Flags from `[all]` are the exception: a command that doesn't use one of them,
such as `--ctx` for `convert`, skips it. Flags in a command's own section are checked like typed ones.

```ini
[serve]
-m gemma-4-31b-it-q4k
--min-p 0.05
```

With that, `./start.sh serve` is enough, and `./start.sh serve --min-p 0.1` overrides one value.
Values can't contain spaces. On/off flags such as `--think` can't be switched off again from the
command line, so remove them from the file instead.

## Command reference

All commands take `-m <model>` (a path or a name in `models/`) unless noted. `metal-g4` or `metal-g4 help` shows
an overview, and `metal-g4 help <command>` (or `metal-g4 <command> --help`) shows a command's options. `serve` and
`run -i` start with a short summary: model, memory, context, prompt cache, sampler and address.
Colors appear only on a terminal; `NO_COLOR=1` turns them off, and `FORCE_COLOR=1` keeps them when
output is piped.

### `metal-g4 convert <hf-repo|dir>`

Downloads (if needed), checks and quantizes a Gemma 4 31B checkpoint into a `.g4m` file.

| Option | Default | |
|---|---|---|
| `-o FILE` | `models/<repo>-q<N>.g4m` | output path (by default the repo name in lower case, like every converted file) |
| `--quant q4k\|q4\|q5\|q6\|q8` | `q4` | format of the transformer weights (`q4k`: 4-bit super-blocks, see below) |
| `--group 32\|64\|128` | auto (32 for QAT, else 64) | values per scale group |
| `--embed-quant qN` | auto (≥ q6 unless QAT) | bits for the token embedding (also the output head) |
| `--override SPEC` | — | per-class bits, e.g. `down=q6,qkv@0-5=q8`. Classes: `qkv`, `o`, `gate_up`, `down`; `@a-b` limits to layers a–b. |
| `--no-qat` | — | do not store detected QAT grids losslessly |
| `--imatrix FILE` | — | activation statistics from `metal-g4 calib` for activation-aware quantization (see [Choosing a quantization](#choosing-a-quantization)) |
| `--legacy-quant` | — | old scale choice (min/max ranges only), for comparisons |

The source can be `org/name`, `org/name@revision` or a local directory with safetensors files.
Anything that is not the Gemma 4 31B dense architecture is rejected with the exact mismatch.

### `metal-g4 run`

Generation in the terminal. It uses the same prompt cache as the server.

| Option | Default | |
|---|---|---|
| `-p TEXT` / `-f FILE` / `-i` | — | single prompt, prompt from a file, or interactive chat |
| `--image A.jpg[,B.png]` | — | pictures placed before the (first) prompt's text; needs `--vision`. In `-i`, type `/image PATH` (or `/image ` and drag a file into the terminal) to attach a picture to your next message; repeat for several. |
| `-n N` | 512 | max new tokens per turn |
| `--raw` | — | send the text as is, without the chat template |
| `--think` | — | enable thinking; the thoughts are shown dimmed on stderr |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--rep-pen`, `--seed` | 1.0, 64, 0.95, 0, 1, random | sampling |
| `--dry`, `--dry-base`, `--dry-allowed`, `--dry-last-n` | 0 (off), 1.75, 2, -1 (whole context) | DRY (see [Samplers](#samplers)) |
| `--xtc`, `--xtc-threshold` | 0 (off), 0.1 | XTC probability and threshold |
| plus the engine and cache options below | | |

### `metal-g4 serve`

OpenAI-compatible HTTP server (see [HTTP API](#http-api)).

| Option | Default | |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8080` | listen address. Use `--host 0.0.0.0` to allow other machines on the network; there is no authentication. |
| `--think` | off | default for `enable_thinking` |
| `--idle-save S` | 30 | save the current chat to SSD after S idle seconds (≤ 0: only at exit) |
| `--unload-after MIN` | 10 | resource saver: after MIN idle minutes, save the chat and free the model, KV cache and every other buffer. The server then uses about 10 MB of memory. The next request reloads the model (a few seconds) and resumes the chat from SSD. `0` never unloads. |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--rep-pen`, `--dry*`, `--xtc*` | as for `run` | used for parameters a request does not send |
| `--quiet` | — | no per-request log line |
| `--dashboard` | — | full-screen live view instead of log lines: the current request with progress bars (prompt processing, generation), generation speed over the last minutes as a graph, context / prompt-cache / SSD / GPU gauges, session totals, recent requests and the log. `q` or Ctrl-C quits (the chat is saved). Needs a terminal. |
| plus the engine and cache options below | | |

Stop with Ctrl-C or SIGTERM. The running request is cancelled and the chat is saved.

### Engine and cache options (`run`, `serve`, `bench`, `logits`)

| Option | Default | |
|---|---|---|
| `--ctx N` | 32768 | context length (full-attention KV capacity) |
| `--kv q8\|f16` | `q8` | KV-cache format |
| `--chunk N` | 512 | prefill chunk size (multiple of 128). It also sizes activations and the sliding-window ring. |
| `--cache-size SIZE` | `16G` | SSD budget for saved chats, all models together (`K`/`M`/`G`/`T`; `0` turns the disk cache off) |
| `--cache-dir DIR` | `cache/kv` | where saved chats go |
| `--cache-min N` | 1024 | don't save chats shorter than this |
| `--no-checkpoint` | — | drop the sliding-window checkpoint (saves ~0.67 GB of GPU memory, but regenerates after long replies reprocess the prompt) |
| `--vision [FILE]` | off | image input: load the vision tower (see [Images](#images)) |
| `--image-tokens N` | 280 | tokens per image: 70, 140, 280, 560 or 1120. More tokens show more detail but cost context and time. |
| `--drafter NAME\|REPO\|DIR` | off | `run` / `serve`: speculative decoding with a Gemma 4 assistant drafter, a `.g4d` from `convert-drafter` or a download (see [Speculative decoding](#speculative-decoding)) |
| `--spec-nodes N` | 15 | draft tokens per step, 1–15 |
| `--no-spec` | — | turn speculative decoding off again (e.g. over a `--drafter` in `defaults.conf`) |
| `--verbose` | — | list every GPU allocation and the weight-read speed at start |

### Other commands

```sh
metal-g4 models                                  # list models, downloads and saved-chat sizes
metal-g4 rm <model | org/repo> [--yes]           # delete a model (+ its saved chats) or a download
metal-g4 info <model>                            # provenance, quantization mix, bits/weight
metal-g4 convert-vision <repo>                   # just the vision tower (models/<repo>.g4v)
metal-g4 convert-drafter <repo>                  # speculative-decoding drafter (models/<repo>.g4d, q4)
metal-g4 calib -m <model> -f a.txt[,b.txt] -o stats.g4im # activation statistics for --imatrix
metal-g4 quant-alloc <repo> --imatrix stats.g4im --budget 0.5G # per-tensor precisions under a size budget
metal-g4 quant-eval <repo> --imatrix stats.g4im  # compare 4-bit formats on sampled matrices
metal-g4 bench -m <model> [--prompt 512] [--gen 128] # prefill and decode speed (wall and GPU ms/token)
metal-g4 tokenize -m <model> "text"              # token ids (or --tokenizer tokenizer.json)
metal-g4 chat-template --messages msgs.json [--think] # print the Gemma 4 rendering of an OpenAI messages array
metal-g4 logits -m <model> --ids "2 105 ..." -o out.bin [--decode | --all] # dump logits (validation)
metal-g4 ppl -m <model> -f text.txt              # perplexity (only meaningful for base models)
metal-g4 spec-check -m <model> --drafter <repo> --ids "..." --kv f16 # speculative decoding vs plain paths
metal-g4 mtp-eval -m <model> -f prompts.txt [--drafter <repo>] [--k 7] # drafter acceptance, best draft trees
```

## HTTP API

| Endpoint | |
|---|---|
| `GET /v1/models` | the loaded model (`id` = file name without `.g4m`; `meta.n_ctx` = context) |
| `POST /v1/chat/completions` | chat; messages are rendered with Gemma 4's chat template |
| `POST /v1/completions` | raw prompt text (`<bos>` is added unless present; special tokens like `<\|turn>` are recognized) |
| `GET /health` | `{"status":"ok"}` |

The `/v1` prefix is optional.

**Request fields.** The standard ones are `messages` / `prompt`, `stream`,
`stream_options.include_usage`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`,
`frequency_penalty`, `presence_penalty`, `seed` and `stop` (a string or a list). metal-g4 also accepts
these extensions:

| Field | Meaning |
|---|---|
| `top_k`, `min_p` | as usual. 0 turns them off. |
| `repetition_penalty` (`repeat_penalty`) | CTRL-style: divides positive logits / multiplies negative logits of seen tokens |
| `penalty_last_n` (`repeat_last_n`) | how many recent context tokens the penalties look at (default 64, `-1` = all). Special tokens are never penalized. |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` (`dry_range`), `dry_sequence_breakers` | DRY. The breakers can be an array of strings or a JSON-encoded array in a string, as llama.cpp accepts. |
| `xtc_probability`, `xtc_threshold` | XTC |
| `chat_template_kwargs.enable_thinking`, `enable_thinking` | thinking block on or off for this request |
| `side_request` | `true` for a request that branches off the chat without continuing it, such as asking for a summary of it. The chat's cache is saved to SSD first and this request's own state is never saved, so the chat's next request (a new turn or a regenerate) loads it back in a fraction of a second instead of reprocessing it. See [Prompt cache](#prompt-cache). |

Samplers run in this order: penalties and DRY, temperature, top-k, top-p, min-p, XTC (see
[Samplers](#samplers)). Only `n = 1` is supported. Audio and tool calls are not.

**Images** (server started with `--vision`): message content may be an array mixing text parts with
`{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}` (also `"image_url": "..."`
or `{"type": "image", "url": ...}`). Only base64 `data:` URLs are accepted (JPEG, PNG, HEIC, WebP,
GIF, … — whatever macOS decodes); web URLs are rejected with 400. As in Gemma's template, images in
an array-form system prompt are ignored. Message text must not contain the literal `<|image|>`.

**Responses.** Responses follow the OpenAI format. The thinking channel arrives as
`reasoning_content`, separate from `content`. Each final response or chunk also carries a
llama.cpp-style `timings` object (`cache_n`, `prompt_n`, `prompt_ms`, `predicted_n`,
`predicted_per_second`), so a client can see how much of the prompt came from the cache.

**Chat formatting.** The server renders Gemma 4's `chat_template.jinja` exactly. It trims messages,
merges consecutive assistant messages, turns later system messages into system turns, removes
thinking from earlier replies, and adds the empty thought channel when thinking is off. This is
checked byte for byte against the Jinja original (`tools/check_chat_template.py`). If the last
message is from the assistant, its turn stays open and the model continues it, which is how
Continue buttons and prefills work.

**Concurrency and cancelling.** The engine runs one request at a time; others wait in line. If the
client disconnects (the stop button, a regenerate, a closed tab), the request is cancelled,
including during prompt processing. Whatever was already processed stays cached, so sending the
same prompt again picks up where it stopped.

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "system", "content": "You are a concise assistant."},
               {"role": "user", "content": "Why is the sky blue?"}],
  "temperature": 0.9, "min_p": 0.05, "max_tokens": 300, "stream": false}'
```

## Samplers

All samplers run on the CPU over the logits in shared memory. A token step first drops every token
more than e^-20 less likely than the best one, then sorts the few that remain, so even with DRY
scanning a 15K-token context, sampling stays far below the ~40 ms a decode step takes.

| Stage | Settings | |
|---|---|---|
| Repetition / frequency / presence penalty | `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `penalty_last_n` (64) | over the last N context tokens; special tokens are exempt |
| **DRY** | `dry_multiplier` (0 = off, typical 0.8), `dry_base` 1.75, `dry_allowed_length` 2, `dry_penalty_last_n` (-1 = whole context), `dry_sequence_breakers` (`\n`, `:`, `"`, `*`) | see below |
| Temperature | `temperature` | ≤ 0 = greedy (penalties and DRY still apply) |
| Top-k, top-p, min-p | `top_k` (64), `top_p` (0.95), `min_p` (0) | standard truncation |
| **XTC** | `xtc_probability` (0 = off, typical 0.5), `xtc_threshold` (0.1) | see below |

**DRY ("Don't Repeat Yourself")** penalizes continuing a sequence that already appeared in the
context. Suppose the text ends with tokens that occurred earlier, and the match is at least
`dry_allowed_length` long. Then the token that followed that earlier occurrence loses
`multiplier · base^(match − allowed)` from its logit. Short echoes are untouched, and copying a
long phrase becomes very unlikely: with the defaults, an 8-token match costs 0.8 · 1.75⁶ ≈ 23.
Matches never extend across a sequence breaker, so repeated quotation marks, newlines and
asterisks don't count toward a match. A breaker is any token whose text contains one of the
breaker strings, or a special token. Breakers themselves are never penalized.

DRY also breaks repetition you asked for: with it on, "write this sentence five times" produces
variations. Turn it off per request with `dry_multiplier: 0`.

**XTC ("Exclude Top Choices")** removes the most predictable continuations some of the time. With
probability `xtc_probability`, if two or more tokens have p ≥ `xtc_threshold`, all of them except
the least likely one are removed. The result is more varied wording without making the text
incoherent. Tokens containing a newline and special tokens (EOS, turn markers) are never removed,
so replies still end normally.

## Prompt cache

Chat frontends send the whole conversation with every request. The prompt cache makes metal-g4 process
only the part that changed. In a chat that is almost always just the last
message or two.

**In memory.** Each request reuses the longest prefix it shares with the KV cache, and only the
rest is processed. Gemma's sliding-window layers keep just the last 1,536 positions, so the cache
can normally only be rewound by about 512 tokens. To make regenerates free anyway, the engine keeps a
**checkpoint** of the sliding window, taken right after each prompt (0.67 GB of GPU memory,
reserved at startup).

| Situation | Processed | Typical time |
|---|---|---|
| Regenerate (any reply length) | 1 token | ~0.05 s |
| New message | your message + the previous reply (Gemma's template formats past replies differently from a fresh one) | ~0.2–1 s |
| Continue | the few new tokens | ~0.2 s |
| Chat outgrew the context, oldest messages dropped | the new message (context shift, below) | ~0.6 s |
| Editing a message far back, or a new chat | everything after the edit | ~650 tok/s |

**Context shifting.** Once a chat no longer fits the context, chat frontends drop the oldest
messages and keep the system prompt at the top. The new prompt is then the
cached conversation with a block cut out of the middle. metal-g4 detects this, removes that block from
the KV cache, and moves everything after it down:
- Full-attention layers derive K from the position, so their V records just move.
- The sliding-window ring is rotated, and its keys are re-rotated to their new positions.

This takes 20–110 ms, after which only the new message is processed. Without it, every turn of a
long chat would reprocess the whole prompt, for example ~70 s at 30K tokens.

This is an approximation, the same one llama.cpp and KoboldCpp make. The kept messages were
processed while the dropped ones were still in context, so the model keeps a faint memory of them.
In tests the next-token distribution stayed close to a fresh run, usually with the same top
choice. Over many shifts the cache drifts further from what a fresh run would hold. Editing an
early message, a new chat, or a server restart gives a fresh state again. A shift is only used
when it saves at least 128 tokens of work and the kept part covers the 1,024-token sliding
window (it always does in practice). Otherwise metal-g4 reprocesses as before.

A frontend that summarises the messages it is about to drop usually sends the chat plus an
instruction first, then the trimmed chat. The cache then ends with that request's prompt and
summary, a few hundred tokens past the kept messages. The shift then starts from the
sliding-window checkpoint taken after the summary prompt instead of the live ring. Measured with a
6.2K-token chat, a 150-token summary and 3.3K tokens dropped: the trimmed prompt reused
2,832 tokens and computed 268, the summary and the new message, in 0.84 s.

**Side requests.** A frontend that asks for something about the chat (a summary, say) sends the
chat plus an instruction and gets a few hundred tokens back. Those tokens sit after the chat in the
cache, and once they are more than about 500 tokens past the last turn's checkpoint, the next regenerate
or turn can't rewind to the chat and reprocesses it from the start. With `"side_request": true` the
chat is saved to SSD before the side request runs (only what changed), the side request's own state
is never saved, and the chat's next request loads it back from disk (0.1–0.5 s). Measured with a
2.1K-token chat, a 600-token reply and a 650-token summary: the regenerate after the summary took 5.2 s
(all 2,101 tokens reprocessed) without the flag and 0.15 s with it.

**On SSD.** When you switch to another chat, quit (including Ctrl-C), or the server has been idle
for `--idle-save` seconds, the current chat is written to `cache/kv`. It is never saved per token.
Saving only writes what changed, and a regenerate or edit of a recent message replaces the chat's file
instead of adding a new one. When a request matches a saved chat much better than what is in
memory (at least 256 more tokens), the state is loaded from disk instead of reprocessed. Loading
24K tokens takes 0.2 s instead of about 40 s.

**Resource saver.** After `--unload-after` minutes without requests (default 10), `serve` saves the
chat and frees the model: weights, KV cache and all other GPU memory, about 19 GB at q4k. The server
keeps listening and uses about 10 MB until the next request. That request first reloads the model
(2–6 s) and then picks the chat up from SSD like any other. `/v1/models` and `/health` answer without
reloading. Chats shorter than `--cache-min` tokens, or any chat when the disk cache is off
(`--cache-size 0`), are not saved, and the next request processes them again.

- Saved chats take about **0.7 GB plus 22 KB per token** (q8 KV), e.g. ~1.2 GB for a 24K-token
  chat.
- The total is kept under `--cache-size` by deleting the **least recently used** chats. The budget
  covers all models under `cache/kv`.
- Each state is tied to the exact model file and KV format, so a different quantization never loads
  another one's states.
- Writes go to a temporary file first, so an interrupted save cannot leave a broken entry.

## Images

Gemma 4 reads pictures through a vision tower (a separate ~0.6B-parameter image encoder) that
turns each image into up to 280 "soft tokens" by default; they sit in the context like text.

1. `metal-g4 convert` writes the tower next to the model as `models/<repo>.g4v` (0.67 GB, 8-bit).
   For a model converted earlier, run `metal-g4 convert-vision google/gemma-4-31B-it`.
2. Start with `--vision`. It looks for `models/<model name>.g4v`, then for the tower of the
   repo the model was converted from, and otherwise uses Google's base-model tower
   (`models/gemma-4-31b-it.g4v`): most finetunes ship it unchanged. The startup
   summary says when it falls back. `--vision FILE` picks a tower explicitly.
3. Send pictures from a chat frontend or an API client (see [HTTP API](#http-api)),
   `metal-g4 run --image photo.jpg -p "..."`, or `/image PATH` in `metal-g4 run -i`.

An image of 280 tokens takes ~0.13 s on the GPU plus its prompt processing (~0.6 s in total).
Images are resized to fit the token budget (aspect ratio kept); `--image-tokens 1120` keeps more
detail (small text, far-away objects) at four times the context and ~1.5 s per image. The prompt
cache treats images like text: regenerates, follow-up messages and saved chats don't encode them again.

## Speculative decoding

Gemma 4 has small companion "assistant" models (model type `gemma4_assistant`, ~0.5B parameters)
trained to guess the next few tokens from the big model's hidden state. Convert one once, like a
model, then pass it with `--drafter`:

```sh
./start.sh convert-drafter <org/drafter-repo>     # -> models/<repo>.g4d (4-bit, ~0.25 GB)
./start.sh serve -m <model> --drafter <repo>      # the name, the repo id or a path all work
```

`--drafter` also takes the repo id or folder of an unconverted download (it is then quantized at
every start, ~0.4 s). It costs +0.3 GB of GPU memory. Generation then works in steps:

1. The drafter proposes a **tree** of candidates: its best guess for each of the next five
   tokens, plus second and third choices near the root (15 tokens by default, `--spec-nodes`).
2. The model computes all 16 positions (the current token + the tree) in **one pass** that costs
   about twice a normal token: on Apple GPUs the matrix units do 16 tokens for the price of 2.
3. Your sampler draws the next token from the model's own probabilities at each node, exactly as
   without a drafter. While the drawn token is one the drafter proposed, it moves on to that node
   and draws again; the first token it didn't foresee ends the step.

Every token therefore comes from the same distribution as without speculation (same sampler,
same penalties), so quality is unchanged. With `--temp 0` the text matches a run without the
drafter up to near-ties: the check pass computes logits with different kernels (differences of
~1e-4 KL), so two candidates within ~0.01 of each other can swap. What changes is
how many tokens one step yields: measured with a 31B roleplay finetune and a community drafter
for it, ~3 tokens per step at temperature 1 + min-p + DRY (~3.1–3.6 greedy):

| | plain | speculative |
|---|---|---|
| roleplay, temp 1, short context | 26–27 tok/s | 33–35 tok/s |
| greedy prose, short context | 27.5 tok/s | 44 tok/s |
| summary at 4.7K context, temp 1 | 20 tok/s | 22–24 tok/s |

The gain shrinks at long context (attention over the cache grows with each of the 16 positions)
and with text the drafter predicts poorly. The drafter must match the model's architecture (31B:
hidden size 5376); one trained on the model you run (or its base) predicts it best.
`run` and `serve` print tokens per step; `run -i` toggles it with `/spec`.

## Choosing a quantization

Quality is measured as KL divergence from the q8 model on answers the model wrote itself (lower is
closer to the original; "same top token" is how often the most likely next token agrees with q8).
Measured on a community finetune of Gemma 4 31B, 4 prompts, ~590 answer tokens:

| Finetune | Size | Mean KL | p95 KL | Same top token | Decode at 2K |
|---|---|---|---|---|---|
| q4, plain rounding | 17.62 GB | 0.084 | 0.38 | 91.0% | 24.6 tok/s |
| q4 + calibration | 17.62 GB | 0.045 | 0.22 | 91.5% | |
| `q4k` + calibration | 17.62 GB | 0.036 | 0.20 | 94.2% | |
| **`q4k` + calibration + bit allocation (+3%)** | **18.15 GB** | **0.030** | **0.145** | **94.9%** | **24.1 tok/s** |
| q5, plain rounding | 21.3 GB | 0.022 | | 96% | 21.7 tok/s |
| q6, plain rounding | 25.0 GB | 0.006 | | 99% | 19.0 tok/s |
| q8 | 32.6 GB | baseline | | | |

Decode speed is limited by memory bandwidth, so speed scales with file size. Stock Gemma 4 31B-it
quantizes more easily (plain q4: 0.034, q5: 0.0077, q6: 0.0036); for it, use Google's QAT
checkpoint (`google/gemma-4-31B-it-qat-q4_0-unquantized`, KL 0.022, auto-detected and stored
losslessly). `--override` raises chosen tensors by hand, for example `--quant q4 --override down=q6`.
The three steps below are what produced the recommended row.

**Activation-aware quantization** improves quality at the same size and speed. Each 4-bit group
stores a scale and an offset, and the converter has to choose them. Gemma 4's matrix inputs are
very uneven: a few channels carry thousands of times the average energy, so rounding errors on
the weights that meet those channels matter far more than others. `metal-g4 calib` runs sample text
through the model and records each input channel's mean square. With `--imatrix`, the converter
then picks every group's scale and offset to minimize the rounding error weighted by those values,
using a least-squares fit over many candidate scales.

On the finetune's q4 this nearly halves the loss: KL 0.084 → 0.045 (p95 0.38 → 0.22) at an identical
17.62 GB. The better scale search alone, without statistics, gives 0.075.

**`q4k` format** (`--quant q4k`) improves quality further at the same 4.5 bits per weight. It
follows llama.cpp's Q4_K layout: super-blocks of 256 weights with fp16 `d` and `dmin`, and a 6-bit
scale and 6-bit offset for each 32 weights, instead of fp16 scale and offset per 64. The finer
groups cost no extra bits because their scales are themselves quantized. The converter also
searches the super-block scales for the lowest activation-weighted error.

| Finetune, 17.62 GB, activation-aware | Mean KL vs q8 | p95 | Same top token |
|---|---|---|---|
| `q4` (affine, scale + offset per 64) | 0.0445 | 0.218 | 91.5% |
| `q4k` | **0.0358** | **0.198** | **94.2%** |

Decoding the 6-bit sub-scales costs a little arithmetic: measured in Low Power Mode (where the GPU
is compute-bound), `q4k` decoded 7% slower. At full power an 18.15 GB `q4k` + allocation
conversion runs at 24.1 tok/s at 2K context, against 24.6 for plain q4 at 17.62 GB.

**Per-tensor bit allocation** spends a small size budget where it helps most. `metal-g4 quant-alloc`
measures every matrix's activation-weighted relative error at q4k, q5 and q6 (embedding q6 / q8)
on sampled rows. It then upgrades greedily by error reduction per extra byte until the budget is
used, and prints the matching `convert` flags. Every matrix output is normalised before it
reaches the residual stream, so relative error is comparable across matrices. With a +3% budget
it mostly picks the attention output projections and the QKV projections of later layers.

| Finetune q4k, activation-aware | Size | Mean KL | p95 | Same top token |
|---|---|---|---|---|
| uniform q4k | 17.62 GB | 0.0358 | 0.198 | 94.2% |
| + allocation (+3%: 61 matrices at q5, 8 at q6) | 18.15 GB | **0.0304** | **0.145** | **94.9%** |

```sh
./build/metal-g4 quant-alloc google/gemma-4-31B-it --imatrix cache/gemma-4-31b-it.g4im --budget 0.495G
# prints e.g.  --quant q4k --override o@0=q5,...
```

`metal-g4 quant-eval <repo> --imatrix stats.g4im` compares candidate formats on sampled matrices
without building them (activation-weighted error). `q4k` beat the alternatives tested there,
including non-uniform 16-level formats (llama.cpp IQ4_NL / IQ4_XS style), in every matrix class.

**The full recipe.** Calibrate with a higher quantization of the same model (q8 is best) on text
that looks like your use: chat-formatted conversations plus some prose. About 15K tokens is enough
(a literal `<bos>` separates documents); replies your own model wrote are best. The q8 file is only needed for calibration and can be deleted afterwards.

```sh
R=google/gemma-4-31B-it                                                        # or any finetune
./build/metal-g4 convert $R --quant q8                                         # reference for calibration
./build/metal-g4 calib -m gemma-4-31b-it-q8 -f my_chats.txt -o cache/gemma-4-31b-it.g4im
./build/metal-g4 quant-alloc $R --imatrix cache/gemma-4-31b-it.g4im --budget 0.495G \
    | tail -1 > cache/gemma-4-31b-it-alloc.txt                                 # +3% (0.53 GB)
bash -c "./build/metal-g4 convert $R $(cat cache/gemma-4-31b-it-alloc.txt) \
    --imatrix cache/gemma-4-31b-it.g4im -o models/gemma-4-31b-it-q4k-im-mix.g4m"
```

Pass the flags through `bash` as shown: zsh does not split `$(...)` into separate arguments.

The KV cache defaults to q8 with per-32-value scales, which costs very little (decode KL vs. the
fp32 reference ~0.004–0.006 with q8 KV, ~0.002 with `--kv f16`). 4-bit
KV is not usable for this model (KL ~0.26 even with Hadamard rotation).

## Memory use

Everything is allocated once at startup (`--verbose` lists it). For an 18.15 GB model at the
default 32K context:

| Buffer | Size |
|---|---|
| Weights (3 segments) | 18.15 GB |
| KV cache, sliding layers (1,536-position ring) | 0.67 GB |
| Sliding checkpoint (`--no-checkpoint` removes it) | 0.67 GB |
| KV cache, full layers (V only, scales with `--ctx`) | 0.71 GB at 32K (~22 KB per token) |
| Activations, prefill scratch, logits | ~0.5 GB |
| **Total** | **~20.7 GB** of the 45.1 GB GPU budget |

A 64K context (`--ctx 65536`) adds about 0.7 GB. `--vision` adds ~0.73 GB at the default 280
tokens per image (0.67 GB of weights; its scratch shares the text model's buffers), ~1 GB at 1120.
`--drafter` adds ~0.3 GB (4-bit weights + 16 rows of activations and logits). The prompt cache's only host-side buffer is a
32 MB staging buffer, created on the first save or load.

## Performance

Measured on the M5 Max 40c at full power (65 W charger) with an 18.15 GB conversion (`q4k` +
calibration + 3% bit allocation). Speed depends on the file size and format, not on which Gemma 4
31B checkpoint it is:

| Context | Decode | Prefill (prompt of that length) |
|---|---|---|
| 512 | 25.6 tok/s (39 ms/token) | 730 tok/s |
| 2K | 24.1 tok/s | 620–675 tok/s |
| 8K | 22.4 tok/s | 480–520 tok/s |
| 30K | 20.8 tok/s | 415 tok/s |

| | |
|---|---|
| Regenerate | ~0.05 s to first token, also after a pause (the model stays GPU-resident while loaded) |
| SSD save / load (24K-token chat) | 0.35 s / 0.20 s |

Where the time goes in decode: reading the weights sets the floor (18.15 GB at ~566 GB/s ≈
32 ms/token). The weight matrix-vector products run at 490–570 GB/s; decoding the 4-bit values
costs about as much arithmetic as reading them, so there is little headroom left. Attention adds
the rest and grows with context: sliding-window layers take ~29 µs each (50 layers), full-attention
layers 57 µs at 2K, 172 µs at 8K and 543 µs at 32K (10 layers).

## Where data is stored

Everything stays inside the repository, and both data folders are git-ignored:

```
models/                      converted .g4m files
cache/hf/                    Hugging Face downloads (cache/hf/<org>/<repo>; deletable after converting)
cache/kv/                    saved prompt-cache states (cache/kv/<model key>/; capped by --cache-size)
models/<repo>.g4v            vision towers (image input, --vision)
models/<repo>.g4d            speculative-decoding drafters (--drafter)
cache/<model>.g4im           calibration statistics for --imatrix (10 MB each, if you calibrate)
build/                       build output
```

Nothing is written to `~/.cache` or other system folders.

## How it works

### Model

Gemma 4 31B has 60 layers in a repeating pattern of 5 sliding-window layers and 1 full-attention
layer.

| | Sliding layers (50) | Full layers (10) |
|---|---|---|
| Attention | 32 query / 16 KV heads, head dim 256 | 32 query / 4 KV heads, head dim 512 |
| Window | 1,024 keys | whole context |
| RoPE | θ = 10k, all dims | θ = 1M, first 64 of 256 frequency pairs |
| KV cache | ring of window + chunk = 1,536 positions | **V only**. There is no `v_proj`: K = rope(V · k_norm), re-derived inside the attention kernel |

Other facts that matter for the implementation:
- Hidden size 5,376, GeGLU FFN 21,504, vocabulary 262,144 with tied embeddings, final logit
  softcap 30.
- The residual stream carries an embedding scale of 73.5.
- Matmul inputs have extreme outlier channels (max/rms up to ~2000). This is why 4-bit PTQ loses
  quality and why per-vector int8 KV failed.

### Engine

| Part | |
|---|---|
| `src/convert/` | HF download (libcurl, resumable), mmap'd safetensors reader, converter (fuses `[q;k;v]` and `[gate;up]` into single matrices), `quant_eval.cpp` (format comparison and per-tensor bit allocation) |
| `src/model/` | config validation, `.g4m` format, quantizer (activation-weighted least-squares scale search; 32-value blocks with fp16 scale ± bias per group, plus `q4k` super-blocks), calibration statistics (`imatrix`), tokenizer (BPE with byte fallback, matches HF) |
| `src/runtime/engine.mm` | memory plan, segmented weight upload (≤ 8 GB buffers), forward-pass encoding, KV rewind / checkpoint / save / load |
| `src/kernels/` | `qmv.metal`: decode matrix-vector with fused epilogues, a K-split variant for narrow outputs, and the QKV projection fused with the per-head Q/K/V prep. `qmm_mpp.metal`: prefill GEMM on Metal 4 tensor ops (bf16 activations × fp16-dequantized weight tiles → fp32). `attn.metal`: decode attention (sliding layers: one SIMD group per 32-key split with online softmax in registers; full layers: flash-decoding with split-K reduce). `attn_prefill.metal`: prefill attention on tensor ops (fp32 Q × fp16 K/V). `norm.metal`: embed, RMSNorm, QKV prep, GeGLU. All weight kernels read scales through one helper, so every format works in every kernel. |
| `src/runtime/prompt_cache.*` | memory vs. disk reuse, save policy, LRU eviction |
| `src/runtime/sampler.h` | CPU sampler over the shared-memory logits |
| `src/server/` | HTTP/1.1 + SSE server, Gemma 4 chat-template port, OpenAI endpoints |

The design choices behind this:
- **No allocation after startup.** All buffers go through a single allocator that keeps a ledger,
  checks the GPU budget and registers them in a residency set.
- **fp32 residual stream and activations.** Values reach the thousands, so the prefill GEMM reads
  bf16 copies, not fp16.
- **fp32 Q in prefill attention.** fp16 Q flipped a sensitive token (KL 0.98). fp16 K, V and
  probabilities are fine.
- **Kernels are templates per weight format** (`q{bits}{s|a}_g{group}` or `q4k`), selected by
  name at load time. One model can mix formats per tensor.

## Development

```sh
./build/metal-g4-tests [json|quant|sampler|gpu|kv_rope|attn] # unit tests on synthetic data, no model needed
./build/metal-g4-tests perf | perf_prefill | perf_attn # kernel throughput at real shapes
python3 tools/check_chat_template.py          # chat template vs. the Jinja original
```

**Numerical validation.** Run this after any kernel or forward-pass change. The chain of trust is:
HF transformers ⟷ `tools/reference.py` (fp32 NumPy, matched layer by layer to ~1e-6 with
`tools/hf_layer_check.py`) ⟷ the engine.

```sh
M=gemma-4-31b-it-q8   # validate with a q8 model (convert --quant q8 first)
IDS="2 $(./build/metal-g4 tokenize -m $M '<|turn>user
Explain why the sky is blue, briefly.<turn|>
<|turn>model
')"
./build/metal-g4 logits -m $M --ctx 4096 --quiet --decode --ids "$IDS" -o /tmp/dec.bin
python3 tools/reference.py --model cache/hf/google/gemma-4-31B-it --ids "$IDS" --out /tmp/ref.npy
python3 tools/compare_logits.py /tmp/ref.npy /tmp/dec.bin
```

Expected for q8: mean KL ≈ 0.004–0.006 with a q8 KV cache, ≈ 0.002 with `--kv f16`. `CLAUDE.md`
has the full procedures, including prompt-cache checks, debug environment variables (`G4_SKIP`,
`G4_NO_MPP`, …) and the invariants the code relies on.

**Perplexity caveat.** Instruction-tuned Gemma 4 gives absurd perplexity on text it didn't write
(also in HF transformers). Compare quantizations by KL on the model's own answers, not with
`metal-g4 ppl`.
