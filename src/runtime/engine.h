// Inference engine for Gemma 4 31B on Apple Silicon (Metal).
//
// Construction performs *all* allocation (weights, KV cache, activations, scratch) and a warm-up
// forward pass; forward() never allocates. Single sequence. The engine remembers which tokens are in
// the KV cache so a new prompt can reuse the longest cached prefix (see rewind()).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/config.h"
#include "model/tokenizer.h"

namespace g4 {

class VisionTower;
struct ImagePatches;

enum class KvType { Q8, F16 };

struct EngineOptions {
  std::string model_path;
  int max_ctx = 32768;      // full-attention cache capacity (tokens)
  int prefill_chunk = 512;  // tokens per prefill step (multiple of 64); sizes activations + ring
  KvType kv = KvType::Q8;
  bool verbose = true;
  bool memory_detail = false;  // print every allocation and the weight-read speed (--verbose)
  // Evaluation mode: also allocate a [chunk][vocab] logits buffer so forward_all() can return
  // logits for every position (perplexity). Costs chunk * vocab * 4 bytes (128 MB at chunk 128).
  bool all_logits = false;
  // Prompt caching: keep a copy of the sliding-window ring taken after each prompt (checkpoint()),
  // so the cache can be rewound to the end of the prompt even after a long reply overwrote the
  // ring (regenerate). Costs one more sliding-ring buffer (~0.67 GB at chunk 512, q8).
  bool rewind_checkpoint = true;
  // Calibration: accumulate sum(x^2) per input channel of every quantized matmul (metal-g4 calib,
  // act_stats()). Costs one small dispatch per matmul input; off for inference.
  bool act_stats = false;
  // Image input: path of a .g4v vision tower (empty = text only; nothing vision-related is loaded or
  // allocated). image_tokens = the largest per-image budget (70/140/280/560/1120 soft tokens); the
  // tower's scratch is sized for it. The prefill chunk is raised to hold the largest image
  // (an image's soft tokens are always computed in one chunk: they attend to each other).
  std::string vision_path;
  int image_tokens = 280;
  // Speculative decoding: a Gemma 4 assistant ("MTP") drafter, as a .g4d file (convert-drafter) or
  // a checkpoint folder (config.json + safetensors, quantised at init); empty = none. ~0.3 GB.
  std::string drafter_path;
};

// On-disk KV state (save_state / load_state). Two files per entry:
//   <base>.g4kv  header + token ids + sliding-layer K/V for positions [swa_lo, n)  (rewritten)
//   <base>.g4kvf full-layer V records, position-major, append-only (record p at p * rec_bytes)
struct KvFileHeader {
  char magic[4];            // "G4KV"
  uint32_t version;
  uint64_t model_key;       // Engine::model_key()
  uint32_t kv_type;         // KvType
  uint32_t n_tokens;        // tokens whose state the entry holds
  uint32_t swa_lo;          // first position with sliding K/V stored
  uint32_t window;
  uint64_t full_rec_bytes;  // bytes per position in the .g4kvf file
  uint64_t swa_pos_bytes;   // bytes per position of the sliding section
  uint32_t reserved[8];
};

class Engine {
 public:
  explicit Engine(const EngineOptions& opt);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const ModelConfig& config() const;
  const Tokenizer& tokenizer() const;
  int pos() const;
  int max_ctx() const;
  void reset();

  // ---- prompt caching ----
  // Tokens whose K/V are in the cache (size == pos()).
  const std::vector<int>& cached_tokens() const;
  // Largest k <= min(n - 1, pos()) such that toks[0..k) equals the cached prefix and the cache can
  // be rewound to k. Rewinding is limited by the sliding-window ring: the window of keys before k
  // must still be present (in the ring or in the checkpoint). Returns 0 if nothing is reusable.
  int reusable_prefix(const int* toks, int n) const;
  // Drop cached tokens from `keep` on (keep must be <= reusable_prefix of the next prompt).
  void rewind(int keep);
  // Snapshot the sliding ring (call after processing a prompt, before generating). No-op when
  // EngineOptions::rewind_checkpoint is off.
  void checkpoint();
  // Sliding attention window (keys per query, incl. itself).
  int window() const;

  // ---- context shifting ----
  // A frontend that runs out of context drops old messages from the middle of the prompt (after
  // the system prompt). shift(at, n) deletes cached positions [at, at+n) and renumbers the rest
  // instead of recomputing it: full-layer V records move down (their K is derived from the
  // position at attention time), the sliding ring is rotated by n slots and its K vectors are
  // re-rotated by -n positions. The kept tokens' K/V still reflect the deleted text (the usual
  // context-shift approximation; llama.cpp / KoboldCpp do the same). Invalidates the checkpoint.
  //
  // shift_reusable: how many leading tokens of toks (<= len - 1) the cache would hold after
  // shift(at, n), given toks[0, at) == cached[0, at) and toks[at..] == cached[at + n..]; 0 if the
  // shift cannot serve them (the sliding window before that point would have to come from
  // positions the ring no longer holds). The ring may also come from the checkpoint: then
  // shift(at, n, reuse) first goes back to it (rewinding a request's output, e.g. a summary
  // request asked after the chat, whose prompt the frontend then trims).
  int shift_reusable(int at, int n, const int* toks, int len) const;
  void shift(int at, int n, int reuse = 0);

  // ---- KV state on disk (see KvFileHeader) ----
  // Identifies the model file + KV format; states are only loaded into the same model.
  uint64_t model_key() const;
  // Write the current state to <base>.g4kv/.g4kvf. Full-layer records [0, full_from) are assumed
  // to be in the .g4kvf file already (same tokens) and are kept; the file is cut to pos() records.
  // Returns bytes written.
  uint64_t save_state(const std::string& base, int full_from);
  // Replace the cache with the first `keep` tokens of a saved state (keep <= n_tokens, and
  // keep - window + 1 >= swa_lo unless swa_lo == 0). Returns bytes read.
  uint64_t load_state(const std::string& base, int keep);
  // Reads a state header + its tokens; false if missing, corrupt or for another model / KV type.
  bool read_state_header(const std::string& base, KvFileHeader* h, std::vector<int>* tokens) const;

  // Run `n` tokens at the current position. Returns logits (vocab floats, softcapped) of the last
  // token, valid until the next call; nullptr when want_logits is false.
  const float* forward(const int* tokens, int n, bool want_logits = true);

  // Speculative verification: run 1..16 tokens and return softcapped logits for every one of them
  // ([n][vocab], valid until the next call). 2..16 tokens cost about one tensor-op matvec pass.
  const float* forward_rows(const int* tokens, int n);

  // Evaluation: run up to `chunk` tokens and return softcapped logits for all of them
  // ([n][vocab], valid until the next call). Requires EngineOptions::all_logits.
  const float* forward_all(const int* tokens, int n);
  int chunk() const;

  // ---- speculative decoding (EngineOptions::drafter_path; runtime/spec.h drives it) ----
  bool has_drafter() const;
  // One drafter pass over n rows (1..16), all querying at position pos() over the cached keys (the
  // drafter has no K/V of its own). Row r drafts the token after toks[r]; its hidden input is the
  // target's final hidden state of position pos() - 1 (src[r] < 0) or the drafter's output hidden
  // of row src[r] of the previous draft() call. Returns the drafter's logits [n][vocab] (no softcap).
  const float* draft(const int* toks, const int* src, int n);
  // Verify a draft tree of n (2..16) tokens: toks[0] is the root (the next token of the sequence),
  // parents[i] < i the parent of node i (parents[0] = -1). Node i is computed at position
  // pos() + depth(i) attending to its ancestors only. Returns softcapped logits [n][vocab]. The
  // tree's K/V are written but not committed: call accept_tree next.
  const float* verify_tree(const int* toks, const int* parents, int n);
  // Commit a root-to-node path of the last verified tree (path[0] = 0, increasing node indices):
  // its K/V move to positions pos() .. pos() + len - 1, which become cached.
  void accept_tree(const int* path, int len);

  // ---- MTP drafting (prototype, metal-g4 mtp-eval) ----
  // Read-only views of the state a Gemma 4 assistant drafter uses, valid until the next forward():
  // the final-norm output of the last forwarded token, and the K/V of the last sliding and the
  // last full layer ([head][slot][dim], slot = pos % cap; Q8: int8 + fp16 scale per 32 values,
  // F16: fp16; full layers cache only V, K = rope(V * k_norm)).
  struct DraftKv {
    const uint8_t *k_data, *k_scale, *v_data, *v_scale;
    int kvh, hd, cap;
  };
  struct DraftView {
    const float* hidden;  // [hidden]
    DraftKv swa, full;
    const float* full_k_norm;  // [full head_dim]
    bool q8;
    int swa_lo;  // first position whose sliding K/V is still in the ring
  };
  DraftView draft_view() const;
  // Dequantized embedding row of token id, times the embedding scale (what the first layer sees).
  void embed_row(int id, float* out) const;

  // GPU execution time of the most recent forward() (sum over its command buffers), seconds.
  double last_gpu_time() const;

  // What loading did, for the CLI's startup summary.
  struct LoadInfo {
    double seconds = 0, read_gbps = 0;
    uint64_t weight_bytes = 0, gpu_bytes = 0, gpu_budget = 0;
    std::string provenance;  // .g4m provenance as JSON (source, format, imatrix, ...)
  };
  LoadInfo load_info() const;

  // Calibration (EngineOptions::act_stats): per-channel sum of squares of each quantized matmul's
  // input over all tokens forwarded so far. Layout: per layer [qkv_in: hidden][o_in: q_dim(l)]
  // [gate_up_in: hidden][down_in: ffn], then [lm_head_in: hidden].
  std::vector<float> act_stats() const;

  // Vision tower (EngineOptions::vision_path), or nullptr.
  VisionTower* vision() const;

  // ---- image input (needs the vision tower) ----
  // An image occupies BOI, n_soft x id, EOI in the token sequence, where id (>= kImageIdBase, never
  // a vocabulary id) stands for that image: a hash of its preprocessed pixels and the tower file,
  // so the prompt cache sees the same image as the same tokens. add_image registers the patches and
  // returns the full run; the tower runs lazily, in the forward() that first computes the run.
  // A run must be computed whole, in one forward() call (its tokens attend to each other on the
  // sliding layers). Images not in the cache and not added since the last forward() are dropped
  // when the next one is added.
  static constexpr int kImageIdBase = 1 << 30;
  static bool is_image_id(int id) { return id >= kImageIdBase; }
  std::vector<int> add_image(const ImagePatches& p);
  // Largest k' <= k such that toks[0, k') does not end inside an image run (a cache cut at k' lets
  // the rest of the prompt compute whole runs). Every reuse point the prompt cache picks goes
  // through this.
  static int image_boundary(const int* toks, int k) {
    while (k > 0 && is_image_id(toks[k]) && toks[k - 1] == toks[k]) --k;
    return k;
  }
  // Tokens of toks[0, n) the next prefill step takes: at most chunk(), never ending inside an
  // image run (forward() splits the same way; callers that poll between steps use this).
  int chunk_len(const int* toks, int n) const;
  // Vision-tower GPU time spent in the most recent forward(), seconds (0 if no image was encoded).
  double last_vision_time() const;

  // Debug: final-normed hidden state of the last token from the most recent forward().
  std::vector<float> last_hidden() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace g4
