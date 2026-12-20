// Token generation with optional speculative decoding (Gemma 4 assistant / MTP drafter).
//
// Plain mode: forward the previous token, sample the next one — the loop run / serve always had.
// Speculative mode (Engine built with a drafter, nodes > 0): each step drafts a small static tree
// of candidate continuations with the drafter (one drafter pass per tree level; node children are
// the drafter's top-ranked tokens), verifies all of it in one target forward (Engine::verify_tree,
// ~2x a decode step for up to 16 tokens) and walks it: at each node the target's own sampler
// draws the next token from the node's logits; if a child holds that token the walk continues
// there, else the drawn token ends the step. Every token is therefore drawn from the target
// model's distribution as in plain decoding (same sampler, same context): the output
// distribution is unchanged, only the RNG stream differs (and greedy near-ties ~0.01 apart can
// flip: verify rows run on the tensor-op matvec, ~1e-4 KL from the decode kernels). Measured acceptance (lunelight q4k,
// roleplay prompts, 15 nodes): ~2.9 tokens per step sampled, ~3.1 greedy.
//
// The tree shape (rank paths: [0, 1] = the best drafter token, then its second-best follower) was
// fitted on roleplay chats with metal-g4 mtp-eval --k 7; nodes N keeps its N most frequent paths.
#pragma once
#include <cstdint>
#include <vector>

#include "runtime/engine.h"
#include "runtime/sampler.h"

namespace g4 {

class Decoder {
 public:
  // nodes: draft tokens per step (1..15); 0 = plain decoding. Ignored without a drafter.
  Decoder(Engine& eng, Sampler& smp, int nodes);

  // Start generating after a prefill that returned `logits` (the prompt's last position).
  void begin(const float* logits);
  // The next token. Calling next() again accepts the previous token into the context.
  int next();
  // End of generation: leave the cache holding the context up to the last token next() returned
  // (keep_last) or up to the one before it (the last token is dropped, e.g. EOS / a stop string).
  void finish(bool keep_last);
  // Tokens in the context including the last returned one (plain decoding: the engine position
  // after forwarding it). Generation must stop before this reaches the engine's max context.
  int ctx_len() const { return (int)ctx_.size(); }

  struct Stats {
    int steps = 0;       // verify steps (speculative)
    int spec_tokens = 0; // tokens produced by them (accepted drafts + the target's own token)
    int plain = 0;       // tokens produced by plain decode steps
    double draft_s = 0, verify_s = 0;
  };
  const Stats& stats() const { return st_; }
  bool speculative() const { return nodes_ > 0 && enabled_; }
  bool available() const { return nodes_ > 0; }  // a drafter is loaded
  void set_enabled(bool on) { enabled_ = on; }

 private:
  struct Node {
    int parent;
    int rank;  // rank of its token among the drafter's (penalty-adjusted) logits at the parent
  };
  Engine& eng_;
  Sampler& smp_;
  int nodes_ = 0;
  bool enabled_ = true;
  std::vector<Node> shape_;  // [0] = root; parents before children
  std::vector<int> ctx_;     // prompt + returned tokens (the last one is not in the cache yet)
  std::vector<int> queue_;   // decided tokens not yet returned (front = queue_[qi_])
  size_t qi_ = 0;
  int base_ = 0;  // ctx_ size at begin()
  const float* logits_ = nullptr;  // plain mode: logits for the next token, if already computed
  std::vector<int> sctx_;          // scratch: sampler context along a tree path
  Stats st_;

  int sample(const float* logits, const std::vector<int>& ctx);
  int step_plain();
  void step_spec();
};

}  // namespace g4
