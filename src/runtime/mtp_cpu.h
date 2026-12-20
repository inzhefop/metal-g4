// Gemma 4 assistant ("MTP") drafter on the CPU, fp32 — a prototype for measuring how many drafted
// tokens the target model would accept (metal-g4 mtp-eval), not for serving (~20 ms per draft step).
//
// Mirrors transformers' Gemma4AssistantForCausalLM + its candidate generator:
//   in      = concat(target_embed(token) * embed_scale, h)   h: the target's final-norm output for
//             the previous position (first step), else the drafter's own post_projection output
//   x       = pre_projection(in)                              [2 * 5376] -> [1024]
//   4 layers (3 sliding, 1 full), Gemma 4 decoder layers with q_proj / o_proj only: they attend to
//             the target's K/V of its last sliding / last full layer (read from the engine's cache),
//             query at a fixed position for every step of one chain, no causal mask over the keys
//   hn      = norm(x);  logits = embed_tokens @ hn (tied, no softcap);  h' = post_projection(hn)
#pragma once
#include <string>
#include <vector>

#include "runtime/engine.h"

namespace g4 {

class MtpDrafter {
 public:
  explicit MtpDrafter(const std::string& dir);  // config.json + *.safetensors
  int vocab() const { return vocab_; }
  int backbone() const { return B_; }

  // One draft step: query at position qpos, keys = target positions [0, n_keys) (sliding layers:
  // the last `window` of them). in_emb / in_hidden: [backbone]. Writes logits [vocab] and the
  // hidden state for the next step [backbone].
  void step(const float* in_emb, const float* in_hidden, const Engine::DraftView& v, int qpos, int n_keys,
            float* logits, float* hidden_out);

 private:
  struct Layer {
    bool full;
    int hd;
    std::vector<float> in_norm, q, q_norm, o, post_attn_norm, pre_ffn_norm, gate, up, down, post_ffn_norm;
    float scalar = 1.0f;
  };
  int D_ = 1024, F_ = 8192, B_ = 5376, vocab_ = 262144, n_heads_ = 32, window_ = 1024;
  float eps_ = 1e-6f, swa_theta_ = 10000.0f, full_theta_ = 1e6f, full_partial_ = 0.25f;
  std::vector<float> embed_, pre_proj_, post_proj_, norm_;
  std::vector<Layer> layers_;

  void attention(const Layer& L, const float* q, const Engine::DraftView& v, int n_keys, float* out) const;
};

}  // namespace g4
