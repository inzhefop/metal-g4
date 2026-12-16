// Gemma 4 31B (dense) text-model hyper-parameters.
//
// The engine is specialised for this one architecture: kernels are instantiated for these exact
// shapes. Config is still read from the checkpoint so finetunes are validated rather than assumed.
#pragma once
#include <array>
#include <cstdint>
#include <string>

#include "util/json.h"

namespace g4 {

enum class LayerKind : uint8_t { Sliding = 0, Full = 1 };

struct ModelConfig {
  int hidden = 5376;
  int ffn = 21504;
  int n_layers = 60;
  int vocab = 262144;
  int n_heads = 32;

  // Sliding-window ("local") layers.
  int swa_head_dim = 256;
  int swa_kv_heads = 16;
  int swa_window = 1024;  // attends to keys with pos > q_pos - window (i.e. `window` keys incl. self)
  float swa_rope_theta = 10000.0f;

  // Full ("global") layers. attention_k_eq_v: no v_proj, V = rmsnorm(k_proj(x)) (no weight),
  // K = rope(V * k_norm.weight). Only V is cached; K is re-derived inside attention.
  int full_head_dim = 512;
  int full_kv_heads = 4;
  float full_rope_theta = 1000000.0f;
  float full_partial_rotary = 0.25f;  // "proportional": first 64 of 256 freq pairs rotate, rest identity

  float rms_eps = 1e-6f;
  float final_logit_softcap = 30.0f;
  float embed_scale = 73.5f;  // sqrt(5376)=73.32 rounded to bf16, matching HF numerics

  int bos_id = 2;
  std::array<int, 3> eos_ids{1, 106, 50};  // <eos>, <turn|>, <tool_response|> per generation_config

  std::array<LayerKind, 60> layer_kind{};

  bool is_full(int l) const { return layer_kind[l] == LayerKind::Full; }
  int head_dim(int l) const { return is_full(l) ? full_head_dim : swa_head_dim; }
  int kv_heads(int l) const { return is_full(l) ? full_kv_heads : swa_kv_heads; }
  int q_dim(int l) const { return n_heads * head_dim(l); }
  int kv_dim(int l) const { return kv_heads(l) * head_dim(l); }
  // Rows of the fused attention input projection: [q | k | v] (sliding) or [q | k] (full).
  int qkv_rows(int l) const { return q_dim(l) + kv_dim(l) * (is_full(l) ? 1 : 2); }
  int n_full_layers() const;
  int full_rope_pairs() const { return (int)(full_partial_rotary * full_head_dim) / 2; }  // 64

  // Parse an HF config.json (top-level Gemma4ForConditionalGeneration or bare text config) and
  // verify it is the 31B-dense shape this engine is built for. Throws with a precise reason.
  static ModelConfig from_hf(const Json& cfg);
  Json to_json() const;
  static ModelConfig from_json(const Json& j);
};

}  // namespace g4
