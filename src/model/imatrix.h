// Activation statistics for activation-aware quantization ("importance matrix").
//
// For every quantized matmul, the mean of x_k^2 over calibration tokens for each input channel k.
// The expected squared output error of a weight row is sum_k E[x_k^2] * (w_k - w^_k)^2 (ignoring
// cross terms), so the converter weights each group's rounding error by these values: errors on
// channels that carry the large outlier activations of Gemma 4 cost the most.
//
// File (.g4im): "G4IM" u32 version, u32 n_layers, u32 hidden, u32 ffn, u32 reserved, u64 tokens,
// u32 q_dim[n_layers], then float32 data laid out as Engine::act_stats():
//   per layer [qkv_in: hidden][o_in: q_dim(l)][gate_up_in: hidden][down_in: ffn], then [lm_in: hidden].
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace g4 {

struct ActStats {
  uint32_t n_layers = 0, hidden = 0, ffn = 0;
  uint64_t tokens = 0;
  std::vector<uint32_t> q_dim;
  std::vector<float> data;  // mean x^2

  // Input-channel statistics for a quantized tensor of the given class ("qkv", "o", "gate_up",
  // "down", "embed" = LM head input) at layer l; nullptr if unavailable.
  const float* input(const std::string& cls, int l) const;
  void save(const std::string& path) const;
  static ActStats load(const std::string& path);
};

}  // namespace g4
