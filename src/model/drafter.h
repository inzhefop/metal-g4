// Gemma 4 assistant ("MTP") drafter for speculative decoding: config, weight layout, quantisation
// and the .g4d file (metal-g4 convert-drafter).
//
// The engine runs the drafter from one buffer of q4a_g64 matrices plus one of fp32 norm weights;
// drafter_layout() fixes where everything goes. It loads either straight from a Hugging Face
// checkpoint (config.json + safetensors, quantised at startup) or from a .g4d file, which is the
// same two buffers already quantised:
//
//   [0, 64)              G4dHeader
//   [64, 64 + json_len)  JSON: {"config": <the checkpoint's config.json>, "provenance": {...}}
//   [data_offset, +w)    weight buffer (drafter_layout(cfg).w_bytes)
//   [.., +small * 4)     fp32 norm weights / layer scalars (drafter_layout(cfg).small_floats)
//
// Bump kG4dVersion when the layout or the quantisation changes.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "model/quant.h"
#include "util/json.h"

namespace g4 {

struct DrafterConfig {
  int D = 0, F = 0, B = 0, vocab = 0, n_heads = 0, n_layers = 0, swa_hd = 0, full_hd = 0, window = 0;
  float swa_theta = 1e4f, full_theta = 1e6f, full_partial = 1.0f, eps = 1e-6f;
  std::vector<bool> full;  // per layer
};
// From a checkpoint's config.json; dies on anything that is not a supported gemma4_assistant.
DrafterConfig drafter_config(const Json& cfg);

struct DMat {  // byte offsets of a q4a_g64 matrix in the weight buffer
  uint64_t q = 0, s = 0, b = 0;
  int rows = 0, cols = 0;
};
struct DLayerLayout {
  bool full = false;
  int hd = 0, qdim = 0;
  DMat q, o, gate_up, down;  // gate_up = [gate; up]
  // float offsets in the small buffer
  uint64_t in_norm = 0, q_norm = 0, post_attn_norm = 0, pre_ffn_norm = 0, post_ffn_norm = 0, scalar = 0;
};
struct DrafterLayout {
  DMat pre, post, head;
  uint64_t norm = 0;
  std::vector<DLayerLayout> layers;
  uint64_t w_bytes = 0, small_floats = 0;
};
inline const QuantSpec kDrafterSpec{4, 64, false};  // "q4a_g64"; q4 vs q8: same acceptance, faster, half the memory
DrafterLayout drafter_layout(const DrafterConfig& c);
// Quantise the checkpoint in `dir` into the two buffers (sized by the layout).
void drafter_quantize(const std::string& dir, const DrafterConfig& c, const DrafterLayout& l, uint8_t* w, float* small);

constexpr uint32_t kG4dVersion = 1;
struct G4dHeader {
  char magic[4];  // "G4DR"
  uint32_t version;
  uint32_t json_len;
  uint32_t reserved0;
  uint64_t data_offset, w_bytes, small_bytes;
  uint64_t reserved[3];
};
static_assert(sizeof(G4dHeader) == 64);
struct G4dFile {
  Json config, provenance;
  uint64_t data_offset = 0, w_bytes = 0, small_bytes = 0;
};
G4dFile read_g4d(const std::string& path);  // checks magic, version and sizes against the layout

// HF repo id or checkpoint dir -> .g4d. models/<repo name>.g4d by default.
void convert_drafter(const std::string& source, const std::string& output);
std::string default_drafter_path(const std::string& source);

}  // namespace g4
