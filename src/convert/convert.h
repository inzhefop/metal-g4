#pragma once
#include <string>
#include <utility>
#include <vector>

namespace g4 {

struct ConvertOptions {
  std::string source;  // HF repo id ("org/name[@rev]") or local directory
  std::string output;  // .g4m path
  int bits = 4;        // 4, 5, 6, 8
  int group = 0;       // 0 = auto (32 for QAT-exact tensors, else 64)
  int embed_bits = 0;  // 0 = auto (same as bits when the embedding is QAT-exact, else max(bits, 6))
  bool allow_qat = true;  // detect QAT grids and store them losslessly
  // Activation-aware quantization: .g4im statistics from `metal-g4 calib` (empty = none). Each group's
  // rounding error is weighted by its input channels' mean square activation.
  std::string imatrix;
  bool legacy_search = false;  // only shrunken min/max ranges (pre-imatrix behaviour)
  bool kquant = false;         // --quant q4k: 4-bit weights as q4k super-blocks (embedding unchanged)
  // Per tensor-class bit overrides, e.g. {"down": 6, "qkv": 8}. Classes: qkv, o, gate_up, down.
  // A class may be restricted to layers with "@a-b", e.g. "down@0-9".
  std::vector<std::pair<std::string, int>> overrides;
  int bits_for(const std::string& cls, int layer) const;
};

void convert_model(const ConvertOptions& opt);

// Vision tower + projector -> .g4v (model/vision.h). Dies if the checkpoint has no tower.
void convert_vision(const std::string& source, const std::string& output);
bool has_vision_tower(const std::string& source);

}  // namespace g4
