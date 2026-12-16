// Gemma 4 vision tower (image input) and its .g4v file.
//
// The vision weights live in their own file next to the models: models/<repo>.g4v. One file serves
// every quantization of a repo, and a finetune without a tower (or with an unchanged one) can use
// the official checkpoint's. Layout mirrors .g4m (format.h), with its own magic and a smaller
// header region:
//
//   [0, 8)        magic "G4VISN\0\0"
//   [8, 12)       u32 version
//   [12, 16)      u32 reserved
//   [16, 24)      u64 meta_len
//   [24, ...)     meta JSON (vision config, tensor table, provenance)
//   [kG4vDataOffset) data section, tensors at 256-byte aligned offsets relative to it
//
// Tensors (V = tower, V<l> = encoder layer l):
//   V.patch_embed   q   [hidden, 3·patch²]      Linear on 2(x − 0.5) pixel patches
//   V.pos_table     f32 [2·pos_size, hidden]    learned x table, then y table
//   V<l>.attn_norm, .post_attn_norm, .pre_ffn_norm, .post_ffn_norm   f32 [hidden]
//   V<l>.qkv        q   [3·hidden, hidden]      [q; k; v]
//   V<l>.q_norm, .k_norm                        f32 [head_dim]
//   V<l>.o          q   [hidden, hidden]
//   V<l>.gate_up    q   [2·ffn_pad, hidden]     [gate; 0; up; 0]: each half zero-padded to ffn_pad
//   V<l>.down       q   [hidden, ffn_pad]       zero columns past ffn (they may dequantize to tiny
//                                               values where a 32-group straddles ffn; they only meet
//                                               activations that are exactly 0)
//   V.std_bias, V.std_scale                     f32 [hidden]
//   V.proj          q   [text_hidden, hidden]   embed_vision projection (after a weightless RMSNorm)
// ffn is padded (4304 -> 4352) so every matrix has a multiple of 128 rows, as qmm_mpp requires;
// gelu(0) · 0 = 0, so the padding changes nothing. Matrices are q8a_g32 (rel RMS error ≤ 0.5%).
#pragma once
#include <cstdint>
#include <map>
#include <string>

#include "model/format.h"
#include "util/json.h"

namespace g4 {

constexpr uint32_t kG4vVersion = 1;
constexpr uint64_t kG4vDataOffset = 1ull << 20;

struct VisionConfig {
  // Encoder (verified shapes; from_hf rejects anything else).
  int hidden = 1152;
  int ffn = 4304;
  int ffn_pad = 4352;  // multiple of 128
  int n_layers = 27;
  int n_heads = 16;
  int head_dim = 72;
  int patch = 16;
  int pool = 3;
  int pos_size = 10240;
  float rope_theta = 100.0f;
  float rms_eps = 1e-6f;
  bool standardize = true;
  int text_hidden = 5376;
  // Prompt expansion: <|image|> -> boi, n × image, eoi.
  int image_token = 258880;
  int boi_token = 255999;
  int eoi_token = 258882;
  // Preprocessing default (processor_config.json max_soft_tokens).
  int default_soft_tokens = 280;

  int patch_values() const { return 3 * patch * patch; }

  static VisionConfig from_hf(const Json& config, const Json* processor_config);
  Json to_json() const;
  static VisionConfig from_json(const Json& j);
};

// Supported per-image soft token budgets (Gemma4ImageProcessor).
bool valid_soft_tokens(int n);

struct G4vHeader {
  VisionConfig cfg;
  std::map<std::string, TensorRec> tensors;
  uint64_t data_len = 0;
  Json provenance;

  const TensorRec& t(const std::string& name) const;
  Json to_json() const;
  static G4vHeader from_json(const Json& j);
  static G4vHeader read(const std::string& path);
  // Every tensor present with the shape the config implies, inside the data section; dies otherwise.
  void validate(uint64_t file_size) const;
};

std::string tn_vlayer(int l, const char* what);  // tn_vlayer(3, "qkv") -> "V3.qkv"

// Where the vision weights for a model are looked for when --vision is given without a path:
//   1. <model stem>.g4v next to the model;
//   2. models/<source repo name>.g4v (the file convert writes);
//   3. the base model's tower: a .g4v (next to the model or in models/) converted from
//      google/gemma-4-31B-it, else the only .g4v there. Finetunes train the language model only
//      and ship Google's tower unchanged (the finetune's is byte-identical), but one that retrained
//      it would get Google's: *note says which file was taken and why, for the startup summary.
// Empty if none.
std::string find_vision_file(const std::string& g4m_path, const G4mHeader& h, std::string* note = nullptr);
// File name convert / convert-vision use for a source ("org/repo[@rev]" or a directory).
std::string default_vision_path(const std::string& source);

// Identity of a .g4v file (size + header + data samples), for prompt-cache keys of image tokens.
uint64_t g4v_key(const std::string& path, uint64_t data_len);

}  // namespace g4
