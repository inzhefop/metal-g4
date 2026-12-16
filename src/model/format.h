// .g4m model file: everything the runtime needs in one file, laid out so the data section can be
// read straight into a single GPU buffer at init.
//
//   [0, 8)        magic "G4MODEL\0"
//   [8, 12)       u32 version
//   [12, 16)      u32 reserved
//   [16, 24)      u64 meta_len
//   [24, ...)     meta JSON (config, tensor table, tokenizer location, chat template, provenance)
//   [kDataOffset) data section — tensors at 256-byte aligned offsets *relative to kDataOffset*
//   [tok_offset)  tokenizer blob (see tokenizer.h), absolute offset stored in meta
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "model/config.h"
#include "model/quant.h"
#include "util/json.h"

namespace g4 {

constexpr uint32_t kG4mVersion = 1;
constexpr uint64_t kDataOffset = 4ull << 20;  // header region reserved for metadata
constexpr uint64_t kTensorAlign = 256;

struct TensorRec {
  std::string name;
  bool quantized = false;  // false => f32 dense
  int64_t rows = 0, cols = 0;  // f32 vectors: rows=1
  QuantSpec spec;
  uint64_t off_q = 0, off_s = 0, off_b = 0;  // relative to data section; f32 data lives at off_q
  uint64_t end() const;
};

struct G4mHeader {
  ModelConfig cfg;
  std::map<std::string, TensorRec> tensors;
  uint64_t data_len = 0;
  uint64_t tok_offset = 0, tok_len = 0;
  std::string chat_template;
  Json provenance;  // source repo, quant settings, converter version

  const TensorRec& t(const std::string& name) const;
  Json to_json() const;
  static G4mHeader from_json(const Json& j);
  static G4mHeader read(const std::string& path);  // reads only the header region
};

// Tensor table <-> JSON (shared by .g4m and .g4v).
Json tensors_to_json(const std::map<std::string, TensorRec>& tensors);
std::map<std::string, TensorRec> tensors_from_json(const Json& ts);

// FNV hash of a file's size, `salt` and 1 MB samples of its header and data section.
uint64_t file_key(const std::string& path, uint64_t data_offset, uint64_t data_len, uint32_t salt);

// Identity of a model file + KV format, used to file saved prompt-cache states
// (cache/kv/<key hex>/): hash of the file size, kv_type and 1 MB samples of header and data.
uint64_t g4m_model_key(const std::string& path, uint64_t data_len, uint32_t kv_type);

// Canonical tensor names inside .g4m.
std::string tn_layer(int l, const char* what);  // e.g. tn_layer(3, "qkv") -> "L3.qkv"

}  // namespace g4
