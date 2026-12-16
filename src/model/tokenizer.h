// Gemma 4 tokenizer: HF "BPE" model with byte_fallback, normalizer ' ' -> U+2581, no effective
// pre-tokenization, and special ("added") tokens matched verbatim before BPE.
//
// Blob format (stored inside .g4m):
//   u32 n_vocab; n_vocab x { u8 kind; u16 len; bytes[len] }   kind: 0 normal, 1 byte <0xXX>, 2 special
//   u32 n_merges; n_merges x { u32 left; u32 right; u32 result }  (index == rank)
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace g4 {

class Tokenizer {
 public:
  // Converter side: parse HF tokenizer.json and produce the blob.
  static std::string build_blob(const std::string& tokenizer_json_text);

  void load_blob(const uint8_t* data, size_t len);
  void load_hf(const std::string& tokenizer_json_text) {
    std::string b = build_blob(tokenizer_json_text);
    load_blob((const uint8_t*)b.data(), b.size());
  }

  // Special tokens in `text` (e.g. "<|turn>") are recognised when parse_special is true.
  std::vector<int> encode(std::string_view text, bool parse_special = true) const;
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
  // Bytes for one token (byte-fallback tokens yield their raw byte; may be partial UTF-8).
  std::string piece(int id) const;
  int token_id(std::string_view s) const;  // -1 if absent
  bool is_special(int id) const { return id >= 0 && id < (int)kind_.size() && kind_[id] == 2; }
  int vocab_size() const { return (int)vocab_.size(); }

 private:
  std::vector<std::string> vocab_;
  std::vector<uint8_t> kind_;
  std::unordered_map<std::string, int> lookup_;
  struct Merge {
    uint32_t rank, result;
  };
  std::unordered_map<uint64_t, Merge> merges_;
  std::vector<int> byte_tok_;  // byte value -> <0xXX> token id
  std::vector<int> specials_;  // ids of special tokens matched in raw text, longest first

  void bpe(std::string_view seg, std::vector<int>& out) const;
};

}  // namespace g4
