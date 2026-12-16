// Minimal JSON DOM parser. Used only at convert/init time (HF config, safetensors headers,
// tokenizer.json, .g4m metadata) — never on the inference hot path.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {

class Json {
 public:
  enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

  Json() = default;
  static Json parse(std::string_view text);  // throws std::runtime_error

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }
  bool is_bool() const { return type_ == Type::Bool; }

  double num() const;
  int64_t i64() const { return (int64_t)num(); }
  bool boolean() const;
  const std::string& str() const;
  const std::vector<Json>& arr() const;
  // Object keys keep insertion order (safetensors / tokenizer order matters for debugging only).
  const std::vector<std::pair<std::string, Json>>& obj() const;

  bool has(std::string_view key) const;
  const Json& operator[](std::string_view key) const;  // throws if missing
  const Json* find(std::string_view key) const;        // nullptr if missing
  const Json& operator[](size_t i) const { return arr().at(i); }
  size_t size() const;

  // Convenience accessors with defaults.
  double num_or(std::string_view key, double def) const;
  std::string str_or(std::string_view key, const std::string& def) const;

  // Builders (for writing .g4m metadata).
  static Json null() { return Json(); }
  static Json from(double v);
  static Json from(int64_t v) { return from((double)v); }
  static Json from(bool v);
  static Json from(std::string v);
  static Json array();
  static Json object();
  Json& push(Json v);
  Json& set(std::string key, Json v);
  std::string dump() const;

 private:
  Type type_ = Type::Null;
  bool b_ = false;
  double n_ = 0;
  std::string s_;
  std::vector<Json> a_;
  std::vector<std::pair<std::string, Json>> o_;
  friend struct JsonParser;
};

}  // namespace g4
