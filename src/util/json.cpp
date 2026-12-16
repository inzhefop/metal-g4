#include "util/json.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace g4 {

struct JsonParser {
  std::string_view s;
  size_t i = 0;

  [[noreturn]] void fail(const char* what) {
    throw std::runtime_error(std::string("json: ") + what + " at offset " + std::to_string(i));
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  bool lit(const char* l) {
    size_t n = strlen(l);
    if (s.compare(i, n, l) == 0) {
      i += n;
      return true;
    }
    return false;
  }
  static void utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out += (char)cp;
    } else if (cp < 0x800) {
      out += (char)(0xC0 | (cp >> 6));
      out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += (char)(0xE0 | (cp >> 12));
      out += (char)(0x80 | ((cp >> 6) & 0x3F));
      out += (char)(0x80 | (cp & 0x3F));
    } else {
      out += (char)(0xF0 | (cp >> 18));
      out += (char)(0x80 | ((cp >> 12) & 0x3F));
      out += (char)(0x80 | ((cp >> 6) & 0x3F));
      out += (char)(0x80 | (cp & 0x3F));
    }
  }
  uint32_t hex4() {
    if (i + 4 > s.size()) fail("bad \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad hex digit");
    }
    return v;
  }
  std::string string() {
    if (s[i] != '"') fail("expected string");
    ++i;
    std::string out;
    while (true) {
      if (i >= s.size()) fail("unterminated string");
      char c = s[i++];
      if (c == '"') break;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i >= s.size()) fail("bad escape");
      char e = s[i++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
            i += 2;
            uint32_t lo = hex4();
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    return out;
  }
  Json value() {
    ws();
    if (i >= s.size()) fail("unexpected end");
    Json j;
    char c = s[i];
    if (c == '{') {
      ++i;
      j.type_ = Json::Type::Object;
      ws();
      if (s[i] == '}') {
        ++i;
        return j;
      }
      while (true) {
        ws();
        std::string k = string();
        ws();
        if (s[i] != ':') fail("expected ':'");
        ++i;
        j.o_.emplace_back(std::move(k), value());
        ws();
        if (s[i] == ',') {
          ++i;
          continue;
        }
        if (s[i] == '}') {
          ++i;
          break;
        }
        fail("expected ',' or '}'");
      }
    } else if (c == '[') {
      ++i;
      j.type_ = Json::Type::Array;
      ws();
      if (s[i] == ']') {
        ++i;
        return j;
      }
      while (true) {
        j.a_.push_back(value());
        ws();
        if (s[i] == ',') {
          ++i;
          continue;
        }
        if (s[i] == ']') {
          ++i;
          break;
        }
        fail("expected ',' or ']'");
      }
    } else if (c == '"') {
      j.type_ = Json::Type::String;
      j.s_ = string();
    } else if (lit("true")) {
      j.type_ = Json::Type::Bool;
      j.b_ = true;
    } else if (lit("false")) {
      j.type_ = Json::Type::Bool;
    } else if (lit("null")) {
    } else if (lit("NaN")) {
      j.type_ = Json::Type::Number;
      j.n_ = NAN;
    } else if (lit("Infinity")) {
      j.type_ = Json::Type::Number;
      j.n_ = INFINITY;
    } else if (lit("-Infinity")) {
      j.type_ = Json::Type::Number;
      j.n_ = -INFINITY;
    } else {
      const char* start = s.data() + i;
      char* end = nullptr;
      // strtod needs a NUL-terminated buffer; numbers are short so copy.
      char buf[64];
      size_t n = 0;
      while (i + n < s.size() && n < sizeof(buf) - 1 &&
             (isdigit((unsigned char)s[i + n]) || s[i + n] == '-' || s[i + n] == '+' || s[i + n] == '.' ||
              s[i + n] == 'e' || s[i + n] == 'E'))
        ++n;
      if (n == 0) fail("unexpected character");
      memcpy(buf, start, n);
      buf[n] = 0;
      j.type_ = Json::Type::Number;
      j.n_ = strtod(buf, &end);
      i += n;
    }
    return j;
  }
};

Json Json::parse(std::string_view text) {
  JsonParser p{text};
  Json j = p.value();
  p.ws();
  if (p.i != text.size()) p.fail("trailing characters");
  return j;
}

static void type_err(const char* want) { throw std::runtime_error(std::string("json: expected ") + want); }

double Json::num() const {
  if (type_ == Type::Bool) return b_ ? 1 : 0;
  if (type_ != Type::Number) type_err("number");
  return n_;
}
bool Json::boolean() const {
  if (type_ != Type::Bool) type_err("bool");
  return b_;
}
const std::string& Json::str() const {
  if (type_ != Type::String) type_err("string");
  return s_;
}
const std::vector<Json>& Json::arr() const {
  if (type_ != Type::Array) type_err("array");
  return a_;
}
const std::vector<std::pair<std::string, Json>>& Json::obj() const {
  if (type_ != Type::Object) type_err("object");
  return o_;
}
const Json* Json::find(std::string_view key) const {
  if (type_ != Type::Object) return nullptr;
  for (auto& [k, v] : o_)
    if (k == key) return &v;
  return nullptr;
}
bool Json::has(std::string_view key) const { return find(key) != nullptr; }
const Json& Json::operator[](std::string_view key) const {
  const Json* j = find(key);
  if (!j) throw std::runtime_error("json: missing key '" + std::string(key) + "'");
  return *j;
}
size_t Json::size() const {
  if (type_ == Type::Array) return a_.size();
  if (type_ == Type::Object) return o_.size();
  return 0;
}
double Json::num_or(std::string_view key, double def) const {
  const Json* j = find(key);
  return (j && (j->is_number() || j->is_bool())) ? j->num() : def;
}
std::string Json::str_or(std::string_view key, const std::string& def) const {
  const Json* j = find(key);
  return (j && j->is_string()) ? j->str() : def;
}

Json Json::from(double v) {
  Json j;
  j.type_ = Type::Number;
  j.n_ = v;
  return j;
}
Json Json::from(bool v) {
  Json j;
  j.type_ = Type::Bool;
  j.b_ = v;
  return j;
}
Json Json::from(std::string v) {
  Json j;
  j.type_ = Type::String;
  j.s_ = std::move(v);
  return j;
}
Json Json::array() {
  Json j;
  j.type_ = Type::Array;
  return j;
}
Json Json::object() {
  Json j;
  j.type_ = Type::Object;
  return j;
}
Json& Json::push(Json v) {
  if (type_ != Type::Array) type_err("array");
  a_.push_back(std::move(v));
  return *this;
}
Json& Json::set(std::string key, Json v) {
  if (type_ != Type::Object) type_err("object");
  for (auto& [k, old] : o_)
    if (k == key) {
      old = std::move(v);
      return *this;
    }
  o_.emplace_back(std::move(key), std::move(v));
  return *this;
}

static void dump_str(std::string& out, const std::string& s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += (char)c;
        }
    }
  }
  out += '"';
}

static void dump_rec(std::string& out, const Json& j) {
  switch (j.type()) {
    case Json::Type::Null: out += "null"; break;
    case Json::Type::Bool: out += j.boolean() ? "true" : "false"; break;
    case Json::Type::Number: {
      double v = j.num();
      char b[40];
      if (v == (double)(int64_t)v && std::fabs(v) < 1e15) snprintf(b, sizeof b, "%lld", (long long)v);
      else snprintf(b, sizeof b, "%.17g", v);
      out += b;
      break;
    }
    case Json::Type::String: dump_str(out, j.str()); break;
    case Json::Type::Array: {
      out += '[';
      bool first = true;
      for (auto& v : j.arr()) {
        if (!first) out += ',';
        first = false;
        dump_rec(out, v);
      }
      out += ']';
      break;
    }
    case Json::Type::Object: {
      out += '{';
      bool first = true;
      for (auto& [k, v] : j.obj()) {
        if (!first) out += ',';
        first = false;
        dump_str(out, k);
        out += ':';
        dump_rec(out, v);
      }
      out += '}';
      break;
    }
  }
}

std::string Json::dump() const {
  std::string out;
  dump_rec(out, *this);
  return out;
}

}  // namespace g4
