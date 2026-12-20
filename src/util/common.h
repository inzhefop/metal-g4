#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g4 {

[[noreturn]] void die(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string strf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_info(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// Redirect log_info (e.g. into the serve dashboard's log panel); nullptr restores stderr.
void set_log_sink(void (*sink)(const std::string&));

#define G4_CHECK(cond, ...)                                                       \
  do {                                                                            \
    if (!(cond)) ::g4::die("%s:%d: check failed: %s: %s", __FILE__, __LINE__, #cond, \
                           ::g4::strf(__VA_ARGS__).c_str());                       \
  } while (0)

inline double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// All program data lives inside the source tree (git-ignored): <root>/models (converted .g4m) and
// <root>/cache/{hf,kv} (HF downloads, saved prompt-cache states). `sub` is relative to the root.
inline std::string data_path(const std::string& sub) { return std::string(G4_ROOT_DIR) + "/" + sub; }

// File stem for a converted model / tower / drafter: the repo name of an HF id or directory
// ("org/Name@rev" -> "name"), lower-cased.
inline std::string converted_stem(std::string name) {
  while (!name.empty() && name.back() == '/') name.pop_back();
  if (size_t at = name.find('@'); at != std::string::npos) name = name.substr(0, at);
  if (size_t sl = name.rfind('/'); sl != std::string::npos) name = name.substr(sl + 1);
  for (char& ch : name) ch = (char)tolower((unsigned char)ch);
  return name;
}

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// Sizes shown to the user are binary: 1 GB = 1024^3 bytes (as parse_size reads "20G").
constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

// ---- 16-bit float helpers (CPU side; converter + reference checks) ----
inline float bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
inline uint16_t f32_to_bf16(float f) {  // round-to-nearest-even
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);  // NaN
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
inline float f16_to_f32(uint16_t h) {
  _Float16 x;
  memcpy(&x, &h, 2);
  return (float)x;
}
inline uint16_t f32_to_f16(float f) {
  _Float16 x = (_Float16)f;
  uint16_t h;
  memcpy(&h, &x, 2);
  return h;
}

}  // namespace g4
