#include "util/common.h"

#include <cstdarg>
#include <cstdlib>

namespace g4 {

static std::string vstrf(const char* fmt, va_list ap) {
  va_list ap2;
  va_copy(ap2, ap);
  int n = vsnprintf(nullptr, 0, fmt, ap2);
  va_end(ap2);
  std::string s(n > 0 ? n : 0, '\0');
  if (n > 0) vsnprintf(s.data(), n + 1, fmt, ap);
  return s;
}

std::string strf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string s = vstrf(fmt, ap);
  va_end(ap);
  return s;
}

void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string s = vstrf(fmt, ap);
  va_end(ap);
  throw std::runtime_error(s);
}

static void (*g_log_sink)(const std::string&) = nullptr;

void set_log_sink(void (*sink)(const std::string&)) { g_log_sink = sink; }

void log_info(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string s = vstrf(fmt, ap);
  va_end(ap);
  if (g_log_sink) g_log_sink(s);
  else fprintf(stderr, "%s\n", s.c_str());
}

}  // namespace g4
