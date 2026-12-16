#include "util/term.h"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "util/common.h"

namespace g4::term {

bool color(FILE* f) {
  if (getenv("NO_COLOR")) return false;
  if (getenv("FORCE_COLOR") || getenv("CLICOLOR_FORCE")) return true;
  const char* t = getenv("TERM");
  if (t && strcmp(t, "dumb") == 0) return false;
  return isatty(fileno(f));
}

std::string paint(FILE* f, const char* sgr, const std::string& s) {
  if (!color(f)) return s;
  return std::string("\x1b[") + sgr + "m" + s + "\x1b[0m";
}

void logo(FILE* f) {
  static const char* art[] = {
      " ██████╗ ██╗  ██╗",
      "██╔════╝ ██║  ██║",
      "██║  ███╗███████║",
      "██║   ██║╚════██║",
      "╚██████╔╝     ██║",
      " ╚═════╝      ╚═╝",
  };
  static const char* shade[] = {"38;5;183", "38;5;147", "38;5;111", "38;5;117", "38;5;123", "38;5;159"};
  const std::string side[] = {
      "",
      bold(f, "metal-g4") + dim(f, strf("  v%s", kVersion)),
      dim(f, "single-user inference engine for Gemma 4 31B"),
      dim(f, "Apple M5 Max · Metal · C++20"),
      "",
      "",
  };
  fputc('\n', f);
  for (int i = 0; i < 6; ++i) {
    fprintf(f, "  %s", paint(f, shade[i], art[i]).c_str());
    if (!side[i].empty()) fprintf(f, "    %s", side[i].c_str());
    fputc('\n', f);
  }
  fputc('\n', f);
}

void kv(FILE* f, const std::string& key, const std::string& value) {
  std::string k = key;
  if (k.size() < 9) k.append(9 - k.size(), ' ');
  fprintf(f, "  %s %s\n", dim(f, k).c_str(), value.c_str());
}

std::string bytes(double b) {
  if (b >= kGiB) return strf("%.2f GB", b / kGiB);
  if (b >= kMiB) return strf("%.0f MB", b / kMiB);
  return strf("%.0f KB", b / 1024);
}

std::string progress(FILE* f, const std::string& label, double done, double total, double rate) {
  constexpr int kWidth = 30;
  const double frac = total > 0 ? std::min(1.0, std::max(0.0, done / total)) : 0.0;
  const int fill = (int)(frac * kWidth + 0.5);
  std::string on, off;
  for (int i = 0; i < kWidth; ++i) (i < fill ? on : off) += i < fill ? "━" : "─";
  std::string k = label;
  if (k.size() < 9) k.append(9 - k.size(), ' ');
  std::string s = "  " + dim(f, k) + " " + accent(f, on) + dim(f, off) + strf("  %3d%%  ", (int)(frac * 100));
  s += dim(f, strf("%.2f / %.2f GB", done / kGiB, total / kGiB));
  if (rate > 0) s += dim(f, strf("  %.1f GB/s", rate / kGiB));
  return s;
}

}  // namespace g4::term
