// Terminal presentation for the CLI: ANSI colors (only on a terminal, never with NO_COLOR or when
// piped), the logo and aligned "key  value" lines for startup summaries.
#pragma once
#include <cstdio>
#include <string>

namespace g4 {

constexpr const char* kVersion = "0.2";

namespace term {

// True if colors are allowed for `f`: NO_COLOR disables, FORCE_COLOR / CLICOLOR_FORCE force them,
// otherwise only on a terminal (and TERM != dumb).
bool color(FILE* f);

// Wrap text in an SGR sequence when `f` supports color, e.g. paint(stderr, "1;36", "x").
std::string paint(FILE* f, const char* sgr, const std::string& s);
inline std::string bold(FILE* f, const std::string& s) { return paint(f, "1", s); }
inline std::string dim(FILE* f, const std::string& s) { return paint(f, "2", s); }
inline std::string accent(FILE* f, const std::string& s) { return paint(f, "38;5;117", s); }  // light cyan
inline std::string good(FILE* f, const std::string& s) { return paint(f, "38;5;114", s); }    // green
inline std::string warn(FILE* f, const std::string& s) { return paint(f, "38;5;215", s); }    // orange
inline std::string bad(FILE* f, const std::string& s) { return paint(f, "1;38;5;203", s); }   // red

// The metal-g4 logo (violet -> cyan gradient) with a tagline to its right.
void logo(FILE* f);
// "  key       value" with the key dimmed and padded to a common width.
void kv(FILE* f, const std::string& key, const std::string& value);

// "18.15 GB", "713 MB"
std::string bytes(double b);

// One-line progress bar for redrawing in place ("\r" + line), e.g.
//   "  loading  ━━━━━━━━━━━━──────────  48%  8.70 / 18.15 GB  6.1 GB/s"
std::string progress(FILE* f, const std::string& label, double done, double total, double rate);

}  // namespace term
}  // namespace g4
