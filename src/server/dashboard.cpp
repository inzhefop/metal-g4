#include "server/dashboard.h"

#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

#include "util/common.h"
#include "util/term.h"

namespace g4 {

namespace {

// ---- palette: black background, orange / amber accents ----
// 24-bit color where the terminal advertises it, else xterm-256: the fixed colors carry a hand-picked
// index (plain nearest-match turns the browns olive), computed ones snap to a warm ramp or gray.
struct Rgb {
  int r, g, b, x = -1;  // x: xterm-256 index, -1 = pick from kRamp
};
constexpr Rgb kBg{10, 9, 8, 232}, kBar{24, 17, 12, 234}, kTrack{40, 29, 21, 236}, kBorder{98, 58, 26, 130},
    kFaint{66, 52, 42, 239}, kMuted{146, 126, 106, 137}, kText{236, 228, 218, 255}, kOrange{255, 140, 26, 208},
    kAmber{255, 186, 80, 215}, kDeep{206, 74, 8, 166}, kEmber{255, 70, 44, 203}, kBlack{0, 0, 0, 16};

Rgb mix(Rgb a, Rgb b, double t) {
  t = std::clamp(t, 0.0, 1.0);
  return {(int)std::lround(a.r + (b.r - a.r) * t), (int)std::lround(a.g + (b.g - a.g) * t),
          (int)std::lround(a.b + (b.b - a.b) * t)};
}
// Bar / chart gradient: deep orange (low) -> amber (high).
Rgb heat(double t) { return t < 0.5 ? mix(kDeep, kOrange, t * 2) : mix(kOrange, kAmber, (t - 0.5) * 2); }

bool truecolor() {
  static const bool tc = [] {
    const char* ct = getenv("COLORTERM");
    if (ct && (strcmp(ct, "truecolor") == 0 || strcmp(ct, "24bit") == 0)) return true;
    const char* tp = getenv("TERM_PROGRAM");
    if (!tp) return false;
    for (const char* t : {"iTerm.app", "vscode", "WezTerm", "ghostty", "kitty", "Hyper", "Tabby"})
      if (strcmp(tp, t) == 0) return true;
    return false;
  }();
  return tc;
}
int to256(Rgb c) {
  if (c.x >= 0) return c.x;
  static const int ramp[] = {52, 88, 94, 130, 136, 166, 172, 202, 208, 209, 214, 215, 216, 222, 223, 137, 173, 180};
  auto rgb = [](int i, int* r, int* g, int* b) {
    static const int lv[] = {0, 95, 135, 175, 215, 255};
    if (i >= 232) *r = *g = *b = 8 + (i - 232) * 10;
    else i -= 16, *r = lv[i / 36], *g = lv[i / 6 % 6], *b = lv[i % 6];
  };
  int best = 232, bd = 1 << 30;
  auto consider = [&](int i) {
    int r, g, b;
    rgb(i, &r, &g, &b);
    const int d = 2 * (r - c.r) * (r - c.r) + 4 * (g - c.g) * (g - c.g) + 3 * (b - c.b) * (b - c.b);
    if (d < bd) bd = d, best = i;
  };
  for (int i : ramp) consider(i);
  for (int i = 232; i < 256; ++i) consider(i);
  return best;
}
std::string fgc(Rgb c) { return truecolor() ? strf("38;2;%d;%d;%d", c.r, c.g, c.b) : strf("38;5;%d", to256(c)); }
std::string bgc(Rgb c) { return truecolor() ? strf("48;2;%d;%d;%d", c.r, c.g, c.b) : strf("48;5;%d", to256(c)); }
// Reset keeps the black background, so \x1b[K / \x1b[J clear to black too.
const std::string& reset() {
  static const std::string r = "\x1b[0;" + bgc(kBg) + "m";
  return r;
}

std::string fg(Rgb c, const std::string& s, bool bold = false) {
  return "\x1b[" + std::string(bold ? "1;" : "") + fgc(c) + "m" + s + reset();
}
std::string span(Rgb bg, Rgb f, const std::string& s, bool bold = false) {
  return "\x1b[" + std::string(bold ? "1;" : "") + fgc(f) + ";" + bgc(bg) + "m" + s + reset();
}
std::string muted(const std::string& s) { return fg(kMuted, s); }
std::string faint(const std::string& s) { return fg(kFaint, s); }
std::string text(const std::string& s, bool bold = false) { return fg(kText, s, bold); }
std::string hot(const std::string& s, bool bold = false) { return fg(kOrange, s, bold); }

// ---- text helpers (ANSI-aware) ----
// Visible width: UTF-8 code points, escape sequences excluded.
int vis(const std::string& s) {
  int n = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = (unsigned char)s[i];
    if (c == 0x1b) {
      while (i < s.size() && s[i] != 'm') ++i;
      continue;
    }
    if ((c & 0xC0) != 0x80) ++n;
  }
  return n;
}
std::string pad(const std::string& s, int w) { return s + std::string(std::max(0, w - vis(s)), ' '); }
std::string lpad(const std::string& s, int w) { return std::string(std::max(0, w - vis(s)), ' ') + s; }
// Cut to w visible columns (keeps escape sequences, ends with a reset).
std::string clip(const std::string& s, int w) {
  std::string out;
  int n = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = (unsigned char)s[i];
    if (c == 0x1b) {
      size_t j = i;
      while (j < s.size() && s[j] != 'm') ++j;
      out.append(s, i, j - i + 1);
      i = j;
      continue;
    }
    if ((c & 0xC0) != 0x80 && n++ >= w) break;
    out += (char)c;
  }
  return out + reset();
}
std::string rep(const char* s, int n) {
  std::string r;
  for (int i = 0; i < n; ++i) r += s;
  return r;
}

std::string num(long v) {  // 12,345
  std::string s = std::to_string(std::labs(v));
  for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert((size_t)i, ",");
  return (v < 0 ? "-" : "") + s;
}
std::string dur(double s) {
  const long t = (long)s;
  if (t >= 3600) return strf("%ldh %02ldm", t / 3600, t / 60 % 60);
  if (t >= 60) return strf("%ldm %02lds", t / 60, t % 60);
  return strf("%lds", t);
}
std::string rate_str(double r) { return r >= 99.95 ? strf("%.0f", r) : strf("%.1f", r); }

// "a · b · c" cut to w columns at an item boundary, with " …" when something was dropped.
std::string fit_items(const std::string& s, int w) {
  if (vis(s) <= w) return s;
  std::string out;
  for (size_t at = 0; at < s.size();) {
    size_t end = s.find(" · ", at);
    if (end == std::string::npos) end = s.size();
    const std::string next = (out.empty() ? "" : out + " · ") + s.substr(at, end - at);
    if (vis(next) + 2 > w) break;
    out = next;
    at = end + std::string(" · ").size();
  }
  return out + " …";
}

// ---- widgets ----
// Gauge: gradient fill with 1/8-cell resolution on a dark track.
std::string bar(double frac, int w) {
  frac = std::clamp(frac, 0.0, 1.0);
  static const char* part[] = {"", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
  const int eighths = (int)std::lround(frac * w * 8), full = eighths / 8, rem = eighths % 8;
  std::string s;
  for (int i = 0; i < w; ++i) {
    const Rgb c = heat(w > 1 ? (double)i / (w - 1) : 1.0);
    if (i < full) s += "\x1b[" + fgc(c) + "m█";
    else if (i == full && rem) s += "\x1b[" + fgc(c) + ";" + bgc(kTrack) + "m" + part[rem] + reset();
    else s += "\x1b[" + fgc(kTrack) + "m█";
  }
  return s + reset();
}
// Indeterminate bar: a glowing segment sweeping back and forth over the track.
std::string scanner(double now, int w) {
  const double ph = std::fmod(now * 0.6, 2.0), pos = (ph < 1 ? ph : 2 - ph) * (w - 1);
  std::string s;
  for (int i = 0; i < w; ++i) {
    const double d = std::fabs(i - pos) / std::max(3.0, w / 8.0);
    s += "\x1b[" + fgc(d < 1 ? mix(kAmber, kTrack, d * d) : kTrack) + "m█";
  }
  return s + reset();
}
// Sparkline, one cell per value (lo .. mx mapped to the 8 levels).
std::string spark(const std::vector<double>& v, double mx, double lo = 0) {
  static const char* lv[] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
  std::string s;
  for (double x : v) {
    if (x <= 0) {
      s += faint("·");
      continue;
    }
    const int k = std::clamp((int)std::ceil((x - lo) / std::max(mx - lo, 1e-9) * 8) - 1, 0, 7);
    s += fg(heat(k / 7.0), lv[k]);
  }
  return s;
}
std::string spinner(double now) {
  static const char* f[] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
  return f[(long)(now * 10) % 10];
}
// Slowly pulsing dot (idle states).
std::string pulse(double now, Rgb lo, Rgb hi) { return fg(mix(lo, hi, 0.5 + 0.5 * std::sin(now * 2.4)), "●"); }

// Large 3-row digits for the headline number, shaded top (amber) to bottom (deep orange).
std::vector<std::string> big(const std::string& s, bool lit) {
  auto glyph = [](char c) -> std::vector<const char*> {
    switch (c) {
      case '0': return {"█▀█", "█ █", "▀▀▀"};
      case '1': return {"▀█ ", " █ ", "▀▀▀"};
      case '2': return {"▀▀█", "█▀▀", "▀▀▀"};
      case '3': return {"▀▀█", " ▀█", "▀▀▀"};
      case '4': return {"█ █", "▀▀█", "  ▀"};
      case '5': return {"█▀▀", "▀▀█", "▀▀▀"};
      case '6': return {"█▀▀", "█▀█", "▀▀▀"};
      case '7': return {"▀▀█", "  █", "  ▀"};
      case '8': return {"█▀█", "█▀█", "▀▀▀"};
      case '9': return {"█▀█", "▀▀█", "▀▀▀"};
      case '.': return {" ", " ", "▀"};
      case '-': return {"   ", "▀▀▀", "   "};
      default: return {" ", " ", " "};
    }
  };
  const Rgb shade[3] = {lit ? kAmber : kMuted, lit ? kOrange : mix(kMuted, kFaint, 0.4), lit ? kDeep : kFaint};
  std::vector<std::string> rows(3);
  for (char c : s) {
    const auto g = glyph(c);
    for (int r = 0; r < 3; ++r) rows[r] += std::string(g[r]) + " ";
  }
  for (int r = 0; r < 3; ++r) rows[r] = fg(shade[r], rows[r], true);
  return rows;
}

// Rounded panel: title in the top border, body padded / clipped to the inner width.
std::vector<std::string> box(const std::string& title, std::vector<std::string> body, int w, int rows = -1) {
  if (rows >= 0) body.resize((size_t)rows);
  const int in = std::max(1, w - 4);
  std::vector<std::string> o;
  const std::string t = fg(kOrange, "◆ ", true) + fg(kAmber, title, true);
  o.push_back(fg(kBorder, "╭─ ") + t + fg(kBorder, " " + rep("─", std::max(0, w - 5 - vis(t))) + "╮"));
  for (auto& l : body) o.push_back(fg(kBorder, "│ ") + pad(clip(l, in), in) + fg(kBorder, " │"));
  o.push_back(fg(kBorder, "╰" + rep("─", std::max(0, w - 2)) + "╯"));
  return o;
}
// Two panels side by side (same height).
std::vector<std::string> beside(const std::vector<std::string>& a, const std::vector<std::string>& b, int wa) {
  std::vector<std::string> o;
  for (size_t i = 0; i < std::max(a.size(), b.size()); ++i)
    o.push_back(pad(i < a.size() ? a[i] : "", wa) + " " + (i < b.size() ? b[i] : ""));
  return o;
}

// Area chart of tokens per second: rows of 1/8-block columns, hotter towards the top, y axis on the left.
std::vector<std::string> chart(const std::vector<double>& v, int h, double top) {
  static const char* part[] = {" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
  std::vector<std::string> o;
  for (int r = h - 1; r >= 0; --r) {
    std::string label = r == h - 1 ? rate_str(top) : r == 0 ? "0" : (h >= 5 && r == (h - 1) / 2) ? rate_str(top * (r + 1) / h) : "";
    std::string line = muted(lpad(label, 5)) + faint(" ┤");
    const Rgb c = heat(h > 1 ? (double)r / (h - 1) : 1.0);
    std::string cur;  // batch runs of one style
    for (size_t i = 0; i < v.size(); ++i) {
      const int e = (int)std::lround(v[i] / top * h * 8) - r * 8;
      if (e >= 8) cur += "\x1b[" + fgc(c) + "m█";
      else if (e > 0) cur += "\x1b[" + fgc(c) + "m" + part[e];
      else if (r == h - 1 || (h >= 5 && r == (h - 1) / 2)) cur += "\x1b[" + fgc(kTrack) + "m" + (i % 2 ? " " : "·");
      else cur += " ";
    }
    o.push_back(line + cur + reset());
  }
  return o;
}

// Wall-clock time of an event `ago` seconds before t_now_s (now_s clock). The now_s -> wall offset
// is measured once, so a past event always maps to the same second (subtracting a truncated `ago`
// from time(nullptr) flipped between two seconds as the sub-second phases drifted apart).
std::string clock_str(double t_now_s, double ago) {
  static const double wall_offset = [] {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9 - now_s();
  }();
  const time_t t = (time_t)std::floor(t_now_s - ago + wall_offset);
  struct tm tm {};
  localtime_r(&t, &tm);
  char b[16];
  strftime(b, sizeof b, "%H:%M:%S", &tm);
  return b;
}

// ---- terminal ----
struct Terminal {
  termios saved{};
  bool raw = false;
  Terminal() {
    if (tcgetattr(STDIN_FILENO, &saved) == 0) {
      termios t = saved;
      t.c_lflag &= ~(ICANON | ECHO);  // keep ISIG: Ctrl-C still raises SIGINT
      t.c_cc[VMIN] = 0;
      t.c_cc[VTIME] = 0;
      raw = tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0;
    }
    fputs(("\x1b[?1049h\x1b[?25l" + reset() + "\x1b[2J").c_str(), stdout);  // alternate screen, hide cursor, black
    fflush(stdout);
  }
  ~Terminal() {
    fputs("\x1b[0m\x1b[?25h\x1b[?1049l", stdout);
    fflush(stdout);
    if (raw) tcsetattr(STDIN_FILENO, TCSANOW, &saved);
  }
  void size(int* w, int* h) const {
    winsize ws{};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) *w = ws.ws_col, *h = ws.ws_row;
    else *w = 100, *h = 40;
  }
  bool quit_key() const {
    char c;
    bool q = false;
    while (raw && read(STDIN_FILENO, &c, 1) == 1) q |= c == 'q' || c == 'Q';
    return q;
  }
};

// ---- one frame ----
std::vector<std::string> render(ServeStats& live, int W, int H) {
  W = std::max(W, 60);
  const int chart_w = std::max(10, W - 4 - 7);
  // Snapshot under the lock, render without it.
  ServeStats::Phase phase;
  std::string model, format, url, sampler;
  int ctx_max, ctx_used, cur_prompt, cur_cached, cur_computed, cur_gen, cur_max, queued, saved_states;
  bool cur_chat;
  double gpu_used, gpu_budget, started, cur_t0, cur_gen_t0, last_done, last_save, unload_after;
  uint64_t disk_used, disk_max;
  long requests, gen_tokens, prompt_tokens, cached_tokens;
  std::vector<RequestRecord> recent;
  std::vector<std::string> log;
  std::vector<double> speed;  // tokens per second, oldest first
  const double now = now_s();
  {
    std::lock_guard<std::mutex> l(live.mu);
    phase = live.phase, model = live.model, format = live.format, url = live.url, sampler = live.sampler;
    ctx_max = live.ctx_max, ctx_used = live.ctx_used, cur_prompt = live.cur_prompt, cur_cached = live.cur_cached;
    cur_computed = live.cur_computed, cur_gen = live.cur_gen, cur_max = live.cur_max, queued = live.queued;
    saved_states = live.saved_states, cur_chat = live.cur_chat, gpu_used = live.gpu_used, gpu_budget = live.gpu_budget;
    started = live.started, cur_t0 = live.cur_t0, cur_gen_t0 = live.cur_gen_t0, last_done = live.last_done;
    last_save = live.last_save, unload_after = live.unload_after, disk_used = live.disk_used, disk_max = live.disk_max;
    requests = live.requests, gen_tokens = live.gen_tokens, prompt_tokens = live.prompt_tokens;
    cached_tokens = live.cached_tokens;
    recent.assign(live.recent.begin(), live.recent.end());
    log.assign(live.log.begin(), live.log.end());
    const long s_now = (long)now;
    for (int k = std::min(chart_w, ServeStats::kSecs) - 1; k >= 1; --k) speed.push_back(live.tokens_at(s_now - k));
    // the current (partial) second, scaled to a rate
    const double frac = std::max(0.25, now - (double)s_now);
    speed.push_back(live.tokens_at(s_now) / frac);
  }

  std::vector<std::string> L;

  // Header bar.
  {
    std::string left = span(kOrange, kBlack, " ◆ METAL-G4 ", true) + span(kTrack, kAmber, " " + model + " ", true) +
                       span(kBar, kMuted, " " + format + " ");
    const bool busy = phase == ServeStats::Phase::Prefill || phase == ServeStats::Phase::Generate;
    std::string right = span(kBar, busy ? kAmber : kMuted, busy ? "● LIVE " : "○ READY ") + span(kBar, kOrange, url + " ") +
                        span(kBar, kMuted, "up " + dur(now - started) + " ");
    const int gap = W - vis(left) - vis(right);
    L.push_back(gap > 0 ? left + span(kBar, kBar, std::string(gap, ' ')) + right : left);
    L.push_back("");
  }

  // NOW: headline number on the left, state on the right.
  {
    std::string headline = "--", unit = "TOK/S";
    bool lit = false;
    std::vector<std::string> st(4);
    const int bw = std::max(10, std::min(48, W - 4 - 24 - 28));
    auto status = [&](const std::string& icon, const std::string& label, Rgb c) {
      return icon + " " + fg(c, label, true) + (queued > 0 ? "  " + span(kOrange, kBlack, strf(" +%d QUEUED ", queued), true) : "");
    };
    if (phase == ServeStats::Phase::Prefill) {
      const int todo = std::max(1, cur_prompt - std::max(cur_cached, 0));
      const double rate = cur_computed / std::max(now - cur_t0, 1e-3);
      headline = strf("%.0f", rate), unit = "TOK/S · PREFILL", lit = true;
      st[0] = status(hot(spinner(now)), "PROCESSING PROMPT", kAmber);
      st[1] = bar((double)cur_computed / todo, bw) + "  " + text(num(cur_computed), true) + muted(" / " + num(todo) + " new tokens");
      st[2] = muted(strf("%s · %s tokens · %s from cache", cur_chat ? "chat" : "text", num(cur_prompt).c_str(),
                         num(std::max(cur_cached, 0)).c_str()));
      st[3] = muted(strf("%.1f s elapsed", now - cur_t0));
    } else if (phase == ServeStats::Phase::Generate) {
      const double rate = cur_gen / std::max(now - cur_gen_t0, 1e-3);
      headline = rate_str(rate), unit = "TOK/S · DECODE", lit = true;
      st[0] = status(hot(spinner(now)), "GENERATING", kAmber);
      st[1] = (cur_max > 0 ? bar((double)cur_gen / cur_max, bw) : scanner(now, bw)) + "  " + text(num(cur_gen), true) +
              muted(cur_max > 0 ? " / " + num(cur_max) + " tokens" : " tokens");
      st[2] = muted(strf("prompt %s tokens · %s from cache", num(cur_prompt).c_str(), num(std::max(cur_cached, 0)).c_str()));
      st[3] = muted(strf("%.1f s elapsed · context %s / %s", now - cur_t0, num(ctx_used).c_str(), num(ctx_max).c_str()));
    } else if (phase == ServeStats::Phase::Save) {
      st[0] = status(hot(spinner(now)), "SAVING CHAT TO SSD", kAmber);
      st[1] = scanner(now, bw);
    } else if (phase == ServeStats::Phase::Loading) {
      st[0] = status(hot(spinner(now)), "LOADING MODEL", kAmber);
      st[1] = scanner(now, bw);
      st[2] = muted("the resource saver had unloaded it · " + dur(now - cur_t0));
    } else {
      const bool sleeping = phase == ServeStats::Phase::Unloaded;
      if (!recent.empty() && recent.back().gen > 0)
        headline = rate_str(recent.back().gen / std::max(recent.back().t_gen, 1e-9)), unit = "TOK/S · LAST REPLY";
      st[0] = status(pulse(now, kFaint, sleeping ? kMuted : kOrange), sleeping ? "SLEEPING" : "IDLE", sleeping ? kMuted : kText) +
              muted(sleeping ? "  model unloaded · the next request loads it" : "  waiting for requests");
      st[2] = muted(last_done > 0 ? "last request " + dur(now - last_done) + " ago" : "no requests yet");
      if (!sleeping && unload_after > 0) {
        const double since = now - (last_done > 0 ? last_done : started);
        st[3] = muted("model unloads in " + dur(std::max(0.0, unload_after - since)));
      }
    }
    std::vector<std::string> digits = big(headline, lit), body;
    for (int r = 0; r < 4; ++r)
      body.push_back(" " + pad(r < 3 ? digits[r] : fg(lit ? kOrange : kMuted, unit), 22) + faint("│ ") + st[r]);
    for (auto& l : box("NOW", body, W)) L.push_back(l);
  }

  // THROUGHPUT: tokens per second over the last minutes.
  {
    const int ch = H >= 46 ? 8 : H >= 40 ? 6 : H >= 34 ? 4 : 3;
    double peak = 0, sum = 0;
    int active = 0;
    for (double v : speed) peak = std::max(peak, v), sum += v, active += v > 0;
    const double top = std::max(5.0, std::ceil(peak / 5) * 5);
    std::vector<std::string> body = chart(speed, ch, top);
    const std::string ago = strf("-%ds", (int)speed.size());
    body.push_back(std::string(5, ' ') + faint(" └" + rep("─", (int)speed.size())));
    body.push_back(std::string(7, ' ') + muted(ago) + std::string(std::max(1, chart_w - (int)ago.size() - 3), ' ') + muted("now"));
    body.push_back(std::string(7, ' ') + muted("peak ") + text(rate_str(peak), true) + muted(" tok/s   avg ") +
                   text(rate_str(active ? sum / active : 0.0), true) + muted(" tok/s while generating") +
                   (phase == ServeStats::Phase::Generate
                        ? muted("   now ") + hot(rate_str(speed.empty() ? 0.0 : speed.back()), true) + muted(" tok/s")
                        : std::string()));
    for (auto& l : box(strf("THROUGHPUT · LAST %s", dur((double)speed.size()).c_str()), body, W)) L.push_back(l);
  }

  // RESOURCES and SESSION, side by side when there is room.
  {
    const bool two = W >= 110;
    const int wa = two ? (W - 1) / 2 : W, wb = two ? W - 1 - wa : W;
    const int in = wa - 4, tw = std::min(36, std::max(16, in / 2 - 2)), gw = std::max(8, in - 8 - 6 - tw);
    auto gauge = [&](const char* name, double frac, const std::string& t) {
      return pad(muted(name), 8) + bar(frac, gw) + lpad(text(strf("%3.0f%%", std::clamp(frac, 0.0, 1.0) * 100)), 5) + " " + t;
    };
    const double hit = prompt_tokens ? (double)cached_tokens / prompt_tokens : 0;
    std::vector<std::string> res = {
        gauge("context", (double)ctx_used / std::max(ctx_max, 1), muted(num(ctx_used) + " / " + num(ctx_max))),
        gauge("cache", hit, muted("of prompt tokens reused")),
        gauge("SSD", disk_max ? (double)disk_used / disk_max : 0,
              disk_max ? muted(fit_items(term::bytes((double)disk_used) + " / " + term::bytes((double)disk_max) +
                                             strf(" · %d chat%s", saved_states, saved_states == 1 ? "" : "s") +
                                             (last_save > 0 ? " · saved " + dur(now - last_save) + " ago" : ""),
                                         in - 8 - gw - 6))
                       : muted("disk cache off")),
        gauge("GPU", gpu_budget > 0 ? gpu_used / gpu_budget : 0,
              muted(term::bytes(gpu_used) + " / " + term::bytes(gpu_budget))),
        pad(muted("sampler"), 8) + faint(fit_items(sampler, in - 8)),
    };

    double pre_t = 0, gen_t = 0;
    long pre_n = 0, gen_n = 0;
    std::vector<double> gen_rates;
    for (auto& r : recent) {
      pre_t += r.t_prefill, pre_n += r.computed, gen_t += r.t_gen, gen_n += r.gen;
      if (r.gen > 0) gen_rates.push_back(r.gen / std::max(r.t_gen, 1e-9));
    }
    auto row = [&](const char* k, const std::string& v) { return pad(muted(k), 13) + v; };
    std::vector<std::string> ses = {
        row("requests", text(num(requests), true)),
        row("generated", text(num(gen_tokens), true) + muted(" tokens")),
        row("prompt", text(num(prompt_tokens), true) + muted(" tokens · ") + hot(num(cached_tokens)) + muted(" from cache")),
        row("avg speed", hot(strf("%.0f", pre_n / std::max(pre_t, 1e-9)), true) + muted(" prefill · ") +
                             hot(rate_str(gen_n / std::max(gen_t, 1e-9)), true) + muted(" decode tok/s")),
    };
    if (gen_rates.size() > 1) {
      const int room = wb - 4 - 13;
      if ((int)gen_rates.size() > room) gen_rates.erase(gen_rates.begin(), gen_rates.end() - room);
      const auto [mn, mx] = std::minmax_element(gen_rates.begin(), gen_rates.end());
      ses.push_back(row("per request", spark(gen_rates, *mx, *mn * 0.9) + muted(strf("  %s–%s tok/s", rate_str(*mn).c_str(), rate_str(*mx).c_str()))));
    } else {
      ses.push_back(row("per request", faint("—")));
    }
    const int rows = (int)std::max(res.size(), ses.size());
    auto a = box("RESOURCES", res, wa, rows), b = box("SESSION", ses, wb, rows);
    if (two) {
      for (auto& l : beside(a, b, wa)) L.push_back(l);
    } else {
      for (auto& l : a) L.push_back(l);
      if ((int)(L.size() + b.size()) <= H - 1)  // skip rather than cut it off
        for (auto& l : b) L.push_back(l);
    }
  }

  // Remaining height: recent requests, then the log. The last line is the footer.
  int room = H - 1 - (int)L.size();
  {
    const int n_req = std::max(1, std::min({(int)recent.size(), std::max(3, (room - 5) / 2), std::max(1, room - 3)}));
    std::vector<std::string> body;
    body.push_back(fg(kMuted, pad("TIME", 10) + pad("KIND", 6) + lpad("PROMPT", 9) + lpad("CACHED", 9) + lpad("NEW", 8) +
                                  lpad("PREFILL", 9) + lpad("GEN", 7) + lpad("TOK/S", 8) + "  FINISH", true));
    if (recent.empty()) body.push_back(faint("—  no requests yet"));
    double best = 1;
    for (auto& r : recent)
      if (r.gen) best = std::max(best, r.gen / std::max(r.t_gen, 1e-9));
    for (int i = (int)recent.size() - 1; i >= 0 && i >= (int)recent.size() - n_req; --i) {
      const RequestRecord& r = recent[i];
      const std::string fin = r.finish == "cancelled" ? hot(r.finish)
                              : r.finish == "error"   ? fg(kEmber, r.finish, true)
                              : r.finish == "length"  ? fg(kAmber, r.finish)
                                                      : muted(r.finish);
      const std::string note = r.from_disk ? faint(" ⇡ SSD") : r.shifted ? faint(strf(" ⇤ shifted %d", r.shifted)) : "";
      const double rt = r.gen ? r.gen / std::max(r.t_gen, 1e-9) : 0;
      body.push_back(pad(muted(clock_str(now, now - r.when)), 10) + pad(text(r.chat ? "chat" : "text"), 6) +
                     lpad(text(num(r.prompt)), 9) + lpad(muted(num(r.cached)), 9) + lpad(text(num(r.computed)), 8) +
                     lpad(muted(strf("%.2fs", r.t_prefill)), 9) + lpad(text(num(r.gen)), 7) +
                     lpad(r.gen ? fg(heat(rt / best), rate_str(rt), true) : faint("—"), 8) + "  " + fin + note);
    }
    if (room >= 4)
      for (auto& l : box("RECENT REQUESTS", body, W)) L.push_back(l);
  }
  room = H - 1 - (int)L.size();
  if (room >= 3) {
    std::vector<std::string> body;
    const int n = std::min((int)log.size(), room - 2);
    if (log.empty()) body.push_back(faint("—"));
    for (int i = (int)log.size() - n; i < (int)log.size(); ++i)
      body.push_back((i == (int)log.size() - 1 ? text(log[i]) : muted(log[i])));
    for (auto& l : box("LOG", body, W, room - 2)) L.push_back(l);
  }
  L.resize((size_t)std::max(1, H - 1));

  // Footer bar.
  {
    std::string left = span(kBar, kBar, " ") + span(kOrange, kBlack, " Q ", true) + span(kBar, kMuted, " quit  ") +
                       span(kOrange, kBlack, " ^C ", true) + span(kBar, kMuted, " quit  ·  the chat is saved on exit ");
    std::string right = span(kBar, kAmber, clock_str(now, 0) + " ");
    const int gap = W - vis(left) - vis(right);
    L.push_back(gap > 0 ? left + span(kBar, kBar, std::string(gap, ' ')) + right : left);
  }
  return L;
}

}  // namespace

void run_dashboard(ServeStats& st, std::atomic<bool>& stop) {
  Terminal term;
  while (!stop) {
    if (term.quit_key()) {
      stop = true;
      break;
    }
    int W, H;
    term.size(&W, &H);
    std::vector<std::string> lines = render(st, W, H);
    std::string frame = "\x1b[H" + reset();
    for (size_t i = 0; i < lines.size(); ++i) {
      frame += clip(lines[i], W) + "\x1b[K";
      if (i + 1 < lines.size()) frame += "\n";
    }
    frame += "\x1b[J";
    fwrite(frame.data(), 1, frame.size(), stdout);
    fflush(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(125));
  }
}

}  // namespace g4
