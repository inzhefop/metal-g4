#include "server/dashboard.h"

#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

#include "util/common.h"
#include "util/term.h"

namespace g4 {

namespace {

// ---- text helpers (ANSI-aware) ----
std::string sgr(const char* code, const std::string& s) { return std::string("\x1b[") + code + "m" + s + "\x1b[0m"; }
std::string dim(const std::string& s) { return sgr("2", s); }
std::string bold(const std::string& s) { return sgr("1", s); }
std::string cyan(const std::string& s) { return sgr("38;5;117", s); }
std::string violet(const std::string& s) { return sgr("38;5;147", s); }
std::string green(const std::string& s) { return sgr("38;5;114", s); }
std::string orange(const std::string& s) { return sgr("38;5;215", s); }
std::string red(const std::string& s) { return sgr("38;5;203", s); }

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
// Cut to w visible columns (keeps escape sequences, adds a reset).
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
  return out + "\x1b[0m";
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

// Horizontal bar with 1/8-cell resolution.
std::string bar(double frac, int w, const char* color) {
  frac = std::clamp(frac, 0.0, 1.0);
  static const char* part[] = {"", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
  const int eighths = (int)std::lround(frac * w * 8);
  std::string fill;
  for (int i = 0; i < eighths / 8; ++i) fill += "█";
  int used = eighths / 8;
  if (eighths % 8 && used < w) fill += part[eighths % 8], ++used;
  std::string rest;
  for (int i = used; i < w; ++i) rest += "░";
  return sgr(color, fill) + dim(rest);
}

// Sparkline over values (scaled to max), one cell per value.
std::string spark(const std::vector<double>& v, double mx, const char* color) {
  static const char* lv[] = {" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
  std::string s;
  for (double x : v) s += x <= 0 ? std::string(dim("·")) : sgr(color, lv[std::clamp((int)std::ceil(x / mx * 8), 1, 8)]);
  return s;
}

std::string rule(const std::string& title, int w) {
  std::string s = dim("── ") + bold(title) + " ";
  int n = w - vis(s);
  std::string line;
  for (int i = 0; i < n; ++i) line += "─";
  return s + dim(line);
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
    fputs("\x1b[?1049h\x1b[?25l", stdout);  // alternate screen, hide cursor
    fflush(stdout);
  }
  ~Terminal() {
    fputs("\x1b[?25h\x1b[?1049l", stdout);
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
  const int spark_w = std::max(10, W - 4);
  {
    std::lock_guard<std::mutex> l(live.mu);
    phase = live.phase, model = live.model, format = live.format, url = live.url, sampler = live.sampler;
    ctx_max = live.ctx_max, ctx_used = live.ctx_used, cur_prompt = live.cur_prompt, cur_cached = live.cur_cached;
    cur_computed = live.cur_computed, cur_gen = live.cur_gen, cur_max = live.cur_max, queued = live.queued;
    saved_states = live.saved_states, cur_chat = live.cur_chat, gpu_used = live.gpu_used, gpu_budget = live.gpu_budget;
    started = live.started, cur_t0 = live.cur_t0, cur_gen_t0 = live.cur_gen_t0, last_done = live.last_done;
    last_save = live.last_save, unload_after = live.unload_after, disk_used = live.disk_used, disk_max = live.disk_max, requests = live.requests;
    gen_tokens = live.gen_tokens, prompt_tokens = live.prompt_tokens, cached_tokens = live.cached_tokens;
    recent.assign(live.recent.begin(), live.recent.end());
    log.assign(live.log.begin(), live.log.end());
    const long s_now = (long)now;
    for (int k = std::min(spark_w, ServeStats::kSecs) - 1; k >= 1; --k) speed.push_back(live.tokens_at(s_now - k));
    // the current (partial) second, scaled to a rate
    const double frac = std::max(0.25, now - (double)s_now);
    speed.push_back(live.tokens_at(s_now) / frac);
  }

  std::vector<std::string> L;
  // Header: logo mark, model, address, uptime.
  {
    std::string left = sgr("1;38;5;183", " g") + sgr("1;38;5;117", "4 ") + dim("│ ") + bold(model) + dim("  " + format);
    std::string right = cyan(url) + dim("  up " + dur(now - started) + " ");
    const int gap = W - vis(left) - vis(right);
    L.push_back(gap > 0 ? left + std::string(gap, ' ') + right : left);
    L.push_back(dim(" sampler defaults: " + sampler));
  }

  // Now.
  L.push_back("");
  L.push_back(rule("Now", W));
  const int bw = std::max(10, std::min(40, W - 60));
  if (phase == ServeStats::Phase::Prefill) {
    const int todo = std::max(1, cur_prompt - std::max(cur_cached, 0));
    const double rate = cur_computed / std::max(now - cur_t0, 1e-3);
    L.push_back(" " + orange("●") + " " + bold("processing prompt") + "  " + bar((double)cur_computed / todo, bw, "38;5;215") +
                strf("  %s / %s new tokens", num(cur_computed).c_str(), num(todo).c_str()));
    L.push_back(dim(strf("   %s %s tokens · %s from cache · %.0f tok/s · %.1fs", cur_chat ? "chat" : "text",
                         num(cur_prompt).c_str(), num(std::max(cur_cached, 0)).c_str(), rate, now - cur_t0)));
  } else if (phase == ServeStats::Phase::Generate) {
    const double rate = cur_gen / std::max(now - cur_gen_t0, 1e-3);
    std::string prog = cur_max > 0 ? "  " + bar((double)cur_gen / cur_max, bw, "38;5;114") +
                                         strf("  %s / %s tokens", num(cur_gen).c_str(), num(cur_max).c_str())
                                   : strf("  %s tokens", num(cur_gen).c_str());
    L.push_back(" " + green("●") + " " + bold("generating") + prog + "  " + bold(strf("%.1f tok/s", rate)));
    L.push_back(dim(strf("   prompt %s tokens (%s from cache) · %.1fs", num(cur_prompt).c_str(),
                         num(std::max(cur_cached, 0)).c_str(), now - cur_t0)));
  } else if (phase == ServeStats::Phase::Save) {
    L.push_back(" " + violet("●") + " " + bold("saving the chat to SSD"));
    L.push_back("");
  } else if (phase == ServeStats::Phase::Loading) {
    L.push_back(" " + orange("●") + " " + bold("loading the model") + dim("  resource saver had unloaded it"));
    L.push_back(dim("   " + dur(now - cur_t0)));
  } else if (phase == ServeStats::Phase::Unloaded) {
    L.push_back(" " + dim("●") + " " + bold("resource saver") + dim("  model unloaded · the next request loads it"));
    L.push_back(dim(last_done > 0 ? "   last request " + dur(now - last_done) + " ago" : "   no requests yet"));
  } else {
    L.push_back(" " + dim("●") + " " + bold("idle") + dim("  waiting for requests"));
    const double since = now - (last_done > 0 ? last_done : started);
    L.push_back(dim((last_done > 0 ? "   last request " + dur(now - last_done) + " ago" : "   no requests yet") +
                    (unload_after > 0 ? " · unloads in " + dur(std::max(0.0, unload_after - since)) : "")));
  }
  if (queued > 0) L.back() += "  " + orange(strf("+%d waiting", queued));

  // Generation speed over time.
  double peak = 1, sum = 0;
  int active = 0;
  for (double v : speed) peak = std::max(peak, v), sum += v, active += v > 0;
  L.push_back("");
  L.push_back(rule(strf("Generation speed · last %d s", (int)speed.size()), W));
  L.push_back("  " + spark(speed, peak, "38;5;117"));
  L.push_back(dim(strf("  peak %.1f tok/s · avg %.1f tok/s while generating", peak, active ? sum / active : 0.0)));

  // Gauges.
  const int gw = std::max(10, W - 46);
  auto gauge = [&](const char* name, double frac, const char* color, const std::string& text) {
    return " " + pad(dim(name), 9) + bar(frac, gw, color) + "  " + text;
  };
  L.push_back("");
  L.push_back(rule("Resources", W));
  L.push_back(gauge("context", (double)ctx_used / std::max(ctx_max, 1), "38;5;117",
                    strf("%s / %s tokens", num(ctx_used).c_str(), num(ctx_max).c_str())));
  const double hit = prompt_tokens ? (double)cached_tokens / prompt_tokens : 0;
  L.push_back(gauge("cache", hit, "38;5;114", strf("%.0f%% of prompt tokens reused", hit * 100)));
  L.push_back(gauge("SSD", disk_max ? (double)disk_used / disk_max : 0, "38;5;147",
                    disk_max ? strf("%s / %s · %d saved chat%s", term::bytes((double)disk_used).c_str(),
                                    term::bytes((double)disk_max).c_str(), saved_states, saved_states == 1 ? "" : "s") +
                                   (last_save > 0 ? dim(" · saved " + dur(now - last_save) + " ago") : "")
                             : std::string("off")));
  L.push_back(gauge("GPU", gpu_budget > 0 ? gpu_used / gpu_budget : 0, "38;5;183",
                    strf("%s / %s", term::bytes(gpu_used).c_str(), term::bytes(gpu_budget).c_str())));

  // Session totals + per-request speeds.
  L.push_back("");
  L.push_back(rule("Session", W));
  {
    double pre_t = 0, gen_t = 0;
    long pre_n = 0, gen_n = 0;
    std::vector<double> gen_rates;
    for (auto& r : recent) {
      pre_t += r.t_prefill, pre_n += r.computed, gen_t += r.t_gen, gen_n += r.gen;
      if (r.gen > 0) gen_rates.push_back(r.gen / std::max(r.t_gen, 1e-9));
    }
    L.push_back(strf(" %s requests · %s tokens generated · %s prompt tokens, %s from cache", bold(num(requests)).c_str(),
                     bold(num(gen_tokens)).c_str(), num(prompt_tokens).c_str(), num(cached_tokens).c_str()));
    L.push_back(dim(strf(" prompt processing %.0f tok/s · generation %.1f tok/s (averages over recent requests)",
                         pre_n / std::max(pre_t, 1e-9), gen_n / std::max(gen_t, 1e-9))));
    if (gen_rates.size() > 1) {
      if ((int)gen_rates.size() > W - 30) gen_rates.erase(gen_rates.begin(), gen_rates.end() - (W - 30));
      double mx = *std::max_element(gen_rates.begin(), gen_rates.end());
      L.push_back(dim(" tok/s per request  ") + spark(gen_rates, mx, "38;5;114"));
    }
  }

  // Remaining height: recent requests, then the log.
  const int footer = 2;
  int room = H - (int)L.size() - footer - 4;
  const int n_req = std::max(0, std::min((int)recent.size(), std::max(3, room / 2)));
  L.push_back("");
  L.push_back(rule("Recent requests", W));
  L.push_back(dim(" " + pad("time", 9) + pad("kind", 6) + lpad("prompt", 9) + lpad("cached", 9) + lpad("new", 8) +
                  lpad("prefill", 9) + lpad("gen", 7) + lpad("tok/s", 8) + "  finish"));
  if (recent.empty()) L.push_back(dim("  —"));
  for (int i = (int)recent.size() - 1; i >= (int)recent.size() - n_req; --i) {
    const RequestRecord& r = recent[i];
    const std::string fin = r.finish == "cancelled" ? orange(r.finish) : r.finish == "error" ? red(r.finish) : dim(r.finish);
    std::string note = r.from_disk ? dim(" (from SSD)") : r.shifted ? dim(strf(" (shifted %d)", r.shifted)) : "";
    L.push_back(" " + pad(dim(clock_str(now, now - r.when)), 9) + pad(r.chat ? "chat" : "text", 6) + lpad(num(r.prompt), 9) +
                lpad(num(r.cached), 9) + lpad(num(r.computed), 8) + lpad(strf("%.2fs", r.t_prefill), 9) +
                lpad(num(r.gen), 7) + lpad(r.gen ? strf("%.1f", r.gen / std::max(r.t_gen, 1e-9)) : "—", 8) + "  " + fin + note);
  }
  room = H - (int)L.size() - footer - 2;
  if (room > 0) {
    L.push_back("");
    L.push_back(rule("Log", W));
    const int n = std::min((int)log.size(), room);
    if (log.empty()) L.push_back(dim("  —"));
    for (int i = (int)log.size() - n; i < (int)log.size(); ++i) L.push_back(" " + dim(log[i]));
  }
  while ((int)L.size() < H - 1) L.push_back("");
  L.resize((size_t)std::max(1, H - 1));
  L.push_back(dim(" q quit · Ctrl-C quit · the chat is saved on exit"));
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
    std::string frame = "\x1b[H";
    for (size_t i = 0; i < lines.size(); ++i) {
      frame += clip(lines[i], W) + "\x1b[K";
      if (i + 1 < lines.size()) frame += "\n";
    }
    frame += "\x1b[J";
    fwrite(frame.data(), 1, frame.size(), stdout);
    fflush(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
  }
}

}  // namespace g4
