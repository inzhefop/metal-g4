// Live state of `metal-g4 serve` for the dashboard (server/dashboard.h). The server updates it at a few
// points per request (queue, prefill chunks, every generated token, finish, SSD saves); the
// dashboard copies it under the mutex a few times per second.
#pragma once
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace g4 {

struct RequestRecord {
  double when = 0;  // finish time (now_s clock)
  bool chat = true, from_disk = false;
  int prompt = 0, cached = 0, computed = 0, shifted = 0, gen = 0, ctx = 0;
  double t_prefill = 0, t_gen = 0;
  std::string finish;
};

struct ServeStats {
  std::mutex mu;
  // Fixed at start.
  std::string model, format, url, sampler;
  int ctx_max = 0;
  double gpu_used = 0, gpu_budget = 0, started = 0;
  double unload_after = 0;  // resource saver: idle seconds before the model is unloaded (0 = never)
  // Current request. Unloaded: resource saver freed the model; Loading: a request brings it back.
  enum class Phase { Idle, Prefill, Generate, Save, Unloaded, Loading } phase = Phase::Idle;
  bool cur_chat = true;
  int cur_prompt = 0, cur_cached = -1, cur_computed = 0, cur_gen = 0, cur_max = -1, queued = 0;
  double cur_t0 = 0, cur_gen_t0 = 0, last_done = 0;
  int ctx_used = 0;
  // Prompt cache on SSD.
  uint64_t disk_used = 0, disk_max = 0;
  int saved_states = 0;
  double last_save = 0;
  // History.
  std::deque<RequestRecord> recent;  // newest last
  std::deque<std::string> log;       // newest last
  long requests = 0, gen_tokens = 0, prompt_tokens = 0, cached_tokens = 0;
  // Generated tokens per wall-clock second over the last kSecs seconds (ring indexed by second).
  static constexpr int kSecs = 240;
  std::vector<int> per_sec = std::vector<int>(kSecs, 0);
  std::vector<long> sec_of = std::vector<long>(kSecs, -1);

  void add_tokens(double now, int n) {  // caller holds mu
    const long s = (long)now;
    const int i = (int)(s % kSecs);
    if (sec_of[i] != s) sec_of[i] = s, per_sec[i] = 0;
    per_sec[i] += n;
  }
  int tokens_at(long s) const { return sec_of[s % kSecs] == s ? per_sec[s % kSecs] : 0; }
  void add_log(const std::string& line) {  // caller holds mu
    log.push_back(line);
    while (log.size() > 300) log.pop_front();
  }
};

}  // namespace g4
