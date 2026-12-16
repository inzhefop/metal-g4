// Prompt caching on top of Engine: reuse the KV cache across requests (in memory) and across
// restarts / chat switches (on SSD).
//
// prefill(prompt) makes the engine hold `prompt` and returns the logits of its last token, computing
// only what is not already cached:
//   1. in memory: the longest prefix of the prompt still in the KV cache (Engine::reusable_prefix);
//   2. context shift: if the prompt is the cached conversation with a block of old messages
//      removed (the frontend trimmed the chat to fit the context), that block is cut out of the
//      cache (Engine::shift) and the rest reused;
//   3. on disk: a saved state sharing a longer prefix is loaded instead if that saves enough work.
//
// Disk entries live under <dir>/<model key>/ (see KvFileHeader in engine.h). States are written only
// when they would otherwise be lost — before switching to a different conversation, and on save()
// (CLI exit; a server calls it when idle) — never per generated token. A conversation keeps one
// entry: later saves append the new full-layer records and rewrite the sliding part; a regenerate /
// edit of a recent message replaces the entry. The total size of all entries (all models) is kept
// under max_bytes by deleting the least recently used ones.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "runtime/engine.h"

namespace g4 {

struct PromptCacheOptions {
  std::string dir;         // root directory; empty = <source dir>/cache/kv
  uint64_t max_bytes = 0;  // SSD budget for saved states; 0 disables the disk cache
  int min_tokens = 1024;   // states shorter than this are not worth saving
  bool verbose = true;
  bool announce = true;    // log the cache summary at startup (the CLI prints its own)
};

struct PrefillInfo {
  int reused = 0;          // prompt tokens taken from the cache (memory or disk)
  int computed = 0;        // prompt tokens run through the model
  bool from_disk = false;
  uint64_t disk_bytes = 0; // bytes read from disk
  double t_disk = 0;       // seconds spent loading
  int shifted = 0;         // tokens cut out of the cache by a context shift
};

class PromptCache {
 public:
  PromptCache(Engine& eng, const PromptCacheOptions& o);
  ~PromptCache();

  // `cancel` is polled between prefill chunks; when it returns true, prefill stops and returns
  // nullptr. The chunks already computed stay cached (a retry of the same prompt resumes there).
  //
  // `side`: a request that branches off the current chat without continuing it (a frontend asking
  // for a summary of the chat, say). Its prompt usually shares the chat's whole prefix, but the
  // tokens it adds would leave the chat's next turn more than the sliding window behind, which
  // forces a reprocess from 0. So the chat's state is saved first (only what changed), the side
  // request's state is never saved, and the chat's next request loads it back from disk.
  const float* prefill(const std::vector<int>& prompt, PrefillInfo* info = nullptr,
                       const std::function<bool()>& cancel = {}, bool side = false);
  // Persist the current state if it is long enough and not already on disk. Returns true if written.
  bool save();
  bool disk_enabled() const { return o_.max_bytes > 0; }
  uint64_t disk_used() const;
  int saved_states() const;  // entries for the loaded model
  uint64_t max_bytes() const { return o_.max_bytes; }

 private:
  struct Entry {
    std::string base;          // path without extension
    std::vector<int> tokens;   // empty for other models' entries (tracked for the budget only)
    int swa_lo = 0;
    uint64_t bytes = 0;
    double used = 0;           // last use (mtime of the .g4kv file)
    bool ours = false;         // belongs to the loaded model
  };
  int usable(const Entry& e, const std::vector<int>& prompt) const;
  struct ShiftPlan {
    int at = 0, n = 0, reuse = 0;  // delete cached [at, at + n), then `reuse` prompt tokens are cached
  };
  ShiftPlan find_shift(const std::vector<int>& prompt) const;
  Entry* find(const std::string& base);
  bool dirty() const;
  void scan();
  void evict(const std::string& keep_base);
  void refresh(Entry& e);

  Engine& eng_;
  PromptCacheOptions o_;
  std::string root_, model_dir_;
  std::vector<Entry> entries_;
  std::string cur_;  // entry the in-memory state descends from ("" = none)
  bool replace_cur_ = false;  // the state was context-shifted: the next save rewrites cur_ entirely
  bool scratch_ = false;      // the state belongs to a side request: never saved
};

// Parses sizes like "20G", "512M", "1.5T", "0" (bytes, binary units).
uint64_t parse_size(const std::string& s);

}  // namespace g4
