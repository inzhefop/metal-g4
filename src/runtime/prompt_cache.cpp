#include "runtime/prompt_cache.h"

#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <random>

#include "util/common.h"

namespace fs = std::filesystem;

namespace g4 {

namespace {

// A divergence within this many tokens of the end of the current conversation (regenerate,
// edit of a recent message) is treated as the same conversation: its disk entry is replaced.
constexpr int kBranch = 2048;
// Load from disk only if that saves at least this many tokens of prefill over the memory cache
// (loading ~1 GB costs about as much as prefilling a few hundred tokens).
constexpr int kMinDiskGain = 256;
// Shift the context only if that saves at least this many tokens of prefill over plain prefix reuse
// (a shift costs ~0.1 s of CPU work and slightly approximates the kept tokens).
constexpr int kMinShiftGain = 128;

// Keeping `keep` of `n` cached tokens continues the same conversation (vs. switching to another).
bool same_conversation(int keep, int n) { return keep >= n - kBranch && 2 * keep >= n; }

int lcp(const std::vector<int>& a, const std::vector<int>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return (int)i;
}

uint64_t file_size(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0 ? (uint64_t)st.st_size : 0;
}

double file_mtime(const std::string& p) {
  struct stat st {};
  if (stat(p.c_str(), &st) != 0) return 0;
  return (double)st.st_mtimespec.tv_sec + st.st_mtimespec.tv_nsec * 1e-9;
}

void remove_entry_files(const std::string& base) {
  unlink((base + ".g4kv").c_str());
  unlink((base + ".g4kvf").c_str());
}

}  // namespace

uint64_t parse_size(const std::string& s) {
  G4_CHECK(!s.empty(), "empty size");
  char* end = nullptr;
  double v = strtod(s.c_str(), &end);
  G4_CHECK(end != s.c_str() && v >= 0, "bad size '%s' (examples: 20G, 512M, 0)", s.c_str());
  std::string unit(end);
  if (!unit.empty() && (unit.back() == 'B' || unit.back() == 'b')) unit.pop_back();
  double mul = 1;
  if (unit == "K" || unit == "k") mul = 1024.0;
  else if (unit == "M" || unit == "m") mul = 1024.0 * 1024;
  else if (unit == "G" || unit == "g") mul = 1024.0 * 1024 * 1024;
  else if (unit == "T" || unit == "t") mul = 1024.0 * 1024 * 1024 * 1024;
  else G4_CHECK(unit.empty(), "bad size unit in '%s' (use K, M, G or T)", s.c_str());
  return (uint64_t)(v * mul);
}

PromptCache::PromptCache(Engine& eng, const PromptCacheOptions& o) : eng_(eng), o_(o) {
  if (!disk_enabled()) return;
  root_ = o_.dir.empty() ? data_path("cache/kv") : o_.dir;
  model_dir_ = root_ + "/" + strf("%016llx", (unsigned long long)eng_.model_key());
  std::error_code ec;
  fs::create_directories(model_dir_, ec);
  G4_CHECK(!ec, "cannot create %s: %s", model_dir_.c_str(), ec.message().c_str());
  scan();
  if (o_.verbose && o_.announce)
    log_info("prompt cache: %s, %d saved states for this model, %.2f / %.2f GB used", root_.c_str(), saved_states(),
             disk_used() / kGiB, o_.max_bytes / kGiB);
}

int PromptCache::saved_states() const {
  int n = 0;
  for (auto& e : entries_) n += e.ours;
  return n;
}

PromptCache::~PromptCache() = default;

void PromptCache::scan() {
  entries_.clear();
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(root_, ec); !ec && it != fs::recursive_directory_iterator();
       it.increment(ec)) {
    const fs::path p = it->path();
    const std::string ext = p.extension().string();
    const std::string base = (p.parent_path() / p.stem()).string();
    if (ext == ".tmp") {  // interrupted save
      unlink(p.c_str());
    } else if (ext == ".g4kvf") {
      if (!fs::exists(base + ".g4kv")) unlink(p.c_str());  // orphan from an interrupted replace
    } else if (ext == ".g4kv") {
      Entry e;
      e.base = base;
      refresh(e);
      if (p.parent_path().string() == model_dir_) {
        KvFileHeader h{};
        if (eng_.read_state_header(base, &h, &e.tokens) &&
            file_size(base + ".g4kvf") >= (uint64_t)h.n_tokens * h.full_rec_bytes) {
          e.ours = true;
          e.swa_lo = (int)h.swa_lo;
        } else {
          remove_entry_files(base);  // unreadable or for a different KV layout
          continue;
        }
      }
      entries_.push_back(std::move(e));
    }
  }
}

void PromptCache::refresh(Entry& e) {
  e.bytes = file_size(e.base + ".g4kv") + file_size(e.base + ".g4kvf");
  e.used = file_mtime(e.base + ".g4kv");
}

PromptCache::Entry* PromptCache::find(const std::string& base) {
  for (auto& e : entries_)
    if (e.base == base) return &e;
  return nullptr;
}

uint64_t PromptCache::disk_used() const {
  uint64_t t = 0;
  for (auto& e : entries_) t += e.bytes;
  return t;
}

int PromptCache::usable(const Entry& e, const std::vector<int>& prompt) const {
  if (!e.ours) return 0;
  const int k = Engine::image_boundary(prompt.data(), std::min(lcp(e.tokens, prompt), (int)prompt.size() - 1));
  if (k <= 0) return 0;
  // The entry stores sliding K/V only for [swa_lo, n): the window before k must be inside it.
  return e.swa_lo <= std::max(0, k - eng_.window() + 1) ? k : 0;
}

PromptCache::ShiftPlan PromptCache::find_shift(const std::vector<int>& prompt) const {
  const std::vector<int>& h = eng_.cached_tokens();
  const int pos = (int)h.size(), np = (int)prompt.size();
  const int l = lcp(h, prompt);
  ShiftPlan best;
  if (l == 0 || l >= pos - 1 || l >= np - 1) return best;
  // The prompt continues at l with what the cache holds at some j > l: blocks [l, j) were dropped.
  // The first j matching to the end of the cache (or of the prompt) is the smallest deletion.
  for (int j = l + 1; j < pos; ++j) {
    if (h[j] != prompt[l]) continue;
    const int r = eng_.shift_reusable(l, j - l, prompt.data(), np);
    if (r > best.reuse) best = {l, j - l, r};
    if (r > 0 && (r == np - 1 || r - l == pos - j)) break;
  }
  return best;
}

bool PromptCache::dirty() const {
  if (eng_.pos() == 0) return false;
  for (auto& e : entries_)
    if (e.base == cur_) return e.tokens != eng_.cached_tokens();
  return true;
}

const float* PromptCache::prefill(const std::vector<int>& prompt, PrefillInfo* info,
                                  const std::function<bool()>& cancel, bool side) {
  const int n = (int)prompt.size();
  G4_CHECK(n > 0, "empty prompt");
  PrefillInfo st;
  if (side) {
    // Keep the chat on disk before the side request overwrites its tail (no-op if it is already
    // saved, too short, or itself a side request's state).
    if (save() && o_.verbose) log_info("prompt cache: side request, saved the chat first");
  }
  const int mem = eng_.reusable_prefix(prompt.data(), n);

  const Entry* best = nullptr;
  int disk = 0;
  if (disk_enabled())
    for (auto& e : entries_) {
      int k = usable(e, prompt);
      if (k > disk) disk = k, best = &e;
    }

  const ShiftPlan sh = find_shift(prompt);
  const bool use_shift = sh.reuse >= mem + kMinShiftGain;

  int keep = mem;
  if (best && disk >= (use_shift ? sh.reuse : mem) + kMinDiskGain) {
    const std::string base = best->base;  // save() below may reorder entries_
    if (eng_.pos() >= o_.min_tokens && dirty()) save();
    const double t0 = now_s();
    st.disk_bytes = eng_.load_state(base, disk);
    st.t_disk = now_s() - t0;
    st.from_disk = true;
    keep = disk;
    cur_ = base;
    replace_cur_ = false;
    utimes((base + ".g4kv").c_str(), nullptr);
    if (Entry* e = find(base)) refresh(*e);
    if (o_.verbose)
      log_info("prompt cache: loaded %d tokens from disk (%.2f GB in %.2fs)", keep, st.disk_bytes / kGiB, st.t_disk);
  } else if (use_shift) {
    // Same conversation, trimmed by the frontend: cut the dropped block out and keep the rest.
    const double t0 = now_s();
    eng_.shift(sh.at, sh.n, sh.reuse);
    eng_.rewind(sh.reuse);
    keep = sh.reuse;
    st.shifted = sh.n;
    replace_cur_ = true;  // the saved entry (if any) holds the unshifted numbering
    if (o_.verbose)
      log_info("prompt cache: context shift, dropped %d tokens at %d, kept %d (%.0f ms)", sh.n, sh.at, keep,
               (now_s() - t0) * 1000);
  } else {
    if (!same_conversation(keep, eng_.pos())) {
      // Switching conversations: keep the current one on disk before it is overwritten.
      if (disk_enabled() && dirty()) save();
      cur_.clear();
      replace_cur_ = false;
    }
    eng_.rewind(keep);
  }
  st.reused = keep;
  // From here on the state is the side request's, or again a chat's (`keep` tokens of a side
  // request's state are a prefix it shared with the chat).
  scratch_ = side;
  const float* logits = nullptr;
  for (int i = keep; i < n;) {
    if (cancel && cancel()) {
      st.computed = i - keep;
      if (info) *info = st;
      return nullptr;
    }
    const int T = eng_.chunk_len(prompt.data() + i, n - i);
    logits = eng_.forward(prompt.data() + i, T, i + T == n);
    i += T;
  }
  st.computed = n - keep;
  eng_.checkpoint();
  if (info) *info = st;
  return logits;
}

bool PromptCache::save() {
  if (scratch_ || !disk_enabled() || eng_.pos() < o_.min_tokens || !dirty()) return false;
  const std::vector<int>& toks = eng_.cached_tokens();

  // Target entry: the conversation we descend from (append, or replace after a recent branch), else
  // a saved state that is a prefix of ours (append), else a new entry.
  std::string base;
  int full_from = 0;
  if (Entry* c = find(cur_)) {
    const int l = lcp(c->tokens, toks);
    if (replace_cur_) base = c->base, full_from = 0;  // context-shifted: rewrite the entry
    else if (l > 0 && same_conversation(l, (int)c->tokens.size())) base = c->base, full_from = l;
  }
  if (base.empty()) {
    for (auto& e : entries_)
      if (e.ours && !e.tokens.empty() && e.tokens.size() <= toks.size() && full_from < (int)e.tokens.size() &&
          lcp(e.tokens, toks) == (int)e.tokens.size())
        base = e.base, full_from = (int)e.tokens.size();
  }
  if (base.empty()) {
    std::random_device rd;
    base = model_dir_ + "/" + strf("%08x%08x", rd(), rd());
    full_from = 0;
  }
  Entry* e = find(base);
  if (e && full_from < (int)e->tokens.size()) {
    // Replacing a branch: invalidate the old header before rewriting its full-layer records.
    unlink((base + ".g4kv").c_str());
    e->tokens.clear();
  }

  const double t0 = now_s();
  uint64_t bytes = 0;
  try {
    bytes = eng_.save_state(base, full_from);
  } catch (const std::exception& ex) {
    remove_entry_files(base);
    if (e) entries_.erase(entries_.begin() + (e - entries_.data()));
    log_info("prompt cache: save failed: %s", ex.what());
    return false;
  }
  if (!e) {
    entries_.push_back(Entry{base});
    e = &entries_.back();
  }
  KvFileHeader h{};
  e->ours = eng_.read_state_header(base, &h, &e->tokens);
  e->swa_lo = (int)h.swa_lo;
  refresh(*e);
  cur_ = base;
  replace_cur_ = false;
  if (o_.verbose)
    log_info("prompt cache: saved %d tokens (%s %.2f GB, entry %.2f GB) in %.2fs", eng_.pos(),
             full_from > 0 ? "wrote" : "new,", bytes / kGiB, e->bytes / kGiB, now_s() - t0);
  evict(base);
  return true;
}

void PromptCache::evict(const std::string& keep_base) {
  // Least recently used first; the state just written goes last (only if it alone is over budget).
  std::sort(entries_.begin(), entries_.end(), [&](const Entry& a, const Entry& b) {
    if ((a.base == keep_base) != (b.base == keep_base)) return b.base == keep_base;
    return a.used < b.used;
  });
  uint64_t total = disk_used();
  while (total > o_.max_bytes && !entries_.empty()) {
    const Entry& e = entries_.front();
    total -= e.bytes;
    if (o_.verbose)
      log_info("prompt cache: evicted %s (%.2f GB) to stay under %.2f GB", e.base.c_str(), e.bytes / kGiB,
               o_.max_bytes / kGiB);
    remove_entry_files(e.base);
    if (e.base == cur_) cur_.clear();
    entries_.erase(entries_.begin());
  }
}

}  // namespace g4
