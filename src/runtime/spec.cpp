#include "runtime/spec.h"

#include <algorithm>

#include "util/common.h"

namespace g4 {

namespace {

// Rank paths in order of measured frequency (prefix-closed: every prefix comes before its
// extensions). metal-g4 mtp-eval --k 7, lunelight q4k + Scotoma-2-31B-MTP, roleplay prompts with
// temp 1 / min-p 0.05 / DRY 0.8; greedy decoding gives nearly the same tree.
const std::vector<std::vector<int>> kTreePaths = {
    {0},    {0, 0},    {0, 0, 0}, {1},          {0, 0, 0, 0}, {0, 1},       {1, 0}, {0, 0, 1},
    {1, 0, 0}, {2},    {0, 1, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 1}, {0, 2}, {2, 0},
};
constexpr int kMaxNodes = 15;  // + root = 16 rows, the tensor-op matvec's tile

// Indices of the k largest values (descending).
void top_k(const float* l, int V, int k, int* out) {
  float best[4];
  for (int i = 0; i < k; ++i) best[i] = -INFINITY, out[i] = 0;
  for (int i = 0; i < V; ++i) {
    const float v = l[i];
    if (v <= best[k - 1]) continue;
    int j = k - 1;
    while (j > 0 && best[j - 1] < v) {
      best[j] = best[j - 1];
      out[j] = out[j - 1];
      --j;
    }
    best[j] = v;
    out[j] = i;
  }
}

}  // namespace

Decoder::Decoder(Engine& eng, Sampler& smp, int nodes) : eng_(eng), smp_(smp) {
  nodes_ = eng.has_drafter() ? std::clamp(nodes, 0, kMaxNodes) : 0;
  if (nodes_ == 0) return;
  // The first nodes_ paths, then sorted by depth (stable): parents before children, and a path's
  // node indices increase (Engine::accept_tree).
  std::vector<std::vector<int>> paths(kTreePaths.begin(), kTreePaths.begin() + nodes_);
  std::stable_sort(paths.begin(), paths.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
  shape_.push_back({-1, 0});
  for (const auto& p : paths) {
    int parent = 0;  // the node whose path is p without its last element
    if (p.size() > 1)
      for (size_t i = 0; i < paths.size(); ++i)
        if (paths[i].size() == p.size() - 1 && std::equal(paths[i].begin(), paths[i].end(), p.begin())) parent = (int)i + 1;
    G4_CHECK(p.size() == 1 || parent > 0, "draft tree is not prefix-closed");
    shape_.push_back({parent, p.back()});
  }
}

void Decoder::begin(const float* logits) {
  ctx_ = eng_.cached_tokens();
  base_ = (int)ctx_.size();
  queue_.clear();
  qi_ = 0;
  logits_ = logits;
  st_ = Stats();
}

int Decoder::sample(const float* logits, const std::vector<int>& ctx) {
  return smp_.sample(logits, ctx.data(), (int)ctx.size());
}

// Plain decode step: forward the pending token (unless logits are at hand), sample.
int Decoder::step_plain() {
  if (!logits_) logits_ = eng_.forward(&ctx_.back(), 1);
  const int id = sample(logits_, ctx_);
  logits_ = nullptr;
  ++st_.plain;
  return id;
}

int Decoder::next() {
  if (qi_ < queue_.size()) {
    ctx_.push_back(queue_[qi_++]);
    return ctx_.back();
  }
  // Speculate once the cache holds everything but the last returned token (the tree's root).
  const int n = (int)shape_.size();
  if (speculative() && !logits_ && eng_.pos() + n <= eng_.max_ctx() && eng_.pos() == (int)ctx_.size() - 1) {
    step_spec();
    ctx_.push_back(queue_[qi_++]);
    return ctx_.back();
  }
  ctx_.push_back(step_plain());
  return ctx_.back();
}

void Decoder::step_spec() {
  const int n = (int)shape_.size(), V = eng_.config().vocab;
  const double t0 = now_s();
  // ---- draft: one drafter pass per level; row = a node that has children ----
  std::vector<int> tok(n), row_of(n, -1);
  tok[0] = ctx_.back();
  std::vector<int> level = {0};  // nodes of the current depth
  while (!level.empty()) {
    std::vector<int> rows, src;
    for (int v : level) {
      bool has_child = false;
      for (int c = v + 1; c < n && !has_child; ++c) has_child = shape_[c].parent == v;
      if (!has_child) continue;
      rows.push_back(v);
      src.push_back(v == 0 ? -1 : row_of[shape_[v].parent]);
    }
    if (rows.empty()) break;
    std::vector<int> rt(rows.size());
    for (size_t r = 0; r < rows.size(); ++r) rt[r] = tok[rows[r]];
    const float* dl = eng_.draft(rt.data(), src.data(), (int)rows.size());
    std::vector<int> next_level;
    for (size_t r = 0; r < rows.size(); ++r) {
      const int v = rows[r];
      row_of[v] = (int)r;
      // Sampler context of node v: ctx_ (ends with the root) + the path below the root.
      sctx_ = ctx_;
      {
        std::vector<int> up;
        for (int u = v; u != 0; u = shape_[u].parent) up.push_back(tok[u]);
        sctx_.insert(sctx_.end(), up.rbegin(), up.rend());
      }
      int kmax = 0;
      for (int c = v + 1; c < n; ++c)
        if (shape_[c].parent == v) kmax = std::max(kmax, shape_[c].rank + 1);
      int best[4];
      top_k(smp_.adjusted_logits(dl + (size_t)r * V, sctx_.data(), (int)sctx_.size()), V, kmax, best);
      for (int c = v + 1; c < n; ++c)
        if (shape_[c].parent == v) {
          tok[c] = best[shape_[c].rank];
          next_level.push_back(c);
        }
    }
    level = std::move(next_level);
  }
  const double t1 = now_s();
  st_.draft_s += t1 - t0;

  // ---- verify + walk ----
  std::vector<int> parents(n);
  for (int i = 0; i < n; ++i) parents[i] = shape_[i].parent;
  const float* L = eng_.verify_tree(tok.data(), parents.data(), n);
  std::vector<int> path = {0};
  sctx_ = ctx_;
  int bonus;
  while (true) {
    const int v = path.back();
    bonus = sample(L + (size_t)v * V, sctx_);
    int child = -1;
    for (int c = v + 1; c < n && child < 0; ++c)
      if (shape_[c].parent == v && tok[c] == bonus) child = c;
    if (child < 0) break;
    path.push_back(child);
    sctx_.push_back(bonus);
  }
  eng_.accept_tree(path.data(), (int)path.size());
  queue_.clear();
  qi_ = 0;
  for (size_t j = 1; j < path.size(); ++j) queue_.push_back(tok[path[j]]);
  queue_.push_back(bonus);
  st_.verify_s += now_s() - t1;
  ++st_.steps;
  st_.spec_tokens += (int)queue_.size();
}

void Decoder::finish(bool keep_last) {
  if ((int)ctx_.size() == base_) return;  // nothing returned
  const int want = (int)ctx_.size() - (keep_last ? 0 : 1);
  if (eng_.pos() > want) eng_.rewind(want);  // accepted drafts never returned
  if (eng_.pos() < want) eng_.forward(&ctx_.back(), 1, false);
  queue_.clear();
  qi_ = 0;
  logits_ = nullptr;
}

}  // namespace g4
