// CPU sampler over the (unified-memory) logits buffer. Scratch is sized once at construction.
//
// Order: repetition / frequency / presence penalties and DRY (on logits) -> temperature -> top-k
// -> top-p -> min-p -> XTC -> draw. Tokens more than e^-20 less likely than the best one are
// dropped up front; only the candidates that can be kept get sorted (see sample()).
//
// DRY ("don't repeat yourself", p-e-w): if the text so far ends with a token sequence that already
// occurred earlier in the context, the token that followed it back then is penalised by
// multiplier * base^(match_length - allowed_length) once the match is at least allowed_length long.
// Matches never extend across a sequence breaker: a token whose text contains one of the breaker
// strings (default "\n", ":", "\"", "*"), or any special token. Breakers themselves are never
// penalised.
// XTC ("exclude top choices"): with probability xtc_probability, if two or more tokens have
// p >= xtc_threshold, all of them except the least likely one are removed. Tokens containing a
// newline and special tokens (EOS, turn markers) are never removed, so replies can still end.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <Accelerate/Accelerate.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "model/tokenizer.h"

namespace g4 {

struct SamplerOptions {
  float temperature = 1.0f;        // <= 0: greedy
  int top_k = 64;                  // 0 = off
  float top_p = 0.95f;             // 1 = off
  float min_p = 0.0f;              // keep tokens with p >= min_p * p_max; 0 = off
  float repetition_penalty = 1.0f; // CTRL-style: logit / rp if > 0 else * rp; 1 = off
  float frequency_penalty = 0.0f;  // OpenAI-style: logit -= count * fp
  float presence_penalty = 0.0f;   // logit -= pp if the token occurred
  int penalty_last_n = 64;         // context tokens the three penalties look at; -1 = all
  float dry_multiplier = 0.0f;     // 0 = DRY off (typical: 0.8)
  float dry_base = 1.75f;
  int dry_allowed_length = 2;
  int dry_penalty_last_n = -1;     // context tokens DRY searches; -1 = all, 0 = off
  std::vector<std::string> dry_sequence_breakers = {"\n", ":", "\"", "*"};
  float xtc_probability = 0.0f;    // 0 = XTC off (typical: 0.5)
  float xtc_threshold = 0.1f;
  int64_t seed = -1;               // < 0: random
};

class Sampler {
 public:
  // pieces[i]: text of token i; special[i]: control token (never penalised, always a DRY breaker).
  Sampler(std::vector<std::string> pieces, std::vector<uint8_t> special)
      : V_((int)pieces.size()), pieces_(std::move(pieces)), special_(std::move(special)),
        rng_(std::random_device{}()) {
    protect_.resize(V_);
    for (int i = 0; i < V_; ++i) protect_[i] = special_[i] || pieces_[i].find('\n') != std::string::npos;
    breaker_.resize(V_);
    buf_.resize(V_);
    xbuf_.resize(V_);
    ebuf_.resize(V_);
    count_.assign(V_, 0);
    dry_len_.assign(V_, 0);
    idx_.reserve(V_);
    cand_.resize(V_);
    probs_.reserve(V_);
  }
  static Sampler from_tokenizer(const Tokenizer& tok, int vocab) {
    std::vector<std::string> p(vocab);
    std::vector<uint8_t> s(vocab);
    for (int i = 0; i < vocab; ++i) p[i] = tok.piece(i), s[i] = tok.is_special(i);
    return Sampler(std::move(p), std::move(s));
  }

  void reset(const SamplerOptions& o) {
    o_ = o;
    rng_.seed(o.seed >= 0 ? (uint64_t)o.seed : std::random_device{}() ^ ((uint64_t)std::random_device{}() << 32));
    if (!breakers_set_ || o.dry_sequence_breakers != breakers_) {
      breakers_ = o.dry_sequence_breakers;
      breakers_set_ = true;
      for (int i = 0; i < V_; ++i) {
        bool b = special_[i];
        for (auto& s : breakers_) b = b || (!s.empty() && pieces_[i].find(s) != std::string::npos);
        breaker_[i] = b;
      }
    }
  }
  const SamplerOptions& options() const { return o_; }

  // Logits after penalties + DRY (the input itself when none are active). Exposed for tests.
  const float* adjusted_logits(const float* logits, const int* ctx, int n_ctx) {
    const bool pen = (o_.repetition_penalty != 1.0f || o_.frequency_penalty != 0.0f || o_.presence_penalty != 0.0f) &&
                     o_.penalty_last_n != 0;
    const bool dry = o_.dry_multiplier > 0.0f && o_.dry_penalty_last_n != 0;
    if ((!pen && !dry) || n_ctx == 0) return logits;
    memcpy(buf_.data(), logits, sizeof(float) * V_);
    if (pen) apply_penalties(ctx, n_ctx);
    if (dry) apply_dry(ctx, n_ctx);
    return buf_.data();
  }

  // `ctx`: the tokens so far (prompt + generated), used by penalties and DRY.
  //
  // Same result as sorting every candidate by logit and walking top-k -> top-p -> min-p, but only
  // the prefix that can be kept gets sorted: on real logits ~40K tokens survive the e^-20 cut, and
  // sorting them all cost 2.3 ms per token (top-k 0 + min-p, a common setting).
  int sample(const float* logits, const int* ctx, int n_ctx) {
    const float* l = adjusted_logits(logits, ctx, n_ctx);
    const float mx = max_of(l, V_);
    if (o_.temperature <= 0.0f) return (int)(std::find(l, l + V_, mx) - l);

    const float T = o_.temperature, thr = mx - 20.0f * T;
    const bool use_p = o_.top_p < 1.0f;
    const int k = o_.top_k;
    // Min-p keeps p >= min_p * p_max, i.e. logit >= mx + T ln(min_p): tokens below this bound (with
    // a margin; the exact test runs in the walk) can be skipped once top-p's normaliser is known.
    const float keep_thr = o_.min_p > 0.0f ? mx + T * std::log(o_.min_p) - 1e-3f * (T + 1.0f) : thr;
    auto prob = [&](int i) { return std::exp((l[i] - mx) / T); };
    double sum = 0;  // sum of the probabilities of all candidates (top-p's normaliser)
    idx_.clear();
    size_t m;  // idx_[0, m): candidates that can still be kept
    if (k > 0) {
      // Candidates = the k best of the e^-20 band. A narrower band gives the same k best whenever
      // it holds at least k tokens, so widen it step by step (one vectorised pass each).
      for (float w : {8.0f, 12.0f, 16.0f, 20.0f}) {
        const float band = std::max(thr, mx - w * T);
        idx_.clear();
        collect(l, band);
        if (idx_.size() >= (size_t)k || band <= thr) break;
      }
      if (idx_.size() > (size_t)k) {
        std::nth_element(idx_.begin(), idx_.begin() + k, idx_.end(), [&](int a, int b) { return l[a] > l[b]; });
        idx_.resize(k);
      }
      if (use_p)
        for (int i : idx_) sum += prob(i);
      m = (size_t)(std::partition(idx_.begin(), idx_.end(), [&](int i) { return l[i] >= keep_thr; }) - idx_.begin());
    } else if (use_p) {
      collect(l, thr);
      const size_t n = idx_.size();
      exp_all(l, mx, T, n);
      double band[4] = {};  // mass within 4, 8, 12, 16 T of the best logit (xbuf_ = (l - mx) / T)
      for (size_t j = 0; j < n; ++j) {
        const double e = ebuf_[j];
        const float x = xbuf_[j];
        sum += e;
        band[0] += x >= -4.0f ? e : 0.0, band[1] += x >= -8.0f ? e : 0.0;
        band[2] += x >= -12.0f ? e : 0.0, band[3] += x >= -16.0f ? e : 0.0;
      }
      // Logit order is a prefix order, so if a band already holds top-p of the mass (with a margin
      // for rounding) the walk ends inside it and nothing below it needs sorting.
      float lo = -INFINITY;
      for (int b = 0; b < 4; ++b)
        if (band[b] >= (o_.top_p + 1e-4) * sum) {
          lo = -4.0f * (b + 1);
          break;
        }
      m = 0;
      for (size_t j = 0; j < n; ++j)
        if (xbuf_[j] >= lo && l[idx_[j]] >= keep_thr) idx_[m++] = idx_[j];
    } else {
      collect(l, std::max(thr, keep_thr));
      m = idx_.size();
    }

    // Walk the candidates in logit order (sorting lazily) until min-p or top-p stops.
    sorted_ = 0;
    probs_.clear();
    const bool truncates = use_p || o_.min_p > 0.0f || o_.xtc_probability > 0.0f;
    double cum = 0, tot = 0;
    size_t keep = 0;
    if (!truncates) {  // plain temperature (+ top-k): every candidate, in any order
      exp_all(l, mx, T, m);
      probs_.assign(ebuf_.begin(), ebuf_.begin() + m);
      for (double p : probs_) tot += p;
      keep = m;
    }
    for (size_t i = 0; i < m && truncates; ++i) {
      sort_prefix(l, i + 1, m);
      const double p = prob(idx_[i]);
      if (o_.min_p > 0.0f && i > 0 && p < o_.min_p * probs_[0]) break;
      probs_.push_back(p);
      tot += p;
      keep = i + 1;
      if (use_p && (cum += p / sum) >= o_.top_p) break;
    }

    size_t first = 0;  // XTC: candidates [0, first) are excluded unless protected
    if (o_.xtc_probability > 0.0f && keep > 1 &&
        std::uniform_real_distribution<float>(0, 1)(rng_) < o_.xtc_probability) {
      size_t above = 0;
      while (above < keep && probs_[above] / tot >= o_.xtc_threshold) ++above;
      if (above >= 2) {
        first = above - 1;
        for (size_t i = 0; i < first; ++i)
          if (!protect_[idx_[i]]) tot -= probs_[i];
      }
    }
    double r = std::uniform_real_distribution<double>(0, tot)(rng_);
    int last = -1;
    for (size_t i = 0; i < keep; ++i) {
      if (i < first && !protect_[idx_[i]]) continue;
      last = idx_[i];
      if ((r -= probs_[i]) <= 0) return last;
    }
    return last;
  }

 private:
  static float max_of(const float* l, int n) {
#if defined(__ARM_NEON)
    float32x4_t a = vdupq_n_f32(-INFINITY), b = a, c = a, d = a;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
      a = vmaxq_f32(a, vld1q_f32(l + i)), b = vmaxq_f32(b, vld1q_f32(l + i + 4));
      c = vmaxq_f32(c, vld1q_f32(l + i + 8)), d = vmaxq_f32(d, vld1q_f32(l + i + 12));
    }
    float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
    for (; i < n; ++i) mx = std::max(mx, l[i]);
    return mx;
#else
    return *std::max_element(l, l + n);
#endif
  }
  // Set idx_ to every token with logit >= t: 16 at a time, branch-free compaction into cand_
  // inside chunks with a hit (~16% of the vocab is within e^-20 of the best token).
  void collect(const float* l, float t) {
    int* c = cand_.data();
    size_t n = 0;
    int i = 0;
#if defined(__ARM_NEON)
    const float32x4_t tv = vdupq_n_f32(t);
    for (; i + 16 <= V_; i += 16) {
      const uint32x4_t h = vorrq_u32(vorrq_u32(vcgeq_f32(vld1q_f32(l + i), tv), vcgeq_f32(vld1q_f32(l + i + 4), tv)),
                                     vorrq_u32(vcgeq_f32(vld1q_f32(l + i + 8), tv), vcgeq_f32(vld1q_f32(l + i + 12), tv)));
      if (vmaxvq_u32(h) == 0) continue;
      for (int j = i; j < i + 16; ++j) c[n] = j, n += l[j] >= t;
    }
#endif
    for (; i < V_; ++i) c[n] = i, n += l[i] >= t;
    idx_.assign(c, c + n);
  }
  // ebuf_[j] = exp((l[idx_[j]] - mx) / T) for j < n, vectorised (vForce; within an ulp or so of
  // std::exp, used for top-p's normaliser and plain temperature sampling only).
  void exp_all(const float* l, float mx, float T, size_t n) {
    for (size_t j = 0; j < n; ++j) xbuf_[j] = (l[idx_[j]] - mx) / T;
    const int ni = (int)n;
    vvexpf(ebuf_.data(), xbuf_.data(), &ni);
  }
  // Make idx_[0, need) the `need` best of idx_[0, m) in descending logit order, sorting a growing
  // block at a time (64, then 4x the sorted length) so a long walk stays O(m log m).
  void sort_prefix(const float* l, size_t need, size_t m) {
    if (need <= sorted_) return;
    auto by_logit = [&](int a, int b) { return l[a] > l[b]; };
    const size_t e = std::min(m, std::max({need, sorted_ * 4, (size_t)64}));
    if (e < m) std::nth_element(idx_.begin() + sorted_, idx_.begin() + e, idx_.begin() + m, by_logit);
    std::sort(idx_.begin() + sorted_, idx_.begin() + e, by_logit);
    sorted_ = e;
  }

  void apply_penalties(const int* ctx, int n_ctx) {
    const int from = o_.penalty_last_n < 0 ? 0 : std::max(0, n_ctx - o_.penalty_last_n);
    touched_.clear();
    for (int i = from; i < n_ctx; ++i) {
      const int id = ctx[i];
      if (id < 0 || id >= V_ || special_[id]) continue;
      if (count_[id]++ == 0) touched_.push_back(id);
    }
    for (int id : touched_) {
      float& v = buf_[id];
      if (o_.repetition_penalty != 1.0f) v = v > 0 ? v / o_.repetition_penalty : v * o_.repetition_penalty;
      v -= count_[id] * o_.frequency_penalty + o_.presence_penalty;
      count_[id] = 0;
    }
  }

  void apply_dry(const int* ctx, int n_ctx) {
    constexpr int kMaxMatch = 64;  // longer matches are penalised as 64 (already prohibitive)
    const int from = o_.dry_penalty_last_n < 0 ? 0 : std::max(0, n_ctx - o_.dry_penalty_last_n);
    const int lastp = n_ctx - 1;
    auto brk = [&](int id) { return id < 0 || id >= V_ || breaker_[id]; };
    if (lastp < from + 1 || brk(ctx[lastp])) return;
    touched_.clear();
    for (int i = lastp - 1; i >= from; --i) {  // earlier occurrences of the last token
      if (ctx[i] != ctx[lastp]) continue;
      const int next = ctx[i + 1];  // what followed it back then
      if (brk(next)) continue;
      int len = 1;
      while (len < kMaxMatch && i - len >= from && ctx[i - len] == ctx[lastp - len] && !brk(ctx[lastp - len])) ++len;
      if (dry_len_[next] == 0) touched_.push_back(next);
      dry_len_[next] = std::max(dry_len_[next], len);
    }
    for (int id : touched_) {
      if (dry_len_[id] >= o_.dry_allowed_length)
        buf_[id] -= o_.dry_multiplier * std::pow(o_.dry_base, (float)(dry_len_[id] - o_.dry_allowed_length));
      dry_len_[id] = 0;
    }
  }

  int V_;
  SamplerOptions o_;
  std::vector<std::string> pieces_;
  std::vector<uint8_t> special_, protect_, breaker_;
  std::vector<std::string> breakers_;
  bool breakers_set_ = false;
  std::mt19937_64 rng_;
  std::vector<float> buf_, xbuf_, ebuf_;
  std::vector<int> count_, dry_len_, touched_, idx_, cand_;
  size_t sorted_ = 0;  // idx_[0, sorted_) is in final order
  std::vector<double> probs_;
};

}  // namespace g4
