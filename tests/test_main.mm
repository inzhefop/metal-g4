// Unit tests: quantizer round-trips and GPU kernels vs CPU references on synthetic data.
// Run: ./build/metal-g4-tests [filter]
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <sstream>
#include <unordered_set>
#include <string>
#include <vector>

#include "kernels/shared.h"
#include "model/quant.h"
#include "model/vision.h"
#include "runtime/engine.h"
#include "runtime/kv_rope.h"
#include "runtime/metal.h"
#include "runtime/sampler.h"
#include "util/common.h"
#include "util/json.h"
#include "vision/image.h"

using namespace g4;

static int g_fail = 0;
#define EXPECT(cond, ...)                                  \
  do {                                                     \
    if (!(cond)) {                                         \
      fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); \
      fprintf(stderr, __VA_ARGS__);                        \
      fprintf(stderr, "\n");                               \
      ++g_fail;                                            \
    }                                                      \
  } while (0)

static std::vector<float> randn(size_t n, uint64_t seed, float sd = 0.02f) {
  std::mt19937_64 r(seed);
  std::normal_distribution<float> d(0, sd);
  std::vector<float> v(n);
  for (auto& x : v) x = d(r);
  return v;
}

struct QMat {
  QuantSpec sp;
  int rows, cols;
  std::vector<uint8_t> q;
  std::vector<uint16_t> s, b;
  std::vector<float> deq;  // CPU dequantized reference
};

static QMat make_qmat(const std::vector<float>& w, int rows, int cols, QuantSpec sp) {
  QMat m{sp, rows, cols};
  m.q.resize(sp.q_bytes(rows, cols));
  m.s.resize(sp.s_bytes(rows, cols) / 2);
  m.b.resize(std::max<uint64_t>(sp.b_bytes(rows, cols) / 2, 1));
  quantize_rows(w.data(), rows, cols, sp, m.q.data(), m.s.data(), m.b.data());
  m.deq.resize((size_t)rows * cols);
  for (int r = 0; r < rows; ++r)
    dequantize_row(m.q.data() + (size_t)r * cols * sp.bits / 8, m.s.data() + (size_t)r * (sp.s_bytes(1, cols) / 2),
                   m.b.data() + (size_t)r * (sp.b_bytes(1, cols) / 2), cols, sp, m.deq.data() + (size_t)r * cols);
  return m;
}

static void test_json() {
  Json j = Json::parse(R"({"a":[1,2.5,"xé"],"b":{"c":true,"d":null}})");
  EXPECT(j["a"][1].num() == 2.5, "num");
  EXPECT(j["a"][2].str() == "x\xc3\xa9", "utf8 escape");
  EXPECT(j["b"]["c"].boolean(), "bool");
  EXPECT(Json::parse(j.dump()).dump() == j.dump(), "roundtrip");
}

// Tiny vocab: 0..7 = "a".."h", 8 = "\n", 9 = "*", 10 = <eos> (special).
static Sampler tiny_sampler() {
  std::vector<std::string> p = {"a", "b", "c", "d", "e", "f", "g", "h", "\n", "*", "<eos>"};
  std::vector<uint8_t> s(p.size(), 0);
  s[10] = 1;
  return Sampler(p, s);
}

static void test_sampler() {
  const int V = 11;
  std::vector<float> zero(V, 0.0f);
  {  // DRY: "a b c d x x a b c" -> continuing with "d" repeats a 3-token match
    Sampler s = tiny_sampler();
    SamplerOptions o;
    o.dry_multiplier = 0.8f;
    o.dry_base = 2.0f;
    o.dry_allowed_length = 2;
    s.reset(o);
    std::vector<int> ctx = {0, 1, 2, 3, 7, 7, 0, 1, 2};
    const float* l = s.adjusted_logits(zero.data(), ctx.data(), (int)ctx.size());
    EXPECT(std::fabs(l[3] + 0.8f * 2.0f) < 1e-6f, "dry: d penalised by 0.8*2^(3-2), got %f", l[3]);
    for (int t : {0, 1, 2, 4, 7}) EXPECT(l[t] == 0.0f, "dry: token %d untouched, got %f", t, l[t]);
    // A breaker inside the earlier occurrence cuts the match: "a * c d x c" -> only "c" matches (len 1 < 2).
    std::vector<int> ctx2 = {0, 9, 2, 3, 7, 2};
    l = s.adjusted_logits(zero.data(), ctx2.data(), (int)ctx2.size());
    EXPECT(l[3] == 0.0f, "dry: match of length 1 is allowed, got %f", l[3]);
    std::vector<int> ctx3 = {1, 9, 2, 3, 7, 9, 2};  // "b * c d x * c": the * before c is a breaker
    l = s.adjusted_logits(zero.data(), ctx3.data(), (int)ctx3.size());
    EXPECT(l[3] == 0.0f, "dry: match must not cross a breaker, got %f", l[3]);
    std::vector<int> ctx4 = {0, 1, 8, 7, 0, 1};  // "a b \n x a b": the next token "\n" is a breaker
    l = s.adjusted_logits(zero.data(), ctx4.data(), (int)ctx4.size());
    EXPECT(l[8] == 0.0f, "dry: breakers are never penalised, got %f", l[8]);
  }
  {  // XTC with probability 1: p = [.5 .3 .15 .05] -> a and b (>= 0.1, not the last above) removed
    Sampler s = tiny_sampler();
    SamplerOptions o;
    o.top_k = 0;
    o.top_p = 1;
    o.xtc_probability = 1;
    o.xtc_threshold = 0.1f;
    o.seed = 1;
    s.reset(o);
    std::vector<float> lg(V, -1e4f);
    lg[0] = std::log(0.5f), lg[1] = std::log(0.3f), lg[2] = std::log(0.15f), lg[3] = std::log(0.05f);
    int hist[V] = {};
    for (int i = 0; i < 4000; ++i) ++hist[s.sample(lg.data(), nullptr, 0)];
    EXPECT(hist[0] == 0 && hist[1] == 0, "xtc: top choices removed (%d, %d)", hist[0], hist[1]);
    EXPECT(std::fabs(hist[2] / 4000.0 - 0.75) < 0.03, "xtc: c drawn with p 0.75, got %.3f", hist[2] / 4000.0);
    // A protected top choice (newline / EOS) stays.
    std::vector<float> lg2(V, -1e4f);
    lg2[10] = std::log(0.5f), lg2[1] = std::log(0.3f), lg2[2] = std::log(0.2f);
    int eos = 0, b = 0;
    for (int i = 0; i < 4000; ++i) {
      int t = s.sample(lg2.data(), nullptr, 0);
      eos += t == 10, b += t == 1;
    }
    EXPECT(eos > 1500 && b == 0, "xtc: eos kept (%d), b removed (%d)", eos, b);
  }
  {  // min-p and top-k
    Sampler s = tiny_sampler();
    SamplerOptions o;
    o.top_k = 0;
    o.top_p = 1;
    o.min_p = 0.5f;
    s.reset(o);
    std::vector<float> lg(V, -1e4f);
    lg[0] = std::log(0.5f), lg[1] = std::log(0.3f), lg[2] = std::log(0.2f);  // min-p keeps p >= 0.25
    for (int i = 0; i < 2000; ++i) {
      int t = s.sample(lg.data(), nullptr, 0);
      EXPECT(t == 0 || t == 1, "min_p: drew %d", t);
      if (t != 0 && t != 1) break;
    }
  }
}

// The sampler before the lazy-sorting rewrite (sort every candidate, then walk). sample() must draw
// the same tokens for the same seed whenever it truncates (top-p, min-p or XTC active).
static int ref_sample(const float* l, int V, const SamplerOptions& o, std::mt19937_64& rng,
                      const std::vector<uint8_t>& protect) {
  if (o.temperature <= 0.0f) return (int)(std::max_element(l, l + V) - l);
  const float mx = *std::max_element(l, l + V);
  const float T = o.temperature, thr = mx - 20.0f * T;
  std::vector<int> idx;
  for (int i = 0; i < V; ++i)
    if (l[i] >= thr) idx.push_back(i);
  auto by_logit = [&](int a, int b) { return l[a] > l[b]; };
  size_t n = idx.size();
  if (o.top_k > 0 && n > (size_t)o.top_k) {
    std::nth_element(idx.begin(), idx.begin() + o.top_k, idx.end(), by_logit);
    n = (size_t)o.top_k;
  }
  std::sort(idx.begin(), idx.begin() + n, by_logit);
  std::vector<double> probs(n);
  double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += probs[i] = std::exp((l[idx[i]] - mx) / T);
  size_t keep = n;
  if (o.top_p < 1.0f) {
    double cum = 0;
    for (size_t i = 0; i < n; ++i)
      if ((cum += probs[i] / sum) >= o.top_p) {
        keep = i + 1;
        break;
      }
  }
  if (o.min_p > 0.0f) {
    const double lim = o.min_p * probs[0];
    size_t k = 1;
    while (k < keep && probs[k] >= lim) ++k;
    keep = k;
  }
  double tot = 0;
  for (size_t i = 0; i < keep; ++i) tot += probs[i];
  size_t first = 0;
  if (o.xtc_probability > 0.0f && keep > 1 && std::uniform_real_distribution<float>(0, 1)(rng) < o.xtc_probability) {
    size_t above = 0;
    while (above < keep && probs[above] / tot >= o.xtc_threshold) ++above;
    if (above >= 2) {
      first = above - 1;
      for (size_t i = 0; i < first; ++i)
        if (!protect[idx[i]]) tot -= probs[i];
    }
  }
  double r = std::uniform_real_distribution<double>(0, tot)(rng);
  int last = -1;
  for (size_t i = 0; i < keep; ++i) {
    if (i < first && !protect[idx[i]]) continue;
    last = idx[i];
    if ((r -= probs[i]) <= 0) return last;
  }
  return last;
}

static void test_sampler_equivalence() {
  const int V = 65536;
  std::vector<std::string> pieces(V, "a");
  std::vector<uint8_t> special(V, 0), protect(V, 0);
  for (int i = 0; i < V; i += 97) pieces[i] = "\n", protect[i] = 1;
  Sampler s(pieces, special);
  std::vector<SamplerOptions> cfgs;
  auto add = [&](int k, float p, float mp, float temp, float xtc) {
    SamplerOptions o;
    o.top_k = k, o.top_p = p, o.min_p = mp, o.temperature = temp, o.xtc_probability = xtc, o.seed = 1234;
    cfgs.push_back(o);
  };
  add(64, 0.95f, 0, 1, 0);      // defaults
  add(0, 1, 0.05f, 1, 0);       // min-p only
  add(0, 0.9f, 0, 1, 0);        // top-p only, long walk
  add(0, 0.999f, 0, 1.5f, 0);
  add(40, 1, 0.02f, 0.8f, 0);
  add(0, 0.95f, 0.1f, 1.2f, 0);
  add(0, 1, 0.02f, 1, 0.5f);    // min-p + XTC
  add(0, 1, 0, 1, 1.0f);        // XTC alone (sorts everything)
  add(10, 1, 0, 1, 0.5f);
  add(0, 1, 0, 0, 0);           // greedy
  int checked = 0;
  for (int dist = 0; dist < 4; ++dist) {
    std::vector<float> lg = randn(V, 100 + dist, dist == 0 ? 1.0f : dist == 1 ? 3.0f : dist == 2 ? 0.3f : 6.0f);
    if (dist == 2) lg[777] = 12.0f;  // one dominant token over a flat tail
    {  // no exact ties: their order (and so the draw) is arbitrary in both versions
      std::unordered_set<float> seen;
      for (float& v : lg)
        while (!seen.insert(v).second) v = std::nextafter(v, 100.0f);
    }
    for (size_t c = 0; c < cfgs.size(); ++c) {
      s.reset(cfgs[c]);
      std::mt19937_64 rng((uint64_t)cfgs[c].seed);
      for (int d = 0; d < 300; ++d) {
        const int a = s.sample(lg.data(), nullptr, 0), b = ref_sample(lg.data(), V, cfgs[c], rng, protect);
        ++checked;
        if (a != b) {
          EXPECT(false, "sampler: cfg %zu dist %d draw %d: %d vs reference %d", c, dist, d, a, b);
          return;
        }
      }
    }
  }
  printf("  sampler: %d draws identical to the reference\n", checked);
}

// Context shifting: K written by qkv_prep at position p, re-rotated on the CPU by -n, must equal
// K written at position p - n (up to one quantisation step).
static void test_kv_rope(Gpu& gpu) {
  const int D = 256, cap = 65536;
  for (bool q8 : {true, false}) {
    for (auto [p, n] : {std::pair{1500, 700}, std::pair{40000, 29000}, std::pair{1023, 1}}) {
      std::vector<float> k = randn(D, 7 + p, 1.0f), w(D, 1.0f);
      const int stride = 2 * D;  // one token row: K head then V head (n_heads = 0)
      id<MTLBuffer> bq = gpu.alloc("t_qkv", stride * 4), bw = gpu.alloc("t_w", D * 4);
      const size_t elt = q8 ? 1 : 2;
      id<MTLBuffer> kd = gpu.alloc("t_kd", (size_t)cap * D * elt), ks = gpu.alloc("t_ks", (size_t)cap * (D / 32) * 2);
      id<MTLBuffer> vd = gpu.alloc("t_vd", (size_t)cap * D * elt), vs = gpu.alloc("t_vs", (size_t)cap * (D / 32) * 2);
      memcpy(bw.contents, w.data(), D * 4);
      for (int pos : {p, p - n}) {
        memcpy(bq.contents, k.data(), D * 4);
        memcpy((float*)bq.contents + D, k.data(), D * 4);
        AttnParams ap{};
        ap.T = 1, ap.pos0 = (uint32_t)pos, ap.n_heads = 0, ap.kv_heads = 1, ap.head_dim = D, ap.cap = cap;
        ap.ring = 1, ap.derive_k = 0, ap.rope_pairs = D / 2, ap.rope_theta = 10000.0f, ap.eps = 1e-6f;
        ap.qkv_stride = stride;
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:gpu.pipeline(q8 ? "qkv_prep_q8_hd256" : "qkv_prep_f16_hd256")];
        [e setBuffer:bq offset:0 atIndex:0];
        [e setBuffer:bw offset:0 atIndex:1];
        [e setBuffer:bw offset:0 atIndex:2];
        [e setBuffer:kd offset:0 atIndex:4];
        [e setBuffer:ks offset:0 atIndex:5];
        [e setBuffer:vd offset:0 atIndex:6];
        [e setBuffer:vs offset:0 atIndex:7];
        [e setBytes:&ap length:sizeof ap atIndex:8];
        TreeInfo tri{};
        [e setBytes:&tri length:sizeof tri atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }
      std::vector<float> cs(D / 2), sn(D / 2), tmp(D);
      rope_shift_table(D, 10000.0f, n, cs.data(), sn.data());
      auto deq = [&](int pos, std::vector<float>& out) {
        out.resize(D);
        const size_t slot = (size_t)pos % cap;
        for (int e = 0; e < D; ++e)
          out[e] = q8 ? (float)((_Float16*)ks.contents)[slot * (D / 32) + e / 32] * ((int8_t*)kd.contents)[slot * D + e]
                      : (float)((_Float16*)kd.contents)[slot * D + e];
      };
      const size_t sp = (size_t)p % cap;
      if (q8)
        rerotate_q8((int8_t*)kd.contents + sp * D, (_Float16*)ks.contents + sp * (D / 32), D, cs.data(), sn.data(),
                    tmp.data());
      else
        rerotate_f16((_Float16*)kd.contents + sp * D, D, cs.data(), sn.data(), tmp.data());
      std::vector<float> a, b;
      deq(p, a);
      deq(p - n, b);
      double err = 0, mx = 0;
      for (int e = 0; e < D; ++e) err = std::max(err, (double)std::fabs(a[e] - b[e])), mx = std::max(mx, (double)std::fabs(b[e]));
      // q8: two quantisations (store + requantise) of ~absmax/254 each; f16: rounding only.
      const double tol = q8 ? 2.5 * mx / 127 : 4e-3 * mx;
      EXPECT(err <= tol, "kv_rope %s p=%d n=%d: max err %.4g (max %.3g, tol %.3g)", q8 ? "q8" : "f16", p, n, err, mx, tol);
    }
  }
}

// The weighted least-squares scale search never does worse than the min/max search on the
// objective it minimises (its candidate set includes the old one).
static void test_quant_search() {
  const int rows = 64, cols = 512;
  std::vector<float> w = randn((size_t)rows * cols, 11, 1.0f), imp(cols);
  std::mt19937 rng(5);
  std::lognormal_distribution<float> ln(0.0f, 2.0f);  // heavy-tailed channel importance, like Gemma's
  for (auto& v : imp) v = ln(rng);
  QuantSpec sp{4, 64, false};
  auto werr = [&](bool search, const float* cw) {
    std::vector<uint8_t> q(sp.q_bytes(rows, cols));
    std::vector<uint16_t> sc(sp.s_bytes(rows, cols) / 2), bi(sp.b_bytes(rows, cols) / 2);
    quantize_rows(w.data(), rows, cols, sp, q.data(), sc.data(), bi.data(), cw, search);
    std::vector<float> out(cols);
    double e = 0;
    for (int r = 0; r < rows; ++r) {
      dequantize_row(q.data() + (size_t)r * cols / 2, sc.data() + (size_t)r * (cols / 64), bi.data() + (size_t)r * (cols / 64),
                     cols, sp, out.data());
      for (int k = 0; k < cols; ++k) {
        const double d = out[k] - w[(size_t)r * cols + k];
        e += (cw ? cw[k] : 1.0) * d * d;
      }
    }
    return e;
  };
  const double legacy = werr(false, nullptr), lsq = werr(true, nullptr);
  {  // q4k (same 4.5 bits/weight) under the importance-weighted objective
    QuantSpec kq{4, 256, false};
    std::vector<uint8_t> q(kq.q_bytes(rows, cols));
    std::vector<uint16_t> sc(kq.s_bytes(rows, cols) / 2), bi(kq.b_bytes(rows, cols) / 2);
    quantize_rows(w.data(), rows, cols, kq, q.data(), sc.data(), bi.data(), imp.data(), true);
    std::vector<float> out(cols);
    double e = 0;
    for (int r = 0; r < rows; ++r) {
      dequantize_row(q.data() + (size_t)r * cols / 2, sc.data() + (size_t)r * (kq.s_bytes(1, cols) / 2),
                     bi.data() + (size_t)r * (kq.b_bytes(1, cols) / 2), cols, kq, out.data());
      for (int k = 0; k < cols; ++k) {
        const double d = out[k] - w[(size_t)r * cols + k];
        e += imp[k] * d * d;
      }
    }
    const double ref_w = werr(true, imp.data());
    EXPECT(e < ref_w, "q4k not better than q4a_g64 on the weighted objective: %g vs %g", e, ref_w);
    printf("  q4k: importance-weighted err %.4f relative to q4a_g64 (same objective)\n", e / ref_w);
  }
  const double legacy_w = werr(false, imp.data()), lsq_w = werr(true, imp.data());
  EXPECT(lsq <= legacy * 1.0001, "lsq search worse than min/max: %g vs %g", lsq, legacy);
  EXPECT(lsq_w <= legacy_w * 1.0001, "weighted search worse than min/max: %g vs %g", lsq_w, legacy_w);
  printf("  quant search: unweighted err %.4f -> %.4f, importance-weighted err %.4f -> %.4f (relative to min/max)\n",
         1.0, lsq / legacy, 1.0, lsq_w / legacy_w);
}

static void test_quant_cpu() {
  const int rows = 64, cols = 512;
  auto w = randn(rows * cols, 1);
  struct Case {
    QuantSpec sp;
    double max_rel;
  } cases[] = {{{4, 64, false}, 0.12}, {{4, 32, true}, 0.14}, {{5, 64, false}, 0.06},
               {{6, 64, false}, 0.03}, {{8, 64, false}, 0.008}, {{8, 128, false}, 0.01}};
  for (auto& c : cases) {
    QMat m = make_qmat(w, rows, cols, c.sp);
    double e = 0, r = 0;
    for (size_t i = 0; i < w.size(); ++i) e += (m.deq[i] - w[i]) * (m.deq[i] - w[i]), r += w[i] * w[i];
    double rel = std::sqrt(e / r);
    EXPECT(rel < c.max_rel, "%s rel-rmse %.4f >= %.4f", c.sp.str().c_str(), rel, c.max_rel);
  }
  // QAT grid: values exactly s*(q-8) stored in bf16 must be detected and round-trip exactly.
  std::vector<float> g(rows * cols);
  std::mt19937 rr(7);
  for (int gi = 0; gi < rows * cols / 32; ++gi) {
    float s = 0.001f + 0.0001f * (gi % 17);
    for (int j = 0; j < 32; ++j) g[gi * 32 + j] = bf16_to_f32(f32_to_bf16(s * ((int)(rr() % 16) - 8)));
  }
  EXPECT(detect_sym_grid(g.data(), rows, cols, 4, 32), "QAT grid not detected");
  EXPECT(!detect_sym_grid(w.data(), rows, cols, 4, 32), "random weights detected as QAT grid");
  QMat m = make_qmat(g, rows, cols, {4, 32, true});
  double e = 0, r = 0;
  for (size_t i = 0; i < g.size(); ++i) e += (m.deq[i] - g[i]) * (m.deq[i] - g[i]), r += g[i] * g[i];
  EXPECT(std::sqrt(e / r) < 5e-3, "QAT grid round-trip rel-rmse %.5f", std::sqrt(e / r));
}

static void test_gpu_matmul(Gpu& gpu) {
  QuantSpec specs[] = {{4, 32, true}, {4, 64, false}, {5, 64, false}, {6, 64, false}, {8, 64, false}, {4, 128, false},
                       {4, 256, false}};
  const int N = 256, K = 1024;
  for (auto sp : specs) {
    auto w = randn((size_t)2 * N * K, 11);
    QMat m = make_qmat(w, 2 * N, K, sp);  // 2N rows so the GeGLU variant can be tested too
    std::string tag = sp.kq() ? std::string("q4k") : strf("q%d%c_g%d", sp.bits, sp.sym ? 's' : 'a', sp.group);
    id<MTLBuffer> bq = gpu.alloc("q", m.q.size()), bs = gpu.alloc("s", m.s.size() * 2),
                  bb = gpu.alloc("b", m.b.size() * 2);
    memcpy(bq.contents, m.q.data(), m.q.size());
    memcpy(bs.contents, m.s.data(), m.s.size() * 2);
    memcpy(bb.contents, m.b.data(), m.b.size() * 2);
    const int T = 40, Tp = 64;
    auto xv = randn((size_t)Tp * K, 5, 1.0f);
    id<MTLBuffer> bx = gpu.alloc("x", xv.size() * 4), by = gpu.alloc("y", (size_t)Tp * 2 * N * 4);
    memcpy(bx.contents, xv.data(), xv.size() * 4);

    auto run = [&](const std::string& kname, int n_out, int t, bool mm) {
      QmvParams p{(uint32_t)n_out, (uint32_t)K, (uint32_t)t, (uint32_t)K, (uint32_t)(2 * N), 30.0f};
      id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:gpu.pipeline(kname)];
      [e setBuffer:bq offset:0 atIndex:0];
      [e setBuffer:bs offset:0 atIndex:1];
      [e setBuffer:bb offset:0 atIndex:2];
      [e setBuffer:bx offset:0 atIndex:3];
      [e setBuffer:by offset:0 atIndex:4];
      [e setBytes:&p length:sizeof p atIndex:5];
      if (mm)
        [e dispatchThreadgroups:MTLSizeMake(n_out / 64, (t + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      else
        [e dispatchThreadgroups:MTLSizeMake((n_out + 15) / 16, t, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    };
    auto ref = [&](int t, int n) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += (double)m.deq[(size_t)n * K + k] * xv[(size_t)t * K + k];
      return acc;
    };
    auto check = [&](const char* what, int t_count, int n_out, std::function<double(int, int)> f, double rtol = 1e-4) {
      const float* y = (const float*)by.contents;
      double max_err = 0, max_ref = 0;
      for (int t = 0; t < t_count; ++t)
        for (int n = 0; n < n_out; ++n) {
          double r = f(t, n);
          max_err = std::max(max_err, std::fabs(y[(size_t)t * 2 * N + n] - r));
          max_ref = std::max(max_ref, std::fabs(r));
        }
      EXPECT(max_err <= rtol * std::max(1.0, max_ref) + 1e-4, "%s %s: max err %.3g (max |ref| %.3g)", what,
             tag.c_str(), max_err, max_ref);
    };

    run("qmv_" + tag, 2 * N, 3, false);
    check("qmv", 3, 2 * N, ref);
    {  // K-split variant: 4 rows per threadgroup
      QmvParams p{(uint32_t)(2 * N), (uint32_t)K, 2, (uint32_t)K, (uint32_t)(2 * N), 30.0f};
      id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:gpu.pipeline("qmv_ks_" + tag)];
      [e setBuffer:bq offset:0 atIndex:0];
      [e setBuffer:bs offset:0 atIndex:1];
      [e setBuffer:bb offset:0 atIndex:2];
      [e setBuffer:bx offset:0 atIndex:3];
      [e setBuffer:by offset:0 atIndex:4];
      [e setBytes:&p length:sizeof p atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(2 * N / 4, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
    check("qmv_ks", 2, 2 * N, ref);
    run("qmv_geglu_" + tag, N, 2, false);
    check("qmv_geglu", 2, N, [&](int t, int n) {
      double g = ref(t, n), u = ref(t, n + N);
      return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    });
    run("qmv_softcap_" + tag, 2 * N, 1, false);
    check("qmv_softcap", 1, 2 * N, [&](int t, int n) { return 30.0 * std::tanh(ref(t, n) / 30.0); });
    {  // decode variants: one row per threadgroup, 8 simdgroups split K (T = 1)
      auto run1 = [&](const std::string& kname, int n_out) {
        QmvParams p{(uint32_t)n_out, (uint32_t)K, 1, (uint32_t)K, (uint32_t)(2 * N), 30.0f};
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:gpu.pipeline(kname)];
        [e setBuffer:bq offset:0 atIndex:0];
        [e setBuffer:bs offset:0 atIndex:1];
        [e setBuffer:bb offset:0 atIndex:2];
        [e setBuffer:bx offset:0 atIndex:3];
        [e setBuffer:by offset:0 atIndex:4];
        [e setBytes:&p length:sizeof p atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      };
      run1("qmv1_" + tag, 2 * N);
      check("qmv1", 1, 2 * N, ref);
      run1("qmv1_geglu_" + tag, N);
      check("qmv1_geglu", 1, N, [&](int t, int n) {
        double g = ref(t, n), u = ref(t, n + N);
        return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
      });
    }
    run("qmm_" + tag, 2 * N, T, true);
    check("qmm", T, 2 * N, ref);
    // bf16 activations (128 padded rows) for the tensor-op GEMM; reference uses the same rounding.
    std::vector<float> xb((size_t)128 * K, 0.0f);
    id<MTLBuffer> bx16 = gpu.alloc("x16", xb.size() * 2), by2 = gpu.alloc("y2", (size_t)128 * 2 * N * 4);
    for (size_t i = 0; i < (size_t)Tp * K; ++i) {
      uint16_t h = f32_to_bf16(xv[i]);
      ((uint16_t*)bx16.contents)[i] = h;
      xb[i] = bf16_to_f32(h);
    }
    {
      QmvParams p{(uint32_t)(2 * N), (uint32_t)K, (uint32_t)T, (uint32_t)K, (uint32_t)(2 * N), 30.0f};
      id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:gpu.pipeline("qmm_mpp_" + tag)];
      [e setBuffer:bq offset:0 atIndex:0];
      [e setBuffer:bs offset:0 atIndex:1];
      [e setBuffer:bb offset:0 atIndex:2];
      [e setBuffer:bx16 offset:0 atIndex:3];
      [e setBuffer:by2 offset:0 atIndex:4];
      [e setBytes:&p length:sizeof p atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(2 * N / 64, (T + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
    {
      const float* y = (const float*)by2.contents;
      double max_err = 0, max_ref = 0;
      for (int t = 0; t < T; ++t)
        for (int n = 0; n < 2 * N; ++n) {
          double r = 0;
          for (int k = 0; k < K; ++k) r += (double)m.deq[(size_t)n * K + k] * xb[(size_t)t * K + k];
          max_err = std::max(max_err, std::fabs(y[(size_t)t * 2 * N + n] - r));
          max_ref = std::max(max_ref, std::fabs(r));
        }
      // fp16 weight tile (one rounding of s*q+b) vs exact dequant: ~2^-11 relative per term.
      EXPECT(max_err <= 2e-3 * std::max(1.0, max_ref), "qmm_mpp %s: max err %.3g (max |ref| %.3g)", tag.c_str(),
             max_err, max_ref);
    }
  }
}

// Decode attention (T=1) over a synthetic Q8 cache vs a CPU reference using the same dequantized
// values. Covers sliding (ring, separate K/V) and full (V-only cache, K = rope(V*w)) layers,
// several key counts, and split-K with the reduce kernel.
static void test_gpu_attention(Gpu& gpu) {
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0, 1);
  for (int full = 0; full < 2; ++full) {
    const int nh = 32, kvh = full ? 4 : 16, hd = full ? 512 : 256, G = nh / kvh;
    const int window = full ? 0 : 1024, cap = full ? 2048 : 1536, rope_pairs = full ? 64 : 128;
    std::vector<int8_t> kd((size_t)kvh * cap * hd), vd((size_t)kvh * cap * hd);
    std::vector<uint16_t> ks((size_t)kvh * cap * hd / 32), vs((size_t)kvh * cap * hd / 32);
    for (auto& v : kd) v = (int8_t)std::clamp((int)std::lrint(nd(rng) * 30), -127, 127);
    for (auto& v : vd) v = (int8_t)std::clamp((int)std::lrint(nd(rng) * 30), -127, 127);
    for (auto& s : ks) s = f32_to_f16(0.02f + 0.01f * std::fabs(nd(rng)));
    for (auto& s : vs) s = f32_to_f16(0.02f + 0.01f * std::fabs(nd(rng)));
    std::vector<float> kw(hd), q((size_t)nh * hd);
    for (auto& w : kw) w = 0.5f + 0.5f * std::fabs(nd(rng));
    for (auto& x : q) x = nd(rng) * 2.0f;  // scores spanning tens of units, like the real model
    std::vector<uint16_t> rope((size_t)cap * 64 * 2);
    for (int p = 0; p < cap; ++p)
      for (int j = 0; j < 64; ++j) {
        float inv = 1.0f / powf(1e6f, (float)(2 * j) / 512.0f);
        double a = (double)((float)p * inv);
        rope[((size_t)p * 64 + j) * 2] = f32_to_f16((float)cos(a));
        rope[((size_t)p * 64 + j) * 2 + 1] = f32_to_f16((float)sin(a));
      }
    auto deq = [&](const std::vector<int8_t>& d, const std::vector<uint16_t>& s, size_t vec, int e) {
      return f16_to_f32(s[vec * (hd / 32) + e / 32]) * d[vec * hd + e];
    };
    id<MTLBuffer> bkd = gpu.alloc("kd", kd.size()), bvd = gpu.alloc("vd", vd.size()),
                  bks = gpu.alloc("ks", ks.size() * 2), bvs = gpu.alloc("vs", vs.size() * 2),
                  bkw = gpu.alloc("kw", hd * 4), bq = gpu.alloc("q", q.size() * 4), brope = gpu.alloc("rope", rope.size() * 2),
                  bout = gpu.alloc("out", (size_t)nh * hd * 4), bpart = gpu.alloc("part", (size_t)nh * 128 * (hd + 2) * 4);
    memcpy(bkd.contents, kd.data(), kd.size());
    memcpy(bvd.contents, vd.data(), vd.size());
    memcpy(bks.contents, ks.data(), ks.size() * 2);
    memcpy(bvs.contents, vs.data(), vs.size() * 2);
    memcpy(bkw.contents, kw.data(), hd * 4);
    memcpy(bq.contents, q.data(), q.size() * 4);
    memcpy(brope.contents, rope.data(), rope.size() * 2);

    for (const char* kern : {"attn", "attn2"})
    for (int pos : {0, 3, 7, 104, 127, 128, 255, 1023, 1500, 2047}) {
      if (full && pos >= cap) continue;
      const bool v2 = kern[4] == '2';
      for (int split_target : {100000, 128, 50, 32}) {
        const int nkeys = full ? pos + 1 : std::min(pos + 1, window);
        int ns = std::clamp((nkeys + split_target - 1) / split_target, 1, 128);
        AttnParams ap{};
        ap.T = 1;
        ap.pos0 = (uint32_t)pos;
        ap.n_heads = nh;
        ap.kv_heads = (uint32_t)kvh;
        ap.head_dim = (uint32_t)hd;
        ap.cap = (uint32_t)cap;
        ap.window = (uint32_t)window;
        ap.ring = full ? 0 : 1;
        ap.derive_k = (uint32_t)full;
        ap.rope_pairs = (uint32_t)rope_pairs;
        ap.qkv_stride = (uint32_t)(nh * hd);
        ap.out_stride = (uint32_t)(nh * hd);
        ap.split_len = (uint32_t)((nkeys + ns - 1) / ns);
        if (v2) {  // attn2: split_len multiple of 32; 4 / (G / 2) splits per threadgroup
          ap.split_len = (uint32_t)align_up(ap.split_len, 32);
          ns = (nkeys + (int)ap.split_len - 1) / (int)ap.split_len;
        }
        ap.n_splits = (uint32_t)ns;
        const int spt = v2 ? 4 / (G / 2) : 1;
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:gpu.pipeline(strf("%s_q8_%s", kern, full ? "full" : "swa"))];
        [e setBuffer:bq offset:0 atIndex:0];
        [e setBuffer:bkd offset:0 atIndex:1];
        [e setBuffer:bks offset:0 atIndex:2];
        [e setBuffer:bvd offset:0 atIndex:3];
        [e setBuffer:bvs offset:0 atIndex:4];
        [e setBuffer:bkw offset:0 atIndex:5];
        [e setBuffer:brope offset:0 atIndex:6];
        [e setBuffer:bout offset:0 atIndex:7];
        [e setBuffer:bpart offset:0 atIndex:8];
        [e setBytes:&ap length:sizeof ap atIndex:9];
        { TreeInfo tri{}; [e setBytes:&tri length:sizeof tri atIndex:10]; }
        [e dispatchThreadgroups:MTLSizeMake(kvh, (ns + spt - 1) / spt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (ns > 1) {
          [e setComputePipelineState:gpu.pipeline("attn_reduce")];
          [e setBuffer:bpart offset:0 atIndex:0];
          [e setBuffer:bout offset:0 atIndex:1];
          [e setBytes:&ap length:sizeof ap atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float* out = (const float*)bout.contents;
        double max_err = 0, max_ref = 0;
        const int lo = pos + 1 - nkeys;
        for (int h = 0; h < nh; ++h) {
          const int kh = h / G;
          std::vector<double> sc(nkeys);
          double mx = -1e300;
          for (int i = 0; i < nkeys; ++i) {
            const int kp = lo + i;
            const size_t vec = (size_t)kh * cap + (full ? kp : kp % cap);
            double d = 0;
            for (int j = 0; j < hd / 2; ++j) {
              double klo, khi;
              if (full) {
                double a = deq(vd, vs, vec, j) * kw[j], b = deq(vd, vs, vec, j + hd / 2) * kw[j + hd / 2];
                if (j < rope_pairs) {
                  double c = f16_to_f32(rope[((size_t)kp * 64 + j) * 2]), s = f16_to_f32(rope[((size_t)kp * 64 + j) * 2 + 1]);
                  klo = a * c - b * s;
                  khi = b * c + a * s;
                } else {
                  klo = a;
                  khi = b;
                }
              } else {
                klo = deq(kd, ks, vec, j);
                khi = deq(kd, ks, vec, j + hd / 2);
              }
              d += q[(size_t)h * hd + j] * klo + q[(size_t)h * hd + j + hd / 2] * khi;
            }
            sc[i] = d;
            mx = std::max(mx, d);
          }
          double L = 0;
          for (auto& s : sc) L += s = std::exp(s - mx);
          for (int e2 = 0; e2 < hd; ++e2) {
            double acc = 0;
            for (int i = 0; i < nkeys; ++i) {
              const int kp = lo + i;
              acc += sc[i] * deq(vd, vs, (size_t)kh * cap + (full ? kp : kp % cap), e2);
            }
            acc /= L;
            max_err = std::max(max_err, std::fabs(out[(size_t)h * hd + e2] - acc));
            max_ref = std::max(max_ref, std::fabs(acc));
          }
        }
        EXPECT(max_err <= 2e-3 * std::max(1.0, max_ref), "%s %s pos %d splits %d: max err %.4g (max |ref| %.3g)",
               kern, full ? "full" : "swa", pos, ns, max_err, max_ref);
      }
    }
  }
}

// Prefill GEMM throughput at the real shapes, T = 512 (random weights). Not a pass/fail test.
static void perf_qmm(Gpu& gpu) {
  struct Shape {
    const char* name;
    int N, K;
  } shapes[] = {{"qkv(swa)", 16384, 5376}, {"gate_up", 43008, 5376}, {"down", 5376, 21504}};
  const int T = 512;
  for (QuantSpec sp : {QuantSpec{4, 64, false}, QuantSpec{4, 32, true}, QuantSpec{8, 64, false}}) {
    std::string tag = sp.kq() ? std::string("q4k") : strf("q%d%c_g%d", sp.bits, sp.sym ? 's' : 'a', sp.group);
    for (auto& s : shapes) {
      id<MTLBuffer> bq = gpu.alloc("pq", sp.q_bytes(s.N, s.K)), bs = gpu.alloc("ps", sp.s_bytes(s.N, s.K)),
                    bz = gpu.alloc("pb", sp.s_bytes(s.N, s.K));
      memset(bq.contents, 0x5a, sp.q_bytes(s.N, s.K));
      memset(bs.contents, 0x10, sp.s_bytes(s.N, s.K));
      memset(bz.contents, 0, sp.s_bytes(s.N, s.K));
      id<MTLBuffer> bx = gpu.alloc("px", (uint64_t)T * s.K * 4), by = gpu.alloc("py", (uint64_t)T * s.N * 4);
      memset(bx.contents, 0, (size_t)T * s.K * 4);  // fp32 for qmm, read as bf16 (zeros) by qmm_mpp
      for (const char* kern : {"qmm_", "qmm_mpp_"}) {
        id<MTLComputePipelineState> ps = gpu.pipeline(kern + tag);
        QmvParams p{(uint32_t)s.N, (uint32_t)s.K, (uint32_t)T, (uint32_t)s.K, (uint32_t)s.N, 0};
        double best = 1e9;
        for (int it = 0; it < 4; ++it) {
          id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:ps];
          [e setBuffer:bq offset:0 atIndex:0];
          [e setBuffer:bs offset:0 atIndex:1];
          [e setBuffer:bz offset:0 atIndex:2];
          [e setBuffer:bx offset:0 atIndex:3];
          [e setBuffer:by offset:0 atIndex:4];
          [e setBytes:&p length:sizeof p atIndex:5];
          bool mpp = strcmp(kern, "qmm_mpp_") == 0;
          [e dispatchThreadgroups:MTLSizeMake(s.N / 64, T / (mpp ? 128 : 32), 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
        }
        printf("  %-9s %-10s %-9s %8.2f ms  %6.2f TFLOPS\n", tag.c_str(), s.name, kern, best * 1e3,
               2.0 * T * s.N * s.K / best / 1e12);
      }
    }
  }
}

// Decode matvec throughput at the real Gemma 4 31B shapes (random weights). Not a pass/fail test.
// Decode attention (T = 1) at real shapes: attn (+ attn_reduce) per layer, GPU time per call.
// G4_ATTN_KERNEL=prefix selects kernel variants named <prefix>_q8_swa / <prefix>_q8_full.
static void perf_attn(Gpu& gpu) {
  const char* pre = getenv("G4_ATTN_KERNEL") ? getenv("G4_ATTN_KERNEL") : "attn";
  // Keys per split: G4_SPLIT, else the engine's rule (decode_split_len in engine.mm).
  const int split_force = getenv("G4_SPLIT") ? atoi(getenv("G4_SPLIT")) : 0;
  struct Shape {
    const char* name;
    bool full;
    int pos;
  } shapes[] = {{"swa ctx 64", false, 63},   {"swa ctx>1K", false, 4095}, {"full ctx 2K", true, 2047},
                {"full ctx 8K", true, 8191}, {"full ctx 32K", true, 32767}};
  std::vector<Shape> shv(std::begin(shapes), std::end(shapes));
  if (const char* cl = getenv("G4_ATTN_CTX")) {  // full-layer contexts only, e.g. "4096,16384"
    shv.clear();
    for (const char* c = cl; *c;) {
      shv.push_back({"full", true, atoi(c) - 1});
      while (*c && *c != ',') ++c;
      if (*c) ++c;
    }
  }
  for (auto& sh : shv) {
    if (!sh.full && ![gpu.library newFunctionWithName:@(strf("%s_q8_swa", pre).c_str())]) continue;  // full-layer only
    const int hd = sh.full ? 512 : 256, kvh = sh.full ? 4 : 16, nh = 32;
    const int cap = sh.full ? 32768 : 1536, window = sh.full ? 0 : 1024;
    const uint64_t data = (uint64_t)kvh * cap * hd, scales = (uint64_t)kvh * cap * (hd / 32) * 2;
    id<MTLBuffer> kd = gpu.alloc("ak", data), ks = gpu.alloc("aks", scales), vd = gpu.alloc("av", data),
                  vs = gpu.alloc("avs", scales);
    for (id<MTLBuffer> b : {kd, vd}) {
      int8_t* q = (int8_t*)b.contents;
      for (uint64_t i = 0; i < data; ++i) q[i] = (int8_t)((i * 2654435761u >> 13) % 255 - 127);
    }
    for (id<MTLBuffer> b : {ks, vs}) {
      _Float16* h = (_Float16*)b.contents;
      for (uint64_t i = 0; i < scales / 2; ++i) h[i] = (_Float16)0.004f;
    }
    std::vector<float> qv = randn((size_t)nh * hd * 3, 3, 0.05f);
    id<MTLBuffer> qkv = gpu.alloc("aq", qv.size() * 4), knw = gpu.alloc("akn", hd * 4),
                  rope = gpu.alloc("arope", (uint64_t)32768 * 64 * 4), out = gpu.alloc("aout", (uint64_t)nh * hd * 4),
                  part = gpu.alloc("apart", (uint64_t)nh * 128 * (hd + 2) * 4);
    memcpy(qkv.contents, qv.data(), qv.size() * 4);
    for (int i = 0; i < hd; ++i) ((float*)knw.contents)[i] = 0.1f;
    for (uint64_t i = 0; i < (uint64_t)32768 * 64; ++i) ((uint32_t*)rope.contents)[i] = 0x3c003c00u;  // (1, 1)
    const int nkeys = sh.full ? sh.pos + 1 : std::min(sh.pos + 1, window);
    const int split_target = split_force ? split_force : std::clamp((int)align_up((nkeys + 47) / 48, 128), 128, 512);
    const int n_splits = std::clamp((nkeys + split_target - 1) / split_target, 1, 128);
    AttnParams ap{};
    ap.T = 1, ap.pos0 = (uint32_t)sh.pos, ap.n_heads = nh, ap.kv_heads = kvh, ap.head_dim = hd, ap.cap = cap;
    ap.window = window, ap.ring = sh.full ? 0 : 1, ap.derive_k = sh.full ? 1 : 0;
    ap.rope_pairs = sh.full ? 64 : hd / 2, ap.qkv_stride = (uint32_t)(nh * hd * 3), ap.out_stride = nh * hd;
    ap.n_splits = (uint32_t)n_splits, ap.split_len = (uint32_t)((nkeys + n_splits - 1) / n_splits);
    if (strcmp(pre, "attn2") == 0) {  // attn2: split_len multiple of 32
      ap.split_len = (uint32_t)align_up(ap.split_len, 32);
      ap.n_splits = (uint32_t)((nkeys + ap.split_len - 1) / ap.split_len);
    }
    id<MTLComputePipelineState> pa = gpu.pipeline(strf("%s_q8_%s", pre, sh.full ? "full" : "swa"));
    id<MTLComputePipelineState> pr = gpu.pipeline("attn_reduce");
    double best = 1e9;
    for (int it = 0; it < 10; ++it) {
      id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      for (int r = 0; r < 20; ++r) {
        [e setComputePipelineState:pa];
        [e setBuffer:qkv offset:0 atIndex:0];
        [e setBuffer:kd offset:0 atIndex:1];
        [e setBuffer:ks offset:0 atIndex:2];
        [e setBuffer:vd offset:0 atIndex:3];
        [e setBuffer:vs offset:0 atIndex:4];
        [e setBuffer:knw offset:0 atIndex:5];
        [e setBuffer:rope offset:0 atIndex:6];
        [e setBuffer:out offset:0 atIndex:7];
        [e setBuffer:part offset:0 atIndex:8];
        [e setBytes:&ap length:sizeof ap atIndex:9];
        { TreeInfo tri{}; [e setBytes:&tri length:sizeof tri atIndex:10]; }
        const int spt = sh.full ? 1 : 4;  // attn2: splits per threadgroup = 4 / (G / HG), HG = 2
        const int gy = strcmp(pre, "attn2") != 0 ? (int)ap.n_splits : ((int)ap.n_splits + spt - 1) / spt;
        [e dispatchThreadgroups:MTLSizeMake(kvh, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (ap.n_splits > 1) {
          [e setComputePipelineState:pr];
          [e setBuffer:part offset:0 atIndex:0];
          [e setBuffer:out offset:0 atIndex:1];
          [e setBytes:&ap length:sizeof ap atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) / 20);
    }
    const double bytes = (double)nkeys * kvh * (sh.full ? 1 : 2) * (hd + hd / 16);
    printf("  %-13s keys %5d splits %3d  %7.1f us  %6.1f GB/s\n", sh.name, nkeys, (int)ap.n_splits, best * 1e6, bytes / best / 1e9);
  }
}

static void perf_qmv(Gpu& gpu) {
  struct Shape {
    const char* name;
    int N, K, mode;
  } shapes[] = {{"qkv(swa)", 16384, 5376, 0}, {"o(swa)", 5376, 8192, 0},  {"gate_up", 21504, 5376, 1},
                {"down", 5376, 21504, 0},     {"qkv(full)", 18432, 5376, 0}, {"lm_head", 262144, 5376, 2}};
  for (QuantSpec sp : {QuantSpec{4, 256, false}, QuantSpec{4, 64, false}, QuantSpec{4, 32, true}, QuantSpec{5, 64, false},
                       QuantSpec{6, 64, false}, QuantSpec{8, 64, false}}) {
    std::string tag = sp.kq() ? std::string("q4k") : strf("q%d%c_g%d", sp.bits, sp.sym ? 's' : 'a', sp.group);
    for (auto& s : shapes) {
      const int rows = s.mode == 1 ? 2 * s.N : s.N;
      uint64_t qb = sp.q_bytes(rows, s.K), sb = sp.s_bytes(rows, s.K), bb = std::max<uint64_t>(sp.b_bytes(rows, s.K), 16);
      id<MTLBuffer> bq = gpu.alloc("pq", qb), bs = gpu.alloc("ps", sb), bz = gpu.alloc("pb", bb);
      memset(bq.contents, 0x5a, qb);
      memset(bs.contents, 0x10, sb);
      id<MTLBuffer> bx = gpu.alloc("px", (uint64_t)s.K * 4), by = gpu.alloc("py", (uint64_t)s.N * 4);
      memset(bx.contents, 0, (size_t)s.K * 4);
      const char* pre = s.mode == 0 ? "qmv_" : s.mode == 1 ? "qmv_geglu_" : "qmv_softcap_";
      id<MTLComputePipelineState> ps = gpu.pipeline(pre + tag);
      QmvParams p{(uint32_t)s.N, (uint32_t)s.K, 1, (uint32_t)s.K, (uint32_t)s.N, 30.0f};
      double best = 1e9;
      for (int it = 0; it < 8; ++it) {
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:bq offset:0 atIndex:0];
        [e setBuffer:bs offset:0 atIndex:1];
        [e setBuffer:bz offset:0 atIndex:2];
        [e setBuffer:bx offset:0 atIndex:3];
        [e setBuffer:by offset:0 atIndex:4];
        [e setBytes:&p length:sizeof p atIndex:5];
        for (int r = 0; r < 10; ++r)
          [e dispatchThreadgroups:MTLSizeMake((s.N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) / 10);
      }
      double bytes = (double)(qb + sb + (sp.sym ? 0 : bb));
      printf("  %-9s %-10s %7.1f us  %6.1f GB/s\n", tag.c_str(), s.name, best * 1e6, bytes / best / 1e9);
    }
  }
}

// Multi-token tensor-op matvec (qmv_tc_*) vs the CPU reference, and its speed vs qmv with grid.y = T.
static void run_qmv_tc(Gpu& gpu, const std::string& kname, id<MTLBuffer> bq, id<MTLBuffer> bs, id<MTLBuffer> bb,
                       id<MTLBuffer> bx, id<MTLBuffer> by, const QmvParams& p, int ks, int reps = 1,
                       double* gpu_s = nullptr) {
  id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:gpu.pipeline(kname)];
  [e setBuffer:bq offset:0 atIndex:0];
  [e setBuffer:bs offset:0 atIndex:1];
  [e setBuffer:bb offset:0 atIndex:2];
  [e setBuffer:bx offset:0 atIndex:3];
  [e setBuffer:by offset:0 atIndex:4];
  [e setBytes:&p length:sizeof p atIndex:5];
  static id<MTLBuffer> yh = gpu.alloc("tc_yh", 16 * 32768 * 2);  // GeGLU bf16 copy (checked separately)
  [e setBuffer:yh offset:0 atIndex:6];
  const uint32_t rows = kname.find("_m16") != std::string::npos ? 16 : 32;
  const uint32_t sgs = kname.find("s8_") != std::string::npos ? 8 : 4;
  const uint32_t tiles = (p.N + rows - 1) / rows, per_tg = sgs / ks;
  for (int r = 0; r < reps; ++r)
    [e dispatchThreadgroups:MTLSizeMake((tiles + per_tg - 1) / per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sgs, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (gpu_s) *gpu_s = (cb.GPUEndTime - cb.GPUStartTime) / reps;
}

static void test_qmv_tc(Gpu& gpu) {
  const int N = 256, K = 2048;
  for (QuantSpec sp : {QuantSpec{4, 256, false}, QuantSpec{4, 64, false}, QuantSpec{4, 32, true}, QuantSpec{5, 64, false},
                       QuantSpec{6, 64, false}, QuantSpec{8, 64, false}}) {
    std::string tag = sp.kq() ? std::string("q4k") : strf("q%d%c_g%d", sp.bits, sp.sym ? 's' : 'a', sp.group);
    const bool has_h = tag == "q4k" || tag == "q4a_g64";
    auto w = randn((size_t)2 * N * K, 21);
    QMat m = make_qmat(w, 2 * N, K, sp);
    id<MTLBuffer> bq = gpu.alloc("q", m.q.size()), bs = gpu.alloc("s", m.s.size() * 2), bb = gpu.alloc("b", m.b.size() * 2);
    memcpy(bq.contents, m.q.data(), m.q.size());
    memcpy(bs.contents, m.s.data(), m.s.size() * 2);
    memcpy(bb.contents, m.b.data(), m.b.size() * 2);
    auto xv = randn((size_t)16 * K, 7, 1.0f);
    for (int k = 0; k < K; k += 97) xv[k] *= 300.0f;  // a few outlier channels like the real activations
    id<MTLBuffer> bx = gpu.alloc("x", xv.size() * 4), by = gpu.alloc("y", (size_t)16 * 2 * N * 4);
    for (auto& v : xv) v = (float)(_Float16)v;  // reference on the fp16-rounded activations
    auto dot = [&](int t, int n) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += (double)m.deq[(size_t)n * K + k] * xv[(size_t)t * K + k];
      return acc;
    };
    for (const char* xt : {"h", "b"})
    for (int mode = 0; mode < 3 && (xt[0] == 'b' || has_h); ++mode)
      for (int ks : {1, 4}) {
        for (int t = 0; t < 16; ++t)  // activations as fp16 / bf16 in tc_perm order
          for (int k = 0; k < K; ++k) {
            const float v = xv[(size_t)t * K + k];
            uint16_t bits;
            if (xt[0] == 'h') { _Float16 h = (_Float16)v; memcpy(&bits, &h, 2); }
            else { uint32_t u; memcpy(&u, &v, 4); bits = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
            ((uint16_t*)bx.contents)[(size_t)t * K + tc_perm(k)] = bits;
          }
        if (ks == 4 && mode != 0) continue;
        for (int T : {1, 3, 8, 16}) {
          const int n_out = mode == 1 ? N : 2 * N;
          memset(by.contents, 0, (size_t)16 * 2 * N * 4);
          QmvParams p{(uint32_t)n_out, (uint32_t)K, (uint32_t)T, (uint32_t)K, (uint32_t)(2 * N), 30.0f};
          const std::string pre = std::string(mode == 0 ? (ks == 4 ? "qmv_tc_ks_" : "qmv_tc_") : mode == 1 ? "qmv_tc_geglu_" : "qmv_tc_softcap_") + xt + "_";
          run_qmv_tc(gpu, pre + tag, bq, bs, bb, bx, by, p, ks);
          const float* y = (const float*)by.contents;
          double max_err = 0, max_ref = 0, leak = 0;
          for (int t = 0; t < 16; ++t)
            for (int n = 0; n < n_out; ++n) {
              const float got = y[(size_t)t * 2 * N + n];
              if (t >= T) { leak = std::max(leak, (double)std::fabs(got)); continue; }
              double r = dot(t, n);
              if (mode == 1) { double g = r, u = dot(t, n + N); r = 0.5 * g * (1 + std::tanh(0.7978845608 * (g + 0.044715 * g * g * g))) * u; }
              if (mode == 2) r = 30.0 * std::tanh(r / 30.0);
              max_err = std::max(max_err, std::fabs(got - r));
              max_ref = std::max(max_ref, std::fabs(r));
            }
          // fp16 weights inside the matrix unit; bf16 activations round to 8 bits (the reference uses fp16 ones).
          const double tol = xt[0] == 'h' ? 2e-3 : 1.5e-2;
          EXPECT(max_err <= tol * std::max(1.0, max_ref) && leak == 0, "%s%s T=%d: max err %.3g (max |ref| %.3g), rows past T %.3g",
                 pre.c_str(), tag.c_str(), T, max_err, max_ref, leak);
        }
      }
  }
}

static void perf_qmv_tc(Gpu& gpu) {
  struct Shape {
    const char* name;
    int N, K, mode;
  } shapes[] = {{"qkv(swa)", 16384, 5376, 0}, {"o(swa)", 5376, 8192, 0},  {"gate_up", 21504, 5376, 1},
                {"down", 5376, 21504, 0},     {"lm_head", 262144, 5376, 2}};
  QuantSpec sp{4, 256, false};
  const std::string tag = "q4k";
  if (const char* v = getenv("TC_OCC")) {  // register pressure: max threads per threadgroup of each pipeline
    std::stringstream vs(v);
    for (std::string name; std::getline(vs, name, ',');) {
      id<MTLComputePipelineState> ps = gpu.pipeline(name);
      printf("  %-28s maxThreads %4lu  staticTG %lu B\n", name.c_str(), (unsigned long)ps.maxTotalThreadsPerThreadgroup,
             (unsigned long)ps.staticThreadgroupMemoryLength);
    }
    return;
  }
  if (const char* v = getenv("TC_VARIANT")) {  // profiling: kernel names on one shape (TC_SHAPE=N,K; default qkv)
    int N = 16384, K = 5376;
    if (const char* sh = getenv("TC_SHAPE")) sscanf(sh, "%d,%d", &N, &K);
    uint64_t qb = sp.q_bytes(N, K), sb = sp.s_bytes(N, K), bb = sp.b_bytes(N, K);
    id<MTLBuffer> bq = gpu.alloc("pq", 2 * qb), bs = gpu.alloc("ps", 2 * sb), bz = gpu.alloc("pb", 2 * bb);  // 2N rows for GeGLU
    qb *= 2, sb *= 2, bb *= 2;
    std::mt19937 rng(3);
    for (uint64_t i = 0; i < qb / 4; ++i) ((uint32_t*)bq.contents)[i] = rng();
    for (uint64_t i = 0; i < sb / 2; ++i) ((uint16_t*)bs.contents)[i] = 0x1000 + (rng() & 0xff);
    for (uint64_t i = 0; i < bb / 4; ++i) ((uint32_t*)bz.contents)[i] = rng();
    id<MTLBuffer> bx = gpu.alloc("px", (uint64_t)16 * K * 4), by = gpu.alloc("py", (uint64_t)16 * N * 4);
    memset(bx.contents, 0, (size_t)16 * K * 4);
    std::stringstream vs(v);
    std::vector<std::string> names;
    for (std::string name; std::getline(vs, name, ',');) names.push_back(name);
    std::vector<double> best(names.size(), 1e9);
    const int T = getenv("TC_T") ? atoi(getenv("TC_T")) : 4;
    for (int round = 0; round < 8; ++round)
      for (size_t i = 0; i < names.size(); ++i) {
        QmvParams p{(uint32_t)N, (uint32_t)K, (uint32_t)T, (uint32_t)K, (uint32_t)N, 30.0f};
        double g;
        if (names[i].rfind("qmv_tc", 0) == 0) {
          run_qmv_tc(gpu, names[i], bq, bs, bz, bx, by, p, names[i].find("_ks8") != std::string::npos ? 8 : names[i].find("_ks2") != std::string::npos ? 2 : names[i].find("_ks_") != std::string::npos ? 4 : 1, 10, &g);
        } else {  // reference: qmv with grid.y = T
          id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:gpu.pipeline(names[i])];
          [e setBuffer:bq offset:0 atIndex:0];
          [e setBuffer:bs offset:0 atIndex:1];
          [e setBuffer:bz offset:0 atIndex:2];
          [e setBuffer:bx offset:0 atIndex:3];
          [e setBuffer:by offset:0 atIndex:4];
          [e setBytes:&p length:sizeof p atIndex:5];
          for (int rep = 0; rep < 10; ++rep)
            [e dispatchThreadgroups:MTLSizeMake(N / 16, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          g = (cb.GPUEndTime - cb.GPUStartTime) / 10;
        }
        best[i] = std::min(best[i], g);
      }
    for (size_t i = 0; i < names.size(); ++i) {
      const bool two = names[i].find("geglu") != std::string::npos;  // reads gate and up
      const double bytes = (qb + sb + bb) / (two ? 1.0 : 2.0);
      printf("  %-24s %7.1f us  %6.1f GB/s\n", names[i].c_str(), best[i] * 1e6, bytes / best[i] / 1e9);
    }
    return;
  }
  printf("  shape      T   qmv x T rows   qmv_tc      (us, GPU; ratio vs qmv T=1)\n");
  for (auto& s : shapes) {
    const int rows = s.mode == 1 ? 2 * s.N : s.N;
    uint64_t qb = sp.q_bytes(rows, s.K), sb = sp.s_bytes(rows, s.K), bb = std::max<uint64_t>(sp.b_bytes(rows, s.K), 16);
    id<MTLBuffer> bq = gpu.alloc("pq", qb), bs = gpu.alloc("ps", sb), bz = gpu.alloc("pb", bb);
    std::mt19937 r(1);
    for (uint64_t i = 0; i < qb / 4; ++i) ((uint32_t*)bq.contents)[i] = r();
    for (uint64_t i = 0; i < sb / 2; ++i) ((uint16_t*)bs.contents)[i] = 0x1000 + (r() & 0xff);
    for (uint64_t i = 0; i < bb / 4; ++i) ((uint32_t*)bz.contents)[i] = r();
    id<MTLBuffer> bx = gpu.alloc("px", (uint64_t)16 * s.K * 4), by = gpu.alloc("py", (uint64_t)16 * s.N * 4);
    for (int i = 0; i < 16 * s.K; ++i) ((float*)bx.contents)[i] = (float)((int)(r() % 2001) - 1000) / 1000.0f;
    id<MTLBuffer> bxh = gpu.alloc("pxh", (uint64_t)16 * s.K * 2);
    for (int i = 0; i < 16 * s.K; ++i) ((_Float16*)bxh.contents)[i] = (_Float16)((float*)bx.contents)[i];
    const char* pre = s.mode == 0 ? "qmv_" : s.mode == 1 ? "qmv_geglu_" : "qmv_softcap_";
    const bool ks = s.mode == 0 && s.N <= 8192;
    const std::string qk = s.mode == 0 && ks ? "qmv_ks_" + tag : pre + tag;
    const std::string tpre = std::string(s.mode == 0 ? (ks ? "qmv_tc_ks_" : "qmv_tc_") : s.mode == 1 ? "qmv_tc_geglu_" : "qmv_tc_softcap_") + "h_";
    double base = 0;
    for (int T : {1, 2, 4, 8, 16}) {
      QmvParams p{(uint32_t)s.N, (uint32_t)s.K, (uint32_t)T, (uint32_t)s.K, (uint32_t)s.N, 30.0f};
      double best_q = 1e9, best_t = 1e9;
      for (int it = 0; it < 6; ++it) {
        if (T <= 8) {
          id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:gpu.pipeline(qk)];
          [e setBuffer:bq offset:0 atIndex:0];
          [e setBuffer:bs offset:0 atIndex:1];
          [e setBuffer:bz offset:0 atIndex:2];
          [e setBuffer:bx offset:0 atIndex:3];
          [e setBuffer:by offset:0 atIndex:4];
          [e setBytes:&p length:sizeof p atIndex:5];
          const uint32_t rpt = ks ? 4 : 16;
          for (int rep = 0; rep < 5; ++rep)
            [e dispatchThreadgroups:MTLSizeMake((s.N + rpt - 1) / rpt, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          best_q = std::min(best_q, (cb.GPUEndTime - cb.GPUStartTime) / 5);
        }
        double g;
        run_qmv_tc(gpu, tpre + tag, bq, bs, bz, bxh, by, p, ks ? 4 : 1, 5, &g);
        best_t = std::min(best_t, g);
      }
      if (T == 1) base = best_q;
      printf("  %-9s %3d   %7.1f (%.2f)  %7.1f (%.2f)   tc %.0f GB/s\n", s.name, T, T <= 8 ? best_q * 1e6 : 0.0,
             T <= 8 ? best_q / base : 0.0, best_t * 1e6, best_t / base, (qb + sb + bb) / best_t / 1e9);
    }
  }
}

// Image preprocessing and the .g4v header (no model needed). Expected values come from
// tools/reference.py, which matches transformers bit for bit; tools/check_preprocess.py compares
// whole images through the ImageIO decoder.
static void test_vision() {
  // Cache cuts snap to the start of an image run (BOI, run, EOI; two different images back to back).
  {
    const int A = Engine::kImageIdBase + 7, B = Engine::kImageIdBase + 9;
    const std::vector<int> t = {2, 5, 255999, A, A, A, 258882, 255999, B, B, 258882, 9};
    const int want[] = {0, 1, 2, 3, 3, 3, 6, 7, 8, 8, 10, 11};
    for (int k = 0; k < (int)t.size(); ++k)
      EXPECT(Engine::image_boundary(t.data(), k) == want[k], "image_boundary(%d) = %d, want %d", k,
             Engine::image_boundary(t.data(), k), want[k]);
  }
  // Opaque pixels pass through the alpha compositing unchanged; transparent ones become white.
  for (int v = 0; v < 256; ++v) {
    uint8_t in[4] = {(uint8_t)v, (uint8_t)(255 - v), (uint8_t)(v / 2), 255}, out[3];
    composite_on_white(in, 1, out);
    EXPECT(out[0] == v && out[1] == 255 - v && out[2] == v / 2, "opaque %d -> %d %d %d", v, out[0], out[1], out[2]);
    in[3] = 0;
    composite_on_white(in, 1, out);
    EXPECT(out[0] == 255 && out[1] == 255 && out[2] == 255, "transparent %d", v);
  }
  {  // half transparent black over white: PIL gives 127
    uint8_t in[4] = {0, 0, 0, 128}, out[3];
    composite_on_white(in, 1, out);
    EXPECT(out[0] == 127, "alpha 128 black -> %d", out[0]);
  }

  // EXIF orientations on a 3x2 image (pixel value = index); 6 then 8 is the identity.
  std::vector<uint8_t> px = {0, 1, 2, 3, 4, 5};
  struct Case { int o, w, h; std::vector<uint8_t> want; } cases[] = {
      {1, 3, 2, {0, 1, 2, 3, 4, 5}}, {2, 3, 2, {2, 1, 0, 5, 4, 3}}, {3, 3, 2, {5, 4, 3, 2, 1, 0}},
      {4, 3, 2, {3, 4, 5, 0, 1, 2}}, {5, 2, 3, {0, 3, 1, 4, 2, 5}}, {6, 2, 3, {3, 0, 4, 1, 5, 2}},
      {7, 2, 3, {5, 2, 4, 1, 3, 0}}, {8, 2, 3, {2, 5, 1, 4, 0, 3}}};
  for (auto& c : cases) {
    int w, h;
    auto o = apply_orientation(px, 3, 2, 1, c.o, &w, &h);
    EXPECT(w == c.w && h == c.h && o == c.want, "orientation %d", c.o);
  }
  {
    int w, h, w2, h2;
    auto r = apply_orientation(px, 3, 2, 1, 6, &w, &h);
    EXPECT(apply_orientation(r, w, h, 1, 8, &w2, &h2) == px && w2 == 3 && h2 == 2, "6 then 8");
  }

  // Target sizes (h, w, tokens) -> (th, tw).
  struct TS { int h, w, toks, th, tw; } ts[] = {{300, 451, 280, 624, 960},   {768, 768, 280, 768, 768},
                                                {30, 50, 70, 288, 480},      {3840, 432, 1120, 4752, 528},
                                                {1000, 10, 280, 8016, 48},   {10, 5000, 70, 48, 3360}};
  for (auto& t : ts) {
    int th, tw;
    image_target_size(t.h, t.w, 16, t.toks, 3, &th, &tw);
    EXPECT(th == t.th && tw == t.tw, "target %dx%d@%d -> %dx%d, want %dx%d", t.h, t.w, t.toks, th, tw, t.th, t.tw);
  }

  // Resize against the reference: sum, a position-weighted checksum, corner pixels.
  RgbImage img{37, 23, std::vector<uint8_t>(37 * 23 * 3)};
  for (int y = 0; y < 23; ++y)
    for (int x = 0; x < 37; ++x)
      for (int c = 0; c < 3; ++c) img.px[(y * 37 + x) * 3 + c] = (uint8_t)((x * 7 + y * 13 + c * 29) % 256);
  struct RS { int th, tw; int64_t sum, chk; int c0[3], c1[3]; } rs[] = {
      {48, 96, 1760273, 972198, {0, 27, 56}, {28, 57, 86}},
      {11, 5, 21036, 726718, {32, 61, 90}, {165, 47, 41}},
      {23, 80, 702925, 993523, {0, 28, 57}, {27, 56, 85}}};
  for (auto& r : rs) {
    RgbImage o = resize_bicubic_aa(img, r.th, r.tw);
    int64_t sum = 0, chk = 0;
    for (size_t i = 0; i < o.px.size(); ++i) sum += o.px[i], chk = (chk + (int64_t)o.px[i] * (int64_t)i) % 1000003;
    const uint8_t* last = &o.px[o.px.size() - 3];
    EXPECT(o.w == r.tw && o.h == r.th && sum == r.sum && chk == r.chk && o.px[0] == r.c0[0] && o.px[1] == r.c0[1] &&
               o.px[2] == r.c0[2] && last[0] == r.c1[0] && last[1] == r.c1[1] && last[2] == r.c1[2],
           "resize to %dx%d: sum %lld chk %lld", r.tw, r.th, (long long)sum, (long long)chk);
  }

  // Patch layout: patch (row 1, col 2) starts at pixel (16, 32), values (row, col, channel). 768x768 at
  // 280 tokens is its own target size (no resize).
  {
    VisionConfig vc;
    RgbImage big{768, 768, std::vector<uint8_t>(768 * 768 * 3)};
    for (size_t i = 0; i < big.px.size(); ++i) big.px[i] = (uint8_t)(i * 31 % 251);
    ImagePatches p = preprocess_image(big, vc, 280);
    EXPECT(p.ph == 48 && p.pw == 48 && p.n_soft == 256 && p.resized.px == big.px, "no-resize patch grid %dx%d", p.pw,
           p.ph);
    auto v = patch_values(p, 16);
    const float* pv = &v[(size_t)(1 * 48 + 2) * 768];
    bool ok = true;
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c)
        for (int ch = 0; ch < 3; ++ch)
          ok &= pv[(r * 16 + c) * 3 + ch] == big.px[((16 + r) * 768 + 32 + c) * 3 + ch] * (float)(1.0 / 255.0);
    EXPECT(ok, "patch value layout");
    bool threw = false;
    try {
      preprocess_image(big, vc, 100);
    } catch (const std::exception&) {
      threw = true;
    }
    EXPECT(threw, "invalid token budget accepted");
  }

  // .g4v header: a consistent tensor table survives JSON and validates; a wrong shape does not.
  {
    G4vHeader h;
    const VisionConfig& c = h.cfg;
    uint64_t off = 0;
    auto add = [&](const std::string& n, int64_t rows, int64_t cols, bool q) {
      TensorRec r;
      r.name = n, r.rows = rows, r.cols = cols, r.quantized = q;
      r.spec = QuantSpec{8, 32, false};
      r.off_q = off;
      off += q ? r.spec.q_bytes(rows, cols) : (uint64_t)rows * cols * 4;
      if (q) r.off_s = off, off += r.spec.s_bytes(rows, cols), r.off_b = off, off += r.spec.b_bytes(rows, cols);
      h.tensors[n] = r;
    };
    add("V.patch_embed", c.hidden, c.patch_values(), true);
    add("V.pos_table", 2 * c.pos_size, c.hidden, false);
    for (int l = 0; l < c.n_layers; ++l) {
      for (const char* n : {"attn_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm"}) add(tn_vlayer(l, n), 1, c.hidden, false);
      add(tn_vlayer(l, "qkv"), 3 * c.hidden, c.hidden, true);
      add(tn_vlayer(l, "q_norm"), 1, c.head_dim, false);
      add(tn_vlayer(l, "k_norm"), 1, c.head_dim, false);
      add(tn_vlayer(l, "o"), c.hidden, c.hidden, true);
      add(tn_vlayer(l, "gate_up"), 2 * c.ffn_pad, c.hidden, true);
      add(tn_vlayer(l, "down"), c.hidden, c.ffn_pad, true);
    }
    add("V.std_bias", 1, c.hidden, false);
    add("V.std_scale", 1, c.hidden, false);
    add("V.proj", c.text_hidden, c.hidden, true);
    h.data_len = off;
    h.provenance = Json::object();
    G4vHeader r = G4vHeader::from_json(Json::parse(h.to_json().dump()));
    bool ok = true;
    try {
      r.validate(kG4vDataOffset + off);
    } catch (const std::exception& e) {
      ok = false;
      fprintf(stderr, "  %s\n", e.what());
    }
    EXPECT(ok && r.tensors.size() == h.tensors.size() && r.cfg.image_token == 258880, "g4v round trip");
    r.tensors["V3.o"].rows = 1024;
    bool threw = false;
    try {
      r.validate(kG4vDataOffset + off);
    } catch (const std::exception&) {
      threw = true;
    }
    EXPECT(threw, "g4v wrong shape accepted");
    threw = false;
    try {
      h.validate(kG4vDataOffset + off - 1);
    } catch (const std::exception&) {
      threw = true;
    }
    EXPECT(threw, "g4v truncated file accepted");
  }
}

int main(int argc, char** argv) {
  std::string filter = argc > 1 ? argv[1] : "";
  auto want = [&](const char* n) { return filter.empty() || strstr(n, filter.c_str()); };
  try {
    if (want("json")) test_json(), printf("json ok\n");
    if (want("quant")) test_quant_cpu(), test_quant_search(), printf("quant_cpu done\n");
    if (want("sampler")) test_sampler(), test_sampler_equivalence(), printf("sampler done\n");
    if (want("vision")) test_vision(), printf("vision done\n");
    if (want("gpu")) {
      Gpu gpu;
      test_gpu_matmul(gpu);
      printf("gpu_matmul done\n");
    }
    if (want("kv_rope")) {
      Gpu gpu;
      test_kv_rope(gpu);
      printf("kv_rope done\n");
    }
    if (want("attn")) {
      Gpu gpu;
      test_gpu_attention(gpu);
      printf("gpu_attention done\n");
    }
    if (want("qmv_tc")) {
      Gpu gpu;
      test_qmv_tc(gpu);
      printf("qmv_tc done\n");
    }
    if (filter == "perf_tc") {
      Gpu gpu;
      perf_qmv_tc(gpu);
    }
    if (filter == "perf") {  // only on explicit request
      Gpu gpu;
      perf_qmv(gpu);
    }
    if (filter == "perf" || filter == "perf_attn") {
      Gpu gpu;
      perf_attn(gpu);
    }
    if (filter == "perf" || filter == "perf_prefill") {
      Gpu gpu;
      perf_qmm(gpu);
    }

  } catch (const std::exception& e) {
    fprintf(stderr, "exception: %s\n", e.what());
    return 1;
  }
  printf(g_fail ? "%d FAILURES\n" : "all passed\n", g_fail);
  return g_fail ? 1 : 0;
}
