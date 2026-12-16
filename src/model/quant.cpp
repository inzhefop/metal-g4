#include "model/quant.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>

#include "util/common.h"

namespace g4 {

std::string QuantSpec::str() const { return kq() ? "q4k" : strf("q%d%s/g%d", bits, sym ? "s" : "a", group); }

namespace {

inline void put_bits(uint32_t* words, int j, int b, uint32_t v) {
  int bit = j * b;
  int w = bit >> 5, o = bit & 31;
  words[w] |= v << o;
  if (o + b > 32) words[w + 1] |= v >> (32 - o);
}
inline uint32_t get_bits(const uint32_t* words, int j, int b) {
  int bit = j * b;
  int w = bit >> 5, o = bit & 31;
  uint64_t v = words[w] | (o + b > 32 ? (uint64_t)words[w + 1] << 32 : 0);
  return (uint32_t)(v >> o) & ((1u << b) - 1);
}

// Quantize one group; returns squared error. Writes packed bits for all 32-blocks of the group.
// wt: per-element importance (E[x_k^2] of the input channel; nullptr = uniform). search: affine
// groups try a refined set of scales with a weighted least-squares fit (k-quant style) instead
// of only shrunken min/max ranges.
double quant_group(const float* x, int n, const QuantSpec& sp, uint32_t* words, uint16_t* s_out, uint16_t* b_out,
                   bool* exact, const float* wt = nullptr, bool search = false) {
  const int qmax = (1 << sp.bits) - 1;
  float lo = x[0], hi = x[0], amax = 0;
  for (int i = 0; i < n; ++i) {
    lo = std::min(lo, x[i]);
    hi = std::max(hi, x[i]);
    amax = std::max(amax, std::fabs(x[i]));
  }

  // Importance weights (normalised so a flat profile matches the unweighted objective; a small
  // floor keeps channels that were silent during calibration from being ignored entirely).
  float wv[128];
  if (wt) {
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += wt[i];
    mean = mean / n + 1e-30;
    for (int i = 0; i < n; ++i) wv[i] = (float)(wt[i] / mean) + 1e-3f;
  } else {
    for (int i = 0; i < n; ++i) wv[i] = 1.0f;
  }
  auto eval = [&](float scale, float bias, uint8_t* qv) {
    double err = 0;
    float inv = scale != 0 ? 1.0f / scale : 0;
    for (int i = 0; i < n; ++i) {
      int q = (int)std::lrint((x[i] - bias) * inv);
      q = std::clamp(q, 0, qmax);
      if (qv) qv[i] = (uint8_t)q;
      float d = scale * q + bias - x[i];
      err += (double)wv[i] * d * d;
    }
    return err;
  };
  auto rnd16 = [](float v) { return f16_to_f32(f32_to_f16(v)); };

  float best_s = 0, best_b = 0;
  double best_e = INFINITY;
  if (sp.sym) {
    // w = s * (q - 2^(b-1)), q in [0, qmax]. Try the q4_0 convention (signed max -> -8) first so
    // QAT checkpoints round-trip exactly, then a few shrunken scales.
    const int zero = 1 << (sp.bits - 1);
    float smax = 0;
    for (int i = 0; i < n; ++i)
      if (std::fabs(x[i]) == amax) smax = x[i];
    float cands[8];
    int nc = 0;
    cands[nc++] = -smax / zero;
    cands[nc++] = amax / (zero - 1);
    cands[nc++] = amax / zero;
    for (float r : {0.95f, 0.9f, 0.85f}) cands[nc++] = amax * r / (zero - 1);
    for (int c = 0; c < nc; ++c) {
      float s = rnd16(std::fabs(cands[c]));
      if (cands[c] < 0) s = -s;  // negative scale flips grid so the extreme lands on q=0
      if (s == 0) continue;
      float b = -s * zero;
      double e = eval(s, b, nullptr);
      if (e < best_e) best_e = e, best_s = s, best_b = b;
    }
  } else {
    for (float r : {1.0f, 0.97f, 0.94f, 0.9f, 0.85f}) {
      float mid = 0.5f * (hi + lo), half = 0.5f * (hi - lo) * r;
      float l = mid - half, h = mid + half;
      if (r == 1.0f) l = lo, h = hi;
      float s = rnd16((h - l) / qmax);
      float b = rnd16(l);
      if (s == 0) s = 1e-8f;
      double e = eval(s, b, nullptr);
      if (e < best_e) best_e = e, best_s = s, best_b = b;
    }
    if (search && hi > lo) {
      // Candidate inverse scales around qmax / (hi - lo); for each: round, fit (scale, bias) by
      // weighted least squares on those integers, round both to fp16, re-round the values with
      // them and keep the lowest weighted error.
      uint8_t qv[128];
      for (int is = 0; is <= 16; ++is) {
        const float iscale = (qmax - 1.0f + 0.125f * is) / (hi - lo);
        double sw = 0, sq = 0, sqq = 0, sx = 0, sqx = 0;
        for (int i = 0; i < n; ++i) {
          const int q = std::clamp((int)std::lrint(iscale * (x[i] - lo)), 0, qmax);
          qv[i] = (uint8_t)q;
          const double w = wv[i];
          sw += w, sq += w * q, sqq += w * q * q, sx += w * x[i], sqx += w * q * x[i];
        }
        for (int it = 0; it < 2; ++it) {
          const double D = sw * sqq - sq * sq;
          if (D <= 0) break;
          const float s = rnd16((float)((sw * sqx - sq * sx) / D));
          const float b = rnd16((float)((sqq * sx - sq * sqx) / D));
          if (!(s > 0)) break;
          const double e = eval(s, b, qv);
          if (e < best_e) best_e = e, best_s = s, best_b = b;
          sq = sqq = sqx = 0;  // refit on the re-rounded integers
          for (int i = 0; i < n; ++i) {
            const double w = wv[i], q = qv[i];
            sq += w * q, sqq += w * q * q, sqx += w * q * x[i];
          }
        }
      }
    }
  }
  if (best_s == 0) best_s = 1e-8f, best_b = sp.sym ? -1e-8f * (1 << (sp.bits - 1)) : 0;

  uint8_t qv[128];
  eval(best_s, best_b, qv);
  double err = 0;  // reported error is unweighted
  for (int i = 0; i < n; ++i) {
    const float d = best_s * qv[i] + best_b - x[i];
    err += (double)d * d;
  }
  for (int blk = 0; blk < n / 32; ++blk) {
    uint32_t* wd = words + blk * sp.bits;
    memset(wd, 0, sp.bits * 4);
    for (int j = 0; j < 32; ++j) put_bits(wd, j, sp.bits, qv[blk * 32 + j]);
  }
  *s_out = f32_to_f16(best_s);
  if (b_out) *b_out = f32_to_f16(best_b);
  double ref = 0;
  for (int i = 0; i < n; ++i) ref += (double)x[i] * x[i];
  // "Exact" = only bf16 storage rounding of a QAT grid remains (~2^-9 relative, i.e. ~1e-5 of the
  // energy), versus ~1e-2 for genuine 4-bit rounding.
  *exact = err <= 2e-5 * ref + 1e-12;
  return err;
}

// Weighted affine fit of n values to q in [0, qmax] with w = s*q + b, b <= 0 (q4k stores -min):
// candidate inverse scales around qmax / (hi - lo), each refit by weighted least squares.
void fit_affine_nonpos(const float* x, const float* w, int n, int qmax, float* s_out, float* b_out) {
  float lo = 0, hi = x[0];
  for (int i = 0; i < n; ++i) lo = std::min(lo, x[i]), hi = std::max(hi, x[i]);
  if (hi <= lo) {
    *s_out = 0, *b_out = lo;
    return;
  }
  double best = INFINITY;
  float bs = (hi - lo) / qmax, bb = lo;
  int q[64];
  auto err = [&](float s, float b) {
    double e = 0;
    const float inv = 1.0f / s;
    for (int i = 0; i < n; ++i) {
      q[i] = std::clamp((int)std::lrint((x[i] - b) * inv), 0, qmax);
      const float d = s * q[i] + b - x[i];
      e += (double)w[i] * d * d;
    }
    return e;
  };
  for (int is = -1; is <= 16; ++is) {
    const float iscale = is < 0 ? qmax / (hi - lo) : (qmax - 1.0f + 0.125f * is) / (hi - lo);
    for (int i = 0; i < n; ++i) q[i] = std::clamp((int)std::lrint(iscale * (x[i] - lo)), 0, qmax);
    for (int it = 0; it < 2; ++it) {
      double sw = 0, sq = 0, sqq = 0, sx = 0, sqx = 0;
      for (int i = 0; i < n; ++i) {
        const double ww = w[i], qq = q[i];
        sw += ww, sq += ww * qq, sqq += ww * qq * qq, sx += ww * x[i], sqx += ww * qq * x[i];
      }
      const double D = sw * sqq - sq * sq;
      if (D <= 0) break;
      float s = (float)((sw * sqx - sq * sx) / D), b = (float)((sqq * sx - sq * sqx) / D);
      if (b > 0) {
        b = 0;
        s = sqq > 0 ? (float)(sqx / sqq) : 0;
      }
      if (!(s > 0)) break;
      const double e = err(s, b);
      if (e < best) best = e, bs = s, bb = b;
    }
  }
  *s_out = bs, *b_out = bb;
}

}  // namespace

double quantize_q4k_superblock(const float* x, const float* wt, uint32_t* qw, uint16_t* ds, uint32_t* packed,
                               float* deq) {
  float w[256];
  if (wt) {
    double mean = 0;
    for (int i = 0; i < 256; ++i) mean += wt[i];
    mean = mean / 256 + 1e-30;
    for (int i = 0; i < 256; ++i) w[i] = (float)(wt[i] / mean) + 1e-3f;
  } else {
    for (int i = 0; i < 256; ++i) w[i] = 1.0f;
  }
  // Per 32-value block: best float (scale, -min); then the super-block scales d, dmin chosen by
  // trying candidates around max / 63 and keeping the lowest weighted error after requantizing.
  float s[8], m[8], smax = 0, mmax = 0;
  for (int j = 0; j < 8; ++j) {
    float b;
    fit_affine_nonpos(x + 32 * j, w + 32 * j, 32, 15, &s[j], &b);
    m[j] = -b;
    smax = std::max(smax, s[j]), mmax = std::max(mmax, m[j]);
  }
  auto rnd16 = [](float v) { return f16_to_f32(f32_to_f16(v)); };
  int sc[8], mn[8];
  uint8_t qv[256];
  auto total = [&](float d, float dmin, bool store) {
    double e = 0;
    for (int j = 0; j < 8; ++j) {
      const int a = d > 0 ? std::clamp((int)std::lrint(s[j] / d), 0, 63) : 0;
      const int c = dmin > 0 ? std::clamp((int)std::lrint(m[j] / dmin), 0, 63) : 0;
      const float bs = d * a, bb = -dmin * c, inv = bs > 0 ? 1.0f / bs : 0.0f;
      for (int i = 32 * j; i < 32 * j + 32; ++i) {
        const int q = bs > 0 ? std::clamp((int)std::lrint((x[i] - bb) * inv), 0, 15) : 0;
        const float r = bs * q + bb - x[i];
        e += (double)w[i] * r * r;
        if (store) {
          qv[i] = (uint8_t)q;
          if (deq) deq[i] = bs * q + bb;
        }
      }
      if (store) sc[j] = a, mn[j] = c;
    }
    return e;
  };
  float bd = rnd16(smax / 63), bm = rnd16(mmax / 63);
  double be = total(bd, bm, false);
  for (int k = -10; k <= 10; ++k) {  // d with dmin fixed, then dmin with the best d
    const float d = rnd16(smax / (63 + 1.5f * k));
    const double t = total(d, bm, false);
    if (t < be) be = t, bd = d;
  }
  for (int k = -10; k <= 10; ++k) {
    const float dm = rnd16(mmax / (63 + 1.5f * k));
    const double t = total(bd, dm, false);
    if (t < be) be = t, bm = dm;
  }
  const double e = total(bd, bm, true);
  for (int blk = 0; blk < 8; ++blk) {
    uint32_t* wd = qw + 4 * blk;
    memset(wd, 0, 16);
    for (int j = 0; j < 32; ++j) put_bits(wd, j, 4, qv[32 * blk + j]);
  }
  ds[0] = f32_to_f16(bd);
  ds[1] = f32_to_f16(bm);
  packed[0] = packed[1] = packed[2] = 0;
  for (int j = 0; j < 8; ++j) {
    put_bits(packed, j, 6, (uint32_t)sc[j]);
    put_bits(packed, 8 + j, 6, (uint32_t)mn[j]);
  }
  return e;
}

QuantStats quantize_rows(const float* w, int64_t rows, int64_t cols, const QuantSpec& sp, uint8_t* q,
                         uint16_t* scales, uint16_t* biases, const float* col_weight, bool search) {
  G4_CHECK(cols % sp.group == 0 && sp.group % 32 == 0, "cols %lld not divisible by group %d", (long long)cols,
           sp.group);
  G4_CHECK(!sp.kq() || (sp.bits == 4 && !sp.sym), "q4k is 4-bit affine only");
  const int64_t gpr = cols / sp.group;
  const uint64_t row_q = (uint64_t)cols * sp.bits / 8;
  std::mutex mu;
  QuantStats total;
  std::mutex* mup = &mu;  // blocks capture C++ objects by const copy; capture pointers instead
  QuantStats* totp = &total;
  const int64_t chunk = 64;
  const int64_t nchunks = (rows + chunk - 1) / chunk;
  dispatch_apply((size_t)nchunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
    QuantStats st;
    int64_t r0 = (int64_t)c * chunk, r1 = std::min(rows, r0 + chunk);
    for (int64_t r = r0; r < r1 && sp.kq(); ++r) {
      const float* x = w + r * cols;
      for (int64_t g = 0; g < cols / 256; ++g) {
        const float* xg = x + g * 256;
        float deq[256];
        quantize_q4k_superblock(xg, col_weight ? col_weight + g * 256 : nullptr,
                                (uint32_t*)(q + r * row_q + g * 128), scales + (r * (cols / 256) + g) * 2,
                                (uint32_t*)biases + (r * (cols / 256) + g) * 3, deq);
        for (int i = 0; i < 256; ++i) {
          const double d = deq[i] - xg[i];
          st.sq_err += d * d;
          st.sq_ref += (double)xg[i] * xg[i];
        }
        st.groups++;
      }
    }
    for (int64_t r = r0; r < r1 && !sp.kq(); ++r) {
      const float* x = w + r * cols;
      for (int64_t g = 0; g < gpr; ++g) {
        bool exact;
        const float* xg = x + g * sp.group;
        st.sq_err += quant_group(xg, sp.group, sp, (uint32_t*)(q + r * row_q + g * sp.group * sp.bits / 8),
                                 scales + r * gpr + g, sp.sym ? nullptr : biases + r * gpr + g, &exact,
                                 col_weight ? col_weight + g * sp.group : nullptr, search);
        for (int i = 0; i < sp.group; ++i) st.sq_ref += (double)xg[i] * xg[i];
        st.groups++;
        st.exact_groups += exact;
      }
    }
    std::lock_guard<std::mutex> lk(*mup);
    totp->sq_err += st.sq_err;
    totp->sq_ref += st.sq_ref;
    totp->groups += st.groups;
    totp->exact_groups += st.exact_groups;
  });
  return total;
}

bool detect_sym_grid(const float* w, int64_t rows, int64_t cols, int bits, int group) {
  if (cols % group) return false;
  QuantSpec sp{bits, group, true};
  const int64_t gpr = cols / group;
  int64_t checked = 0, exact = 0;
  std::vector<uint8_t> q(cols * bits / 8 + 64);
  std::vector<uint16_t> s(gpr);
  // Sample ~64 rows spread over the matrix.
  int64_t step = std::max<int64_t>(1, rows / 64);
  for (int64_t r = 0; r < rows; r += step) {
    for (int64_t g = 0; g < gpr; ++g) {
      bool ex;
      quant_group(w + r * cols + g * group, group, sp, (uint32_t*)(q.data() + g * group * bits / 8), &s[g], nullptr,
                  &ex);
      checked++;
      exact += ex;
    }
  }
  return checked > 0 && exact >= checked * 0.995;
}

void dequantize_row(const uint8_t* q, const uint16_t* scales, const uint16_t* biases, int64_t cols,
                    const QuantSpec& sp, float* out) {
  if (sp.kq()) {  // scales / biases point at this row's super-block data
    const uint32_t* pk = (const uint32_t*)biases;
    for (int64_t blk = 0; blk < cols / 32; ++blk) {
      const int64_t sb = blk / 8, j = blk % 8;
      const float d = f16_to_f32(scales[2 * sb]), dmin = f16_to_f32(scales[2 * sb + 1]);
      const float s = d * get_bits(pk + 3 * sb, (int)j, 6), b = -dmin * get_bits(pk + 3 * sb, 8 + (int)j, 6);
      const uint32_t* wd = (const uint32_t*)(q + blk * 16);
      for (int i = 0; i < 32; ++i) out[blk * 32 + i] = s * get_bits(wd, i, 4) + b;
    }
    return;
  }
  const int zero = 1 << (sp.bits - 1);
  for (int64_t blk = 0; blk < cols / 32; ++blk) {
    const uint32_t* wd = (const uint32_t*)(q + blk * 32 * sp.bits / 8);
    int64_t g = blk * 32 / sp.group;
    float s = f16_to_f32(scales[g]);
    float b = sp.sym ? -s * zero : f16_to_f32(biases[g]);
    for (int j = 0; j < 32; ++j) out[blk * 32 + j] = s * get_bits(wd, j, sp.bits) + b;
  }
}

}  // namespace g4
