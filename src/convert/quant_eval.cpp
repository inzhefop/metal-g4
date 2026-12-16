// metal-g4 quant-eval: compare 4-bit weight formats on a real checkpoint without building kernels.
//
// For sampled rows of each matrix class in a few layers, every candidate format quantizes and
// dequantizes the weights (CPU, imatrix-weighted search), and the activation-weighted relative
// error  sum_k E[x_k^2] (w - w^)^2 / sum_k E[x_k^2] w^2  is reported. This is the objective that
// predicted the end-to-end KL gain of activation-aware quantization, so it ranks formats cheaply.
//
// Formats (bits per weight incl. scales):
//   q4a_g64  4.50  uniform 16 levels, fp16 scale + bias per 64            (current format)
//   q4a_g32  5.00  same per 32                                             (reference: finer groups)
//   q4k      4.50  256-superblock: fp16 d, dmin; per 32: 6-bit scale, 6-bit min (llama.cpp Q4_K);
//                  d / dmin searched for the lowest weighted error (model/quant.cpp)
//   nl32     4.50  16 non-uniform levels (llama.cpp IQ4_NL table), fp16 scale per 32
//   nlk      4.25  non-uniform levels, 256-superblock fp16 d + 6-bit signed scale per 32 (IQ4_XS)
#include "convert/quant_eval.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <sstream>
#include <vector>

#include "convert/hf.h"
#include "convert/safetensors.h"
#include "model/imatrix.h"
#include "model/quant.h"
#include "util/common.h"

namespace g4 {

namespace {

constexpr float kNL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

float rnd16(float v) { return f16_to_f32(f32_to_f16(v)); }

// Weighted affine fit of n values to q in [0, qmax]: w = s*q + b. Candidate inverse scales around
// qmax/(hi-lo), least-squares refit; if nonpos_bias, b is constrained to <= 0 (Q4_K stores -min).
void fit_affine(const float* x, const float* w, int n, int qmax, bool nonpos_bias, float* s_out, float* b_out) {
  float lo = x[0], hi = x[0];
  for (int i = 0; i < n; ++i) lo = std::min(lo, x[i]), hi = std::max(hi, x[i]);
  if (nonpos_bias) lo = std::min(lo, 0.0f);
  if (hi <= lo) {
    *s_out = 0, *b_out = lo;
    return;
  }
  double best = INFINITY;
  float bs = (hi - lo) / qmax, bb = lo;
  int q[256];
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
      if (nonpos_bias && b > 0) {  // refit the scale with b = 0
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

double affine_err_q(const float* x, const float* w, int n, int qmax, float s, float b, float* out) {
  double e = 0;
  const float inv = s != 0 ? 1.0f / s : 0;
  for (int i = 0; i < n; ++i) {
    const int q = std::clamp((int)std::lrint((x[i] - b) * inv), 0, qmax);
    out[i] = s * q + b;
    const float d = out[i] - x[i];
    e += (double)w[i] * d * d;
  }
  return e;
}

// Non-uniform: nearest table entry for x / d.
inline int nl_code(float v) {
  int best = 0;
  float bd = std::fabs(v - kNL[0]);
  for (int k = 1; k < 16; ++k) {
    const float d = std::fabs(v - kNL[k]);
    if (d < bd) bd = d, best = k;
  }
  return best;
}

// Best scale d for n values on the non-uniform grid (weighted); search over sign and magnitude.
float fit_nl(const float* x, const float* w, int n) {
  float amax = 0, vmax = 0;
  for (int i = 0; i < n; ++i)
    if (std::fabs(x[i]) > amax) amax = std::fabs(x[i]), vmax = x[i];
  if (amax == 0) return 0;
  double best = INFINITY;
  float bd = vmax / kNL[0];
  for (int sign : {-1, 1})
    for (int k = -10; k <= 10; ++k) {
      float d = sign * amax / (127.0f * (1.0f + 0.02f * k));
      for (int it = 0; it < 2; ++it) {
        double num = 0, den = 0, e = 0;
        for (int i = 0; i < n; ++i) {
          const float v = kNL[nl_code(x[i] / d)];
          num += (double)w[i] * x[i] * v, den += (double)w[i] * v * v;
          const float r = d * v - x[i];
          e += (double)w[i] * r * r;
        }
        if (e < best) best = e, bd = d;
        if (den <= 0) break;
        d = (float)(num / den);
      }
    }
  return bd;
}

double nl_err(const float* x, const float* w, int n, float d, float* out) {
  double e = 0;
  for (int i = 0; i < n; ++i) {
    out[i] = d != 0 ? d * kNL[nl_code(x[i] / d)] : 0;
    const float r = out[i] - x[i];
    e += (double)w[i] * r * r;
  }
  return e;
}

// Quantize + dequantize one row (cols multiple of 256) in format f; returns weighted error.
double fake_row(const std::string& f, const float* x, const float* w, int64_t cols, float* out) {
  double e = 0;
  if (f == "q4a_g64" || f == "q4a_g32") {
    const int g = f == "q4a_g64" ? 64 : 32;
    for (int64_t c = 0; c < cols; c += g) {
      float s, b;
      fit_affine(x + c, w + c, g, 15, false, &s, &b);
      e += affine_err_q(x + c, w + c, g, 15, rnd16(s), rnd16(b), out + c);
    }
  } else if (f == "q4k") {  // the converter's implementation (model/quant.cpp)
    for (int64_t c = 0; c < cols; c += 256) {
      uint32_t q[32], pk[3];
      uint16_t ds[2];
      e += quantize_q4k_superblock(x + c, w + c, q, ds, pk, out + c);
    }
  } else if (f == "nl32") {
    for (int64_t c = 0; c < cols; c += 32) e += nl_err(x + c, w + c, 32, rnd16(fit_nl(x + c, w + c, 32)), out + c);
  } else if (f == "nlk") {
    for (int64_t c = 0; c < cols; c += 256) {
      float d[8], amax = 0;
      for (int j = 0; j < 8; ++j) d[j] = fit_nl(x + c + 32 * j, w + c + 32 * j, 32), amax = std::max(amax, std::fabs(d[j]));
      const float D = rnd16(amax / 31);
      for (int j = 0; j < 8; ++j) {
        const int ls = D > 0 ? std::clamp((int)std::lrint(d[j] / D), -32, 31) : 0;
        e += nl_err(x + c + 32 * j, w + c + 32 * j, 32, D * ls, out + c + 32 * j);
      }
    }
  } else {
    die("unknown format %s", f.c_str());
  }
  return e;
}

}  // namespace

void quant_eval(const std::string& source, const std::string& imatrix, const std::string& layers_csv, int rows_max) {
  SafetensorsModel st(hf_resolve(source));
  ActStats im = ActStats::load(imatrix);
  std::string pre;
  for (const char* p : {"model.language_model.", "model.", "language_model.model.", ""})
    if (st.has(std::string(p) + "embed_tokens.weight")) {
      pre = p;
      break;
    }
  const std::vector<std::string> fmts = {"q4a_g64", "q4k", "nl32", "nlk", "q4a_g32"};
  struct Item {
    std::string cls, src;
  };
  std::vector<int> layers;
  std::stringstream ls(layers_csv);
  for (std::string t; std::getline(ls, t, ',');) layers.push_back(std::stoi(t));

  std::map<std::string, std::vector<double>> by_cls;  // class -> per-format error / ref sums
  printf("%-8s %-9s", "layer", "matrix");
  for (auto& f : fmts) printf(" %9s", f.c_str());
  printf("   (activation-weighted relative error, lower is better)\n");
  for (int l : layers) {
    const std::string L = strf("layers.%d.", l);
    const std::vector<Item> items = {{"qkv", L + "self_attn.q_proj.weight"}, {"qkv", L + "self_attn.k_proj.weight"},
                                     {"o", L + "self_attn.o_proj.weight"},   {"gate_up", L + "mlp.gate_proj.weight"},
                                     {"gate_up", L + "mlp.up_proj.weight"},  {"down", L + "mlp.down_proj.weight"}};
    for (auto& it : items) {
      const TensorView& t = st.get(pre + it.src);
      const int64_t rows = std::min<int64_t>(t.shape[0], rows_max), cols = t.shape[1];
      // Evenly spaced sample of rows.
      std::vector<float> w((size_t)rows * cols);
      const int64_t step = t.shape[0] / rows;
      for (int64_t r = 0; r < rows; ++r) t.to_f32(r * step * cols, cols, w.data() + r * cols);
      const float* imp = im.input(it.cls, l);
      std::vector<float> wt(cols);
      double mean = 0;
      for (int64_t k = 0; k < cols; ++k) mean += imp[k];
      mean /= cols;
      for (int64_t k = 0; k < cols; ++k) wt[k] = (float)(imp[k] / mean) + 1e-3f;
      double ref = 0;
      for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < cols; ++k) ref += (double)wt[k] * w[r * cols + k] * w[r * cols + k];
      std::string name = it.src.substr(L.size());
      name = name.substr(name.find('.') + 1);
      name = name.substr(0, name.find('.'));
      printf("%-8d %-9s", l, name.c_str());
      auto& acc = by_cls[it.cls];
      acc.resize(2 * fmts.size(), 0.0);
      for (size_t fi = 0; fi < fmts.size(); ++fi) {
        std::vector<double> errs(rows);
        const float* wp = w.data();
        const float* wtp = wt.data();
        double* ep = errs.data();
        const std::string f = fmts[fi];
        const std::string* fp = &f;
        dispatch_apply((size_t)rows, DISPATCH_APPLY_AUTO, ^(size_t r) {
          std::vector<float> out(cols);
          ep[r] = fake_row(*fp, wp + r * cols, wtp, cols, out.data());
        });
        double e = 0;
        for (double v : errs) e += v;
        printf(" %9.5f", e / ref);
        acc[2 * fi] += e, acc[2 * fi + 1] += ref;
      }
      printf("\n");
      fflush(stdout);
    }
  }
  printf("\nper class (sum):\n");
  for (auto& [cls, acc] : by_cls) {
    printf("%-8s %-9s", "", cls.c_str());
    for (size_t fi = 0; fi < fmts.size(); ++fi) printf(" %9.5f", acc[2 * fi] / acc[2 * fi + 1]);
    printf("\n");
  }
}

}  // namespace g4

namespace g4 {

// ---------------------------------------------------------------------------------------------
// metal-g4 quant-alloc: per-tensor bit allocation under a size budget. For every quantized matrix
// (layer x {qkv, o, gate_up, down}, plus the embedding / LM head), the activation-weighted
// relative error at each candidate precision is measured on sampled rows with the converter's own
// quantizer (imatrix-weighted). Every matrix output passes through a normalisation before it
// reaches the residual stream, so relative error is a common currency across matrices. Upgrades
// are then chosen greedily by error reduction per extra byte until the budget is spent; the result
// is printed as --override / --embed-quant arguments for metal-g4 convert.
void quant_alloc(const std::string& source, const std::string& imatrix, double budget_bytes, int rows_max) {
  SafetensorsModel st(hf_resolve(source));
  ActStats im = ActStats::load(imatrix);
  std::string pre;
  for (const char* p : {"model.language_model.", "model.", "language_model.model.", ""})
    if (st.has(std::string(p) + "embed_tokens.weight")) {
      pre = p;
      break;
    }
  struct Mat {
    std::string cls;
    int layer;
    std::vector<std::string> parts;
    int64_t params = 0;
    std::vector<int> bits;     // candidate precisions, ascending; bits[0] = base
    std::vector<double> err;   // relative weighted error per candidate
    size_t level = 0;          // chosen candidate
  };
  std::vector<Mat> mats;
  mats.push_back({"embed", -1, {"embed_tokens.weight"}, 0, {6, 8}});
  for (int l = 0; l < (int)im.n_layers; ++l) {
    const std::string L = strf("layers.%d.", l);
    std::vector<std::string> qkv = {L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight"};
    if (st.has(pre + L + "self_attn.v_proj.weight")) qkv.push_back(L + "self_attn.v_proj.weight");
    mats.push_back({"qkv", l, qkv, 0, {4, 5, 6}});
    mats.push_back({"o", l, {L + "self_attn.o_proj.weight"}, 0, {4, 5, 6}});
    mats.push_back({"gate_up", l, {L + "mlp.gate_proj.weight", L + "mlp.up_proj.weight"}, 0, {4, 5, 6}});
    mats.push_back({"down", l, {L + "mlp.down_proj.weight"}, 0, {4, 5, 6}});
  }
  auto spec_for = [](int bits) { return bits == 4 ? QuantSpec{4, 256, false} : QuantSpec{bits, 64, false}; };
  double t0 = now_s();
  for (size_t mi = 0; mi < mats.size(); ++mi) {
    Mat& m = mats[mi];
    const float* imp = im.input(m.cls, m.layer);
    // Sample rows evenly from every part (fused matrices: q, k, v / gate, up).
    std::vector<double> e(m.bits.size(), 0.0);
    double ref = 0;
    for (auto& pn : m.parts) {
      const TensorView& t = st.get(pre + pn);
      const int64_t cols = t.shape[1];
      m.params += t.shape[0] * cols;
      const int64_t rows = std::min<int64_t>(t.shape[0], std::max(32, rows_max / (int)m.parts.size()));
      const int64_t step = t.shape[0] / rows;
      std::vector<float> w((size_t)rows * cols), wt(cols), deq(cols);
      for (int64_t r = 0; r < rows; ++r) t.to_f32(r * step * cols, cols, w.data() + r * cols);
      double mean = 0;
      for (int64_t k = 0; k < cols; ++k) mean += imp[k];
      mean /= cols;
      for (int64_t k = 0; k < cols; ++k) wt[k] = (float)(imp[k] / mean) + 1e-3f;
      for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < cols; ++k) ref += (double)wt[k] * w[r * cols + k] * w[r * cols + k];
      for (size_t bi = 0; bi < m.bits.size(); ++bi) {
        const QuantSpec sp = spec_for(m.bits[bi]);
        std::vector<uint8_t> q(sp.q_bytes(rows, cols));
        std::vector<uint16_t> sc(sp.s_bytes(rows, cols) / 2), bz(std::max<uint64_t>(sp.b_bytes(rows, cols) / 2, 1));
        quantize_rows(w.data(), rows, cols, sp, q.data(), sc.data(), bz.data(), wt.data(), true);
        for (int64_t r = 0; r < rows; ++r) {
          dequantize_row(q.data() + r * sp.q_bytes(1, cols), sc.data() + r * (sp.s_bytes(1, cols) / 2),
                         bz.data() + r * (sp.b_bytes(1, cols) / 2), cols, sp, deq.data());
          for (int64_t k = 0; k < cols; ++k) {
            const double d = deq[k] - w[r * cols + k];
            e[bi] += wt[k] * d * d;
          }
        }
      }
      t.release();
    }
    for (size_t bi = 0; bi < m.bits.size(); ++bi) m.err.push_back(e[bi] / ref);
    fprintf(stderr, "\r  measured %zu/%zu matrices  %.0fs   ", mi + 1, mats.size(), now_s() - t0);
  }
  fprintf(stderr, "\n");

  // Greedy: repeatedly take the next upgrade step with the largest error reduction per byte.
  auto bytes_of = [&](const Mat& m, int bits) { return m.params * spec_for(bits).bpw() / 8.0; };
  double spent = 0;
  while (true) {
    int best = -1;
    double best_ratio = 0, best_cost = 0;
    for (size_t i = 0; i < mats.size(); ++i) {
      const Mat& m = mats[i];
      if (m.level + 1 >= m.bits.size()) continue;
      const double cost = bytes_of(m, m.bits[m.level + 1]) - bytes_of(m, m.bits[m.level]);
      const double gain = m.err[m.level] - m.err[m.level + 1];
      if (spent + cost > budget_bytes || gain <= 0) continue;
      if (gain / cost > best_ratio) best_ratio = gain / cost, best = (int)i, best_cost = cost;
    }
    if (best < 0) break;
    mats[best].level++;
    spent += best_cost;
  }

  double base_err = 0, new_err = 0;
  for (auto& m : mats) base_err += m.err[0], new_err += m.err[m.level];
  printf("upgrades (relative weighted error before -> after):\n");
  std::vector<std::string> ov;
  int embed_bits = 0;
  for (auto& m : mats) {
    if (m.level == 0) continue;
    const int b = m.bits[m.level];
    printf("  %-8s layer %2d  q%d -> q%d   %.5f -> %.5f\n", m.cls.c_str(), m.layer, m.bits[0], b, m.err[0], m.err[m.level]);
    if (m.cls == "embed") embed_bits = b;
    else ov.push_back(strf("%s@%d=q%d", m.cls.c_str(), m.layer, b));
  }
  std::string ovs;
  for (size_t i = 0; i < ov.size(); ++i) ovs += (i ? "," : "") + ov[i];
  printf("extra size %.2f GB of %.2f GB budget; summed relative error %.4f -> %.4f\n", spent / kGiB, budget_bytes / kGiB,
         base_err, new_err);
  printf("convert flags:\n  --quant q4k%s%s%s\n", embed_bits ? strf(" --embed-quant q%d", embed_bits).c_str() : "",
         ovs.empty() ? "" : " --override ", ovs.c_str());
}

}  // namespace g4
