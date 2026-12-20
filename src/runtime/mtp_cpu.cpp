#include "runtime/mtp_cpu.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "convert/safetensors.h"
#include "util/common.h"
#include "util/json.h"

namespace g4 {

namespace {

void rmsnorm(const float* x, const float* w, int n, float eps, float* out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  const float r = 1.0f / std::sqrt((float)(ss / n) + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * r * (w ? w[i] : 1.0f);
}

// y[rows] = W[rows][cols] x
void matvec(const std::vector<float>& W, int rows, int cols, const float* x, float* y) {
  cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, W.data(), cols, x, 1, 0.0f, y, 1);
}

float gelu_tanh(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

// rotate_half RoPE on pairs (j, j + D/2); pairs >= rotated stay as they are (reference.py rope()).
void rope(float* v, int D, int pos, float theta, int rotated) {
  const int half = D / 2;
  for (int j = 0; j < rotated; ++j) {
    const float inv = 1.0f / std::pow(theta, (float)(2 * j) / (float)D);
    const float ang = (float)pos * inv;
    const float c = std::cos(ang), s = std::sin(ang);
    const float a = v[j], b = v[j + half];
    v[j] = a * c - b * s;
    v[j + half] = b * c + a * s;
  }
}

// One cached vector (head h, slot) -> fp32.
void load_vec(const uint8_t* data, const uint8_t* scale, bool q8, int D, uint64_t vec, float* out) {
  if (q8) {
    const int8_t* d = (const int8_t*)data + vec * D;
    const _Float16* s = (const _Float16*)scale + vec * (D / 32);
    for (int e = 0; e < D; ++e) out[e] = (float)s[e / 32] * d[e];
  } else {
    const _Float16* d = (const _Float16*)data + vec * D;
    for (int e = 0; e < D; ++e) out[e] = (float)d[e];
  }
}

std::vector<float> load(const SafetensorsModel& m, const std::string& name, int64_t numel) {
  const TensorView& t = m.get(name);
  G4_CHECK(t.numel() == numel, "%s: %lld values, expected %lld", name.c_str(), (long long)t.numel(), (long long)numel);
  std::vector<float> v((size_t)numel);
  t.to_f32(0, numel, v.data());
  return v;
}

}  // namespace

MtpDrafter::MtpDrafter(const std::string& dir) {
  std::ifstream f(dir + "/config.json");
  G4_CHECK(f, "%s/config.json not found", dir.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  const Json cfg = Json::parse(ss.str());
  G4_CHECK(cfg.str_or("model_type", "") == "gemma4_assistant", "%s is not a Gemma 4 assistant drafter (model_type %s)",
           dir.c_str(), cfg.str_or("model_type", "?").c_str());
  G4_CHECK(!cfg.has("use_ordered_embeddings") || !cfg["use_ordered_embeddings"].boolean(),
           "drafters with ordered (centroid) embeddings are not supported");
  const Json& tc = cfg["text_config"];
  D_ = (int)tc["hidden_size"].i64();
  F_ = (int)tc["intermediate_size"].i64();
  B_ = (int)cfg["backbone_hidden_size"].i64();
  vocab_ = (int)tc["vocab_size"].i64();
  n_heads_ = (int)tc["num_attention_heads"].i64();
  window_ = (int)tc["sliding_window"].i64();
  eps_ = (float)tc.num_or("rms_norm_eps", 1e-6);
  const Json& rp = tc["rope_parameters"];
  swa_theta_ = (float)rp["sliding_attention"].num_or("rope_theta", 10000.0);
  full_theta_ = (float)rp["full_attention"].num_or("rope_theta", 1e6);
  full_partial_ = (float)rp["full_attention"].num_or("partial_rotary_factor", 1.0);
  const int n_layers = (int)tc["num_hidden_layers"].i64();
  G4_CHECK((int)tc["num_kv_shared_layers"].i64() == n_layers, "drafter layers must all share the target's K/V");
  const int swa_hd = (int)tc["head_dim"].i64(), full_hd = (int)tc["global_head_dim"].i64();

  SafetensorsModel m(dir);
  embed_ = load(m, "model.embed_tokens.weight", (int64_t)vocab_ * D_);
  pre_proj_ = load(m, "pre_projection.weight", (int64_t)D_ * 2 * B_);
  post_proj_ = load(m, "post_projection.weight", (int64_t)B_ * D_);
  norm_ = load(m, "model.norm.weight", D_);
  for (int l = 0; l < n_layers; ++l) {
    Layer L;
    L.full = tc["layer_types"][(size_t)l].str() == "full_attention";
    L.hd = L.full ? full_hd : swa_hd;
    const int qd = n_heads_ * L.hd;
    const std::string p = strf("model.layers.%d.", l);
    L.in_norm = load(m, p + "input_layernorm.weight", D_);
    L.q = load(m, p + "self_attn.q_proj.weight", (int64_t)qd * D_);
    L.q_norm = load(m, p + "self_attn.q_norm.weight", L.hd);
    L.o = load(m, p + "self_attn.o_proj.weight", (int64_t)D_ * qd);
    L.post_attn_norm = load(m, p + "post_attention_layernorm.weight", D_);
    L.pre_ffn_norm = load(m, p + "pre_feedforward_layernorm.weight", D_);
    L.gate = load(m, p + "mlp.gate_proj.weight", (int64_t)F_ * D_);
    L.up = load(m, p + "mlp.up_proj.weight", (int64_t)F_ * D_);
    L.down = load(m, p + "mlp.down_proj.weight", (int64_t)D_ * F_);
    L.post_ffn_norm = load(m, p + "post_feedforward_layernorm.weight", D_);
    if (m.has(p + "layer_scalar")) L.scalar = load(m, p + "layer_scalar", 1)[0];
    layers_.push_back(std::move(L));
  }
}

void MtpDrafter::attention(const Layer& L, const float* q, const Engine::DraftView& v, int n_keys, float* out) const {
  const Engine::DraftKv& kv = L.full ? v.full : v.swa;
  G4_CHECK(kv.hd == L.hd, "drafter head_dim %d != target %d", L.hd, kv.hd);
  const int D = L.hd, G = n_heads_ / kv.kvh;
  // The query sits at position n_keys and sees keys kp > qp - window (as the target's sliding layers).
  const int k_lo = L.full ? 0 : std::max(0, n_keys - window_ + 1);
  G4_CHECK(L.full || k_lo >= v.swa_lo, "sliding keys from %d are no longer cached (ring starts at %d)", k_lo, v.swa_lo);
  const int nk = n_keys - k_lo;
  const int rotated = L.full ? (int)(full_partial_ * D) / 2 : D / 2;
  struct Ctx {
    const Layer* L;
    const Engine::DraftView* v;
    const Engine::DraftKv* kv;
    const float* q;
    float* out;
    int D, G, k_lo, nk, rotated;
    float theta;
  } ctx{&L, &v, &kv, q, out, D, G, k_lo, nk, rotated, full_theta_};
  dispatch_apply_f((size_t)kv.kvh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, [](void* p, size_t h) {
    const Ctx& c = *(const Ctx*)p;
    const int D = c.D;
    std::vector<float> K((size_t)c.nk * D), V((size_t)c.nk * D);
    for (int i = 0; i < c.nk; ++i) {
      const int pos = c.k_lo + i;
      const uint64_t vec = (uint64_t)h * c.kv->cap + (uint64_t)pos % c.kv->cap;
      float* vv = &V[(size_t)i * D];
      load_vec(c.kv->v_data, c.kv->v_scale, c.v->q8, D, vec, vv);
      float* kk = &K[(size_t)i * D];
      if (c.L->full) {  // K = rope(V * k_norm)
        for (int e = 0; e < D; ++e) kk[e] = vv[e] * c.v->full_k_norm[e];
        rope(kk, D, pos, c.theta, c.rotated);
      } else {
        load_vec(c.kv->k_data, c.kv->k_scale, c.v->q8, D, vec, kk);
      }
    }
    std::vector<float> s((size_t)c.nk);
    for (int g = 0; g < c.G; ++g) {
      const int head = (int)h * c.G + g;
      const float* qh = c.q + (size_t)head * D;
      float mx = -INFINITY;
      for (int i = 0; i < c.nk; ++i) {
        float d = 0;
        for (int e = 0; e < D; ++e) d += qh[e] * K[(size_t)i * D + e];
        s[i] = d;  // attention scale 1.0
        mx = std::max(mx, d);
      }
      double sum = 0;
      for (int i = 0; i < c.nk; ++i) sum += (s[i] = std::exp(s[i] - mx));
      float* o = c.out + (size_t)head * D;
      std::fill(o, o + D, 0.0f);
      for (int i = 0; i < c.nk; ++i) {
        const float w = (float)(s[i] / sum);
        for (int e = 0; e < D; ++e) o[e] += w * V[(size_t)i * D + e];
      }
    }
  });
}

void MtpDrafter::step(const float* in_emb, const float* in_hidden, const Engine::DraftView& v, int qpos, int n_keys,
                      float* logits, float* hidden_out) {
  std::vector<float> in((size_t)2 * B_), x(D_), xn(D_), t(D_), q, o, g(F_), u(F_);
  std::copy(in_emb, in_emb + B_, in.begin());
  std::copy(in_hidden, in_hidden + B_, in.begin() + B_);
  matvec(pre_proj_, D_, 2 * B_, in.data(), x.data());
  for (const Layer& L : layers_) {
    const int qd = n_heads_ * L.hd;
    q.assign(qd, 0.0f);
    o.assign(qd, 0.0f);
    rmsnorm(x.data(), L.in_norm.data(), D_, eps_, xn.data());
    matvec(L.q, qd, D_, xn.data(), q.data());
    const int rotated = L.full ? (int)(full_partial_ * L.hd) / 2 : L.hd / 2;
    for (int h = 0; h < n_heads_; ++h) {
      float* qh = &q[(size_t)h * L.hd];
      rmsnorm(qh, L.q_norm.data(), L.hd, eps_, qh);
      rope(qh, L.hd, qpos, L.full ? full_theta_ : swa_theta_, rotated);
    }
    attention(L, q.data(), v, n_keys, o.data());
    matvec(L.o, D_, qd, o.data(), t.data());
    rmsnorm(t.data(), L.post_attn_norm.data(), D_, eps_, t.data());
    for (int i = 0; i < D_; ++i) x[i] += t[i];
    rmsnorm(x.data(), L.pre_ffn_norm.data(), D_, eps_, xn.data());
    matvec(L.gate, F_, D_, xn.data(), g.data());
    matvec(L.up, F_, D_, xn.data(), u.data());
    for (int i = 0; i < F_; ++i) g[i] = gelu_tanh(g[i]) * u[i];
    matvec(L.down, D_, F_, g.data(), t.data());
    rmsnorm(t.data(), L.post_ffn_norm.data(), D_, eps_, t.data());
    for (int i = 0; i < D_; ++i) x[i] = (x[i] + t[i]) * L.scalar;
  }
  rmsnorm(x.data(), norm_.data(), D_, eps_, xn.data());
  matvec(embed_, vocab_, D_, xn.data(), logits);
  matvec(post_proj_, B_, D_, xn.data(), hidden_out);
}

}  // namespace g4
