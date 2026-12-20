// Element-wise / normalisation kernels: embedding lookup, RMSNorm, fused residual+norm,
// per-head Q/K/V preparation (norm + RoPE + KV-cache quantised store), GeGLU.
#include "fused.h"
#include "kvcache.h"
#include "quant.h"
#include "shared.h"

constant constexpr uint NT = 1024;  // threads per row-reduction threadgroup

// Block-wide sum over NT threads (32 simdgroups).
inline float tg_sum(float v, threadgroup float* scratch, uint tid, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float r = simd_sum(lane < NT / 32 ? scratch[lane] : 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// ---------------------------------------------------------------------------------------------
// x[t] = dequant(embed[token[t]]) * scale.   Grid: (D/32, T), 32 threads per threadgroup.
// A token with the top bit set is an image soft token: x[t] = img[t] (unscaled, as Gemma 4 does).
template <int BITS, int GROUP, bool SYM>
kernel void embed(const device uchar* W [[buffer(0)]],
                  const device half* S [[buffer(1)]],
                  const device half* Bz [[buffer(2)]],
                  const device uint* tokens [[buffer(3)]],
                  device float* x [[buffer(4)]],
                  constant NormParams& p [[buffer(5)]],
                  const device float* img [[buffer(6)]],
                  uint2 gid [[thread_position_in_grid]]) {
  const uint b = gid.x, t = gid.y;
  const uint D = p.D;
  if (b >= D / 32) return;
  const uint row = tokens[t];
  if (row & 0x80000000u) {
    for (int j = 0; j < 32; ++j) x[t * D + b * 32 + j] = img[(ulong)t * D + b * 32 + j];
    return;
  }
  uint w[BITS];
  load_block<BITS>(W + (ulong)row * (D * BITS / 8) + b * (32 * BITS / 8), w);
  const float2 sb = block_sb<BITS, GROUP, SYM>(S, Bz, row, D, b * 32);
  device float* xr = x + t * D + b * 32;
  for (int j = 0; j < 32; ++j) xr[j] = fma(sb.x, (float)qbits<BITS>(w, j), sb.y) * p.scale;
}

#define EMBED_INST(B, G, SY, TAG)                                                             \
  template [[host_name("embed_" TAG)]] kernel void embed<B, G, SY>(                         \
      const device uchar*, const device half*, const device half*, const device uint*, device float*, \
      constant NormParams&, const device float*, uint2);
EMBED_INST(4, 32, true, "q4s_g32")
EMBED_INST(4, 64, false, "q4a_g64")
EMBED_INST(4, 32, false, "q4a_g32")
EMBED_INST(4, 128, false, "q4a_g128")
EMBED_INST(5, 64, false, "q5a_g64")
EMBED_INST(6, 64, false, "q6a_g64")
EMBED_INST(8, 64, false, "q8a_g64")
EMBED_INST(5, 32, false, "q5a_g32")
EMBED_INST(6, 32, false, "q6a_g32")
EMBED_INST(8, 32, false, "q8a_g32")
EMBED_INST(5, 128, false, "q5a_g128")
EMBED_INST(6, 128, false, "q6a_g128")
EMBED_INST(8, 128, false, "q8a_g128")
EMBED_INST(4, 256, false, "q4k")

// ---------------------------------------------------------------------------------------------
// out[t] = rmsnorm(x[t]) * w.   Grid: (T), NT threads.
kernel void rmsnorm(const device float* x [[buffer(0)]],
                    const device float* w [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant NormParams& p [[buffer(3)]],
                    device bfloat* out16 [[buffer(4)]],
                    uint t [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[NT / 32];
  const device float* xr = x + t * p.D;
  float ss = 0.0f;
  for (uint i = tid; i < p.D; i += NT) ss += xr[i] * xr[i];
  float inv = rsqrt(tg_sum(ss, scratch, tid, sg, lane) / p.D + p.eps);
  device float* o = out + t * p.D;
  for (uint i = tid; i < p.D; i += NT) {
    const float v = xr[i] * inv * w[i];
    o[i] = v;
    if (p.bf16_out) out16[t * p.D + (p.bf16_out == 2 ? tc_perm(i) : i)] = (bfloat)v;
  }
}

// Fused residual step:
//   x[t]  = (x[t] + rmsnorm(branch[t]) * w_branch) * scale[0]
//   xn[t] = rmsnorm(x[t]) * w_next
// Used after attention (scale = 1) and after the MLP (scale = layer_scalar, w_next = next
// layer's input norm or the final norm). Grid: (T), NT threads. D <= NT * 8.
kernel void add_norm(device float* x [[buffer(0)]],
                     const device float* branch [[buffer(1)]],
                     const device float* w_branch [[buffer(2)]],
                     const device float* w_next [[buffer(3)]],
                     device float* xn [[buffer(4)]],
                     const device float* scale [[buffer(5)]],
                     constant NormParams& p [[buffer(6)]],
                     device bfloat* xn16 [[buffer(7)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[NT / 32];
  constexpr int PER = 8;
  const uint D = p.D;
  const device float* br = branch + t * p.in_stride;
  device float* xr = x + t * D;
  float bv[PER];
  float ss = 0.0f;
  for (int k = 0; k < PER; ++k) {
    uint i = tid + k * NT;
    bv[k] = i < D ? br[i] : 0.0f;
    ss += bv[k] * bv[k];
  }
  float inv_b = rsqrt(tg_sum(ss, scratch, tid, sg, lane) / D + p.eps);
  const float s = scale[0];
  float xv[PER];
  ss = 0.0f;
  for (int k = 0; k < PER; ++k) {
    uint i = tid + k * NT;
    if (i < D) {
      xv[k] = (xr[i] + bv[k] * inv_b * w_branch[i]) * s;
      xr[i] = xv[k];
    } else {
      xv[k] = 0.0f;
    }
    ss += xv[k] * xv[k];
  }
  float inv_x = rsqrt(tg_sum(ss, scratch, tid, sg, lane) / D + p.eps);
  device float* o = xn + t * D;
  for (int k = 0; k < PER; ++k) {
    uint i = tid + k * NT;
    if (i < D) {
      const float v = xv[k] * inv_x * w_next[i];
      o[i] = v;
      if (p.bf16_out) xn16[t * D + (p.bf16_out == 2 ? tc_perm(i) : i)] = (bfloat)v;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Per-head preparation after the fused QKV projection. One simdgroup per (head slot, token).
// Head slots: [0, n_heads) = Q, then kv_heads K slots, then (sliding only) kv_heads V slots.
// Each lane owns c = hd/64 elements in each half of the head so RoPE pairs (i, i+hd/2) are local.
//   Q:            q = rope(rmsnorm(q) * q_norm_w)        -> written back in place (qkv buffer)
//   K (sliding):  k = rope(rmsnorm(k) * k_norm_w)        -> K cache
//   V (sliding):  v = rmsnorm(v)                          -> V cache
//   K (full):     v = rmsnorm(k_raw)                      -> V cache (K re-derived in attention)
// RoPE angles are computed exactly in fp32 here (once per head per token).
// Grid: (n_heads + kv_heads * (derive_k ? 1 : 2), T); 32 threads per threadgroup.
template <int KVT, int C>
kernel void qkv_prep(device float* qkv [[buffer(0)]],
                     const device float* q_norm_w [[buffer(1)]],
                     const device float* k_norm_w [[buffer(2)]],
                     device uchar* k_data [[buffer(4)]],
                     device half* k_scale [[buffer(5)]],
                     device uchar* v_data [[buffer(6)]],
                     device half* v_scale [[buffer(7)]],
                     constant AttnParams& p [[buffer(8)]],
                     const device TreeInfo& tr [[buffer(9)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  qkv_prep_one<KVT, C>(qkv, q_norm_w, k_norm_w, k_data, k_scale, v_data, v_scale, p, tg.x, tg.y, lane,
                       p.tree ? tr.tpos[tg.y] : p.pos0 + tg.y);
}

#define PREP_INST(KVT, C, TAG)                                                                      \
  template [[host_name("qkv_prep_" TAG)]] kernel void qkv_prep<KVT, C>(                           \
      device float*, const device float*, const device float*, device uchar*, device half*,         \
      device uchar*, device half*, constant AttnParams&, const device TreeInfo&, uint2, uint);
PREP_INST(G4_KV_Q8, 4, "q8_hd256")
PREP_INST(G4_KV_Q8, 8, "q8_hd512")
PREP_INST(G4_KV_F16, 4, "f16_hd256")
PREP_INST(G4_KV_F16, 8, "f16_hd512")

// ---------------------------------------------------------------------------------------------
// h[t][i] = gelu_tanh(gu[t][i]) * gu[t][N + i]  (prefill path; decode fuses this into qmv).
kernel void geglu(const device float* gu [[buffer(0)]],
                  device float* h [[buffer(1)]],
                  constant NormParams& p [[buffer(2)]],
                  device bfloat* h16 [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x, t = gid.y;
  if (i >= p.D) return;
  const device float* r = gu + (ulong)t * 2 * p.D;
  const float v = gelu_tanh(r[i]) * r[p.D + i];
  h[(ulong)t * p.D + i] = v;
  if (p.bf16_out) h16[(ulong)t * p.D + i] = (bfloat)v;
}

// out16[t][i] = bf16(in[t][i]) for i < D (in row stride in_stride, out row stride D).
kernel void to_bf16(const device float* in [[buffer(0)]],
                    device bfloat* out16 [[buffer(1)]],
                    constant NormParams& p [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.D) return;
  out16[(ulong)gid.y * p.D + (p.bf16_out == 2 ? tc_perm(gid.x) : gid.x)] = (bfloat)in[(ulong)gid.y * p.in_stride + gid.x];
}

// In-place final-logit softcap over [T][vocab]: y = c * tanh(y / c).
kernel void softcap(device float* y [[buffer(0)]],
                    constant NormParams& p [[buffer(1)]],
                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.D) return;
  device float* v = y + (ulong)gid.y * p.D + gid.x;
  *v = p.scale * precise::tanh(*v / p.scale);
}

// ---------------------------------------------------------------------------------------------
// Calibration (metal-g4 calib): stats[d] += sum_t x[t][d]^2 over T rows of stride in_stride.
// Grid: D threads.
kernel void accum_sq(const device float* x [[buffer(0)]],
                     device float* stats [[buffer(1)]],
                     constant NormParams& p [[buffer(2)]],
                     uint d [[thread_position_in_grid]]) {
  if (d >= p.D) return;
  float s = 0.0f;
  for (uint t = 0; t < p.T; ++t) {
    const float v = x[t * p.in_stride + d];
    s += v * v;
  }
  stats[d] += s;
}
