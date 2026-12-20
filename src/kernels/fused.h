// Pieces shared by the stand-alone kernels and the fused decode kernels.
//
// last_tg: "last threadgroup finishes" synchronisation inside one dispatch. Every threadgroup
// calls it once after writing its results; it returns true in exactly one of `total` callers
// (the last to arrive), which then sees all other threadgroups' device writes and runs a small
// follow-up step (here: the per-head Q/K/V prep after the QKV projection) that would otherwise be
// a separate dependent dispatch. The counter is reset by the last threadgroup, so it can be reused
// by the next dispatch (dispatches in a compute encoder run one after another).
#pragma once
#include <metal_stdlib>
using namespace metal;
#include "shared.h"

inline bool last_tg(device atomic_uint* counter, uint total, uint tid, threadgroup uint* flag) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);  // release
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    const uint prev = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    const bool last = prev == total - 1;
    if (last) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    *flag = last ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool last = *flag != 0;
  if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);  // acquire
  return last;
}

// Per-head preparation after the fused QKV projection for head slot `slot_h` of token t, run by
// one simdgroup (see qkv_prep in norm.metal for the layout and the operations).
template <int KVT, int C>
inline void qkv_prep_one(device float* qkv, const device float* q_norm_w, const device float* k_norm_w,
                         device uchar* k_data, device half* k_scale, device uchar* v_data, device half* v_scale,
                         constant AttnParams& p, uint slot_h, uint t, uint lane, uint rope_pos) {
  const uint hd = p.head_dim, half_d = hd / 2;
  const uint pos = p.pos0 + t;  // cache slot (rope_pos: RoPE position, differs in tree mode)
  const uint nh = p.n_heads, kvh = p.kv_heads;
  device float* row = qkv + t * p.qkv_stride;

  // 0 = Q, 1 = K, 2 = V-from-v_proj, 3 = V-from-k_proj (full layers)
  uint kind, h;
  if (slot_h < nh) { kind = 0; h = slot_h; }
  else if (slot_h < nh + kvh) { kind = p.derive_k ? 3 : 1; h = slot_h - nh; }
  else { kind = 2; h = slot_h - nh - kvh; }

  device float* src = kind == 0 ? row + h * hd
                    : (kind == 2 ? row + nh * hd + kvh * hd + h * hd : row + nh * hd + h * hd);
  const uint e0 = lane * C;
  float lo[C], hi[C];
  for (int i = 0; i < C; ++i) {
    lo[i] = src[e0 + i];
    hi[i] = src[half_d + e0 + i];
  }
  float ss = 0.0f;
  for (int i = 0; i < C; ++i) ss += lo[i] * lo[i] + hi[i] * hi[i];
  float inv = rsqrt(simd_sum(ss) / hd + p.eps);
  for (int i = 0; i < C; ++i) {
    lo[i] *= inv;
    hi[i] *= inv;
  }
  if (kind == 0 || kind == 1) {
    const device float* w = kind == 0 ? q_norm_w : k_norm_w;
    for (int i = 0; i < C; ++i) {
      lo[i] *= w[e0 + i];
      hi[i] *= w[half_d + e0 + i];
    }
    // rotate_half RoPE on rotated pairs; pairs >= rope_pairs are identity (partial rotary).
    // inv_freq_j = theta^(-2j/hd) (denominator is the full head_dim for "proportional" too).
    for (int i = 0; i < C; ++i) {
      uint j = e0 + i;
      if (j < p.rope_pairs) {
        float inv_freq = 1.0f / precise::pow(p.rope_theta, (float)(2 * j) / (float)hd);
        float c, s = precise::sincos((float)rope_pos * inv_freq, c);
        float a = lo[i], b = hi[i];
        lo[i] = a * c - b * s;
        hi[i] = b * c + a * s;
      }
    }
  }
  if (kind == 0) {
    for (int i = 0; i < C; ++i) {
      src[e0 + i] = lo[i];
      src[half_d + e0 + i] = hi[i];
    }
    return;
  }

  // Store into the cache.
  device uchar* data = kind == 1 ? k_data : v_data;
  device half* scales = kind == 1 ? k_scale : v_scale;
  const uint slot = p.ring ? pos % p.cap : pos;
  const ulong vec = (ulong)h * p.cap + slot;
  if (KVT == G4_KV_Q8) {
    // One fp16 scale per 32 elements (see kvcache.h for why not per vector). A group spans
    // 32/C lanes in each half; reduce |max| across them with xor-shuffles.
    float alo = 0.0f, ahi = 0.0f;
    for (int i = 0; i < C; ++i) {
      alo = max(alo, fabs(lo[i]));
      ahi = max(ahi, fabs(hi[i]));
    }
    for (ushort m = 1; m < 32 / C; m <<= 1) {
      alo = max(alo, simd_shuffle_xor(alo, m));
      ahi = max(ahi, simd_shuffle_xor(ahi, m));
    }
    // Round the scale to fp16 first so quantisation uses the value attention will dequantise with.
    half slo = (half)(alo / 127.0f), shi = (half)(ahi / 127.0f);
    float islo = (float)slo > 0.0f ? 1.0f / (float)slo : 0.0f;
    float ishi = (float)shi > 0.0f ? 1.0f / (float)shi : 0.0f;
    device char* d = (device char*)data + vec * hd;
    for (int i = 0; i < C; ++i) {
      d[e0 + i] = (char)clamp(rint(lo[i] * islo), -127.0f, 127.0f);
      d[half_d + e0 + i] = (char)clamp(rint(hi[i] * ishi), -127.0f, 127.0f);
    }
    if (e0 % 32 == 0) {
      scales[vec * (hd / 32) + e0 / 32] = slo;
      scales[vec * (hd / 32) + (half_d + e0) / 32] = shi;
    }
  } else {
    device half* d = (device half*)data + vec * hd;
    for (int i = 0; i < C; ++i) {
      d[e0 + i] = (half)lo[i];
      d[half_d + e0 + i] = (half)hi[i];
    }
  }
}
