// KV-cache element access.
//
// Q8: int8 data [vec][hd] + one fp16 scale per 32 elements [vec][hd/32] (symmetric, absmax/127).
// Per-32 scales instead of one per vector: Gemma 4 V vectors have outlier channels
// (max/rms ~ 6-7), and a per-vector scale raised end-to-end logit KL from 0.004 to 0.053 in
// simulation (tools/reference.py --kv-sim q8vec vs q8g32). The extra cost is 0.5 bit/element.
#pragma once
#include <metal_stdlib>
using namespace metal;
#include "shared.h"

template <int KVT>
struct KV;

template <>
struct KV<G4_KV_Q8> {
  // Load N (<= 32, never crossing a 32-group) consecutive elements starting at element e.
  template <int N>
  static inline void load(const device uchar* data, const device half* scales, uint vec, uint hd, uint e,
                          thread float* out) {
    float s = (float)scales[(ulong)vec * (hd / 32) + e / 32];
    const device char* p = (const device char*)data + (ulong)vec * hd + e;
    for (int i = 0; i < N; ++i) out[i] = s * (float)p[i];
  }
};

template <>
struct KV<G4_KV_F16> {
  template <int N>
  static inline void load(const device uchar* data, const device half* scales, uint vec, uint hd, uint e,
                          thread float* out) {
    const device half* p = (const device half*)data + (ulong)vec * hd + e;
    for (int i = 0; i < N; ++i) out[i] = (float)p[i];
  }
};
