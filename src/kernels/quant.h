// Bit-unpacking helpers for the 32-value block format described in src/model/quant.h.
#pragma once
#include <metal_stdlib>
using namespace metal;

// Extract value j (compile-time after unrolling) of a BITS-bit block stored in `w` (BITS words).
template <int BITS>
inline uint qbits(thread const uint* w, int j) {
  const int bit = j * BITS;
  const int i = bit >> 5, o = bit & 31;
  uint v = w[i] >> o;
  if (o + BITS > 32) v |= w[i + 1] << (32 - o);
  return v & ((1u << BITS) - 1u);
}

// Load one block's BITS words from device memory.
template <int BITS>
inline void load_block(const device uchar* p, thread uint* w) {
  if (BITS == 4) {
    uint4 v = *(const device uint4*)p;
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
  } else if (BITS == 8) {
    uint4 a = *(const device uint4*)p, b = *((const device uint4*)p + 1);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  } else {
    // 5/6-bit blocks are 20/24 bytes: only 4-byte aligned.
    for (int i = 0; i < BITS; ++i) w[i] = ((const device uint*)p)[i];
  }
}

// 6-bit field at bit offset `bit` of a little-endian uint32 bitstream.
inline uint get6(const device uint* p, uint bit) {
  const uint i = bit >> 5, o = bit & 31;
  uint v = p[i] >> o;
  if (o > 26) v |= p[i + 1] << (32 - o);
  return v & 63u;
}

// Scale and bias (w = s * q + bias) of the 32-value block starting at column k of `row`.
//   GROUP 32/64/128: one fp16 scale (+ fp16 bias, or the symmetric offset) per group.
//   GROUP 256 = "q4k" (k-quant super-blocks of 256 values): S holds (d, dmin) fp16 per super-block,
//     Bz 3 uint32 per super-block packing 8 six-bit scales (bits 6j..) then 8 six-bit mins
//     (bits 48+6j..); block j: s = d * sc_j, bias = -dmin * m_j.
template <int BITS, int GROUP, bool SYM>
inline float2 block_sb(const device half* S, const device half* Bz, uint row, uint K, uint k) {
  if (GROUP == 256) {
    const uint sb = row * (K / 256) + k / 256, j = (k / 32) & 7u;
    const float d = (float)S[2 * sb], dmin = (float)S[2 * sb + 1];
    const device uint* pk = (const device uint*)Bz + 3 * sb;
    return float2(d * (float)get6(pk, 6 * j), -dmin * (float)get6(pk, 48 + 6 * j));
  }
  const ulong g = (ulong)row * (K / GROUP) + k / GROUP;
  const float s = (float)S[g];
  return float2(s, SYM ? -s * (float)(1 << (BITS - 1)) : (float)Bz[g]);
}

// q4k scale / bias with the block's position j in its super-block known (decode: a lane always
// sees the same j, so the 6-bit field offsets are loop-invariant).
inline float2 q4k_sb(const device half* S, const device half* Bz, uint sb, uint j) {
  const float d = (float)S[2 * sb], dmin = (float)S[2 * sb + 1];
  const device uint* pk = (const device uint*)Bz + 3 * sb;
  return float2(d * (float)get6(pk, 6 * j), -dmin * (float)get6(pk, 48 + 6 * j));
}

inline float gelu_tanh(float x) {
  const float k0 = 0.7978845608028654f;  // sqrt(2/pi)
  return 0.5f * x * (1.0f + precise::tanh(k0 * (x + 0.044715f * x * x * x)));
}
