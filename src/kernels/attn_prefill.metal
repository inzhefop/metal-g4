// Prefill attention on the M5 matrix units (tensor ops), one layer per call sequence:
//
//   q_pack                          Q (roped, in the qkv buffer) -> fp16 [kv_head][T*G][hd]
//   for each key block of KB keys:
//     kv_unpack                     K, V -> fp16 [kv_head][KB][hd]  (full layers: K = rope(V * w))
//     bgemm_qk   (tensor ops)       S = Q . K^T                    [kv_head][T*G][KB] fp32
//     attn_softmax                  causal/window mask, running (m, l), P = exp(S - m) fp16,
//                                   rescale O by exp(m_old - m_new)
//     bgemm_pv   (tensor ops)       O += P . V                     [kv_head][T*G][hd] fp32
//   attn_finalize                   O / l -> attention output (fp32 + bf16 copy for o_proj)
//
// A fused flash-attention kernel does not fit: head_dim 512 needs more than 32 KB of threadgroup
// memory per tile. All operands here live in device memory, so matmul2d runs without staging.
// Precision: Q is fp32 (fp16 Q flipped a sensitive token, KL 0.98 vs 0.2 for the scalar kernel —
// large dot products amplify Q's rounding); K, V and P are fp16 (measured harmless). Accumulation
// is fp32. Tried and rejected: fp32 K (no gain), split-Q fp16 pairs (same cost as fp32 Q), and a
// fused Q.K^T+softmax kernel recomputing scores in 64x64 tiles (slower: the precise score GEMM is
// compute-bound, not bound by the fp32 score round trip).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "kvcache.h"
#include "shared.h"

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr float AP_NEG_BIG = -1e30f;

// Q fp32 [t][qkv_stride] (head h at h*hd) -> q16[z][t*G + g][hd]. Grid: (hd, T*G, kv_heads).
template <typename QT>
kernel void ap_q_pack(const device float* qkv [[buffer(0)]],
                      device QT* q16 [[buffer(1)]],
                      constant APParams& p [[buffer(2)]],
                      uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, r = gid.y, z = gid.z;
  if (d >= p.head_dim || r >= p.T * p.G) return;
  const uint t = r / p.G, g = r % p.G;
  q16[((ulong)z * p.T * p.G + r) * p.head_dim + d] =
      (QT)qkv[(ulong)t * p.qkv_stride + (z * p.G + g) * p.head_dim + d];
}

// Keys kb0 + i, i < KB -> kh/vh [z][i][hd]; out-of-range keys are zero (P is 0 there, and
// 0 * garbage could be NaN). Grid: (hd/2, KB, kv_heads) — one thread per RoPE pair.
template <int KVT, typename QT, typename PT>
kernel void ap_kv_unpack(const device uchar* k_data [[buffer(0)]],
                         const device half* k_scale [[buffer(1)]],
                         const device uchar* v_data [[buffer(2)]],
                         const device half* v_scale [[buffer(3)]],
                         const device float* k_norm_w [[buffer(4)]],
                         const device half2* rope [[buffer(5)]],
                         device QT* kh [[buffer(6)]],
                         device PT* vh [[buffer(7)]],
                         constant APParams& p [[buffer(8)]],
                         uint3 gid [[thread_position_in_grid]]) {
  const uint j = gid.x, i = gid.y, z = gid.z;
  const uint hd = p.head_dim, half_d = hd / 2;
  if (j >= half_d || i >= p.KB) return;
  const ulong o = ((ulong)z * p.KB + i) * hd;
  const uint kp = p.kb0 + i;
  if (kp >= p.k_hi) {
    kh[o + j] = kh[o + half_d + j] = (QT)0;
    vh[o + j] = vh[o + half_d + j] = (PT)0;
    return;
  }
  const uint vec = z * p.cap + (p.ring ? kp % p.cap : kp);
  float vlo, vhi;
  KV<KVT>::template load<1>(v_data, v_scale, vec, hd, j, &vlo);
  KV<KVT>::template load<1>(v_data, v_scale, vec, hd, half_d + j, &vhi);
  float klo, khi;
  if (p.derive_k) {
    const float a = vlo * k_norm_w[j], b = vhi * k_norm_w[half_d + j];
    if (j < p.rope_pairs) {
      const float2 cs = float2(rope[(ulong)kp * p.rope_pairs + j]);
      klo = a * cs.x - b * cs.y;
      khi = b * cs.x + a * cs.y;
    } else {
      klo = a;
      khi = b;
    }
  } else {
    KV<KVT>::template load<1>(k_data, k_scale, vec, hd, j, &klo);
    KV<KVT>::template load<1>(k_data, k_scale, vec, hd, half_d + j, &khi);
  }
  kh[o + j] = (QT)klo;
  kh[o + half_d + j] = (QT)khi;
  vh[o + j] = (PT)vlo;
  vh[o + half_d + j] = (PT)vhi;
}

// Batched device-tensor GEMM: C[z] = A[z] (M x K) * B[z]^T (B stored N x K)        [TRB]
//                             C[z] += A[z] (M x K) * B[z]   (B stored K x N)        [!TRB, ACC]
// Tiles TM x TN; edge tiles are bounds-checked by matmul2d through the tensor extents.
// Grid: (ceil(N/TN), ceil(M/TM), batch). Threadgroup: 128 threads.
template <typename TA, typename TB, bool TRB, bool ACC>
kernel void ap_bgemm(const device TA* A [[buffer(0)]],
                     const device TB* B [[buffer(1)]],
                     device float* C [[buffer(2)]],
                     constant BGemmParams& p [[buffer(3)]],
                     uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int TM = 64, TN = 64;
  const int m0 = tg.y * TM, n0 = tg.x * TN;
  if (m0 >= (int)p.M || n0 >= (int)p.N) return;
  const int mm = min(TM, (int)p.M - m0), nn = min(TN, (int)p.N - n0);
  const device TA* a = A + (ulong)tg.z * p.sa + (ulong)m0 * p.lda;
  device float* c = C + (ulong)tg.z * p.sc + (ulong)m0 * p.ldc + n0;
  auto tA = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
      (device TA*)a, dextents<int32_t, 2>(p.K, mm), array<int32_t, 2>{1, (int32_t)p.lda});
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      c, dextents<int32_t, 2>(nn, mm), array<int32_t, 2>{1, (int32_t)p.ldc});
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, TRB, false,
                                            ACC ? matmul2d_descriptor::mode::multiply_accumulate
                                                : matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  if (TRB) {
    const device TB* b = B + (ulong)tg.z * p.sb + (ulong)n0 * p.ldb;
    auto tB = tensor<device TB, dextents<int32_t, 2>, tensor_inline>(
        (device TB*)b, dextents<int32_t, 2>(p.K, nn), array<int32_t, 2>{1, (int32_t)p.ldb});
    op.run(tA, tB, tC);
  } else {
    const device TB* b = B + (ulong)tg.z * p.sb + n0;
    auto tB = tensor<device TB, dextents<int32_t, 2>, tensor_inline>(
        (device TB*)b, dextents<int32_t, 2>(nn, p.K), array<int32_t, 2>{1, (int32_t)p.ldb});
    op.run(tA, tB, tC);
  }
}

#define AP_BGEMM(TA, TB, TRB, ACC, NAME)                                  \
  template [[host_name(NAME)]] kernel void ap_bgemm<TA, TB, TRB, ACC>(    \
      const device TA*, const device TB*, device float*, constant BGemmParams&, uint3);
AP_BGEMM(float, half, true, false, "ap_bgemm_qk_f32")  // fp32 Q x fp16 K (default)
AP_BGEMM(half, half, true, false, "ap_bgemm_qk_f16")   // fp16 Q x fp16 K (G4_AP_PREC=f16)
AP_BGEMM(half, half, false, true, "ap_bgemm_pv_f16")

// One threadgroup per score row (r, z). Masks the block, updates the row's running max m and sum
// l, writes P (fp16) and rescales the row of O. Grid: (T*G, kv_heads). Threadgroup: 256.
template <typename PT>
kernel void ap_softmax(const device float* S [[buffer(0)]],
                       device PT* P [[buffer(1)]],
                       device float* O [[buffer(2)]],
                       device float* ml [[buffer(3)]],  // [z][T*G][2] = (m, l)
                       constant APParams& p [[buffer(4)]],
                       const device uint* qlim [[buffer(5)]],  // [T] (p.lim): last key per query
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  const uint r = tg.x, z = tg.y;
  const uint R = p.T * p.G;
  const uint qp = p.p0 + r / p.G;
  // Image blocks (sliding layers): a query also sees the later keys of its own block.
  const uint kmax = p.lim ? qlim[r / p.G] : qp;
  const ulong row = (ulong)z * R + r;
  const device float* s = S + row * p.KB;
  device PT* pr = P + row * p.KB;

  auto valid = [&](uint j) {
    const uint kp = p.kb0 + j;
    return kp < p.k_hi && kp <= kmax && (p.window == 0 || kp + p.window > qp);
  };

  float mx = AP_NEG_BIG;
  for (uint j = tid; j < p.kbv; j += 256)
    if (valid(j)) mx = max(mx, s[j]);
  mx = simd_max(mx);
  if (lane == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = red[0];
  for (int i = 1; i < 8; ++i) mx = max(mx, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float m_old = p.first ? AP_NEG_BIG : ml[row * 2], l_old = p.first ? 0.0f : ml[row * 2 + 1];
  const float m_new = max(m_old, mx);
  float sum = 0.0f;
  for (uint j = tid; j < p.kbv; j += 256) {
    const float e = valid(j) ? exp(s[j] - m_new) : 0.0f;
    pr[j] = (PT)e;
    sum += e;
  }
  sum = simd_sum(sum);
  if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0.0f;
  for (int i = 0; i < 8; ++i) sum += red[i];

  // A row with no valid key yet keeps m = NEG_BIG; exp(NEG_BIG - NEG_BIG) = 1 must not leak in.
  const float corr = (p.first || m_old == AP_NEG_BIG) ? 0.0f : exp(m_old - m_new);
  device float* o = O + row * p.head_dim;
  for (uint d = tid; d < p.head_dim; d += 256) o[d] = p.first ? 0.0f : o[d] * corr;
  if (tid == 0) {
    ml[row * 2] = m_new;
    ml[row * 2 + 1] = l_old * corr + sum;
  }
}

// out[t][(z*G+g)*hd + d] = O / l, plus the bf16 copy o_proj's GEMM reads ([t][qdim]).
// Grid: (hd, T*G, kv_heads).
kernel void ap_finalize(const device float* O [[buffer(0)]],
                        const device float* ml [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        device bfloat* out16 [[buffer(3)]],
                        constant APParams& p [[buffer(4)]],
                        uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, r = gid.y, z = gid.z;
  if (d >= p.head_dim || r >= p.T * p.G) return;
  const ulong row = (ulong)z * p.T * p.G + r;
  const float l = ml[row * 2 + 1];
  const float v = l > 0.0f ? O[row * p.head_dim + d] / l : 0.0f;
  const uint t = r / p.G, h = z * p.G + r % p.G;
  out[(ulong)t * p.out_stride + h * p.head_dim + d] = v;
  out16[(ulong)t * p.qdim + h * p.head_dim + d] = (bfloat)v;
}

#define AP_UNPACK(KVT, QT, PT, NAME)                                                                      \
  template [[host_name(NAME)]] kernel void ap_kv_unpack<KVT, QT, PT>(                                    \
      const device uchar*, const device half*, const device uchar*, const device half*, const device float*, \
      const device half2*, device QT*, device PT*, constant APParams&, uint3);
AP_UNPACK(G4_KV_Q8, half, half, "ap_kv_unpack_q8")
AP_UNPACK(G4_KV_F16, half, half, "ap_kv_unpack_f16")

template [[host_name("ap_q_pack_f16")]] kernel void ap_q_pack<half>(const device float*, device half*,
                                                                   constant APParams&, uint3);
template [[host_name("ap_q_pack_f32")]] kernel void ap_q_pack<float>(const device float*, device float*,
                                                                    constant APParams&, uint3);
template [[host_name("ap_softmax_f16")]] kernel void ap_softmax<half>(
    const device float*, device half*, device float*, device float*, constant APParams&, const device uint*, uint2,
    uint, uint, uint);


