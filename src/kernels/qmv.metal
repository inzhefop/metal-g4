// Quantized matrix-vector product for decode (memory-bandwidth bound).
//
// Each simdgroup owns R consecutive output rows. Lanes stride over 32-value blocks of the row, so
// one iteration of a simdgroup reads a contiguous 32*BITS*4-byte span per row (fully coalesced).
// The x block (32 floats) and its sum are loaded once per iteration and reused for all R rows.
//
// MODE 0: y = W x
// MODE 1: GeGLU — W holds [gate; up] (2N rows); y[n] = gelu_tanh(gate[n]) * up[n]
// MODE 2: logits — y = softcap * tanh(W x / softcap)
//
// KSPLIT: all SG simdgroups share the same R rows and split K between them (partial sums reduced
// through threadgroup memory). Used for narrow-output matrices (o_proj, down_proj: N = 5376 with
// K up to 21504) so the grid has 4x more threadgroups to hide memory latency.
//
// Grid: (ceil(N / (R*SG)), T), or (ceil(N / R), T) with KSPLIT. Threadgroup: SG simdgroups.
//
// qmv1_* (decode gate_up and down): one row per threadgroup, 8 simdgroups splitting K (R = 1,
// SG = 8, KSPLIT). Alone these run at ~580-595 GB/s vs ~537 for 4 rows x 4 simdgroups; in the
// full decode chain they save ~2 ms per token on gate_up + down. Not used for qkv / o / lm_head:
// one row per threadgroup re-reads x 4x as often (L2 traffic), and in the chain that made o
// slower (+1.2 ms) and the fused qkv + prep much slower (+7.6 ms: 256 atomic arrivals per head).
#include "fused.h"
#include "quant.h"
#include "shared.h"

// The product itself; no early returns so fused kernels can synchronise afterwards. `red`:
// threadgroup scratch of SG * 2R floats (KSPLIT only).
template <int BITS, int GROUP, bool SYM, int MODE, int R, int SG, bool KSPLIT>
inline void qmv_impl(const device uchar* W, const device half* S, const device half* Bz, const device float* x,
                     device float* y, constant QmvParams& p, uint2 tg, uint sg, uint lane, threadgroup float* red) {
  const uint K = p.K;
  const uint nb = K / 32;                 // blocks per row
  const uint row_bytes = K * BITS / 8;
  const uint n0 = KSPLIT ? tg.x * R : (tg.x * SG + sg) * R;
  const bool active = n0 < p.N;
  const uint t = tg.y;
  const device float* xt = x + t * p.x_stride;

  constexpr int NR = (MODE == 1) ? 2 * R : R;  // gate rows + up rows for GeGLU
  uint rows[NR];
  for (int r = 0; r < R; ++r) {
    uint n = min(n0 + r, p.N - 1);  // clamp: tail rows recompute the last row, never stored
    rows[r] = n;
    if (MODE == 1) rows[R + r] = n + p.N;
  }

  float acc[NR];
  for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

  for (uint b = KSPLIT ? sg * 32 + lane : lane; active && b < nb; b += KSPLIT ? 32 * SG : 32) {
    float xv[32];
    float xsum = 0.0f;
    const device float4* xp = (const device float4*)(xt + b * 32);
    for (int i = 0; i < 8; ++i) {
      float4 v = xp[i];
      xv[4 * i + 0] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
      xsum += v.x + v.y + v.z + v.w;
    }
    for (int r = 0; r < NR; ++r) {
      uint w[BITS];
      load_block<BITS>(W + rows[r] * row_bytes + b * (32 * BITS / 8), w);
      float d = 0.0f;
      if (BITS == 4) {
        // OR two nibbles into the mantissa of 1024.0h: as_type<half2> gives (1024 + q) for both
        // values with no integer->float conversion, and the subtraction is exact (q in [0, 15]).
        // Word i holds values 8i..8i+7; (w >> 4j) & 0x000F000F yields values 8i+j and 8i+j+4.
        for (int i = 0; i < 4; ++i)
          for (int jj = 0; jj < 4; ++jj) {
            const half2 q = as_type<half2>(((w[i] >> (4 * jj)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            d = fma((float)q.x, xv[8 * i + jj], d);
            d = fma((float)q.y, xv[8 * i + jj + 4], d);
          }
      } else {
        for (int j = 0; j < 32; ++j) d = fma((float)qbits<BITS>(w, j), xv[j], d);
      }
      if (SYM) {
        const float s = (float)S[rows[r] * (K / GROUP) + b * 32 / GROUP];
        acc[r] += s * (d - (float)(1 << (BITS - 1)) * xsum);
      } else if (GROUP == 256) {  // b % 8 == lane % 8 for every b this lane visits
        const float2 sb = q4k_sb(S, Bz, rows[r] * (K / 256) + b / 8, lane & 7u);
        acc[r] += sb.x * d + sb.y * xsum;
      } else {
        const float2 sb = block_sb<BITS, GROUP, SYM>(S, Bz, rows[r], K, b * 32);
        acc[r] += sb.x * d + sb.y * xsum;
      }
    }
  }

  for (int r = 0; r < NR; ++r) acc[r] = simd_sum(acc[r]);
  bool store = active && lane == 0;
  if (KSPLIT) {
    if (lane == 0)
      for (int r = 0; r < NR; ++r) red[sg * NR + r] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < NR; ++r) {
      float v = 0.0f;
      for (int k = 0; k < SG; ++k) v += red[k * NR + r];
      acc[r] = v;
    }
    store = store && sg == 0;
  }
  if (store) {
    device float* yt = y + t * p.y_stride;
    for (int r = 0; r < R; ++r) {
      uint n = n0 + r;
      if (n >= p.N) break;
      float v = acc[r];
      if (MODE == 1) v = gelu_tanh(v) * acc[R + r];
      if (MODE == 2) v = p.softcap * precise::tanh(v / p.softcap);
      yt[n] = v;
    }
  }
}

template <int BITS, int GROUP, bool SYM, int MODE, int R, int SG, bool KSPLIT>
kernel void qmv(const device uchar* W [[buffer(0)]],
                const device half* S [[buffer(1)]],
                const device half* Bz [[buffer(2)]],
                const device float* x [[buffer(3)]],
                device float* y [[buffer(4)]],
                constant QmvParams& p [[buffer(5)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[SG * 2 * R];
  qmv_impl<BITS, GROUP, SYM, MODE, R, SG, KSPLIT>(W, S, Bz, x, y, p, tg, sg, lane, red);
}

// Decode (T = 1) QKV projection with the per-head preparation fused in: when the last of the
// threadgroups covering a head slot (hd rows) finishes, its first simdgroup runs qkv_prep for that
// slot (norm, RoPE, KV-cache store). counter[slot]. Grid: (ceil(N / 16)), 128 threads.
template <int BITS, int GROUP, bool SYM, int KVT, int C>
kernel void qmv_prep(const device uchar* W [[buffer(0)]],
                     const device half* S [[buffer(1)]],
                     const device half* Bz [[buffer(2)]],
                     const device float* x [[buffer(3)]],
                     device float* qkv [[buffer(4)]],
                     constant QmvParams& p [[buffer(5)]],
                     const device float* q_norm_w [[buffer(6)]],
                     const device float* k_norm_w [[buffer(7)]],
                     device uchar* k_data [[buffer(8)]],
                     device half* k_scale [[buffer(9)]],
                     device uchar* v_data [[buffer(10)]],
                     device half* v_scale [[buffer(11)]],
                     constant AttnParams& ap [[buffer(12)]],
                     device atomic_uint* counter [[buffer(13)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HD = 64 * C, ROWS_TG = 16;
  threadgroup uint flag;
  qmv_impl<BITS, GROUP, SYM, 0, 4, 4, false>(W, S, Bz, x, qkv, p, tg, sg, lane, nullptr);
  const uint slot = tg.x * ROWS_TG / HD;
  if (!last_tg(counter + slot, HD / ROWS_TG, tid, &flag)) return;
  if (sg == 0) qkv_prep_one<KVT, C>(qkv, q_norm_w, k_norm_w, k_data, k_scale, v_data, v_scale, ap, slot, 0, lane, ap.pos0);
}

#define QMV_INST_K(B, G, SY, M, KS, NAME)                                                            \
  template [[host_name(NAME)]] kernel void qmv<B, G, SY, M, 4, 4, KS>(                             \
      const device uchar*, const device half*, const device half*, const device float*, device float*, \
      constant QmvParams&, uint2, uint, uint);
#define QMV_INST(B, G, SY, M, NAME) QMV_INST_K(B, G, SY, M, false, NAME)
#define QMV1_INST(B, G, SY, M, NAME)                                                              \
  template [[host_name(NAME)]] kernel void qmv<B, G, SY, M, 1, 8, true>(                           \
      const device uchar*, const device half*, const device half*, const device float*, device float*, \
      constant QmvParams&, uint2, uint, uint);

#define QMV_FUSED(B, G, SY, TAG)                                                                   \
  QMV_PREP(B, G, SY, G4_KV_Q8, 4, "qmv_prep_q8_hd256_" TAG)                                          \
  QMV_PREP(B, G, SY, G4_KV_Q8, 8, "qmv_prep_q8_hd512_" TAG)                                          \
  QMV_PREP(B, G, SY, G4_KV_F16, 4, "qmv_prep_f16_hd256_" TAG)                                        \
  QMV_PREP(B, G, SY, G4_KV_F16, 8, "qmv_prep_f16_hd512_" TAG)
#define QMV_PREP(B, G, SY, KVT, C, NAME)                                                          \
  template [[host_name(NAME)]] kernel void qmv_prep<B, G, SY, KVT, C>(                            \
      const device uchar*, const device half*, const device half*, const device float*, device float*, \
      constant QmvParams&, const device float*, const device float*, device uchar*, device half*,  \
      device uchar*, device half*, constant AttnParams&, device atomic_uint*, uint2, uint, uint, uint);

#define QMV_ALL_MODES(B, G, SY, TAG) \
  QMV_INST(B, G, SY, 0, "qmv_" TAG)  \
  QMV_INST_K(B, G, SY, 0, true, "qmv_ks_" TAG) \
  QMV_INST(B, G, SY, 1, "qmv_geglu_" TAG) \
  QMV_INST(B, G, SY, 2, "qmv_softcap_" TAG) \
  QMV1_INST(B, G, SY, 0, "qmv1_" TAG) \
  QMV1_INST(B, G, SY, 1, "qmv1_geglu_" TAG) \
  QMV_FUSED(B, G, SY, TAG)

QMV_ALL_MODES(4, 32, true, "q4s_g32")
QMV_ALL_MODES(4, 64, false, "q4a_g64")
QMV_ALL_MODES(4, 32, false, "q4a_g32")
QMV_ALL_MODES(4, 128, false, "q4a_g128")
QMV_ALL_MODES(5, 64, false, "q5a_g64")
QMV_ALL_MODES(6, 64, false, "q6a_g64")
QMV_ALL_MODES(8, 64, false, "q8a_g64")
QMV_ALL_MODES(5, 32, false, "q5a_g32")
QMV_ALL_MODES(6, 32, false, "q6a_g32")
QMV_ALL_MODES(8, 32, false, "q8a_g32")
QMV_ALL_MODES(5, 128, false, "q5a_g128")
QMV_ALL_MODES(6, 128, false, "q6a_g128")
QMV_ALL_MODES(8, 128, false, "q8a_g128")
QMV_ALL_MODES(4, 256, false, "q4k")
