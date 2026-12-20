// Multi-token matvec for 2..16 tokens (speculative-decoding verification, short prompt tails) on
// the M5 GPU matrix units:  Y[t][n] = sum_k W[n][k] * X[t][k]
//
// The old small-T path (qmv with grid.y = T) reads and unpacks every weight once per token (T = 4:
// 2.4-2.8x a decode matvec, T = 8: 4.6-5.5x); a 16-token tile of the prefill GEMM is flat in T but
// ~2x+ because it stages the dequantized weight tile through threadgroup memory behind barriers.
// Here each weight block is loaded and unpacked once, by one thread, straight into the left-input
// cooperative tensor of a single-simdgroup matmul2d: no threadgroup memory, no barriers in the K
// loop. The matrix unit does the multiply-adds, so the cost is flat from 1 to 16 tokens
// (measured 2026-12-20, q4k, isolated: qkv ~1.4x, gate_up ~1.6x, down ~1.7-1.9x a decode matvec).
//
// Activations are read in tc_perm order (kernels/shared.h): the hardware's operand layout gives a
// thread the column quad q of four rows, and with that order those 32 columns are exactly block q
// of each row (one 16-byte load per row, the magic-1024 unpack in registers). Producers write the
// permuted bf16 copy (NormParams::bf16_out == 2; MODE 1 writes down's input itself). The layout is
// implementation defined: qmv_tc_probe checks it at engine load (Engine falls back to qmv/GEMM).
//
// Limits found while tuning (see CLAUDE.md): the matrix unit computes at least 16 token columns
// (8 or 4 cost the same), which alone takes ~0.6-0.8x the weights' memory time; fp32 activations
// as the right operand were 4x slower (converted on every run), a linear-layout left operand 3x
// (also converted per run); deeper prefetch (2-3 steps), 8-way K splits, 16-row tiles, a
// double-buffered left operand and loading only T activation rows did not help.
//
// MODE 0: y = W x;  1: GeGLU (W = [gate; up], 2N rows; y = gelu(gate) * up);  2: softcap (logits)
// Each simdgroup owns 32 rows; KS simdgroups of a threadgroup split K (partials reduced through a
// 2 KB threadgroup slot per tile). Grid: (ceil(N / (32 * SG / KS)), 1). Threadgroup: 32 * SG.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "quant.h"
#include "shared.h"

using namespace metal;
using namespace mpp::tensor_ops;

template <int BITS, int GROUP, bool SYM, int MODE, int SG, int KS, typename XE>
kernel void qmv_tc(const device uchar* W [[buffer(0)]],
                   const device half* S [[buffer(1)]],
                   const device half* Bz [[buffer(2)]],
                   const device XE* X [[buffer(3)]],   // [16][K] in tc_perm order, row stride x_stride
                   device float* Y [[buffer(4)]],
                   constant QmvParams& p [[buffer(5)]],
                   device bfloat* Yh [[buffer(6)]],    // MODE 1: bf16 copy of Y in tc_perm order
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr int M = 32, NT = 16, TK = 128;
  constexpr int NMAT = MODE == 1 ? 2 : 1;  // GeGLU: a gate tile and an up tile
  const uint K = p.K, row_bytes = K * BITS / 8;
  const uint tile = tg * (SG / KS) + sg / KS, kpart = sg % KS;
  const uint klen = K / KS, kbeg = kpart * klen;
  const uint n0 = tile * M;

  constexpr auto desc = matmul2d_descriptor(M, NT, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device XE, extents<int32_t, TK, NT>, tensor_inline>;
  auto a = op.template get_left_input_cooperative_tensor<half, XE, float>();
  auto c0 = op.template get_destination_cooperative_tensor<decltype(a), XT, float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(a), XT, float>();
#pragma unroll
  for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f, c1[i] = 0.0f;

  // Element 64h + 8g + 4s + j of `a` is column 16g + 4q + j of row r0 + 8s + 16h (tc_perm).
  const uint quad = (uint)a.get_multidimensional_index((uint16_t)0)[0] >> 2;
  uint rows[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    rows[r] = min(n0 + (uint)a.get_multidimensional_index((uint16_t)(64 * (r >> 1) + 4 * (r & 1)))[1], p.N - 1);
  const array<int32_t, 2> xstr{1, (int32_t)p.x_stride};

  // Steps (matrix m, 128-wide K slice); the next step's blocks load during this step's work.
  const uint nsteps = klen / TK, total = NMAT * nsteps;
  auto load_step = [&](uint st, thread uint (&w)[4][BITS], thread float2 (&sb)[4]) {
    const uint m = st / nsteps, kb = kbeg + (st % nsteps) * TK + 32 * quad;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint row = rows[r] + (m == 1 ? p.N : 0);
      load_block<BITS>(W + (ulong)row * row_bytes + (kb / 32) * (32 * BITS / 8), w[r]);
      sb[r] = block_sb<BITS, GROUP, SYM>(S, Bz, row, K, kb);
    }
  };
  uint wc[4][BITS];
  float2 sc[4];
  load_step(0, wc, sc);
  for (uint st = 0; st < total; ++st) {
    uint wn[4][BITS];
    float2 sn[4];
    if (st + 1 < total) load_step(st + 1, wn, sn);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      // Value v of this thread's block goes to element e0 + 8 (v / 4) + v % 4.
      const int e0 = 64 * (r >> 1) + 4 * (r & 1);
      const half2 hs = half2((half)sc[r].x), hb = half2((half)sc[r].y), k1024 = half2(1024.0h);
      if (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) {  // values 8i + j and 8i + j + 4
            const half2 v = fma(as_type<half2>(((wc[r][i] >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - k1024, hs, hb);
            a[e0 + 16 * i + j] = v.x;
            a[e0 + 16 * i + 8 + j] = v.y;
          }
      } else if (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {  // values 4i, 4i + 2 (lo) and 4i + 1, 4i + 3 (hi)
          const half2 lo = fma(as_type<half2>((wc[r][i] & 0x00FF00FFu) | 0x64006400u) - k1024, hs, hb);
          const half2 hi = fma(as_type<half2>(((wc[r][i] >> 8) & 0x00FF00FFu) | 0x64006400u) - k1024, hs, hb);
          a[e0 + 8 * i + 0] = lo.x, a[e0 + 8 * i + 2] = lo.y, a[e0 + 8 * i + 1] = hi.x, a[e0 + 8 * i + 3] = hi.y;
        }
      } else {
#pragma unroll
        for (int v = 0; v < 32; ++v)
          a[e0 + 8 * (v >> 2) + (v & 3)] = (half)fma(sc[r].x, (float)qbits<BITS>(wc[r], v), sc[r].y);
      }
    }
    const uint m = st / nsteps, k0 = kbeg + (st % nsteps) * TK;
    XT tX((device XE*)X + k0, extents<int32_t, TK, NT>(), xstr);
    if (m == 0) op.run(a, tX, c0);
    else op.run(a, tX, c1);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      sc[r] = sn[r];
      for (int i = 0; i < BITS; ++i) wc[r][i] = wn[r][i];
    }
  }

  if (KS > 1) {  // reduce the K parts partner by partner (same destination layout in every simdgroup)
    threadgroup float red[SG / KS][M * NT];
    threadgroup float* slot = red[sg / KS];
    const uint cap = c0.get_capacity();
    for (int mm = 0; mm < NMAT; ++mm)
      for (uint src = 1; src < (uint)KS; ++src) {
        if (kpart == src)
          for (uint16_t i = 0; i < cap; ++i) slot[i * 32 + lane] = mm == 0 ? c0[i] : c1[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kpart == 0)
          for (uint16_t i = 0; i < cap; ++i) {
            if (mm == 0) c0[i] += slot[i * 32 + lane];
            else c1[i] += slot[i * 32 + lane];
          }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    if (kpart != 0) return;
  }

  // Element-wise store (Y is [token][row]; a strided tensor store does not handle that).
  // Destination index: [0] = token, [1] = row.
#pragma unroll
  for (uint16_t i = 0; i < c0.get_capacity(); ++i)
    if (c0.is_valid_element(i)) {
      const auto ix = c0.get_multidimensional_index(i);
      const uint t = (uint)ix[0], r = n0 + (uint)ix[1];
      if (t >= p.T || r >= p.N) continue;
      float v = c0[i];
      if (MODE == 1) v = gelu_tanh(v) * c1[i];
      if (MODE == 2) v = p.softcap * precise::tanh(v / p.softcap);
      Y[(ulong)t * p.y_stride + r] = v;
      if (MODE == 1) Yh[(ulong)t * p.N + tc_perm(r)] = (bfloat)v;
    }
}

#define QMV_TC_ONE(B, G, SY, MODE, KS, XE, NAME)                                                    \
  template [[host_name(NAME)]] kernel void qmv_tc<B, G, SY, MODE, 4, KS, XE>(                          \
      const device uchar*, const device half*, const device half*, const device XE*, device float*,     \
      constant QmvParams&, device bfloat*, uint, uint, uint);
#define QMV_TC_XE(B, G, SY, XE, X, TAG)                              \
  QMV_TC_ONE(B, G, SY, 0, 1, XE, "qmv_tc_" X "_" TAG)                \
  QMV_TC_ONE(B, G, SY, 0, 2, XE, "qmv_tc_ks2_" X "_" TAG)            \
  QMV_TC_ONE(B, G, SY, 0, 4, XE, "qmv_tc_ks_" X "_" TAG)             \
  QMV_TC_ONE(B, G, SY, 1, 1, XE, "qmv_tc_geglu_" X "_" TAG)          \
  QMV_TC_ONE(B, G, SY, 1, 2, XE, "qmv_tc_geglu_ks2_" X "_" TAG)      \
  QMV_TC_ONE(B, G, SY, 2, 1, XE, "qmv_tc_softcap_" X "_" TAG)
#define QMV_TC_INST(B, G, SY, TAG) QMV_TC_XE(B, G, SY, bfloat, "b", TAG)

QMV_TC_XE(4, 256, false, half, "h", "q4k")  // fp16 activations: tests / perf_tc only
QMV_TC_XE(4, 64, false, half, "h", "q4a_g64")
QMV_TC_INST(4, 32, true, "q4s_g32")
QMV_TC_INST(4, 64, false, "q4a_g64")
QMV_TC_INST(4, 32, false, "q4a_g32")
QMV_TC_INST(4, 128, false, "q4a_g128")
QMV_TC_INST(5, 64, false, "q5a_g64")
QMV_TC_INST(6, 64, false, "q6a_g64")
QMV_TC_INST(8, 64, false, "q8a_g64")
QMV_TC_INST(5, 32, false, "q5a_g32")
QMV_TC_INST(6, 32, false, "q6a_g32")
QMV_TC_INST(8, 32, false, "q8a_g32")
QMV_TC_INST(5, 128, false, "q5a_g128")
QMV_TC_INST(6, 128, false, "q6a_g128")
QMV_TC_INST(8, 128, false, "q8a_g128")
QMV_TC_INST(4, 256, false, "q4k")

// Layout check (Engine load, metal-g4-tests): (column, row) of every element of the left-input
// cooperative tensor qmv_tc uses, out[(lane * 128 + i) * 2 + {0, 1}], -1 for invalid elements.
kernel void qmv_tc_probe(device int* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr auto desc = matmul2d_descriptor(32, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<half, bfloat, float>();
  for (uint16_t i = 0; i < 128; ++i) {
    const bool v = i < a.get_capacity() && a.is_valid_element(i);
    const auto ix = a.get_multidimensional_index(i);
    out[(lane * 128 + i) * 2 + 0] = v ? ix[0] : -1;
    out[(lane * 128 + i) * 2 + 1] = v ? ix[1] : -1;
  }
}
