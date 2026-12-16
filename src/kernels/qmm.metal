// Quantized matrix-matrix product for prefill: Y[t][n] = sum_k X[t][k] * W[n][k].
//
// v1: straightforward simdgroup-matrix GEMM in fp32 (fp32 avoids Gemma's large-activation
// overflow risk in fp16). Tile BM=32 tokens x BN=64 rows x BK=32; 4 simdgroups in a 2x2 layout,
// each owning a 16x32 sub-tile (2x4 8x8 accumulators). Weights are dequantized into threadgroup
// memory once per tile and shared by all 32 tokens.
//
// T is padded to a multiple of 32 by the host (activation buffers are sized for the max chunk),
// so there is no row masking; padded rows produce unused values.
//
// Grid: (N / 64, ceil(T / 32)). Threadgroup: 128 threads.
#include "quant.h"
#include "shared.h"

constant constexpr int BM = 32, BN = 64, BK = 32;

template <int BITS, int GROUP, bool SYM>
kernel void qmm(const device uchar* W [[buffer(0)]],
                const device half* S [[buffer(1)]],
                const device half* Bz [[buffer(2)]],
                const device float* X [[buffer(3)]],
                device float* Y [[buffer(4)]],
                constant QmvParams& p [[buffer(5)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float Xs[BM][BK + 4];
  threadgroup float Ws[BN][BK + 4];

  const uint K = p.K;
  const uint row_bytes = K * BITS / 8;
  const uint n_base = tg.x * BN;
  const uint t_base = tg.y * BM;

  const uint sm = (sg >> 1) * 16;  // token offset of this simdgroup's sub-tile
  const uint sn = (sg & 1) * 32;   // row offset

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  // Dequant assignment: 64 rows x 1 block, two threads per block (16 values each).
  const uint dq_row = tid >> 1, dq_half = tid & 1;
  const uint wn = n_base + dq_row;

  for (uint k0 = 0; k0 < K; k0 += BK) {
    // X tile: 32 x 32 floats, 8 per thread.
    for (uint i = tid; i < BM * BK / 4; i += 128) {
      uint r = i / (BK / 4), c4 = i % (BK / 4);
      float4 v = *(const device float4*)(X + (t_base + r) * p.x_stride + k0 + c4 * 4);
      Xs[r][c4 * 4 + 0] = v.x; Xs[r][c4 * 4 + 1] = v.y; Xs[r][c4 * 4 + 2] = v.z; Xs[r][c4 * 4 + 3] = v.w;
    }
    {
      uint w[BITS];
      load_block<BITS>(W + wn * row_bytes + (k0 / 32) * (32 * BITS / 8), w);
      const float2 sb = block_sb<BITS, GROUP, SYM>(S, Bz, wn, K, k0);
      for (int j = 0; j < 16; ++j) {
        int jj = (int)dq_half * 16 + j;
        Ws[dq_row][jj] = fma(sb.x, (float)qbits<BITS>(w, jj), sb.y);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_float8x8 a[2], b[4];
      for (int i = 0; i < 2; ++i) simdgroup_load(a[i], &Xs[sm + i * 8][kk], BK + 4);
      // B[k][n] = Ws[n][k]: load transposed.
      for (int j = 0; j < 4; ++j) simdgroup_load(b[j], &Ws[sn + j * 8][kk], BK + 4, ulong2(0, 0), true);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], Y + (t_base + sm + i * 8) * p.y_stride + n_base + sn + j * 8, p.y_stride);
}

#define QMM_INST(B, G, SY, TAG)                                                                    \
  template [[host_name("qmm_" TAG)]] kernel void qmm<B, G, SY>(                                  \
      const device uchar*, const device half*, const device half*, const device float*, device float*, \
      constant QmvParams&, uint2, uint, uint);

QMM_INST(4, 32, true, "q4s_g32")
QMM_INST(4, 64, false, "q4a_g64")
QMM_INST(4, 32, false, "q4a_g32")
QMM_INST(4, 128, false, "q4a_g128")
QMM_INST(5, 64, false, "q5a_g64")
QMM_INST(6, 64, false, "q6a_g64")
QMM_INST(8, 64, false, "q8a_g64")
QMM_INST(5, 32, false, "q5a_g32")
QMM_INST(6, 32, false, "q6a_g32")
QMM_INST(8, 32, false, "q8a_g32")
QMM_INST(5, 128, false, "q5a_g128")
QMM_INST(6, 128, false, "q6a_g128")
QMM_INST(8, 128, false, "q8a_g128")
QMM_INST(4, 256, false, "q4k")
