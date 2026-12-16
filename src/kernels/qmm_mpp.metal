// Prefill GEMM on the M5 GPU matrix units via Metal Performance Primitives (matmul2d):
//   Y[t][n] = sum_k X[t][k] * W[n][k]
//
// Activations are read by matmul2d straight from device memory as bf16 (producers write a bf16
// copy during prefill; bf16 keeps fp32's exponent range — Gemma activations reach the thousands),
// so only the weight tile is staged in threadgroup memory (fp16). 4/8-bit weights are
// dequantized with the "magic 1024" trick: OR-ing a nibble/byte into the mantissa of fp16 1024.0
// gives 1024 + q exactly; subtract 1024 (exact) and apply s, b with one half2 fma per two values.
// fp32 accumulation in a cooperative tensor.
//
// Tile 128 tokens x 64 rows x 64 k, 4 simdgroups, 8 KB threadgroup memory: ~54 TFLOPS on the
// gate_up shape (ceiling with unquantized operands from memory: ~64). Staging both operands (v1)
// reached only ~27. T is padded to a multiple of 128 by the host (buffers sized for the chunk).
//
// Grid: (N / TN, ceil(T / TM)). Threadgroup: 32 * SG threads.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "quant.h"
#include "shared.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Dequantize one 32-value block (BITS words in w) into dst[0..32) as half.
template <int BITS, bool SYM>
inline void dequant_block_half(thread const uint* w, float s, float bz, threadgroup half* dst) {
  if (BITS == 4) {
    // word i holds values 8i..8i+7 (nibble k = value 8i+k). (w >> 4j) & 0x000F000F gives
    // values (8i+j, 8i+j+4) in the two halves.
    // Subtract 1024 first (exact in fp16) — folding -1024*s into the bias would cancel two
    // values ~1000x larger than the weight and lose most of its precision.
    const half2 hs = half2((half)s), hb = half2((half)bz), k1024 = half2(1024.0h);
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        uint u = ((w[i] >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        half2 q = as_type<half2>(u) - k1024;  // exact (v_lo, v_hi)
        half2 r = fma(q, hs, hb);
        dst[8 * i + j] = r.x;
        dst[8 * i + j + 4] = r.y;
      }
    }
  } else if (BITS == 8) {
    const half2 hs = half2((half)s), hb = half2((half)bz), k1024 = half2(1024.0h);
    for (int i = 0; i < 8; ++i) {
      uint lo = (w[i] & 0x00FF00FFu) | 0x64006400u;          // bytes 0, 2
      uint hi = ((w[i] >> 8) & 0x00FF00FFu) | 0x64006400u;   // bytes 1, 3
      half2 a = fma(as_type<half2>(lo) - k1024, hs, hb), b = fma(as_type<half2>(hi) - k1024, hs, hb);
      dst[4 * i + 0] = a.x;
      dst[4 * i + 2] = a.y;
      dst[4 * i + 1] = b.x;
      dst[4 * i + 3] = b.y;
    }
  } else {
    for (int j = 0; j < 32; ++j) dst[j] = (half)fma(s, (float)qbits<BITS>(w, j), bz);
  }
}

template <int BITS, int GROUP, bool SYM, int TM, int TN, int TK, int SG>
kernel void qmm_mpp(const device uchar* W [[buffer(0)]],
                     const device half* S [[buffer(1)]],
                     const device half* Bz [[buffer(2)]],
                     const device bfloat* X [[buffer(3)]],
                     device float* Y [[buffer(4)]],
                     constant QmvParams& p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Ws[TN * TK];
  constexpr int NT = 32 * SG;
  constexpr int BPR = TK / 32;
  const uint K = p.K;
  const uint row_bytes = K * BITS / 8;
  const uint n_base = tg.x * TN;
  const uint t_base = tg.y * TM;

  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<SG>> op;
  // Activation rows padded to a multiple of TM by the host (bf16, row stride x_stride).
  using XT = tensor<device bfloat, extents<int32_t, TK, TM>, tensor_inline>;
  const device bfloat* xrow = X + (ulong)t_base * p.x_stride;
  const array<int32_t, 2> xstr{1, (int32_t)p.x_stride};
  auto tW = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(Ws, extents<int32_t, TK, TN>());
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(tW), float>();
#pragma unroll
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0.0f;

  for (uint k0 = 0; k0 < K; k0 += TK) {
    for (uint b = tid; b < TN * BPR; b += NT) {
      const uint row = b / BPR, blk = b % BPR;
      const uint wn = n_base + row;
      const uint kb = k0 + blk * 32;
      uint w[BITS];
      load_block<BITS>(W + (ulong)wn * row_bytes + (kb / 32) * (32 * BITS / 8), w);
      const float2 sb = block_sb<BITS, GROUP, SYM>(S, Bz, wn, K, kb);
      dequant_block_half<BITS, SYM>(w, sb.x, sb.y, Ws + row * TK + blk * 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    XT tX((device bfloat*)xrow + k0, extents<int32_t, TK, TM>(), xstr);
    op.run(tX, tW, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Y + (ulong)t_base * p.y_stride + n_base, dextents<int32_t, 2>(TN, TM), array<int32_t, 2>{1, (int32_t)p.y_stride});
  cT.store(tY);
}

#define QMM_MPP_INST(B, G, SY, TAG)                                                                 \
  template [[host_name("qmm_mpp_" TAG)]] kernel void qmm_mpp<B, G, SY, 128, 64, 64, 4>(            \
      const device uchar*, const device half*, const device half*, const device bfloat*, device float*, \
      constant QmvParams&, uint2, uint);

QMM_MPP_INST(4, 32, true, "q4s_g32")
QMM_MPP_INST(4, 64, false, "q4a_g64")
QMM_MPP_INST(4, 32, false, "q4a_g32")
QMM_MPP_INST(4, 128, false, "q4a_g128")
QMM_MPP_INST(5, 64, false, "q5a_g64")
QMM_MPP_INST(6, 64, false, "q6a_g64")
QMM_MPP_INST(8, 64, false, "q8a_g64")
QMM_MPP_INST(5, 32, false, "q5a_g32")
QMM_MPP_INST(6, 32, false, "q6a_g32")
QMM_MPP_INST(8, 32, false, "q8a_g32")
QMM_MPP_INST(5, 128, false, "q5a_g128")
QMM_MPP_INST(6, 128, false, "q6a_g128")
QMM_MPP_INST(8, 128, false, "q8a_g128")
QMM_MPP_INST(4, 256, false, "q4k")
