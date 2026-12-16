// Vision-tower attention as one fused kernel (flash attention on the tensor units). Gemma 4's
// vision encoder attends bidirectionally over all N patches, 16 heads x 72 dims (padded to 80).
//
// One simdgroup owns 32 queries of one head and walks the keys in blocks of BK:
//   S = Q . K^T          matmul2d, scores stay in registers (linear layout: a thread owns a row)
//   online softmax       per row in registers: running max m and sum l, P = exp(S - m) (fp16)
//   O += P . V           matmul2d with P handed over as the left operand (never leaves registers)
// and finally writes O / l as bf16 straight into the o-projection's input [t][hidden].
// The unfused version (ap_bgemm + ap_softmax per 1024-key block) moved ~1.4 GB of fp32 scores and
// fp16 probabilities through memory per layer at 280 tokens; this keeps them on chip.
//
// Grid: (ceil(N / (32 * SG)), n_heads) threadgroups of 32 * SG threads (SG independent simdgroups
// that read the same K/V blocks, so they share them through the caches).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "shared.h"

using namespace metal;
using namespace mpp::tensor_ops;

template <typename QT, int D, int BK, int BQ, int SG>
kernel void vis_flash(const device float* qh [[buffer(0)]],   // [head][n_pad][D] fp32 (roped)
                      const device half* kh [[buffer(1)]],    // [head][n_pad][D]
                      const device half* vh [[buffer(2)]],    // [head][n_pad][D]
                      device bfloat* out [[buffer(3)]],       // [N][hidden], head h at h * head_dim
                      constant VisParams& p [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint tid [[thread_index_in_simdgroup]]) {
  constexpr int NT = 32;
  // Per simdgroup and query row of its tile: running max m, running sum l, this block's rescale
  // factor, and a scratch slot. The cooperative tensors' layouts are implementation defined;
  // elements find their row's values here by row index.
  threadgroup float st[SG][4][BQ];
  threadgroup float* m = st[sg][0];
  threadgroup float* l = st[sg][1];
  threadgroup float* corr = st[sg][2];
  threadgroup float* m_old = st[sg][3];
  const uint q0 = (tg.x * SG + sg) * BQ, h = tg.y, N = p.N;
  if (q0 >= N) return;  // uniform per simdgroup; simdgroups are independent
  const ulong head = (ulong)h * p.n_pad;

  using KT = tensor<device half, extents<int32_t, D, BK>, tensor_inline>;
  constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc =
      matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroup> qk;
  matmul2d<pv_desc, execution_simdgroup> pv;

  auto q = qk.template get_left_input_cooperative_tensor<QT, half, float>();
  auto s = qk.template get_destination_cooperative_tensor<decltype(q), KT, float>();
  auto s16 = qk.template get_destination_cooperative_tensor<decltype(q), KT, half>();  // P, same layout as s
  auto rr = qk.template get_row_reduction_destination_cooperative_tensor<decltype(q), KT, float>();
  auto pr = pv.template get_left_input_cooperative_tensor<half, half, float>();
  auto o = pv.template get_destination_cooperative_tensor<decltype(pr), KT, float>();

#pragma unroll
  for (uint16_t i = 0; i < q.get_capacity(); ++i)
    if (q.is_valid_element(i)) {
      const auto ix = q.get_multidimensional_index(i);  // (column, row)
      const uint t = q0 + ix[1];
      q[i] = t < p.n_pad ? (QT)qh[(head + t) * D + ix[0]] : (QT)0;  // rows past N are zero (prep)
    }
  // Row (and for s, column) of every element: fixed by the layouts, so computed once.
  constexpr int SC = BQ * BK / 32, OC = BQ * D / 32;  // elements per thread (checked below)
  if (s.get_capacity() > SC || o.get_capacity() > OC || rr.get_capacity() > BQ) return;
  ushort s_row[SC], o_row[OC];
#pragma unroll
  for (uint16_t i = 0; i < s.get_capacity(); ++i)
    s_row[i] = s.is_valid_element(i) ? (ushort)s.get_multidimensional_index(i)[1] : (ushort)0;
  // Row of each row-reduction element, or -1 if an earlier element of this thread holds that row.
  constexpr int RC = BQ;
  short rr_row[RC];
#pragma unroll
  for (uint16_t i = 0; i < RC; ++i) {
    rr_row[i] = -1;
    if (i < rr.get_capacity() && rr.is_valid_element(i)) {
      const int row = rr.get_multidimensional_index(i)[0];
      bool first = true;
      for (uint16_t j = 0; j < i; ++j)
        if (rr.is_valid_element(j) && rr.get_multidimensional_index(j)[0] == row) first = false;
      rr_row[i] = first ? (short)row : (short)-1;
    }
  }
#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i) {
    o_row[i] = o.is_valid_element(i) ? (ushort)o.get_multidimensional_index(i)[1] : (ushort)0;
    if (o.is_valid_element(i)) o[i] = 0.0f;
  }
  for (uint r = tid; r < BQ; r += NT) m[r] = -INFINITY, l[r] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k0 = 0; k0 < N; k0 += BK) {
    KT tK((device half*)kh + (head + k0) * D, extents<int32_t, D, BK>(), array<int32_t, 2>{1, D});
    qk.run(q, tK, s);
    const int kv = (int)min((uint)BK, N - k0);  // valid keys (K/V rows past N are zero)
    if (kv < BK) {
#pragma unroll
      for (uint16_t i = 0; i < s.get_capacity(); ++i)
        if (s.is_valid_element(i) && s.get_multidimensional_index(i)[0] >= kv) s[i] = -INFINITY;
    }
    // New row max -> m (old one kept for the rescale factor).
    reduce_rows(s, rr, reduction_operation::max, -INFINITY);
    for (uint r = tid; r < BQ; r += NT) m_old[r] = m[r];
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint16_t i = 0; i < RC; ++i)
      if (rr_row[i] >= 0) m[rr_row[i]] = max(m_old[rr_row[i]], rr[i]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // P = exp(S - m): fp32 in s for the row sum, fp16 in s16 as the P.V operand.
#pragma unroll
    for (uint16_t i = 0; i < s.get_capacity(); ++i)
      if (s.is_valid_element(i)) {
        const float e = exp(s[i] - m[s_row[i]]);
        s[i] = e;
        s16[i] = (half)e;
      }
    pr = pv.template get_left_input_cooperative_tensor<half, half, float>(s16);
    reduce_rows(s, rr, reduction_operation::sum, 0.0f);
    bool moved = false;  // some row's max grew: O must be rescaled
    for (uint r = tid; r < BQ; r += NT) {
      corr[r] = exp(m_old[r] - m[r]);  // 0 on the first block
      l[r] *= corr[r];
      moved |= m[r] != m_old[r];
    }
    moved = simd_any(moved);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Add each row's block sum once (a row may be held by several threads after reduce_rows).
#pragma unroll
    for (uint16_t i = 0; i < RC; ++i)
      if (rr_row[i] >= 0) m_old[rr_row[i]] = rr[i];  // reuse m_old as the block-sum slot
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < BQ; r += NT) l[r] += m_old[r];
    if (moved) {
#pragma unroll
      for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] *= corr[o_row[i]];
    }
    KT tV((device half*)vh + (head + k0) * D, extents<int32_t, D, BK>(), array<int32_t, 2>{1, D});
    pv.run(pr, tV, o);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (uint16_t i = 0; i < o.get_capacity(); ++i)
    if (o.is_valid_element(i)) {
      const auto ix = o.get_multidimensional_index(i);
      const uint t = q0 + ix[1];
      if (t < N && (uint)ix[0] < p.head_dim)
        out[(ulong)t * p.hidden + h * p.head_dim + ix[0]] = (bfloat)(o[i] / l[ix[1]]);
    }
}

// 64-key blocks, 32 queries per simdgroup, 4 simdgroups per threadgroup. Measured (280 / 1120
// tokens, whole tower): 132 / ~1500 ms vs 151 / 1566 unfused. 64-query tiles, 128-key blocks and
// relaxed-precision matmuls were slower (register pressure); fp32 Q fails the P hand-off.
template [[host_name("vis_flash")]] kernel void vis_flash<half, 80, 64, 32, 4>(
    const device float*, const device half*, const device half*, device bfloat*, constant VisParams&, uint2, uint, uint);
