// Vision tower kernels (Gemma 4 image encoder). The matmuls run on qmm_mpp / qmm and the attention
// on the tensor-op building blocks of attn_prefill.metal (ap_bgemm, ap_softmax with every key
// valid); these kernels do the rest. Host side: runtime/vision_tower.mm.
#include <metal_stdlib>

#include "shared.h"

using namespace metal;

// x[t] += pos_x[t % pw] + pos_y[t / pw] (learned tables, [2 * pos_size][hidden]). Grid: (hidden, N).
kernel void vis_pos_add(device float* x [[buffer(0)]],
                        const device float* table [[buffer(1)]],
                        constant VisParams& p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x, t = gid.y;
  if (i >= p.hidden || t >= p.N) return;
  const uint px = t % p.pw, py = t / p.pw;
  x[(ulong)t * p.hidden + i] += table[(ulong)px * p.hidden + i] + table[(ulong)(p.pos_size + py) * p.hidden + i];
}

// Per (slot, token): slot < H: q head, < 2H: k head, else v head. RMSNorm over head_dim (q, k with
// their weights, v without), axial RoPE for q and k (first half of the dims rotated by the patch's
// x, second half by its y; rotate_half within each half), written padded to hd_pad:
// q -> fp32 qh, k -> fp16 kh, v -> fp16 vh. Rows t >= N are written as zeros.
// rope: [pos][head_dim / 4] (cos, sin). Grid: (3H, n_pad) threadgroups of 32 threads.
kernel void vis_prep(const device float* qkv [[buffer(0)]],
                     const device float* q_norm [[buffer(1)]],
                     const device float* k_norm [[buffer(2)]],
                     const device float2* rope [[buffer(3)]],
                     device float* qh [[buffer(4)]],
                     device half* kh [[buffer(5)]],
                     device half* vh [[buffer(6)]],
                     constant VisParams& p [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float v[128];
  const uint slot = tg.x, t = tg.y, H = p.n_heads, hd = p.head_dim;
  const uint kind = slot / H, h = slot % H;  // 0 q, 1 k, 2 v
  const ulong o = ((ulong)h * p.n_pad + t) * p.hd_pad;
  if (t >= p.N) {
    for (uint d = lane; d < p.hd_pad; d += 32) {
      if (kind == 0) qh[o + d] = 0.0f;
      else if (kind == 1) kh[o + d] = 0.0h;
      else vh[o + d] = 0.0h;
    }
    return;
  }
  const device float* r = qkv + (ulong)t * 3 * p.hidden + slot * hd;  // [q | k | v], head-major
  float ss = 0.0f;
  for (uint d = lane; d < hd; d += 32) ss += r[d] * r[d];
  const float inv = rsqrt(simd_sum(ss) / hd + p.eps);
  const device float* w = kind == 0 ? q_norm : k_norm;
  for (uint d = lane; d < hd; d += 32) v[d] = r[d] * inv * (kind < 2 ? w[d] : 1.0f);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (kind == 2) {
    for (uint d = lane; d < p.hd_pad; d += 32) vh[o + d] = d < hd ? (half)v[d] : 0.0h;
    return;
  }
  const uint part = hd / 2, nf = hd / 4;  // channels per axis, frequencies per axis
  const uint pos[2] = {t % p.pw, t / p.pw};
  float out[4];
  uint idx[4];
  int n = 0;
  for (uint pr = lane; pr < 2 * nf; pr += 32) {  // RoPE pair pr: axis c, frequency i
    const uint c = pr / nf, i = pr % nf, a = c * part + i, b = a + nf;
    const float2 cs = rope[(ulong)pos[c] * nf + i];
    out[n] = v[a] * cs.x - v[b] * cs.y, idx[n++] = a;
    out[n] = v[b] * cs.x + v[a] * cs.y, idx[n++] = b;
  }
  for (int k = 0; k < n; ++k) {
    if (kind == 0) qh[o + idx[k]] = out[k];
    else kh[o + idx[k]] = (half)out[k];
  }
  for (uint d = hd + lane; d < p.hd_pad; d += 32) {
    if (kind == 0) qh[o + d] = 0.0f;
    else kh[o + d] = 0.0h;
  }
}

// Attention output of heads h0.. (O / l from the online softmax, O [z][N][hd_pad]) -> bf16
// [t][hidden] for o_proj. Grid: (head_dim, N, heads in group).
kernel void vis_attn_out(const device float* O [[buffer(0)]],
                         const device float* ml [[buffer(1)]],
                         device bfloat* out16 [[buffer(2)]],
                         constant VisParams& p [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, t = gid.y, z = gid.z;
  if (d >= p.head_dim || t >= p.N) return;
  const ulong row = (ulong)z * p.N + t;
  const float l = ml[row * 2 + 1];
  const float v = l > 0.0f ? O[row * p.hd_pad + d] / l : 0.0f;
  out16[(ulong)t * p.hidden + (p.h0 + z) * p.head_dim + d] = (bfloat)v;
}

// pool x pool average by patch position, x sqrt(hidden), then (h - std_bias) * std_scale.
// Output token s covers patch rows sy*pool.. and columns sx*pool.. (row-major over the pooled
// grid). Grid: (hidden, n_soft).
kernel void vis_pool(const device float* x [[buffer(0)]],
                     const device float* std_bias [[buffer(1)]],
                     const device float* std_scale [[buffer(2)]],
                     device float* out [[buffer(3)]],
                     constant VisParams& p [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x, s = gid.y;
  if (i >= p.hidden || s >= p.n_soft) return;
  const uint gw = p.pw / p.pool, sy = s / gw, sx = s % gw;
  float sum = 0.0f;
  for (uint dy = 0; dy < p.pool; ++dy)
    for (uint dx = 0; dx < p.pool; ++dx)
      sum += x[((ulong)(sy * p.pool + dy) * p.pw + sx * p.pool + dx) * p.hidden + i];
  float v = sum / (float)(p.pool * p.pool) * p.out_scale;
  if (p.standardize) v = (v - std_bias[i]) * std_scale[i];
  out[(ulong)s * p.hidden + i] = v;
}
