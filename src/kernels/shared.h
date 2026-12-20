// Structs shared between host (C++) and Metal kernels. Plain 32-bit fields only so layouts agree.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint g4_u32;
typedef int g4_i32;
#else
#include <cstdint>
typedef uint32_t g4_u32;
typedef int32_t g4_i32;
#endif

// KV cache element formats (Metal function-constant / template selector).
#define G4_KV_F16 0
#define G4_KV_Q8 1

// Index of activation k in the permuted copy the kernel reads (within each 128-wide K step).
// With 16-bit right operands the matrix unit's automatic left-input layout (M 32, K 128) gives
// each thread four rows {r, r+8, r+16, r+24} and the column quad q: columns 16g + 4q + j
// (g = 0..7, j = 0..3); element 64h + 8g + 4s + j is column 16g + 4q + j of row r + 8s + 16h.
// Storing activation 32q + 4g + j at column 16g + 4q + j makes a thread's 32 columns exactly
// block q of each of its rows, so it loads one 16-byte block per row (the 4 quads of a row are
// 64 contiguous bytes) and unpacks it in registers. Checked by metal-g4-tests qmv_tc and at load.
inline g4_u32 tc_perm(g4_u32 k) {
  const g4_u32 o = k & 31u, q = (k >> 5) & 3u;
  return (k & ~127u) | (16u * (o >> 2) + 4u * q + (o & 3u));
}

// Quantized matrix operand: y[t][n] = sum_k W[n][k] * x[t][k]
struct QmvParams {
  g4_u32 N;          // rows (outputs)
  g4_u32 K;          // cols (inputs)
  g4_u32 T;          // tokens (batch rows of x / y)
  g4_u32 x_stride;   // floats between consecutive x rows
  g4_u32 y_stride;   // floats between consecutive y rows
  float softcap;     // final logit softcap (only for the *_softcap variant)
};

struct NormParams {
  g4_u32 T;
  g4_u32 D;
  float eps;
  float scale;       // multiply after the residual add (layer_scalar) / embed scale
  g4_u32 in_stride;  // floats between rows of the second input (branch output)
  g4_u32 bf16_out;   // 1: also write a bf16 copy of the output (prefill GEMM input); 2: in tc_perm order
                     // (tensor-op matvec input; to_bf16 reads it as the order flag)
};

// Per-layer attention parameters.
//
// Cache layout per layer (Q8): data int8 [kv_heads][cap][head_dim],
//                              scale fp16 [kv_heads][cap][head_dim/32] (see kvcache.h).
//   Sliding layers keep separate K and V arrays and a ring of `cap` slots (slot = pos % cap).
//   Full layers keep only V (= unit-RMS normalised k_proj output, no weight); K is derived as
//   rope(V * k_norm_w) inside the attention kernel (attention_k_eq_v). cap = max context.
struct AttnParams {
  g4_u32 T;            // query tokens in this step
  g4_u32 pos0;         // absolute position of query token 0
  g4_u32 n_heads;      // 32
  g4_u32 kv_heads;     // 16 (sliding) / 4 (full)
  g4_u32 head_dim;     // 256 / 512
  g4_u32 cap;          // cache slots per head
  g4_u32 window;       // sliding window (keys with kp > qp - window); 0 = unlimited
  g4_u32 ring;         // 1 = ring buffer addressing (slot = pos % cap)
  g4_u32 derive_k;     // 1 = K = rope(V * k_norm_w) (full layers)
  g4_u32 rope_pairs;   // rotated frequency pairs (head_dim/2 for sliding, 64 for full)
  float rope_theta;
  float eps;
  g4_u32 qkv_stride;   // floats per token row in the qkv buffer
  g4_u32 split_len;    // keys per split (decode split-K)
  g4_u32 n_splits;
  g4_u32 out_stride;   // floats per token row of attention output
  g4_u32 tree;         // 1 = draft-tree verification / drafter queries (TreeInfo at buffer 10 / 9)
};

// Tree attention (speculative decoding). The chunk's T tokens are nodes of a draft tree stored at
// cache positions pos0 + t, but query t sits at position tpos[t] (pos0 + its depth: RoPE and the
// sliding window use that) and sees the keys before pos0 plus the chunk keys pos0 + i whose bit i
// is set in mask[t] (its ancestors and itself). The MTP drafter uses the same mode with mask 0:
// every row queries at tpos and sees only the keys before pos0.
struct TreeInfo {
  g4_u32 tpos[16];
  g4_u32 mask[16];
};

// Prefill attention on the matrix units (attn_prefill.metal). One layer, one prefill chunk of T
// query tokens at positions p0..p0+T-1; keys [k_lo, k_hi) processed in blocks of KB.
// Rows of the per-KV-head score matrix are r = t * G + g (query token t, head g of the GQA group).
struct APParams {
  g4_u32 T, G, kv_heads, head_dim;
  g4_u32 p0, k_lo, k_hi;    // query start position; key range
  g4_u32 kb0, KB, kbv;      // current key block start, block capacity, block columns in use (mult. of 64)
  g4_u32 window, ring, cap; // sliding window (0 = full), ring addressing, cache slots
  g4_u32 derive_k, rope_pairs;
  g4_u32 qkv_stride, out_stride, qdim;
  g4_u32 first;             // first key block of this layer: initialise O / m / l
  g4_u32 lim;               // 1: row t's last visible key is qlim[t] (image blocks), not its own position
};

// Batched GEMM on device tensors (tensor ops): C[z] (=|+=) A[z] * op(B[z]).
struct BGemmParams {
  g4_u32 M, N, K;
  g4_u32 lda, ldb, ldc;     // row strides (elements)
  g4_u32 sa, sb, sc;        // batch strides (elements)
};

// Vision tower (vision.metal). One image of N patches on a pw-wide grid; per-head arrays are
// [head][n_pad][hd_pad] (head_dim padded with zeros for the tensor-op GEMMs, rows past N zero).
struct VisParams {
  g4_u32 N, pw;              // patches, patch-grid width
  g4_u32 hidden, n_heads;    // 1152, 16
  g4_u32 head_dim, hd_pad;   // 72, 80
  g4_u32 n_pad;              // rows of the per-head arrays
  g4_u32 pos_size;           // position-table rows per axis
  g4_u32 pool, n_soft;       // pooling kernel, output tokens
  float eps;
  float out_scale;           // sqrt(hidden), applied after pooling
  g4_u32 standardize;
  g4_u32 h0;                 // first head of the group (vis_attn_out)
};
