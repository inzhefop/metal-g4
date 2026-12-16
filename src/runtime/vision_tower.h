// Gemma 4 vision tower on the GPU: preprocessed image patches -> soft tokens [n_soft][text hidden].
//
// Like Engine, everything is allocated at construction, sized for the largest image budget
// (`max_tokens` soft tokens = max_tokens * 9 patches); encode() never allocates. Inside an Engine the
// tower shares its Gpu (one ledger and residency set); `metal-g4 vision-features` opens one on its own.
//
// Per image (N patches, one command buffer): patch embedding (fp32 GEMM on the exact pixel values) +
// learned x/y position tables; 27 encoder layers — RMSNorm, QKV GEMM (qmm_mpp, bf16 activations),
// vis_prep (q/k/v norms + axial RoPE into per-head arrays, head_dim 72 padded to 80), bidirectional
// attention on the tensor-op kernels of prefill attention (S = Q.K^T per 1024-key block, online
// softmax with every key valid, O += P.V; 4 heads at a time), o GEMM + add_norm, GeGLU MLP +
// add_norm; 3x3 position pooling x sqrt(hidden) + standardisation; weightless RMSNorm; projection.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model/vision.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace g4 {

struct ImagePatches;
class Gpu;

class VisionTower {
 public:
  // Own Metal context (standalone use).
  static std::unique_ptr<VisionTower> open(const std::string& path, int max_tokens, bool verbose);
  // Scratch buffers an owner may lend (role name -> bytes the tower needs for `max_tokens`). The
  // Engine sizes its own activation buffers of the same roles to the larger of both and lends them:
  // the tower only runs between the text model's forward passes, never during one, and keeps
  // nothing in them across encode() calls. Roles: x, xn, branch, xn_bf16, attn_bf16, qkv, gate_up,
  // ffn, ffn_bf16, scores, probs16, attn_out.
  static std::map<std::string, uint64_t> shareable_scratch(const std::string& path, int max_tokens);
#ifdef __OBJC__
  // Shares `gpu` (Engine): allocations go into its ledger; call before gpu.make_resident(). Lent
  // buffers (role -> buffer, at least the shareable_scratch size) are used instead of allocating.
  static std::unique_ptr<VisionTower> create(Gpu& gpu, const std::string& path, int max_tokens, bool verbose,
                                             const std::map<std::string, id<MTLBuffer>>& lent = {});
  // Soft tokens of the last encode(), [max_tokens rounded up to 128][text_hidden] fp32.
  id<MTLBuffer> feature_buffer() const;
#endif
  ~VisionTower();
  VisionTower(const VisionTower&) = delete;
  VisionTower& operator=(const VisionTower&) = delete;

  const VisionConfig& config() const;
  const std::string& path() const;
  int max_tokens() const;  // largest per-image budget the buffers are sized for
  uint64_t key() const;    // g4v_key of the file (prompt-cache identity of image tokens)
  uint64_t weight_bytes() const;
  uint64_t scratch_bytes() const;  // allocated by the tower itself (lent buffers not counted)

  // Run the tower on one image (p.n_soft <= max_tokens). The soft tokens stay on the GPU until the
  // next call. Returns n_soft; *gpu_seconds = GPU time of the command buffer.
  int encode(const ImagePatches& p, double* gpu_seconds = nullptr);
  // Copy of the last encode's soft tokens, [n_soft][text_hidden].
  std::vector<float> features() const;

  struct Impl;

 private:
  VisionTower();
  std::unique_ptr<Impl> impl_;
};

}  // namespace g4
