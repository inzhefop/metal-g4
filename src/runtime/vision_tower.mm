#include "runtime/vision_tower.h"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <filesystem>

#include "kernels/shared.h"
#include "runtime/metal.h"
#include "util/common.h"
#include "vision/image.h"

namespace g4 {

namespace {

constexpr int kHeadPad = 80;     // head_dim 72 -> multiple of 16 for matmul2d
constexpr int kHeadGroup = 4;    // heads per attention pass (score scratch = 4 x N x 1024 fp32)
constexpr int kKeyBlock = 1024;  // keys per score block (ap_softmax online softmax)

struct VQW {  // quantized matrix in the vision weight buffer
  uint64_t q = 0, s = 0, b = 0;
  int rows = 0, cols = 0;
  id<MTLComputePipelineState> mpp = nil, f32 = nil;
};

struct VLayer {
  uint64_t attn_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, q_norm, k_norm;
  VQW qkv, o, gate_up, down;
};

std::string tag_of(const QuantSpec& s) {
  return s.kq() ? std::string("q4k") : strf("q%d%c_g%d", s.bits, s.sym ? 's' : 'a', s.group);
}

}  // namespace

struct VisionTower::Impl {
  std::unique_ptr<Gpu> own;
  Gpu* gpu = nullptr;
  std::string path;
  G4vHeader hdr;
  int max_tokens = 0, n_max = 0, n_pad = 0, soft_pad = 0;
  uint64_t key = 0, scratch = 0;
  int last_n_soft = 0;

  id<MTLBuffer> w = nil;  // the whole data section
  VQW patch_embed, proj;
  uint64_t pos_table = 0, std_bias = 0, std_scale = 0;
  std::vector<VLayer> layers;

  id<MTLBuffer> vin, vx, vxn, vbr, vxn16, vattn16, vqkv, qh, kh, vh, S, P, O, ml, vgu, vff, vff16, pool, pooln,
      pool16, feat, rope, ones, one;
  id<MTLComputePipelineState> p_rmsnorm, p_add_norm, p_geglu, p_qk, p_sm, p_pv, p_pos, p_prep, p_out, p_pool;
  // Fused attention (vision_flash.metal); G4_VIS_FLASH=0 selects the unfused block kernels.
  id<MTLComputePipelineState> p_flash = nil;
  static constexpr int kFlashRows = 4 * 32;  // queries per threadgroup (4 simdgroups x 32)

  std::map<std::string, id<MTLBuffer>> lent;
  id<MTLBuffer> alloc(const char* name, uint64_t bytes) {
    if (auto it = lent.find(name); it != lent.end()) {
      G4_CHECK(it->second.length >= bytes, "lent vision buffer %s too small", name);
      return it->second;
    }
    scratch += bytes;
    return gpu->alloc(std::string("vision_") + name, bytes);
  }
  VQW qw(const std::string& name) {
    const TensorRec& t = hdr.t(name);
    VQW m;
    m.q = t.off_q, m.s = t.off_s, m.b = t.spec.sym ? t.off_s : t.off_b;
    m.rows = (int)t.rows, m.cols = (int)t.cols;
    m.mpp = gpu->pipeline("qmm_mpp_" + tag_of(t.spec));
    m.f32 = gpu->pipeline("qmm_" + tag_of(t.spec));
    G4_CHECK(m.rows % 64 == 0 && m.cols % 64 == 0, "%s: %d x %d does not tile", name.c_str(), m.rows, m.cols);
    return m;
  }
  void load(Gpu& g, const std::string& file, int budget, bool verbose);
  static std::map<std::string, uint64_t> shared_sizes(const VisionConfig& c, int budget);
  void matmul(id<MTLComputeCommandEncoder> enc, const VQW& m, id<MTLBuffer> x, int x_stride, id<MTLBuffer> y,
              int y_stride, int T, bool fp32_input);
  void add_norm(id<MTLComputeCommandEncoder> enc, uint64_t w_branch, id<MTLBuffer> w_next_buf, uint64_t w_next,
                int N);
  void attention(id<MTLComputeCommandEncoder> enc, int N);
};

void VisionTower::Impl::load(Gpu& g, const std::string& file, int budget, bool verbose) {
  gpu = &g;
  path = file;
  hdr = G4vHeader::read(file);
  const VisionConfig& c = hdr.cfg;
  G4_CHECK(valid_soft_tokens(budget), "--image-tokens must be 70, 140, 280, 560 or 1120 (got %d)", budget);
  G4_CHECK(c.head_dim <= kHeadPad && kHeadPad % 16 == 0, "vision head_dim %d", c.head_dim);
  max_tokens = budget;
  n_max = budget * c.pool * c.pool;
  n_pad = (int)align_up((uint64_t)n_max, 128);
  soft_pad = (int)align_up((uint64_t)budget, 128);
  const uint64_t H = c.hidden, Np = n_pad, Nm = n_max;

  // Weights: one buffer holding the data section as stored.
  double t0 = now_s();
  w = gpu->alloc("vision_weights", hdr.data_len);
  {
    int fd = ::open(file.c_str(), O_RDONLY);
    G4_CHECK(fd >= 0, "open %s", file.c_str());
    fcntl(fd, F_NOCACHE, 1);
    uint8_t* dst = (uint8_t*)w.contents;
    uint64_t done = 0;
    while (done < hdr.data_len) {
      ssize_t r = pread(fd, dst + done, std::min<uint64_t>(hdr.data_len - done, 256ull << 20),
                        (off_t)(kG4vDataOffset + done));
      G4_CHECK(r > 0, "read %s", file.c_str());
      done += (uint64_t)r;
    }
    close(fd);
  }
  patch_embed = qw("V.patch_embed");
  proj = qw("V.proj");
  pos_table = hdr.t("V.pos_table").off_q;
  if (c.standardize) std_bias = hdr.t("V.std_bias").off_q, std_scale = hdr.t("V.std_scale").off_q;
  layers.resize(c.n_layers);
  for (int l = 0; l < c.n_layers; ++l) {
    VLayer& L = layers[l];
    L.attn_norm = hdr.t(tn_vlayer(l, "attn_norm")).off_q;
    L.post_attn_norm = hdr.t(tn_vlayer(l, "post_attn_norm")).off_q;
    L.pre_ffn_norm = hdr.t(tn_vlayer(l, "pre_ffn_norm")).off_q;
    L.post_ffn_norm = hdr.t(tn_vlayer(l, "post_ffn_norm")).off_q;
    L.q_norm = hdr.t(tn_vlayer(l, "q_norm")).off_q;
    L.k_norm = hdr.t(tn_vlayer(l, "k_norm")).off_q;
    L.qkv = qw(tn_vlayer(l, "qkv"));
    L.o = qw(tn_vlayer(l, "o"));
    L.gate_up = qw(tn_vlayer(l, "gate_up"));
    L.down = qw(tn_vlayer(l, "down"));
  }

  // Scratch for the largest image (shareable roles possibly lent by the Engine).
  const uint64_t heads = (uint64_t)c.n_heads;
  const std::map<std::string, uint64_t> sz = shared_sizes(c, budget);
  vin = alloc("patches", Np * c.patch_values() * 4);
  vx = alloc("x", sz.at("x"));
  vxn = alloc("xn", sz.at("xn"));
  vbr = alloc("branch", sz.at("branch"));
  vxn16 = alloc("xn_bf16", sz.at("xn_bf16"));
  vattn16 = alloc("attn_bf16", sz.at("attn_bf16"));
  vqkv = alloc("qkv", sz.at("qkv"));
  qh = alloc("q", heads * Np * kHeadPad * 4);
  kh = alloc("k16", heads * Np * kHeadPad * 2);
  vh = alloc("v16", heads * Np * kHeadPad * 2);
  S = alloc("scores", sz.at("scores"));
  P = alloc("probs16", sz.at("probs16"));
  O = alloc("attn_out", sz.at("attn_out"));
  ml = alloc("attn_stats", heads * Nm * 2 * 4);
  vgu = alloc("gate_up", sz.at("gate_up"));
  vff = alloc("ffn", sz.at("ffn"));
  vff16 = alloc("ffn_bf16", sz.at("ffn_bf16"));
  pool = alloc("pooled", (uint64_t)soft_pad * H * 4);
  pooln = alloc("pooled_norm", (uint64_t)soft_pad * H * 4);
  pool16 = alloc("pooled_bf16", (uint64_t)soft_pad * H * 2);
  feat = alloc("soft_tokens", (uint64_t)soft_pad * c.text_hidden * 4);
  const int nf = c.head_dim / 4;  // frequencies per axis
  rope = alloc("rope", (uint64_t)c.pos_size * nf * 8);
  ones = alloc("ones", H * 4);
  one = alloc("one", 4);

  // Axial RoPE table: inv_freq_i = 1 / theta^(2i / (head_dim / 2)), fp32 angle pos * inv (as HF).
  {
    float* r = (float*)rope.contents;
    for (int p = 0; p < c.pos_size; ++p)
      for (int i = 0; i < nf; ++i) {
        const float inv = 1.0f / powf(c.rope_theta, (float)(2 * i) / (float)(c.head_dim / 2));
        const double ang = (double)((float)p * inv);
        r[((size_t)p * nf + i) * 2 + 0] = (float)cos(ang);
        r[((size_t)p * nf + i) * 2 + 1] = (float)sin(ang);
      }
    float* o = (float*)ones.contents;
    for (uint64_t i = 0; i < H; ++i) o[i] = 1.0f;
    *(float*)one.contents = 1.0f;
  }

  p_rmsnorm = gpu->pipeline("rmsnorm");
  p_add_norm = gpu->pipeline("add_norm");
  p_geglu = gpu->pipeline("geglu");
  p_qk = gpu->pipeline("ap_bgemm_qk_f32");
  p_sm = gpu->pipeline("ap_softmax_f16");
  if (const char* f = getenv("G4_VIS_FLASH"); !f || atoi(f) != 0) {
    p_flash = gpu->pipeline("vis_flash");
  }
  p_pv = gpu->pipeline("ap_bgemm_pv_f16");
  p_pos = gpu->pipeline("vis_pos_add");
  p_prep = gpu->pipeline("vis_prep");
  p_out = gpu->pipeline("vis_attn_out");
  p_pool = gpu->pipeline("vis_pool");
  key = g4v_key(file, hdr.data_len);
  if (verbose)
    log_info("vision tower %s: %.2f GB weights + %.2f GB scratch (up to %d tokens per image), %.1fs",
             std::filesystem::path(file).filename().c_str(), hdr.data_len / kGiB, scratch / kGiB, budget,
             now_s() - t0);
}

std::map<std::string, uint64_t> VisionTower::Impl::shared_sizes(const VisionConfig& c, int budget) {
  const uint64_t Nm = (uint64_t)budget * c.pool * c.pool, Np = align_up(Nm, 128), H = c.hidden;
  const uint64_t qkv_w = 3ull * c.n_heads * c.head_dim, heads = (uint64_t)c.n_heads;
  return {{"x", Np * H * 4},
          {"xn", Np * H * 4},
          {"branch", Np * H * 4},
          {"xn_bf16", Np * H * 2},
          {"attn_bf16", Np * H * 2},
          {"qkv", Np * qkv_w * 4},
          {"gate_up", Np * 2 * c.ffn_pad * 4},
          {"ffn", Np * c.ffn_pad * 4},
          {"ffn_bf16", Np * c.ffn_pad * 2},
          {"scores", (uint64_t)kHeadGroup * Nm * kKeyBlock * 4},
          {"probs16", (uint64_t)kHeadGroup * Nm * kKeyBlock * 2},
          {"attn_out", heads * Nm * kHeadPad * 4}};
}

std::map<std::string, uint64_t> VisionTower::shareable_scratch(const std::string& path, int max_tokens) {
  return Impl::shared_sizes(G4vHeader::read(path).cfg, max_tokens);
}

void VisionTower::Impl::matmul(id<MTLComputeCommandEncoder> enc, const VQW& m, id<MTLBuffer> x, int x_stride,
                               id<MTLBuffer> y, int y_stride, int T, bool fp32_input) {
  QmvParams p{};
  p.N = (uint32_t)m.rows;
  p.K = (uint32_t)m.cols;
  p.T = (uint32_t)T;
  p.x_stride = (uint32_t)x_stride;
  p.y_stride = (uint32_t)y_stride;
  [enc setBuffer:w offset:m.q atIndex:0];
  [enc setBuffer:w offset:m.s atIndex:1];
  [enc setBuffer:w offset:m.b atIndex:2];
  [enc setBuffer:x offset:0 atIndex:3];
  [enc setBuffer:y offset:0 atIndex:4];
  [enc setBytes:&p length:sizeof p atIndex:5];
  if (fp32_input) {  // fp32 simdgroup GEMM: 32 tokens x 64 rows
    [enc setComputePipelineState:m.f32];
    [enc dispatchThreadgroups:MTLSizeMake(m.rows / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {  // tensor ops on bf16 activations (row stride K): 128 tokens x 64 rows
    [enc setComputePipelineState:m.mpp];
    [enc dispatchThreadgroups:MTLSizeMake(m.rows / 64, (T + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
}

// x = x + rmsnorm(branch) * w_branch;  xn = rmsnorm(x) * w_next (fp32 + bf16).
void VisionTower::Impl::add_norm(id<MTLComputeCommandEncoder> enc, uint64_t w_branch, id<MTLBuffer> w_next_buf,
                                 uint64_t w_next, int N) {
  const VisionConfig& c = hdr.cfg;
  NormParams np{(uint32_t)N, (uint32_t)c.hidden, c.rms_eps, 1.0f, (uint32_t)c.hidden, 1};
  [enc setComputePipelineState:p_add_norm];
  [enc setBuffer:vx offset:0 atIndex:0];
  [enc setBuffer:vbr offset:0 atIndex:1];
  [enc setBuffer:w offset:w_branch atIndex:2];
  [enc setBuffer:w_next_buf offset:w_next atIndex:3];
  [enc setBuffer:vxn offset:0 atIndex:4];
  [enc setBuffer:one offset:0 atIndex:5];
  [enc setBytes:&np length:sizeof np atIndex:6];
  [enc setBuffer:vxn16 offset:0 atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

// Bidirectional attention over the N patches, kHeadGroup heads per pass, keys in blocks of
// kKeyBlock: the prefill-attention building blocks with every key valid (p0 = N puts every query
// "after" every key; no window).
void VisionTower::Impl::attention(id<MTLComputeCommandEncoder> enc, int N) {
  const VisionConfig& c = hdr.cfg;
  if (p_flash) {
    VisParams vp{};
    vp.N = (uint32_t)N;
    vp.hidden = (uint32_t)c.hidden;
    vp.head_dim = (uint32_t)c.head_dim;
    vp.hd_pad = kHeadPad;
    vp.n_pad = (uint32_t)n_pad;
    [enc setComputePipelineState:p_flash];
    [enc setBuffer:qh offset:0 atIndex:0];
    [enc setBuffer:kh offset:0 atIndex:1];
    [enc setBuffer:vh offset:0 atIndex:2];
    [enc setBuffer:vattn16 offset:0 atIndex:3];
    [enc setBytes:&vp length:sizeof vp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + kFlashRows - 1) / kFlashRows, c.n_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(kFlashRows, 1, 1)];
    return;
  }
  const uint32_t D = kHeadPad, G = kHeadGroup, Nu = (uint32_t)N, Np = (uint32_t)n_pad, KB = kKeyBlock;
  for (int h0 = 0; h0 < c.n_heads; h0 += kHeadGroup) {
    const uint64_t qoff = (uint64_t)h0 * Np * D * 4, koff = (uint64_t)h0 * Np * D * 2;
    const uint64_t ooff = (uint64_t)h0 * Nu * D * 4, mloff = (uint64_t)h0 * Nu * 2 * 4;
    APParams ap{};
    ap.T = Nu;
    ap.G = 1;
    ap.kv_heads = G;
    ap.head_dim = D;
    ap.p0 = Nu;
    ap.k_lo = 0;
    ap.k_hi = Nu;
    ap.KB = KB;
    for (uint32_t kb0 = 0; kb0 < Nu; kb0 += KB) {
      ap.kb0 = kb0;
      ap.kbv = (uint32_t)align_up(std::min(KB, Nu - kb0), 64);
      ap.first = kb0 == 0 ? 1 : 0;

      BGemmParams qk{Nu, ap.kbv, D, D, D, KB, Np * D, Np * D, Nu * KB};
      [enc setComputePipelineState:p_qk];
      [enc setBuffer:qh offset:qoff atIndex:0];
      [enc setBuffer:kh offset:koff + (uint64_t)kb0 * D * 2 atIndex:1];
      [enc setBuffer:S offset:0 atIndex:2];
      [enc setBytes:&qk length:sizeof qk atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((ap.kbv + 63) / 64, (Nu + 63) / 64, G)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:p_sm];
      [enc setBuffer:S offset:0 atIndex:0];
      [enc setBuffer:P offset:0 atIndex:1];
      [enc setBuffer:O offset:ooff atIndex:2];
      [enc setBuffer:ml offset:mloff atIndex:3];
      [enc setBytes:&ap length:sizeof ap atIndex:4];
      [enc setBuffer:ml offset:0 atIndex:5];  // qlim: unused (ap.lim = 0, no mask)
      [enc dispatchThreadgroups:MTLSizeMake(Nu, G, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      BGemmParams pv{Nu, D, ap.kbv, KB, D, D, Nu * KB, Np * D, Nu * D};
      [enc setComputePipelineState:p_pv];
      [enc setBuffer:P offset:0 atIndex:0];
      [enc setBuffer:vh offset:koff + (uint64_t)kb0 * D * 2 atIndex:1];
      [enc setBuffer:O offset:ooff atIndex:2];
      [enc setBytes:&pv length:sizeof pv atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, (Nu + 63) / 64, G)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    VisParams vp{};
    vp.N = Nu;
    vp.hidden = (uint32_t)c.hidden;
    vp.head_dim = (uint32_t)c.head_dim;
    vp.hd_pad = D;
    vp.h0 = (uint32_t)h0;
    [enc setComputePipelineState:p_out];
    [enc setBuffer:O offset:ooff atIndex:0];
    [enc setBuffer:ml offset:mloff atIndex:1];
    [enc setBuffer:vattn16 offset:0 atIndex:2];
    [enc setBytes:&vp length:sizeof vp atIndex:3];
    [enc dispatchThreads:MTLSizeMake(c.head_dim, Nu, G) threadsPerThreadgroup:MTLSizeMake(72, 1, 1)];
  }
}

// ------------------------------------------------------------------------------------------------

VisionTower::VisionTower() : impl_(std::make_unique<Impl>()) {}
VisionTower::~VisionTower() = default;

std::unique_ptr<VisionTower> VisionTower::open(const std::string& path, int max_tokens, bool verbose) {
  std::unique_ptr<VisionTower> v(new VisionTower());
  @autoreleasepool {
    v->impl_->own = std::make_unique<Gpu>();
    v->impl_->load(*v->impl_->own, path, max_tokens, verbose);
    v->impl_->own->make_resident();
  }
  return v;
}

std::unique_ptr<VisionTower> VisionTower::create(Gpu& gpu, const std::string& path, int max_tokens, bool verbose,
                                                 const std::map<std::string, id<MTLBuffer>>& lent) {
  std::unique_ptr<VisionTower> v(new VisionTower());
  v->impl_->lent = lent;
  v->impl_->load(gpu, path, max_tokens, verbose);
  return v;
}

id<MTLBuffer> VisionTower::feature_buffer() const { return impl_->feat; }
const VisionConfig& VisionTower::config() const { return impl_->hdr.cfg; }
const std::string& VisionTower::path() const { return impl_->path; }
int VisionTower::max_tokens() const { return impl_->max_tokens; }
uint64_t VisionTower::key() const { return impl_->key; }
uint64_t VisionTower::weight_bytes() const { return impl_->hdr.data_len; }
uint64_t VisionTower::scratch_bytes() const { return impl_->scratch; }

int VisionTower::encode(const ImagePatches& img, double* gpu_seconds) {
  Impl& I = *impl_;
  const VisionConfig& c = I.hdr.cfg;
  const int N = img.n_patches();
  G4_CHECK(img.n_soft <= I.max_tokens && N <= I.n_max,
           "image has %d soft tokens, the vision tower was set up for at most %d (--image-tokens)", img.n_soft,
           I.max_tokens);
  G4_CHECK(img.pw % c.pool == 0 && img.ph % c.pool == 0, "patch grid %dx%d not a multiple of %d", img.pw, img.ph,
           c.pool);
  // Pixel input as the model computes it: 2 * (x / 255 - 0.5), fp32.
  {
    const std::vector<float> pv = patch_values(img, c.patch);
    float* dst = (float*)I.vin.contents;
    for (size_t i = 0; i < pv.size(); ++i) dst[i] = 2.0f * (pv[i] - 0.5f);
  }
  const uint32_t H = (uint32_t)c.hidden;
  VisParams vp{};
  vp.N = (uint32_t)N;
  vp.pw = (uint32_t)img.pw;
  vp.hidden = H;
  vp.n_heads = (uint32_t)c.n_heads;
  vp.head_dim = (uint32_t)c.head_dim;
  vp.hd_pad = kHeadPad;
  vp.n_pad = (uint32_t)I.n_pad;
  vp.pos_size = (uint32_t)c.pos_size;
  vp.pool = (uint32_t)c.pool;
  vp.n_soft = (uint32_t)img.n_soft;
  vp.eps = c.rms_eps;
  vp.out_scale = sqrtf((float)c.hidden);
  vp.standardize = c.standardize ? 1 : 0;
  const uint32_t n_rows_pad = (uint32_t)align_up((uint64_t)N, 64);  // K/V rows the attention reads

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [I.gpu->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // Patch embedding (exact fp32 input) + position tables, then layer 0's input norm.
    I.matmul(enc, I.patch_embed, I.vin, c.patch_values(), I.vx, (int)H, N, true);
    [enc setComputePipelineState:I.p_pos];
    [enc setBuffer:I.vx offset:0 atIndex:0];
    [enc setBuffer:I.w offset:I.pos_table atIndex:1];
    [enc setBytes:&vp length:sizeof vp atIndex:2];
    [enc dispatchThreads:MTLSizeMake(H, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    {
      NormParams np{(uint32_t)N, H, c.rms_eps, 1.0f, H, 1};
      [enc setComputePipelineState:I.p_rmsnorm];
      [enc setBuffer:I.vx offset:0 atIndex:0];
      [enc setBuffer:I.w offset:I.layers[0].attn_norm atIndex:1];
      [enc setBuffer:I.vxn offset:0 atIndex:2];
      [enc setBytes:&np length:sizeof np atIndex:3];
      [enc setBuffer:I.vxn16 offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    const int qkv_w = 3 * c.n_heads * c.head_dim;
    for (int l = 0; l < c.n_layers; ++l) {
      const VLayer& L = I.layers[l];
      I.matmul(enc, L.qkv, I.vxn16, (int)H, I.vqkv, qkv_w, N, false);
      [enc setComputePipelineState:I.p_prep];
      [enc setBuffer:I.vqkv offset:0 atIndex:0];
      [enc setBuffer:I.w offset:L.q_norm atIndex:1];
      [enc setBuffer:I.w offset:L.k_norm atIndex:2];
      [enc setBuffer:I.rope offset:0 atIndex:3];
      [enc setBuffer:I.qh offset:0 atIndex:4];
      [enc setBuffer:I.kh offset:0 atIndex:5];
      [enc setBuffer:I.vh offset:0 atIndex:6];
      [enc setBytes:&vp length:sizeof vp atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(3 * c.n_heads, n_rows_pad, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      I.attention(enc, N);
      I.matmul(enc, L.o, I.vattn16, (int)H, I.vbr, (int)H, N, false);
      I.add_norm(enc, L.post_attn_norm, I.w, L.pre_ffn_norm, N);
      I.matmul(enc, L.gate_up, I.vxn16, (int)H, I.vgu, 2 * c.ffn_pad, N, false);
      NormParams gp{(uint32_t)N, (uint32_t)c.ffn_pad, 0, 0, 0, 1};
      [enc setComputePipelineState:I.p_geglu];
      [enc setBuffer:I.vgu offset:0 atIndex:0];
      [enc setBuffer:I.vff offset:0 atIndex:1];
      [enc setBytes:&gp length:sizeof gp atIndex:2];
      [enc setBuffer:I.vff16 offset:0 atIndex:3];
      [enc dispatchThreads:MTLSizeMake(c.ffn_pad, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      I.matmul(enc, L.down, I.vff16, c.ffn_pad, I.vbr, (int)H, N, false);
      if (l + 1 < c.n_layers) I.add_norm(enc, L.post_ffn_norm, I.w, I.layers[l + 1].attn_norm, N);
      else I.add_norm(enc, L.post_ffn_norm, I.ones, 0, N);  // xn unused after the last layer
    }

    // Pooling + standardisation, weightless RMSNorm, projection into the text model's space.
    [enc setComputePipelineState:I.p_pool];
    [enc setBuffer:I.vx offset:0 atIndex:0];
    [enc setBuffer:I.w offset:I.std_bias atIndex:1];
    [enc setBuffer:I.w offset:I.std_scale atIndex:2];
    [enc setBuffer:I.pool offset:0 atIndex:3];
    [enc setBytes:&vp length:sizeof vp atIndex:4];
    [enc dispatchThreads:MTLSizeMake(H, img.n_soft, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    {
      NormParams np{(uint32_t)img.n_soft, H, c.rms_eps, 1.0f, H, 1};
      [enc setComputePipelineState:I.p_rmsnorm];
      [enc setBuffer:I.pool offset:0 atIndex:0];
      [enc setBuffer:I.ones offset:0 atIndex:1];
      [enc setBuffer:I.pooln offset:0 atIndex:2];
      [enc setBytes:&np length:sizeof np atIndex:3];
      [enc setBuffer:I.pool16 offset:0 atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(img.n_soft, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    I.matmul(enc, I.proj, I.pool16, (int)H, I.feat, c.text_hidden, img.n_soft, false);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "vision command buffer failed: %s",
             cb.error ? cb.error.localizedDescription.UTF8String : "?");
    if (gpu_seconds) *gpu_seconds = cb.GPUEndTime - cb.GPUStartTime;
  }
  I.last_n_soft = img.n_soft;
  return img.n_soft;
}

std::vector<float> VisionTower::features() const {
  const Impl& I = *impl_;
  const size_t n = (size_t)I.last_n_soft * I.hdr.cfg.text_hidden;
  const float* f = (const float*)I.feat.contents;
  return std::vector<float>(f, f + n);
}

}  // namespace g4
