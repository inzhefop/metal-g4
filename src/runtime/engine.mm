#include "runtime/engine.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <mutex>
#include <thread>

#include "convert/safetensors.h"
#include "kernels/shared.h"
#include "model/format.h"
#include "runtime/kv_rope.h"
#include "runtime/metal.h"
#include "runtime/vision_tower.h"
#include "util/common.h"
#include "util/json.h"
#include "vision/image.h"
#include "util/term.h"

namespace g4 {

namespace {

std::string spec_tag(const QuantSpec& s) {
  return s.kq() ? std::string("q4k") : strf("q%d%c_g%d", s.bits, s.sym ? 's' : 'a', s.group);
}

// A location in the weights: buffer segment + offset within it. The .g4m data section is split
// into segments (<= kMaxSegment, at tensor boundaries) because Metal caps single buffers at
// maxBufferLength (~30 GB here; a q8 model is 33 GB).
struct WRef {
  id<MTLBuffer> buf = nil;
  uint64_t off = 0;
};

struct QW {  // quantized weight matrix
  WRef q, s, b;
  int rows = 0, cols = 0;
  QuantSpec spec;
  id<MTLComputePipelineState> mv, mv_ks, mv_geglu, mv_softcap, mm, mm_mpp;
  id<MTLComputePipelineState> mv1 = nil;  // T = 1, one row per threadgroup (gate_up, down only)
  // 2 <= T <= kTcMaxT: tensor-op matvec (qmv_tc_*, reads tc_perm-ordered bf16 activations);
  // tc_ks = simdgroups splitting K (tc for mode 0, tc_geglu for mode 1).
  id<MTLComputePipelineState> tc = nil, tc_geglu = nil, tc_softcap = nil;
  int tc_ks = 1, tc_geglu_ks = 1;
};

struct Layer {
  bool full = false;
  int hd = 0, kvh = 0, qdim = 0, qkv_rows = 0;
  WRef attn_norm, q_norm, k_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, scalar;
  QW qkv, o, gate_up, down;
  id<MTLComputePipelineState> qkv_prep_fused;  // decode: qkv matvec + per-head prep (qmv_prep_*)
  // KV cache: offsets into kv_swa (sliding) or kv_full (full) buffers.
  uint64_t k_data = 0, k_scale = 0, v_data = 0, v_scale = 0;
  uint32_t cap = 0;
};

// Gemma 4 assistant ("MTP") drafter for speculative decoding (EngineOptions::drafter_path):
// 4 small decoder layers that attend to the target's K/V of its last sliding / last full layer
// (q_proj / o_proj only), fed concat(target_embed(token) * embed_scale, hidden) through
// pre_projection; a tied 262144-row head and post_projection (the next step's hidden). Weights are
// quantised to q4a_g64 at load (0.25 GB) and run on the target's kernels. Mirrors runtime/mtp_cpu.cpp.
struct DLayer {
  bool full = false;
  int hd = 0, qdim = 0, target = 0;  // target: the target layer whose K/V it reads
  WRef in_norm, q_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, scalar;
  QW q, o, gate_up, down;
};

struct Drafter {
  int D = 0, F = 0, B = 0, qmax = 0;
  id<MTLBuffer> w = nil, small = nil;  // quantised matrices; fp32 norms + scalars
  QW pre, post, head;
  WRef norm;
  std::vector<DLayer> layers;
  // Activations for up to kTcMaxT rows (bf16 copies in tc_perm order for the tensor-op matvec).
  id<MTLBuffer> in, in16, x, xn, xn16, q, att, att16, br, h, h16, logits, tree;
  id<MTLBuffer> hid[2];  // output hidden states of the last two passes ([16][B]); cur = latest
  int cur = 0;
};

constexpr int kQmvRowsPerTg = 16;  // R(4) * SG(4) in qmv.metal
constexpr int kMaxSplits = 128;
constexpr int kSmallT = 8;  // T above this uses the GEMM path (unless the tensor-op matvec takes it)
constexpr int kTcMaxT = 16; // T in [2, kTcMaxT] runs on qmv_tc_* (one 16-token tile)
constexpr uint64_t kMaxSegment = 8ull << 30;
constexpr int kApKB = 1024;  // keys per block in tensor-op prefill attention

// Keys per split for T = 1 attention (`attn`: full layers, and sliding layers with G4_ATTN1):
// nkeys / 48 rounded up to a 128-key block, clamped to [128, 512]. Short contexts need many small
// splits to fill the 40 cores; long ones are faster with fewer, longer splits (less per-split
// setup and reduce work). Full layer, perf_attn sweep (us, 128-key splits -> this rule):
// 8K 157 -> 144, 12K 222 -> 185, 16K 297 -> 252, 24K 402 -> 363, 32K 503 -> 476; <= 4K unchanged.
inline int decode_split_len(int nkeys) {
  return std::clamp((int)align_up((uint64_t)(nkeys + 47) / 48, 128), 128, 512);
}

inline void bindw(id<MTLComputeCommandEncoder> enc, const WRef& r, int idx) {
  [enc setBuffer:r.buf offset:r.off atIndex:idx];
}

}  // namespace

struct Engine::Impl {
  EngineOptions opt;
  G4mHeader hdr;
  Tokenizer tok;
  Gpu gpu;
  std::unique_ptr<VisionTower> vision;  // after gpu: released before it
  // Images (Engine::add_image): soft tokens on the host once encoded ([n_soft][hidden]).
  struct Image {
    ImagePatches patches;  // until encoded
    int n_soft = 0;
    std::vector<float> feat;
    uint64_t gen = 0;  // forward_gen when added
  };
  std::map<int, Image> images;
  uint64_t forward_gen = 0;
  double last_vision = 0;
  // Per chunk: soft-token rows ([C][hidden], row t = chunk token t) and the last key each query
  // sees on sliding layers ([C]); chunk_img is set while a chunk with image tokens is encoded.
  id<MTLBuffer> img_feat = nil, qlim = nil;
  bool chunk_img = false;
  void prepare_images(const int* toks, int n);
  int chunk_len(const int* toks, int i, int n) const;
  void stage_chunk(const int* toks, int T);
  int C = 0;  // prefill chunk
  int pos = 0;
  int last_T = 1;
  // Prompt cache state: hist[p] = token at position p (size == pos). Sliding K/V is valid for
  // positions [swa_lo, pos); the checkpoint holds the ring as it was at ckpt_pos (valid for
  // [ckpt_lo, ckpt_pos), trimmed when the cache is rewound below it).
  std::vector<int> hist;
  int swa_lo = 0;
  id<MTLBuffer> ckpt = nil;
  int ckpt_pos = 0, ckpt_lo = 0;
  uint64_t model_key = 0;
  std::vector<uint8_t> stage;  // host staging for state save/load (allocated on first use)
  int need_lo(int keep) const { return std::max(0, keep - hdr.cfg.swa_window + 1); }
  void after_forward(const int* toks, int n);
  void blit(id<MTLBuffer> src, id<MTLBuffer> dst);
  uint64_t full_rec_bytes() const;
  uint64_t swa_pos_bytes() const;
  // Sliding-layer cache arrays in file order: (layer, K then V, data then scale).
  struct SwaSection {
    uint64_t off, row;  // byte offset in kv_swa / ckpt; bytes per (head, position)
    uint32_t cap;
    int kvh;
  };
  std::vector<SwaSection> swa_sections() const;
  // Copy sliding positions [p0, p1) of every head between a ring buffer and a file section laid out
  // [head][position - file_lo][row]; parallel pread/pwrite of the (at most 2) contiguous slot runs.
  bool swa_io(int fd, bool write, uint8_t* ring, const std::vector<uint64_t>& file_off, int file_lo, int file_n,
              int p0, int p1);  // rows in the most recent chunk
  double last_gpu = 0;
  double load_s = 0, read_gbps = 0;  // load_info()
  uint64_t weight_bytes = 0;
  int ring = 0;  // sliding ring capacity
  size_t kv_elt = 1;

  struct Segment {
    uint64_t begin, end;  // range within the data section
    id<MTLBuffer> buf;
  };
  std::vector<Segment> segs;
  id<MTLBuffer> kv_swa, kv_full, rope, x, xn, qkv, attn, gu, hbuf, br, logits, tokens, part, one;
  QW embed;
  WRef final_norm;
  std::vector<Layer> layers;
  id<MTLBuffer> logits_all = nil;
  id<MTLBuffer> xn16 = nil, attn16 = nil, h16 = nil;
  id<MTLComputePipelineState> p_to_bf16 = nil;
  // Tensor-op prefill attention scratch + pipelines.
  id<MTLBuffer> ap_q = nil, ap_kh = nil, ap_vh = nil, ap_s = nil, ap_p = nil, ap_o = nil, ap_ml = nil;
  id<MTLComputePipelineState> p_ap_pack = nil, p_ap_unpack = nil, p_ap_qk = nil, p_ap_sm = nil, p_ap_pv = nil,
                              p_ap_fin = nil;
  void encode_prefill_attention(id<MTLComputeCommandEncoder> enc, const Layer& L, int T);
  id<MTLComputePipelineState> p_softcap = nil;
  id<MTLComputePipelineState> p_embed, p_rmsnorm, p_add_norm, p_geglu, p_reduce, p_prep_swa, p_prep_full,
      p_attn_swa, p_attn_full, p_attn2_swa;
  // Decode (T = 1): the QKV projection and the per-head prep (norm, RoPE, KV store) run as one
  // dispatch (qmv_prep, kernels/fused.h); `sync` holds its per-head completion counters.
  // G4_NO_FUSE=1 restores the separate dispatches. Fusing attention + split reduce and
  // o/down + add_norm the same way was measured slower (the last threadgroup's tail work sits on
  // the critical path: +1 ms and +4.7 ms per token) and removed.
  bool fuse = true;
  id<MTLBuffer> sync = nil;
  // Calibration statistics (EngineOptions::act_stats): see Engine::act_stats for the layout.
  id<MTLBuffer> astats = nil;
  id<MTLComputePipelineState> p_accum_sq = nil;
  std::vector<uint64_t> astats_off;  // per layer: offset (floats) of its qkv_in section
  uint64_t astats_lm = 0, astats_n = 0;
  void accum(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, uint64_t stats_off, int D, int stride, int T);

  int qkv_stride = 0, attn_stride = 0;
  bool use_mpp = true;  // G4_NO_MPP=1 selects the fp32 GEMM
  bool tc_attn = true;  // tensor-op prefill attention (G4_NO_TC_ATTN=1: scalar kernel)
  bool tc_mv = true;    // 2..kTcMaxT tokens on the tensor-op matvec (G4_NO_TC_MV=1: qmv / GEMM)
  int logits_row = 0;   // row of `logits` holding the last token's logits (tensor-op matvec: T - 1)
  bool tc_chunk(int T) const { return tc_mv && T >= 2 && T <= kTcMaxT && !chunk_img; }
  bool tc_layout_ok();
  // Tensor-op prefill attention Q precision: fp32 (default) or fp16 (G4_AP_PREC=f16: faster at
  // long context, but measurably less accurate at sensitive tokens).
  bool ap_q16 = false;
  // Profiling aid: G4_SKIP=prep,attn,norm,qkv,o,gu,down,lm drops those dispatches (output becomes
  // garbage; only GPU-time deltas are meaningful).
  enum : uint32_t { kPrep = 1, kAttn = 2, kNorm = 4, kQkv = 8, kO = 16, kGu = 32, kDown = 64, kLm = 128 };
  uint32_t skip = 0;
  int ksplit_max_n = 8192;  // qmv K-split for N <= this (G4_KSPLIT_N overrides; 0 disables)
  bool qmv1 = true;  // decode gate_up / down on qmv1_* (G4_QMV1=0: qmv / qmv_ks)
  // Keys per decode-attention split (attn, T = 1). 0 = by context length (decode_split_len);
  // G4_SPLIT=N forces N.
  int split_target = 0;
  // Sliding-layer decode uses attn2 (one simdgroup per 32-key split, no barriers in the key loop):
  // 2.3x faster than attn at a full window. Full layers stay on attn (compute-bound there, 8 heads
  // x 512 dims per key; attn2 is slower). G4_ATTN1=1 forces attn everywhere.
  bool attn2_swa = true;
  int split_swa = 32;  // keys per attn2 split (multiple of 32; G4_SPLIT_SWA overrides)

  void load(const EngineOptions& o);
  void plan_segments();
  void load_weights();
  WRef at(uint64_t off) const;
  WRef f32(const std::string& name) const { return at(hdr.t(name).off_q); }
  QW make_qw(const std::string& name);
  void encode_matmul(id<MTLComputeCommandEncoder> enc, const QW& w, id<MTLBuffer> xb, uint64_t xoff, int x_stride,
                     id<MTLBuffer> yb, uint64_t yoff, int y_stride, int T, int mode, id<MTLBuffer> x16 = nil,
                     id<MTLBuffer> h16o = nil);
  void encode_chunk(id<MTLComputeCommandEncoder> enc, int T, bool want_logits, bool all_rows = false);
  // Decode command buffer for the current position, encoded but not committed. forward() keeps
  // the next step's one (next_cb, for position next_pos) ready while the GPU runs the current one.
  id<MTLCommandBuffer> encode_decode();
  id<MTLCommandBuffer> next_cb = nil;
  int next_pos = -1;

  // ---- speculative decoding ----
  // tree: TreeInfo of the chunk being encoded when tree_mode (verify_tree); every attention / prep
  // dispatch binds it (unused otherwise). tree_toks: the last verified tree, until accept_tree.
  id<MTLBuffer> tree = nil;
  bool tree_mode = false;
  std::vector<int> tree_toks;
  std::unique_ptr<Drafter> drafter;
  void load_drafter(const std::string& dir);
  QW pack_qw(id<MTLBuffer> buf, uint64_t& cursor, const SafetensorsModel& m, const std::vector<std::string>& names,
             int rows_each, int cols, bool fill);
  void qw_pipes(QW& w);
  void encode_draft(id<MTLComputeCommandEncoder> enc, int n);
};

QW Engine::Impl::make_qw(const std::string& name) {
  const TensorRec& t = hdr.t(name);
  G4_CHECK(t.quantized, "%s is not quantized", name.c_str());
  QW w;
  w.q = at(t.off_q);
  w.s = at(t.off_s);
  w.b = at(t.spec.sym ? t.off_s : t.off_b);
  w.rows = (int)t.rows;
  w.cols = (int)t.cols;
  w.spec = t.spec;
  qw_pipes(w);
  return w;
}

void Engine::Impl::qw_pipes(QW& w) {
  std::string tag = spec_tag(w.spec);
  w.mv = gpu.pipeline("qmv_" + tag);
  w.mv_ks = gpu.pipeline("qmv_ks_" + tag);
  w.mv_geglu = gpu.pipeline("qmv_geglu_" + tag);
  w.mv_softcap = gpu.pipeline("qmv_softcap_" + tag);
  w.mm = gpu.pipeline("qmm_" + tag);
  w.mm_mpp = gpu.pipeline("qmm_mpp_" + tag);
  // Tensor-op matvec: split K across simdgroups for narrow matrices (more threadgroups in flight);
  // each part must be a whole number of 128-wide steps.
  auto ks_for = [&](int want) {
    while (want > 1 && (w.cols % (128 * want)) != 0) want /= 2;
    return want;
  };
  w.tc_ks = ks_for(w.rows <= 8192 ? 4 : 2);
  w.tc = gpu.pipeline(w.tc_ks == 4 ? "qmv_tc_ks_b_" + tag : w.tc_ks == 2 ? "qmv_tc_ks2_b_" + tag : "qmv_tc_b_" + tag);
  w.tc_geglu_ks = ks_for(2);
  w.tc_geglu = gpu.pipeline(w.tc_geglu_ks == 2 ? "qmv_tc_geglu_ks2_b_" + tag : "qmv_tc_geglu_b_" + tag);
  w.tc_softcap = gpu.pipeline("qmv_tc_softcap_b_" + tag);
}

void Engine::Impl::load(const EngineOptions& o) {
  opt = o;
  double t0 = now_s();
  hdr = G4mHeader::read(opt.model_path);
  const ModelConfig& c = hdr.cfg;
  C = opt.prefill_chunk;
  G4_CHECK(C >= 128 && C % 128 == 0, "--chunk must be a positive multiple of 128");
  if (!opt.vision_path.empty() && C < (int)align_up((uint64_t)opt.image_tokens, 128)) {
    C = (int)align_up((uint64_t)opt.image_tokens, 128);  // an image's soft tokens fit one chunk
    if (opt.verbose) log_info("prefill chunk raised to %d for images of up to %d tokens", C, opt.image_tokens);
  }
  use_mpp = !getenv("G4_NO_MPP");
  tc_attn = !getenv("G4_NO_TC_ATTN");
  tc_mv = use_mpp && !getenv("G4_NO_TC_MV") && tc_layout_ok();
  if (const char* pr = getenv("G4_AP_PREC")) {
    G4_CHECK(std::string(pr) == "f16" || std::string(pr) == "f32", "G4_AP_PREC must be f32 or f16");
    ap_q16 = std::string(pr) == "f16";
  }
  if (const char* sp = getenv("G4_SPLIT")) split_target = std::max(1, atoi(sp));
  if (getenv("G4_ATTN1")) attn2_swa = false;
  if (const char* sp = getenv("G4_SPLIT_SWA")) split_swa = std::max(32, atoi(sp) / 32 * 32);
  if (const char* ks = getenv("G4_KSPLIT_N")) ksplit_max_n = atoi(ks);
  if (const char* q1 = getenv("G4_QMV1")) qmv1 = atoi(q1) != 0;
  if (const char* sk = getenv("G4_SKIP")) {
    std::string v = sk;
    const std::pair<const char*, uint32_t> names[] = {{"prep", kPrep}, {"attn", kAttn}, {"norm", kNorm}, {"qkv", kQkv},
                                                      {"o", kO},       {"gu", kGu},     {"down", kDown}, {"lm", kLm}};
    for (auto& [n, b] : names)
      if (("," + v + ",").find(std::string(",") + n + ",") != std::string::npos) skip |= b;
  }
  G4_CHECK(opt.max_ctx >= C, "--ctx must be >= chunk");
  kv_elt = opt.kv == KvType::Q8 ? 1 : 2;
  ring = c.swa_window + C;

  // Tokenizer (CPU).
  {
    std::vector<uint8_t> blob(hdr.tok_len);
    int fd = open(opt.model_path.c_str(), O_RDONLY);
    G4_CHECK(fd >= 0 && pread(fd, blob.data(), blob.size(), (off_t)hdr.tok_offset) == (ssize_t)blob.size(),
             "read tokenizer");
    close(fd);
    tok.load_blob(blob.data(), blob.size());
  }

  // ---- memory plan: every buffer the engine will ever use ----
  plan_segments();

  layers.resize(c.n_layers);
  uint64_t swa_bytes = 0, full_bytes = 0;
  auto carve = [](uint64_t& cursor, uint64_t n) {
    uint64_t off = align_up(cursor, 256);
    cursor = off + n;
    return off;
  };
  for (int l = 0; l < c.n_layers; ++l) {
    Layer& L = layers[l];
    L.full = c.is_full(l);
    L.hd = c.head_dim(l);
    L.kvh = c.kv_heads(l);
    L.qdim = c.q_dim(l);
    L.qkv_rows = c.qkv_rows(l);
    uint64_t cap = L.full ? (uint64_t)opt.max_ctx : (uint64_t)ring;
    L.cap = (uint32_t)cap;
    uint64_t data = (uint64_t)L.kvh * cap * L.hd * kv_elt;
    uint64_t sc = opt.kv == KvType::Q8 ? (uint64_t)L.kvh * cap * (L.hd / 32) * 2 : 16;  // fp16 per 32 elts
    if (L.full) {
      L.v_data = carve(full_bytes, data);
      L.v_scale = carve(full_bytes, sc);
      L.k_data = L.v_data;
      L.k_scale = L.v_scale;
    } else {
      L.k_data = carve(swa_bytes, data);
      L.k_scale = carve(swa_bytes, sc);
      L.v_data = carve(swa_bytes, data);
      L.v_scale = carve(swa_bytes, sc);
    }
  }
  kv_swa = gpu.alloc("kv_cache_sliding", swa_bytes);
  if (opt.rewind_checkpoint) ckpt = gpu.alloc("kv_sliding_checkpoint", swa_bytes);
  hist.reserve((size_t)opt.max_ctx);
  kv_full = gpu.alloc(strf("kv_cache_full[%dk]", opt.max_ctx / 1024), full_bytes);
  rope = gpu.alloc("rope_table_full", (uint64_t)opt.max_ctx * c.full_rope_pairs() * 4);

  qkv_stride = 0;
  attn_stride = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    qkv_stride = std::max(qkv_stride, c.qkv_rows(l));
    attn_stride = std::max(attn_stride, c.q_dim(l));
  }
  const uint64_t H = c.hidden;
  // The vision tower (if any) borrows these activation buffers between forward passes: size each
  // to the larger of both uses (VisionTower::shareable_scratch).
  std::map<std::string, uint64_t> vis_need;
  if (!opt.vision_path.empty()) vis_need = VisionTower::shareable_scratch(opt.vision_path, opt.image_tokens);
  auto act = [&](const char* name, const char* role, uint64_t bytes) {
    auto it = vis_need.find(role);
    return gpu.alloc(name, it == vis_need.end() ? bytes : std::max(bytes, it->second));
  };
  x = act("act_x", "x", C * H * 4);
  xn = act("act_xn", "xn", C * H * 4);
  br = act("act_branch", "branch", C * H * 4);
  qkv = act("act_qkv", "qkv", (uint64_t)C * qkv_stride * 4);
  attn = gpu.alloc("act_attn", (uint64_t)C * attn_stride * 4);
  gu = act("act_gate_up", "gate_up", (uint64_t)C * 2 * c.ffn * 4);
  hbuf = act("act_ffn", "ffn", (uint64_t)C * c.ffn * 4);
  // bf16 copies of GEMM inputs for the tensor-op prefill path.
  xn16 = act("act_xn_bf16", "xn_bf16", C * H * 2);
  attn16 = act("act_attn_bf16", "attn_bf16", (uint64_t)C * attn_stride * 2);
  h16 = act("act_ffn_bf16", "ffn_bf16", (uint64_t)C * c.ffn * 2);
  if (use_mpp) {
    const uint64_t rows = (uint64_t)C * c.n_heads;  // T*G rows summed over KV heads
    uint64_t kv_elems = 0;
    for (int l = 0; l < c.n_layers; ++l) kv_elems = std::max<uint64_t>(kv_elems, (uint64_t)c.kv_heads(l) * kApKB * c.head_dim(l));
    ap_q = gpu.alloc("prefill_attn_q", rows * c.full_head_dim * (ap_q16 ? 2 : 4));
    ap_kh = gpu.alloc("prefill_attn_k16", kv_elems * 2);
    ap_vh = gpu.alloc("prefill_attn_v16", kv_elems * 2);
    ap_s = act("prefill_attn_scores", "scores", rows * kApKB * 4);
    ap_p = act("prefill_attn_probs16", "probs16", rows * kApKB * 2);
    ap_o = act("prefill_attn_out", "attn_out", rows * c.full_head_dim * 4);
    ap_ml = gpu.alloc("prefill_attn_stats", rows * 2 * 4);
  }
  logits = gpu.alloc("logits", (uint64_t)kTcMaxT * c.vocab * 4);  // tensor-op matvec: every row
  tokens = gpu.alloc("tokens", (uint64_t)C * 4);
  part = gpu.alloc("attn_partials", (uint64_t)c.n_heads * kMaxSplits * (c.full_head_dim + 2) * 4);
  one = gpu.alloc("const_one", 4);
  tree = gpu.alloc("tree_info", sizeof(TreeInfo));
  memset(tree.contents, 0, sizeof(TreeInfo));
  if (!opt.vision_path.empty()) {
    img_feat = gpu.alloc("image_soft_tokens", (uint64_t)C * H * 4);
    qlim = gpu.alloc("image_key_limits", (uint64_t)C * 4);
  }
  if (opt.all_logits) logits_all = gpu.alloc("logits_all_rows", (uint64_t)C * c.vocab * 4);
  *(float*)one.contents = 1.0f;

  if (opt.memory_detail) gpu.print_ledger();

  // ---- pipelines (all created now, none lazily during inference) ----
  embed = make_qw("embed");
  p_embed = gpu.pipeline("embed_" + spec_tag(embed.spec));
  final_norm = f32("final_norm");
  for (int l = 0; l < c.n_layers; ++l) {
    Layer& L = layers[l];
    L.attn_norm = f32(tn_layer(l, "attn_norm"));
    L.q_norm = f32(tn_layer(l, "q_norm"));
    L.k_norm = f32(tn_layer(l, "k_norm"));
    L.post_attn_norm = f32(tn_layer(l, "post_attn_norm"));
    L.pre_ffn_norm = f32(tn_layer(l, "pre_ffn_norm"));
    L.post_ffn_norm = f32(tn_layer(l, "post_ffn_norm"));
    L.scalar = f32(tn_layer(l, "scalar"));
    L.qkv = make_qw(tn_layer(l, "qkv"));
    L.o = make_qw(tn_layer(l, "o"));
    L.gate_up = make_qw(tn_layer(l, "gate_up"));
    L.down = make_qw(tn_layer(l, "down"));
    if (qmv1) {
      L.gate_up.mv1 = gpu.pipeline("qmv1_geglu_" + spec_tag(L.gate_up.spec));
      L.down.mv1 = gpu.pipeline("qmv1_" + spec_tag(L.down.spec));
    }
    G4_CHECK(L.qkv.rows == L.qkv_rows && L.qkv.cols == c.hidden, "layer %d qkv shape", l);
    G4_CHECK(L.gate_up.rows == 2 * c.ffn && L.down.cols == c.ffn, "layer %d mlp shape", l);
    for (const QW* w : {&L.qkv, &L.o, &L.gate_up, &L.down})
      G4_CHECK(w->rows % 128 == 0, "layer %d: GEMM needs rows %% 128 == 0 (got %d)", l, w->rows);
  }
  const char* kvn = opt.kv == KvType::Q8 ? "q8" : "f16";
  p_rmsnorm = gpu.pipeline("rmsnorm");
  p_add_norm = gpu.pipeline("add_norm");
  p_geglu = gpu.pipeline("geglu");
  p_reduce = gpu.pipeline("attn_reduce");
  p_softcap = gpu.pipeline("softcap");
  p_to_bf16 = gpu.pipeline("to_bf16");
  p_ap_pack = gpu.pipeline(ap_q16 ? "ap_q_pack_f16" : "ap_q_pack_f32");
  p_ap_unpack = gpu.pipeline(strf("ap_kv_unpack_%s", kvn));
  p_ap_qk = gpu.pipeline(ap_q16 ? "ap_bgemm_qk_f16" : "ap_bgemm_qk_f32");
  p_ap_sm = gpu.pipeline("ap_softmax_f16");
  p_ap_pv = gpu.pipeline("ap_bgemm_pv_f16");
  p_ap_fin = gpu.pipeline("ap_finalize");
  p_prep_swa = gpu.pipeline(strf("qkv_prep_%s_hd%d", kvn, c.swa_head_dim));
  p_prep_full = gpu.pipeline(strf("qkv_prep_%s_hd%d", kvn, c.full_head_dim));
  p_attn_swa = gpu.pipeline(strf("attn_%s_swa", kvn));
  p_attn_full = gpu.pipeline(strf("attn_%s_full", kvn));
  p_attn2_swa = gpu.pipeline(strf("attn2_%s_swa", kvn));
  for (Layer& L : layers)
    L.qkv_prep_fused = gpu.pipeline(strf("qmv_prep_%s_hd%d_%s", kvn, L.hd, spec_tag(L.qkv.spec).c_str()));
  fuse = !getenv("G4_NO_FUSE");
  if (opt.act_stats) {
    for (const Layer& L : layers) {
      astats_off.push_back(astats_n);
      astats_n += 2 * (uint64_t)c.hidden + (uint64_t)L.qdim + (uint64_t)c.ffn;
    }
    astats_lm = astats_n;
    astats_n += c.hidden;
    astats = gpu.alloc("calibration_stats", astats_n * 4);
    memset(astats.contents, 0, astats_n * 4);
    p_accum_sq = gpu.pipeline("accum_sq");
  }
  sync = gpu.alloc("sync_counters", 256 * 4);
  memset(sync.contents, 0, 256 * 4);
  G4_CHECK(c.n_heads + 2 * c.swa_kv_heads <= 256, "sync counter layout");

  // Model identity for saved KV states: file size + header region + samples of the weights.
  model_key = g4m_model_key(opt.model_path, hdr.data_len, (uint32_t)opt.kv);

  // ---- fill constant data ----
  {
    uint16_t* r = (uint16_t*)rope.contents;  // half2 (cos, sin)
    const int P = c.full_rope_pairs();
    for (int p = 0; p < opt.max_ctx; ++p)
      for (int j = 0; j < P; ++j) {
        float inv = 1.0f / powf(c.full_rope_theta, (float)(2 * j) / (float)c.full_head_dim);
        double ang = (double)((float)p * inv);  // fp32 angle, as in HF
        r[((size_t)p * P + j) * 2 + 0] = f32_to_f16((float)cos(ang));
        r[((size_t)p * P + j) * 2 + 1] = f32_to_f16((float)sin(ang));
      }
  }
  load_weights();
  if (!opt.drafter_path.empty()) load_drafter(opt.drafter_path);
  if (!opt.vision_path.empty()) {
    std::map<std::string, id<MTLBuffer>> lent = {
        {"x", x},           {"xn", xn},     {"branch", br},  {"xn_bf16", xn16},       {"attn_bf16", attn16},
        {"qkv", qkv},       {"gate_up", gu}, {"ffn", hbuf},  {"ffn_bf16", h16}};
    if (ap_s) lent.insert({{"scores", ap_s}, {"probs16", ap_p}, {"attn_out", ap_o}});
    vision = VisionTower::create(gpu, opt.vision_path, opt.image_tokens, opt.memory_detail, lent);
  }
  gpu.make_resident();
  load_s = now_s() - t0;
  if (opt.memory_detail) log_info("loaded %s in %.1fs", opt.model_path.c_str(), load_s);
}

void Engine::Impl::plan_segments() {
  // Tensor spans in data-section order; cut a new segment when adding a tensor would exceed the cap.
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (auto& [n, t] : hdr.tensors) spans.emplace_back(t.off_q, t.end());
  std::sort(spans.begin(), spans.end());
  const uint64_t cap = std::min<uint64_t>(kMaxSegment, gpu.device.maxBufferLength);
  uint64_t b = 0, e = 0;
  auto flush = [&]() {
    if (e > b) segs.push_back({b, e, gpu.alloc(strf("weights[%zu]", segs.size()), e - b)});
  };
  for (auto& [s0, s1] : spans) {
    G4_CHECK(s1 - s0 <= cap, "tensor of %.2f GB exceeds max buffer length", (s1 - s0) / kGiB);
    if (s1 - b > cap) {
      flush();
      b = s0;
    }
    e = std::max(e, s1);
  }
  flush();
}

WRef Engine::Impl::at(uint64_t off) const {
  for (auto& sg : segs)
    if (off >= sg.begin && off < sg.end) return {sg.buf, off - sg.begin};
  die("weight offset %llu outside all segments", (unsigned long long)off);
}

void Engine::Impl::load_weights() {
  double t0 = now_s();
  int fd = open(opt.model_path.c_str(), O_RDONLY);
  G4_CHECK(fd >= 0, "open %s", opt.model_path.c_str());
  fcntl(fd, F_NOCACHE, 1);  // don't keep a second copy of the weights in the page cache
  const uint64_t chunk = 64ull << 20;
  uint64_t total = 0, all = 0;
  for (auto& sg : segs) all += sg.end - sg.begin;
  __block bool ok = true;

  // Progress bar on a terminal (not with --quiet / when stderr is redirected): the read workers
  // add to `got`, a separate thread redraws the line 10x/s and clears it when loading ends.
  std::atomic<uint64_t> got{0};
  std::atomic<uint64_t>* gotp = &got;
  std::atomic<bool> finished{false};
  std::mutex mu;
  std::condition_variable cv;
  std::thread bar;
  if (opt.verbose && isatty(STDERR_FILENO))
    bar = std::thread([&] {
      std::unique_lock<std::mutex> lk(mu);
      while (!finished) {
        const double done = (double)got.load(), dt = now_s() - t0;
        fprintf(stderr, "\r%s\x1b[K", term::progress(stderr, "loading", done, (double)all, dt > 0.2 ? done / dt : 0).c_str());
        fflush(stderr);
        cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return finished.load(); });
      }
      fprintf(stderr, "\r\x1b[2K");
      fflush(stderr);
    });

  for (auto& sg : segs) {
    const uint64_t len_all = sg.end - sg.begin, base = sg.begin;
    const size_t n = (size_t)((len_all + chunk - 1) / chunk);
    uint8_t* dst = (uint8_t*)sg.buf.contents;
    dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) {
      uint64_t off = i * chunk, len = std::min(chunk, len_all - off), done = 0;
      while (done < len) {
        ssize_t r = pread(fd, dst + off + done, len - done, (off_t)(kDataOffset + base + off + done));
        if (r <= 0) {
          ok = false;
          return;
        }
        done += (uint64_t)r;
        gotp->fetch_add((uint64_t)r, std::memory_order_relaxed);
      }
    });
    total += len_all;
  }
  close(fd);
  if (bar.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu);
      finished = true;
    }
    cv.notify_one();
    bar.join();
  }
  G4_CHECK(ok, "failed reading weights from %s", opt.model_path.c_str());
  weight_bytes = total;
  read_gbps = total / kGiB / (now_s() - t0);
  if (opt.memory_detail)
    log_info("read %.2f GB of weights in %.1fs (%.1f GB/s)", total / kGiB, now_s() - t0, read_gbps);
}

// qmv_tc unpacks weights straight into the matrix unit's (implementation-defined) operand layout:
// check it is the one tc_perm assumes, else run 2..16-token chunks on the old kernels.
bool Engine::Impl::tc_layout_ok() {
  id<MTLBuffer> b = [gpu.device newBufferWithLength:32 * 128 * 2 * 4 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:gpu.pipeline("qmv_tc_probe")];
  [e setBuffer:b offset:0 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const int* o = (const int*)b.contents;
  std::vector<int> seen(32 * 128, 0);
  bool ok = true;
  for (int lane = 0; lane < 32 && ok; ++lane) {
    const int* l = o + lane * 128 * 2;
    const int q = l[0] / 4, r0 = l[1];
    for (int h = 0; h < 2; ++h)
      for (int g = 0; g < 8; ++g)
        for (int sb = 0; sb < 2; ++sb)
          for (int j = 0; j < 4; ++j) {
            const int i = 64 * h + 8 * g + 4 * sb + j, col = 16 * g + 4 * q + j, row = r0 + 8 * sb + 16 * h;
            if (l[2 * i] != col || l[2 * i + 1] != row || row >= 32 || seen[row * 128 + col]++) ok = false;
          }
  }
  if (!ok) log_info("tensor-op matvec disabled: unexpected matrix-unit operand layout (2..16-token chunks use qmv)");
  return ok;
}

void Engine::Impl::encode_matmul(id<MTLComputeCommandEncoder> enc, const QW& w, id<MTLBuffer> xb, uint64_t xoff,
                                 int x_stride, id<MTLBuffer> yb, uint64_t yoff, int y_stride, int T, int mode,
                                 id<MTLBuffer> x16, id<MTLBuffer> h16o) {
  QmvParams p{};
  p.K = (uint32_t)w.cols;
  p.T = (uint32_t)T;
  p.x_stride = (uint32_t)x_stride;
  p.y_stride = (uint32_t)y_stride;
  p.softcap = hdr.cfg.final_logit_softcap;
  bindw(enc, w.q, 0);
  bindw(enc, w.s, 1);
  bindw(enc, w.b, 2);
  [enc setBuffer:xb offset:xoff atIndex:3];
  [enc setBuffer:yb offset:yoff atIndex:4];
  if (tc_chunk(T)) {  // tensor-op matvec on the tc_perm-ordered bf16 copy (row stride K), 32 rows per simdgroup
    G4_CHECK(x16 != nil, "tensor-op matvec needs the bf16 activation copy");
    p.N = (uint32_t)(mode == 1 ? w.rows / 2 : w.rows);
    p.x_stride = (uint32_t)w.cols;
    const int ks = mode == 0 ? w.tc_ks : mode == 1 ? w.tc_geglu_ks : 1;
    [enc setBuffer:x16 offset:0 atIndex:3];
    [enc setComputePipelineState:mode == 0 ? w.tc : mode == 1 ? w.tc_geglu : w.tc_softcap];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setBuffer:(h16o ? h16o : h16) offset:0 atIndex:6];  // mode 1 writes down's input there
    const uint32_t tiles = (p.N + 31) / 32, per_tg = 4 / ks;
    [enc dispatchThreadgroups:MTLSizeMake((tiles + per_tg - 1) / per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return;
  }
  if (mode == 0 && (T > kSmallT || chunk_img)) {
    p.N = (uint32_t)w.rows;
    if (use_mpp) {  // tensor-op GEMM on bf16 activations (x16, row stride K): 128 tokens x 64 rows
      G4_CHECK(x16 != nil, "GEMM path needs the bf16 activation copy");
      p.x_stride = (uint32_t)w.cols;
      [enc setBuffer:x16 offset:0 atIndex:3];
      [enc setComputePipelineState:w.mm_mpp];
      [enc setBytes:&p length:sizeof p atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(w.rows / 64, (T + 127) / 128, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {  // fp32 simdgroup GEMM (reference numerics): 32 tokens x 64 rows
      [enc setComputePipelineState:w.mm];
      [enc setBytes:&p length:sizeof p atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(w.rows / 64, (T + 31) / 32, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return;
  }
  p.N = (uint32_t)(mode == 1 ? w.rows / 2 : w.rows);
  if (T == 1 && w.mv1 && mode != 2) {  // qmv1_*: one row per threadgroup, 8 simdgroups split K
    [enc setComputePipelineState:w.mv1];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(p.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return;
  }
  // Narrow outputs with long rows (o_proj, down_proj): split K across the 4 simdgroups.
  const bool ksplit = mode == 0 && p.N <= (uint32_t)ksplit_max_n;
  [enc setComputePipelineState:mode == 0 ? (ksplit ? w.mv_ks : w.mv) : mode == 1 ? w.mv_geglu : w.mv_softcap];
  [enc setBytes:&p length:sizeof p atIndex:5];
  const uint32_t rows_per_tg = ksplit ? kQmvRowsPerTg / 4 : kQmvRowsPerTg;
  [enc dispatchThreadgroups:MTLSizeMake((p.N + rows_per_tg - 1) / rows_per_tg, T, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Engine::Impl::accum(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, uint64_t stats_off, int D, int stride,
                         int T) {
  NormParams np{(uint32_t)T, (uint32_t)D, 0, 0, (uint32_t)stride, 0};
  [enc setComputePipelineState:p_accum_sq];
  [enc setBuffer:xb offset:0 atIndex:0];
  [enc setBuffer:astats offset:stats_off * 4 atIndex:1];
  [enc setBytes:&np length:sizeof np atIndex:2];
  [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Engine::Impl::encode_prefill_attention(id<MTLComputeCommandEncoder> enc, const Layer& L, const int T) {
  const ModelConfig& c = hdr.cfg;
  const uint32_t G = (uint32_t)(c.n_heads / L.kvh), R = (uint32_t)T * G, hd = (uint32_t)L.hd;
  id<MTLBuffer> kvb = L.full ? kv_full : kv_swa;
  APParams ap{};
  ap.T = (uint32_t)T;
  ap.G = G;
  ap.kv_heads = (uint32_t)L.kvh;
  ap.head_dim = hd;
  ap.p0 = (uint32_t)pos;
  ap.window = L.full ? 0 : (uint32_t)c.swa_window;
  ap.k_lo = (ap.window && ap.p0 + 1 > ap.window) ? ap.p0 + 1 - ap.window : 0;  // first key query 0 sees
  ap.k_hi = ap.p0 + (uint32_t)T;
  ap.KB = kApKB;
  ap.ring = L.full ? 0 : 1;
  ap.cap = L.cap;
  ap.derive_k = L.full ? 1 : 0;
  ap.rope_pairs = (uint32_t)(L.full ? c.full_rope_pairs() : L.hd / 2);
  ap.qkv_stride = (uint32_t)qkv_stride;
  ap.out_stride = (uint32_t)attn_stride;
  ap.qdim = (uint32_t)L.qdim;
  ap.lim = (chunk_img && !L.full) ? 1 : 0;  // image blocks are bidirectional on sliding layers only

  [enc setComputePipelineState:p_ap_pack];
  [enc setBuffer:qkv offset:0 atIndex:0];
  [enc setBuffer:ap_q offset:0 atIndex:1];
  [enc setBytes:&ap length:sizeof ap atIndex:2];
  [enc dispatchThreads:MTLSizeMake(hd, R, L.kvh) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

  for (uint32_t kb0 = ap.k_lo; kb0 < ap.k_hi; kb0 += kApKB) {
    ap.kb0 = kb0;
    ap.kbv = (uint32_t)align_up(std::min<uint32_t>(kApKB, ap.k_hi - kb0), 64);
    ap.first = kb0 == ap.k_lo ? 1 : 0;

    [enc setComputePipelineState:p_ap_unpack];
    [enc setBuffer:kvb offset:L.k_data atIndex:0];
    [enc setBuffer:kvb offset:L.k_scale atIndex:1];
    [enc setBuffer:kvb offset:L.v_data atIndex:2];
    [enc setBuffer:kvb offset:L.v_scale atIndex:3];
    bindw(enc, L.k_norm, 4);
    [enc setBuffer:rope offset:0 atIndex:5];
    [enc setBuffer:ap_kh offset:0 atIndex:6];
    [enc setBuffer:ap_vh offset:0 atIndex:7];
    [enc setBytes:&ap length:sizeof ap atIndex:8];
    [enc dispatchThreads:MTLSizeMake(hd / 2, ap.kbv, L.kvh) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    BGemmParams qk{R, ap.kbv, hd, hd, hd, (uint32_t)kApKB, R * hd, (uint32_t)kApKB * hd, R * (uint32_t)kApKB};
    [enc setComputePipelineState:p_ap_qk];
    [enc setBuffer:ap_q offset:0 atIndex:0];
    [enc setBuffer:ap_kh offset:0 atIndex:1];
    [enc setBuffer:ap_s offset:0 atIndex:2];
    [enc setBytes:&qk length:sizeof qk atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((ap.kbv + 63) / 64, (R + 63) / 64, L.kvh)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  
    [enc setComputePipelineState:p_ap_sm];
    [enc setBuffer:ap_s offset:0 atIndex:0];
    [enc setBuffer:ap_p offset:0 atIndex:1];
    [enc setBuffer:ap_o offset:0 atIndex:2];
    [enc setBuffer:ap_ml offset:0 atIndex:3];
    [enc setBytes:&ap length:sizeof ap atIndex:4];
    [enc setBuffer:(ap.lim ? qlim : ap_ml) offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(R, L.kvh, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    BGemmParams pv{R, hd, ap.kbv, (uint32_t)kApKB, hd, hd, R * (uint32_t)kApKB, (uint32_t)kApKB * hd, R * hd};
    [enc setComputePipelineState:p_ap_pv];
    [enc setBuffer:ap_p offset:0 atIndex:0];
    [enc setBuffer:ap_vh offset:0 atIndex:1];
    [enc setBuffer:ap_o offset:0 atIndex:2];
    [enc setBytes:&pv length:sizeof pv atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(hd / 64, (R + 63) / 64, L.kvh) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  [enc setComputePipelineState:p_ap_fin];
  [enc setBuffer:ap_o offset:0 atIndex:0];
  [enc setBuffer:ap_ml offset:0 atIndex:1];
  [enc setBuffer:attn offset:0 atIndex:2];
  [enc setBuffer:attn16 offset:0 atIndex:3];
  [enc setBytes:&ap length:sizeof ap atIndex:4];
  [enc dispatchThreads:MTLSizeMake(hd, R, L.kvh) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Engine::Impl::encode_chunk(id<MTLComputeCommandEncoder> enc, const int T, bool want_logits, bool all_rows) {
  const ModelConfig& c = hdr.cfg;
  const uint32_t H = c.hidden;
  // Prefill GEMMs read bf16 activation copies; producers write them only when needed.
  // A chunk with image tokens always takes this path (its attention needs the per-query key limits).
  const bool tcm = !all_rows && tc_chunk(T);  // tensor-op matvec: producers write tc_perm bf16 copies
  const bool gemm = use_mpp && !tcm && (T > kSmallT || all_rows || chunk_img);
  const uint32_t want16 = gemm ? 1u : tcm ? 2u : 0u;

  // Embedding.
  {
    NormParams np{(uint32_t)T, H, c.rms_eps, c.embed_scale, H};
    [enc setComputePipelineState:p_embed];
    bindw(enc, embed.q, 0);
    bindw(enc, embed.s, 1);
    bindw(enc, embed.b, 2);
    [enc setBuffer:tokens offset:0 atIndex:3];
    [enc setBuffer:x offset:0 atIndex:4];
    [enc setBytes:&np length:sizeof np atIndex:5];
    [enc setBuffer:(chunk_img ? img_feat : x) offset:0 atIndex:6];  // read only for image tokens
    [enc dispatchThreads:MTLSizeMake(H / 32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
  // Input norm of layer 0.
  {
    NormParams np{(uint32_t)T, H, c.rms_eps, 1.0f, H, want16};
    [enc setComputePipelineState:p_rmsnorm];
    [enc setBuffer:x offset:0 atIndex:0];
    bindw(enc, layers[0].attn_norm, 1);
    [enc setBuffer:xn offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof np atIndex:3];
    [enc setBuffer:xn16 offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  }

  for (int l = 0; l < c.n_layers; ++l) {
    const Layer& L = layers[l];
    id<MTLBuffer> kvb = L.full ? kv_full : kv_swa;

    const bool fz = fuse && T == 1 && !gemm && skip == 0 && !astats;  // fused qkv + prep
    if (astats) accum(enc, xn, astats_off[l], (int)H, (int)H, T);

    AttnParams ap{};
    ap.T = (uint32_t)T;
    ap.pos0 = (uint32_t)pos;
    ap.n_heads = (uint32_t)c.n_heads;
    ap.kv_heads = (uint32_t)L.kvh;
    ap.head_dim = (uint32_t)L.hd;
    ap.cap = L.cap;
    ap.window = L.full ? 0 : (uint32_t)c.swa_window;
    ap.ring = L.full ? 0 : 1;
    ap.derive_k = L.full ? 1 : 0;
    ap.rope_pairs = (uint32_t)(L.full ? c.full_rope_pairs() : L.hd / 2);
    ap.rope_theta = L.full ? c.full_rope_theta : c.swa_rope_theta;
    ap.eps = c.rms_eps;
    ap.qkv_stride = (uint32_t)qkv_stride;
    ap.out_stride = (uint32_t)attn_stride;
    ap.tree = tree_mode ? 1 : 0;

    if (fz) {  // QKV projection; the last threadgroup of each head slot runs its prep
      QmvParams qp{(uint32_t)L.qkv.rows, (uint32_t)L.qkv.cols, 1, H, (uint32_t)qkv_stride, 0.0f};
      [enc setComputePipelineState:L.qkv_prep_fused];
      bindw(enc, L.qkv.q, 0);
      bindw(enc, L.qkv.s, 1);
      bindw(enc, L.qkv.b, 2);
      [enc setBuffer:xn offset:0 atIndex:3];
      [enc setBuffer:qkv offset:0 atIndex:4];
      [enc setBytes:&qp length:sizeof qp atIndex:5];
      bindw(enc, L.q_norm, 6);
      bindw(enc, L.k_norm, 7);
      [enc setBuffer:kvb offset:L.k_data atIndex:8];
      [enc setBuffer:kvb offset:L.k_scale atIndex:9];
      [enc setBuffer:kvb offset:L.v_data atIndex:10];
      [enc setBuffer:kvb offset:L.v_scale atIndex:11];
      [enc setBytes:&ap length:sizeof ap atIndex:12];
      [enc setBuffer:sync offset:0 atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(L.qkv.rows / kQmvRowsPerTg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (!(skip & kQkv)) {
      encode_matmul(enc, L.qkv, xn, 0, H, qkv, 0, qkv_stride, T, 0, xn16);
    }

    // Q/K/V norm + RoPE + cache store.
    if (!fz && !(skip & kPrep)) {
    [enc setComputePipelineState:L.full ? p_prep_full : p_prep_swa];
    [enc setBuffer:qkv offset:0 atIndex:0];
    bindw(enc, L.q_norm, 1);
    bindw(enc, L.k_norm, 2);
    [enc setBuffer:kvb offset:L.k_data atIndex:4];
    [enc setBuffer:kvb offset:L.k_scale atIndex:5];
    [enc setBuffer:kvb offset:L.v_data atIndex:6];
    [enc setBuffer:kvb offset:L.v_scale atIndex:7];
    [enc setBytes:&ap length:sizeof ap atIndex:8];
    [enc setBuffer:tree offset:0 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(c.n_heads + L.kvh * (L.full ? 1 : 2), T, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Attention.
    int n_splits = 1;
    if (T == 1 || (!gemm && T <= kTcMaxT)) {  // decode / verification: split K (partials hold T * splits <= kMaxSplits)
      // Tree mode: a query's keys are up to a window before its position plus <= T chunk keys.
      const int nkeys = tree_mode ? (L.full ? pos : std::min(pos, c.swa_window)) + T
                                  : L.full ? pos + T : std::min(pos + T, c.swa_window);
      const int len = split_target > 0 ? split_target : decode_split_len(nkeys);
      n_splits = std::clamp((nkeys + len - 1) / len, 1, kMaxSplits / T);
      ap.split_len = (uint32_t)((nkeys + n_splits - 1) / n_splits);
    } else {
      ap.split_len = 0xFFFFFFFFu;
    }
    ap.n_splits = (uint32_t)n_splits;
    if (gemm && tc_attn && !(skip & kAttn)) {
      encode_prefill_attention(enc, L, T);  // tensor ops; also writes attn16 for o_proj
    } else if (!(skip & kAttn)) {
    const bool v2 = T == 1 && !L.full && attn2_swa;
    uint32_t grid_y = (uint32_t)n_splits;
    if (v2) {  // 32-key splits, 4 per threadgroup (G = 2 heads per simdgroup)
      const int nkeys = std::min(pos + 1, c.swa_window);
      ap.split_len = (uint32_t)split_swa;
      n_splits = (nkeys + split_swa - 1) / split_swa;
      ap.n_splits = (uint32_t)n_splits;
      grid_y = (uint32_t)((n_splits + 3) / 4);
    }
    [enc setComputePipelineState:v2 ? p_attn2_swa : L.full ? p_attn_full : p_attn_swa];
    [enc setBuffer:qkv offset:0 atIndex:0];
    [enc setBuffer:kvb offset:L.k_data atIndex:1];
    [enc setBuffer:kvb offset:L.k_scale atIndex:2];
    [enc setBuffer:kvb offset:L.v_data atIndex:3];
    [enc setBuffer:kvb offset:L.v_scale atIndex:4];
    bindw(enc, L.k_norm, 5);
    [enc setBuffer:rope offset:0 atIndex:6];
    [enc setBuffer:attn offset:0 atIndex:7];
    [enc setBuffer:part offset:0 atIndex:8];
    [enc setBytes:&ap length:sizeof ap atIndex:9];
    [enc setBuffer:tree offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(L.kvh, grid_y, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (n_splits > 1) {
      [enc setComputePipelineState:p_reduce];
      [enc setBuffer:part offset:0 atIndex:0];
      [enc setBuffer:attn offset:0 atIndex:1];
      [enc setBytes:&ap length:sizeof ap atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    }

    // Output projection + residual + pre-FFN norm.
    if (((gemm && !tc_attn) || tcm) && !(skip & kO)) {  // convert the attention output for o_proj
      NormParams cp{(uint32_t)T, (uint32_t)L.qdim, 0, 0, (uint32_t)attn_stride, tcm ? 2u : 1u};
      [enc setComputePipelineState:p_to_bf16];
      [enc setBuffer:attn offset:0 atIndex:0];
      [enc setBuffer:attn16 offset:0 atIndex:1];
      [enc setBytes:&cp length:sizeof cp atIndex:2];
      [enc dispatchThreads:MTLSizeMake(L.qdim, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (astats) accum(enc, attn, astats_off[l] + H, L.qdim, attn_stride, T);
    if (!(skip & kO)) encode_matmul(enc, L.o, attn, 0, attn_stride, br, 0, H, T, 0, attn16);
    NormParams np{(uint32_t)T, H, c.rms_eps, 1.0f, H, want16};
    if (!(skip & kNorm)) {
    [enc setComputePipelineState:p_add_norm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:br offset:0 atIndex:1];
    bindw(enc, L.post_attn_norm, 2);
    bindw(enc, L.pre_ffn_norm, 3);
    [enc setBuffer:xn offset:0 atIndex:4];
    [enc setBuffer:one offset:0 atIndex:5];
    [enc setBytes:&np length:sizeof np atIndex:6];
    [enc setBuffer:xn16 offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    // MLP.
    if (astats) accum(enc, xn, astats_off[l] + H + L.qdim, (int)H, (int)H, T);
    if (skip & kGu) {
    } else if ((T <= kSmallT || tcm) && !chunk_img) {
      encode_matmul(enc, L.gate_up, xn, 0, H, hbuf, 0, c.ffn, T, 1, xn16);
    } else {
      encode_matmul(enc, L.gate_up, xn, 0, H, gu, 0, 2 * c.ffn, T, 0, xn16);
      NormParams gp{(uint32_t)T, (uint32_t)c.ffn, 0, 0, 0, want16};
      [enc setComputePipelineState:p_geglu];
      [enc setBuffer:gu offset:0 atIndex:0];
      [enc setBuffer:hbuf offset:0 atIndex:1];
      [enc setBuffer:h16 offset:0 atIndex:3];
      [enc setBytes:&gp length:sizeof gp atIndex:2];
      [enc dispatchThreads:MTLSizeMake(c.ffn, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (astats) accum(enc, hbuf, astats_off[l] + 2 * H + L.qdim, c.ffn, c.ffn, T);
    if (!(skip & kDown)) encode_matmul(enc, L.down, hbuf, 0, c.ffn, br, 0, H, T, 0, h16);

    // Residual + layer scalar + next layer's input norm (or the final norm).
    if (!(skip & kNorm)) {
    [enc setComputePipelineState:p_add_norm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:br offset:0 atIndex:1];
    bindw(enc, L.post_ffn_norm, 2);
    bindw(enc, (l + 1 < c.n_layers ? layers[l + 1].attn_norm : final_norm), 3);
    [enc setBuffer:xn offset:0 atIndex:4];
    bindw(enc, L.scalar, 5);
    [enc setBytes:&np length:sizeof np atIndex:6];
    [enc setBuffer:xn16 offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
  }

  if (astats) accum(enc, xn, astats_lm, (int)H, (int)H, T);
  if (all_rows) {
    // Every row through the GEMM path (T padded to the tile), then the softcap in place.
    encode_matmul(enc, embed, xn, 0, H, logits_all, 0, c.vocab, std::max(T, kSmallT + 1), 0, xn16);
    NormParams sp{(uint32_t)T, (uint32_t)c.vocab, 0, c.final_logit_softcap, 0};
    [enc setComputePipelineState:p_softcap];
    [enc setBuffer:logits_all offset:0 atIndex:0];
    [enc setBytes:&sp length:sizeof sp atIndex:1];
    [enc dispatchThreads:MTLSizeMake(c.vocab, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else if (want_logits && !(skip & kLm) && tcm) {  // every row (flat cost), last one at row T - 1
    encode_matmul(enc, embed, xn, 0, H, logits, 0, c.vocab, T, 2, xn16);
  } else if (want_logits && !(skip & kLm)) {
    encode_matmul(enc, embed, xn, (uint64_t)(T - 1) * H * 4, H, logits, 0, c.vocab, 1, 2);
  }
  logits_row = tcm && want_logits ? T - 1 : 0;
}

// ------------------------------------------------------------------------------------------------

// Construction and destruction run in their own autorelease pools: `serve` (resource saver) builds
// and drops engines on long-lived threads, where autoreleased Metal objects would otherwise pile up.
Engine::Engine(const EngineOptions& opt) : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    impl_->load(opt);
    // Warm-up: exercise both the decode and prefill paths once so every pipeline and driver-side
    // structure is touched before the first real request, then reset.
    int bos = impl_->hdr.cfg.bos_id;
    std::vector<int> warm(std::min(impl_->C, 64), bos);
    forward(warm.data(), (int)warm.size(), false);
    forward(&bos, 1, true);
    reset();
  }
}

Engine::~Engine() {
  @autoreleasepool {
    impl_.reset();
  }
}
const ModelConfig& Engine::config() const { return impl_->hdr.cfg; }
VisionTower* Engine::vision() const { return impl_->vision.get(); }
const Tokenizer& Engine::tokenizer() const { return impl_->tok; }
int Engine::pos() const { return impl_->pos; }
int Engine::max_ctx() const { return impl_->opt.max_ctx; }
void Engine::reset() {
  impl_->pos = 0;
  impl_->hist.clear();
  impl_->swa_lo = 0;
  impl_->ckpt_pos = impl_->ckpt_lo = 0;
}
int Engine::window() const { return impl_->hdr.cfg.swa_window; }
uint64_t Engine::model_key() const { return impl_->model_key; }
const std::vector<int>& Engine::cached_tokens() const { return impl_->hist; }

Engine::DraftView Engine::draft_view() const {
  const Impl& I = *impl_;
  const ModelConfig& c = I.hdr.cfg;
  int ls = -1, lf = -1;
  for (int l = 0; l < c.n_layers; ++l) (c.is_full(l) ? lf : ls) = l;
  auto kv = [&](const Layer& L, id<MTLBuffer> b) {
    const uint8_t* base = (const uint8_t*)b.contents;
    return DraftKv{base + L.k_data, base + L.k_scale, base + L.v_data, base + L.v_scale, L.kvh, L.hd, (int)L.cap};
  };
  const Layer& F = I.layers[lf];
  DraftView v{};
  v.hidden = (const float*)I.xn.contents + (size_t)(std::max(I.last_T, 1) - 1) * c.hidden;
  v.swa = kv(I.layers[ls], I.kv_swa);
  v.full = kv(F, I.kv_full);
  v.full_k_norm = (const float*)((const uint8_t*)F.k_norm.buf.contents + F.k_norm.off);
  v.q8 = I.opt.kv == KvType::Q8;
  v.swa_lo = I.swa_lo;
  return v;
}

void Engine::embed_row(int id, float* out) const {
  const Impl& I = *impl_;
  const QW& e = I.embed;
  const QuantSpec& sp = e.spec;
  const auto* q = (const uint8_t*)e.q.buf.contents + e.q.off + (uint64_t)id * sp.q_bytes(1, e.cols);
  const auto* s = (const uint16_t*)((const uint8_t*)e.s.buf.contents + e.s.off + (uint64_t)id * sp.s_bytes(1, e.cols));
  const uint16_t* b =
      sp.sym ? nullptr
             : (const uint16_t*)((const uint8_t*)e.b.buf.contents + e.b.off + (uint64_t)id * sp.b_bytes(1, e.cols));
  dequantize_row(q, s, b, e.cols, sp, out);
  for (int i = 0; i < e.cols; ++i) out[i] *= I.hdr.cfg.embed_scale;
}

void Engine::Impl::after_forward(const int* toks, int n) {
  hist.insert(hist.end(), toks, toks + n);
  pos += n;
  last_T = n;
  swa_lo = std::max(swa_lo, pos - ring);  // the ring now holds the last `ring` positions
}

void Engine::Impl::blit(id<MTLBuffer> src, id<MTLBuffer> dst) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu.queue commandBufferWithUnretainedReferences];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:src.length];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU blit failed");
  }
}

int Engine::reusable_prefix(const int* toks, int n) const {
  const Impl& I = *impl_;
  int l = 0;
  const int lim = std::min(n - 1, I.pos);
  while (l < lim && I.hist[l] == toks[l]) ++l;
  l = image_boundary(toks, l);  // the rest must start outside an image run
  if (l == 0) return 0;
  if (I.swa_lo <= I.need_lo(l)) return l;  // window before l still in the ring
  // Otherwise the checkpoint may still hold it (e.g. regenerating after a long reply).
  const int k = image_boundary(toks, std::min(l, I.ckpt_pos));
  if (I.ckpt && k > 0 && I.ckpt_lo <= I.need_lo(k)) return k;
  return 0;
}

void Engine::rewind(int keep) {
  Impl& I = *impl_;
  G4_CHECK(keep >= 0 && keep <= I.pos, "rewind(%d) outside [0, %d]", keep, I.pos);
  G4_CHECK(keep == I.pos || image_boundary(I.hist.data(), keep) == keep, "rewind(%d) inside an image", keep);
  if (keep == 0) {
    reset();
    return;
  }
  if (I.swa_lo > I.need_lo(keep)) {
    G4_CHECK(I.ckpt && keep <= I.ckpt_pos && I.ckpt_lo <= I.need_lo(keep),
             "rewind(%d): sliding window no longer cached", keep);
    I.blit(I.ckpt, I.kv_swa);
    I.swa_lo = I.ckpt_lo;
  }
  I.pos = keep;
  I.hist.resize((size_t)keep);
  I.ckpt_pos = std::min(I.ckpt_pos, keep);  // checkpoint positions >= keep no longer match
}

void Engine::checkpoint() {
  Impl& I = *impl_;
  if (!I.ckpt || I.pos == 0) return;
  I.blit(I.kv_swa, I.ckpt);
  I.ckpt_pos = I.pos;
  I.ckpt_lo = I.swa_lo;
}

// ---- context shifting ----

int Engine::shift_reusable(int at, int n, const int* toks, int len) const {
  const Impl& I = *impl_;
  if (at <= 0 || n <= 0 || at >= len) return 0;
  for (int i = 0; i < at; ++i)
    if (I.hist[i] != toks[i]) return 0;
  // The deleted block must not cut an image run of the cache.
  if (at + n < I.pos && (image_boundary(I.hist.data(), at) != at || image_boundary(I.hist.data(), at + n) != at + n))
    return 0;
  // With the sliding ring as it is (cache up to `end`, sliding K/V from `lo`) ...
  auto reuse_with = [&](int lo, int end) {
    if (at + n >= end) return 0;
    int k = 0;
    const int lim = std::min(len - at, end - at - n);
    while (k < lim && toks[at + k] == I.hist[at + n + k]) ++k;
    const int reuse = image_boundary(toks, std::min(at + k, len - 1));
    // After the shift sliding K/V is valid from max(lo, at + n) - n on; the window before
    // `reuse` must lie inside that (so it never reaches back into [0, at) either).
    const int new_lo = std::max(lo, at + n) - n;
    if (reuse <= at || new_lo > I.need_lo(reuse)) return 0;
    return reuse;
  };
  // ... or as the checkpoint holds it: the end of the last prompt, before its reply moved the
  // ring on (a summary request after the chat: its prompt and output follow the kept messages).
  int r = reuse_with(I.swa_lo, I.pos);
  if (I.ckpt && I.ckpt_pos > 0) r = std::max(r, reuse_with(I.ckpt_lo, I.ckpt_pos));
  return r;
}

void Engine::shift(int at, int n, int reuse) {
  Impl& I = *impl_;
  // Serve `reuse` from the checkpoint if the live ring no longer can (see shift_reusable).
  if (reuse > 0 && I.ckpt && I.ckpt_pos > at + n && reuse <= I.ckpt_pos - n &&
      (reuse > I.pos - n || std::max(I.swa_lo, at + n) - n > I.need_lo(reuse))) {
    I.blit(I.ckpt, I.kv_swa);
    I.swa_lo = I.ckpt_lo;
    I.pos = I.ckpt_pos;
    I.hist.resize((size_t)I.ckpt_pos);
  }
  G4_CHECK(at > 0 && n > 0 && at + n < I.pos, "shift(%d, %d) outside the cache (%d tokens)", at, n, I.pos);
  const ModelConfig& c = I.hdr.cfg;
  const bool q8 = I.opt.kv == KvType::Q8;
  const int old_pos = I.pos, new_lo = std::max(I.swa_lo, at + n) - n, new_pos = I.pos - n;
  uint8_t* swa = (uint8_t*)I.kv_swa.contents;
  uint8_t* full = (uint8_t*)I.kv_full.contents;

  // Work items: full-layer arrays to compact, sliding arrays to rotate by n slots.
  struct Job {
    uint8_t* base;  // [kvh][cap][row]
    uint64_t row;
    uint32_t cap;
    int kvh;
    bool full;
  };
  std::vector<Job> jobs;
  for (const Layer& L : I.layers) {
    const uint64_t drow = (uint64_t)L.hd * I.kv_elt, srow = (uint64_t)L.hd / 16;
    if (L.full) {
      jobs.push_back({full + L.v_data, drow, L.cap, L.kvh, true});
      if (q8) jobs.push_back({full + L.v_scale, srow, L.cap, L.kvh, true});
    } else {
      for (uint64_t off : {L.k_data, L.v_data}) jobs.push_back({swa + off, drow, L.cap, L.kvh, false});
      if (q8)
        for (uint64_t off : {L.k_scale, L.v_scale}) jobs.push_back({swa + off, srow, L.cap, L.kvh, false});
    }
  }
  const Job* jp = jobs.data();
  const int kvh_max = std::max(c.swa_kv_heads, c.full_kv_heads);
  dispatch_apply(jobs.size() * (size_t)kvh_max, DISPATCH_APPLY_AUTO, ^(size_t idx) {
    const Job& j = jp[idx / kvh_max];
    const int h = (int)(idx % kvh_max);
    if (h >= j.kvh) return;
    uint8_t* a = j.base + (uint64_t)h * j.cap * j.row;
    if (j.full) {  // positions [at + n, old_pos) -> [at, new_pos)
      memmove(a + (uint64_t)at * j.row, a + (uint64_t)(at + n) * j.row, (uint64_t)(old_pos - at - n) * j.row);
    } else {  // slot s -> s - n (mod cap): rotate the array left by r slots
      const uint64_t r = (uint64_t)n % j.cap;
      if (r == 0) return;
      std::vector<uint8_t> tmp(a, a + r * j.row);
      memmove(a, a + r * j.row, (j.cap - r) * j.row);
      memcpy(a + (j.cap - r) * j.row, tmp.data(), tmp.size());
    }
  });

  // Re-rotate the kept sliding K vectors from position p to p - n (kv_rope.h).
  std::vector<const Layer*> sl;
  for (const Layer& L : I.layers)
    if (!L.full) sl.push_back(&L);
  const Layer* const* slp = sl.data();
  const int kvh = c.swa_kv_heads;
  const float theta = c.swa_rope_theta;
  if (new_lo < new_pos)
    dispatch_apply(sl.size() * (size_t)kvh, DISPATCH_APPLY_AUTO, ^(size_t idx) {
      const Layer& L = *slp[idx / kvh];
      const int h = (int)(idx % kvh), D = L.hd;
      std::vector<float> cs(D / 2), sn(D / 2), tmp(D);
      rope_shift_table(D, theta, n, cs.data(), sn.data());
      for (int p = new_lo; p < new_pos; ++p) {
        const uint64_t vec = (uint64_t)h * L.cap + (uint32_t)p % L.cap;
        if (q8)
          rerotate_q8((int8_t*)(swa + L.k_data) + vec * D, (_Float16*)(swa + L.k_scale) + vec * (D / 32), D,
                      cs.data(), sn.data(), tmp.data());
        else
          rerotate_f16((_Float16*)(swa + L.k_data) + vec * D, D, cs.data(), sn.data(), tmp.data());
      }
    });

  I.hist.erase(I.hist.begin() + at, I.hist.begin() + at + n);
  I.pos = new_pos;
  I.swa_lo = new_lo;
  I.ckpt_pos = I.ckpt_lo = 0;  // the checkpoint holds the old numbering
}

// ---- KV state on disk ----

uint64_t Engine::Impl::full_rec_bytes() const {
  uint64_t b = 0;
  for (const Layer& L : layers)
    if (L.full) b += (uint64_t)L.kvh * ((uint64_t)L.hd * kv_elt + (opt.kv == KvType::Q8 ? (uint64_t)L.hd / 16 : 0));
  return b;
}

uint64_t Engine::Impl::swa_pos_bytes() const {
  uint64_t b = 0;
  for (const Layer& L : layers)
    if (!L.full) b += 2 * ((uint64_t)L.kvh * L.hd * kv_elt + (opt.kv == KvType::Q8 ? (uint64_t)L.kvh * L.hd / 16 : 0));
  return b;
}

namespace {

constexpr size_t kStageBytes = 32u << 20;

// Sequential writer/reader through a staging buffer (large I/O, page cache bypassed).
struct Stager {
  int fd;
  uint8_t* buf;
  size_t cap, used = 0;
  uint64_t total = 0;
  bool ok = true;
  void flush_write() {
    size_t done = 0;
    while (done < used) {
      ssize_t r = write(fd, buf + done, used - done);
      if (r <= 0) {
        ok = false;
        break;
      }
      done += (size_t)r;
    }
    total += used;
    used = 0;
  }
  void put(const void* p, size_t n) {
    while (n) {
      size_t k = std::min(n, cap - used);
      memcpy(buf + used, p, k);
      used += k;
      p = (const uint8_t*)p + k;
      n -= k;
      if (used == cap) flush_write();
    }
  }
  // Reader: `avail` bytes buffered starting at buf + used.
  size_t avail = 0;
  void get(void* p, size_t n) {
    while (n) {
      if (avail == 0) {
        used = 0;
        ssize_t r = read(fd, buf, cap);
        if (r <= 0) {
          ok = false;
          memset(p, 0, n);
          return;
        }
        avail = (size_t)r;
        total += (uint64_t)r;
      }
      size_t k = std::min(n, avail);
      memcpy(p, buf + used, k);
      used += k;
      avail -= k;
      p = (uint8_t*)p + k;
      n -= k;
    }
  }
};

// Row addresses of one sliding/full cache array: [kvh][cap][row] with slot = pos % cap (ring) or pos.
struct CacheRows {
  uint8_t* base;
  uint64_t row;   // bytes per (head, position)
  uint32_t cap;
  uint8_t* at(int head, int pos) const { return base + ((uint64_t)head * cap + (uint32_t)pos % cap) * row; }
};

}  // namespace

std::vector<Engine::Impl::SwaSection> Engine::Impl::swa_sections() const {
  std::vector<SwaSection> v;
  const bool q8 = opt.kv == KvType::Q8;
  for (const Layer& L : layers) {
    if (L.full) continue;
    for (int kv = 0; kv < 2; ++kv) {
      v.push_back({kv ? L.v_data : L.k_data, (uint64_t)L.hd * kv_elt, L.cap, L.kvh});
      if (q8) v.push_back({kv ? L.v_scale : L.k_scale, (uint64_t)L.hd / 16, L.cap, L.kvh});
    }
  }
  return v;
}

bool Engine::Impl::swa_io(int fd, bool write, uint8_t* ring, const std::vector<uint64_t>& file_off, int file_lo,
                          int file_n, int p0, int p1) {
  if (p1 <= p0) return true;
  const auto secs = swa_sections();
  const SwaSection* sp = secs.data();
  const uint64_t* fo = file_off.data();
  const int kvh = secs[0].kvh;
  __block bool ok = true;
  dispatch_apply(secs.size() * (size_t)kvh, DISPATCH_APPLY_AUTO, ^(size_t job) {
    const SwaSection& sc = sp[job / kvh];
    const uint64_t h = job % kvh;
    for (int p = p0; p < p1;) {
      const uint32_t slot = (uint32_t)p % sc.cap;
      const int n = std::min(p1 - p, (int)(sc.cap - slot));
      uint8_t* mem = ring + sc.off + (h * sc.cap + slot) * sc.row;
      const off_t f = (off_t)(fo[job / kvh] + (h * (uint64_t)file_n + (uint64_t)(p - file_lo)) * sc.row);
      const size_t len = (size_t)n * sc.row;
      if ((write ? pwrite(fd, mem, len, f) : pread(fd, mem, len, f)) != (ssize_t)len) ok = false;
      p += n;
    }
  });
  return ok;
}

bool Engine::read_state_header(const std::string& base, KvFileHeader* h, std::vector<int>* tokens) const {
  const Impl& I = *impl_;
  int fd = open((base + ".g4kv").c_str(), O_RDONLY);
  if (fd < 0) return false;
  bool ok = pread(fd, h, sizeof *h, 0) == (ssize_t)sizeof *h && memcmp(h->magic, "G4KV", 4) == 0 && h->version == 1 &&
            h->model_key == I.model_key && h->kv_type == (uint32_t)I.opt.kv && h->window == (uint32_t)window() &&
            h->full_rec_bytes == I.full_rec_bytes() && h->swa_pos_bytes == I.swa_pos_bytes() &&
            h->swa_lo <= h->n_tokens && h->n_tokens > 0;
  if (ok && tokens) {
    tokens->resize(h->n_tokens);
    ok = pread(fd, tokens->data(), h->n_tokens * 4ull, sizeof *h) == (ssize_t)(h->n_tokens * 4ull);
  }
  close(fd);
  return ok;
}

uint64_t Engine::save_state(const std::string& base, int full_from) {
  Impl& I = *impl_;
  G4_CHECK(I.pos > 0, "save_state: empty cache");
  full_from = std::clamp(full_from, 0, I.pos);
  if (I.stage.empty()) I.stage.resize(kStageBytes);
  const bool q8 = I.opt.kv == KvType::Q8;

  // Full-layer V records [full_from, pos), appended after the records already in the file.
  const std::string full_path = base + ".g4kvf";
  int fd = open(full_path.c_str(), O_WRONLY | O_CREAT, 0644);
  G4_CHECK(fd >= 0, "cannot write %s", full_path.c_str());
  fcntl(fd, F_NOCACHE, 1);
  const uint64_t rec = I.full_rec_bytes();
  G4_CHECK(ftruncate(fd, (off_t)(full_from * rec)) == 0 && lseek(fd, (off_t)(full_from * rec), SEEK_SET) >= 0,
           "seek %s", full_path.c_str());
  Stager w{fd, I.stage.data(), I.stage.size()};
  for (int p = full_from; p < I.pos; ++p)
    for (const Layer& L : I.layers) {
      if (!L.full) continue;
      CacheRows d{(uint8_t*)I.kv_full.contents + L.v_data, (uint64_t)L.hd * I.kv_elt, L.cap};
      CacheRows sc{(uint8_t*)I.kv_full.contents + L.v_scale, (uint64_t)L.hd / 16, L.cap};
      for (int h = 0; h < L.kvh; ++h) {
        w.put(d.at(h, p), d.row);
        if (q8) w.put(sc.at(h, p), sc.row);
      }
    }
  w.flush_write();
  uint64_t total = w.total;
  G4_CHECK(w.ok, "write %s failed (disk full?)", full_path.c_str());
  close(fd);

  // Header + tokens + sliding K/V for [lo, pos), written to a temp file and renamed into place.
  // Positions below the ring's range come from the checkpoint when it reaches further back, so a
  // reloaded state can still be rewound to the end of the last prompt (regenerate after a restart).
  const bool from_ckpt = I.ckpt && I.ckpt_pos > 0 && I.ckpt_lo < I.swa_lo && I.ckpt_pos >= I.swa_lo;
  const int lo = from_ckpt ? I.ckpt_lo : I.swa_lo;
  const std::string meta = base + ".g4kv", tmp = meta + ".tmp";
  fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  G4_CHECK(fd >= 0, "cannot write %s", tmp.c_str());
  fcntl(fd, F_NOCACHE, 1);
  KvFileHeader h{};
  memcpy(h.magic, "G4KV", 4);
  h.version = 1;
  h.model_key = I.model_key;
  h.kv_type = (uint32_t)I.opt.kv;
  h.n_tokens = (uint32_t)I.pos;
  h.swa_lo = (uint32_t)lo;
  h.window = (uint32_t)window();
  h.full_rec_bytes = rec;
  h.swa_pos_bytes = I.swa_pos_bytes();
  const int ns = I.pos - lo;
  const auto secs = I.swa_sections();
  std::vector<uint64_t> foff(secs.size());
  uint64_t o = sizeof h + I.hist.size() * 4;
  for (size_t i = 0; i < secs.size(); ++i) foff[i] = o, o += (uint64_t)secs[i].kvh * ns * secs[i].row;
  bool ok = pwrite(fd, &h, sizeof h, 0) == (ssize_t)sizeof h &&
            pwrite(fd, I.hist.data(), I.hist.size() * 4, sizeof h) == (ssize_t)(I.hist.size() * 4);
  // Positions [lo, swa_lo) only exist in the checkpoint; the rest comes from the live ring.
  if (ok && from_ckpt)
    ok = I.swa_io(fd, true, (uint8_t*)I.ckpt.contents, foff, lo, ns, lo, std::min(I.swa_lo, I.pos));
  if (ok) ok = I.swa_io(fd, true, (uint8_t*)I.kv_swa.contents, foff, lo, ns, std::max(lo, I.swa_lo), I.pos);
  total += o;
  close(fd);
  if (!ok) unlink(tmp.c_str());
  G4_CHECK(ok, "write %s failed (disk full?)", tmp.c_str());
  G4_CHECK(rename(tmp.c_str(), meta.c_str()) == 0, "rename %s", tmp.c_str());
  return total;
}

uint64_t Engine::load_state(const std::string& base, int keep) {
  Impl& I = *impl_;
  KvFileHeader h{};
  G4_CHECK(read_state_header(base, &h, nullptr), "%s.g4kv: not a state of this model", base.c_str());
  G4_CHECK(keep > 0 && keep <= (int)h.n_tokens && keep <= I.opt.max_ctx, "load_state: bad keep %d", keep);
  G4_CHECK(h.swa_lo == 0 || (int)h.swa_lo <= I.need_lo(keep), "load_state: window before %d not stored", keep);
  if (I.stage.empty()) I.stage.resize(kStageBytes);
  const bool q8 = I.opt.kv == KvType::Q8;
  reset();

  // Full-layer records [0, keep).
  int fd = open((base + ".g4kvf").c_str(), O_RDONLY);
  G4_CHECK(fd >= 0, "open %s.g4kvf", base.c_str());
  fcntl(fd, F_NOCACHE, 1);
  Stager r{fd, I.stage.data(), I.stage.size()};
  for (int p = 0; p < keep; ++p)
    for (const Layer& L : I.layers) {
      if (!L.full) continue;
      CacheRows d{(uint8_t*)I.kv_full.contents + L.v_data, (uint64_t)L.hd * I.kv_elt, L.cap};
      CacheRows sc{(uint8_t*)I.kv_full.contents + L.v_scale, (uint64_t)L.hd / 16, L.cap};
      for (int hd = 0; hd < L.kvh; ++hd) {
        r.get(d.at(hd, p), d.row);
        if (q8) r.get(sc.at(hd, p), sc.row);
      }
    }
  uint64_t total = r.total;
  bool ok = r.ok;
  close(fd);
  G4_CHECK(ok, "%s.g4kvf is truncated", base.c_str());

  // Sliding K/V: the file stores [swa_lo, n); load [lo, keep) with lo = the most the ring can hold.
  const int lo = std::max((int)h.swa_lo, keep - I.ring);
  fd = open((base + ".g4kv").c_str(), O_RDONLY);
  G4_CHECK(fd >= 0, "open %s.g4kv", base.c_str());
  fcntl(fd, F_NOCACHE, 1);
  {
    const int ns = (int)(h.n_tokens - h.swa_lo);
    const auto secs = I.swa_sections();
    std::vector<uint64_t> foff(secs.size());
    uint64_t o = sizeof h + h.n_tokens * 4ull;
    for (size_t i = 0; i < secs.size(); ++i) foff[i] = o, o += (uint64_t)secs[i].kvh * ns * secs[i].row;
    ok = I.swa_io(fd, false, (uint8_t*)I.kv_swa.contents, foff, (int)h.swa_lo, ns, lo, keep);
    total += (uint64_t)(keep - lo) * I.swa_pos_bytes();
  }
  close(fd);
  G4_CHECK(ok, "%s.g4kv is truncated", base.c_str());

  KvFileHeader h2{};
  std::vector<int> toks;
  G4_CHECK(read_state_header(base, &h2, &toks), "re-read %s.g4kv", base.c_str());
  I.hist.assign(toks.begin(), toks.begin() + keep);
  I.pos = keep;
  I.swa_lo = lo;
  I.ckpt_pos = I.ckpt_lo = 0;
  return total;
}

id<MTLCommandBuffer> Engine::Impl::encode_decode() {
  id<MTLCommandBuffer> cb = [gpu.queue commandBufferWithUnretainedReferences];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  encode_chunk(enc, 1, true);
  [enc endEncoding];
  return cb;
}

const float* Engine::forward(const int* toks, int n, bool want_logits) {
  Impl& I = *impl_;
  G4_CHECK(n > 0, "forward: no tokens");
  G4_CHECK(I.pos + n <= I.opt.max_ctx, "context full: %d + %d > --ctx %d", I.pos, n, I.opt.max_ctx);
  I.last_gpu = 0;
  I.prepare_images(toks, n);  // checks token ids; runs the vision tower on new images
  if (n == 1 && want_logits && !is_image_id(toks[0])) {
    // Decode step. The command buffer depends only on the position (the token id is read from
    // `tokens` when it runs), so the next step's buffer is encoded while the GPU runs this one.
    @autoreleasepool {
      id<MTLCommandBuffer> cb = I.next_cb && I.next_pos == I.pos ? I.next_cb : I.encode_decode();
      I.next_cb = nil;
      *(uint32_t*)I.tokens.contents = (uint32_t)toks[0];
      [cb commit];
      if (I.pos + 2 <= I.opt.max_ctx) {
        ++I.pos;  // encode_chunk reads the position
        I.next_cb = I.encode_decode();
        I.next_pos = I.pos--;
      }
      [cb waitUntilCompleted];
      G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU error: %s",
               cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
      I.last_gpu = cb.GPUEndTime - cb.GPUStartTime;
    }
    I.after_forward(toks, 1);
    return (const float*)I.logits.contents;
  }
  for (int i = 0, T; i < n; i += T) {
    T = I.chunk_len(toks, i, n);
    const bool last = i + T == n;
    I.stage_chunk(toks + i, T);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [I.gpu.queue commandBufferWithUnretainedReferences];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      I.encode_chunk(enc, T, want_logits && last);
      I.chunk_img = false;  // the pre-encoded decode buffers never see it
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU error: %s",
               cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
      I.last_gpu += cb.GPUEndTime - cb.GPUStartTime;
    }
    I.after_forward(toks + i, T);
  }
  return want_logits ? (const float*)I.logits.contents + (size_t)I.logits_row * I.hdr.cfg.vocab : nullptr;
}

double Engine::last_gpu_time() const { return impl_->last_gpu; }
double Engine::last_vision_time() const { return impl_->last_vision; }
int Engine::chunk_len(const int* toks, int n) const { return impl_->chunk_len(toks, 0, n); }

// ---- image input ----

std::vector<int> Engine::add_image(const ImagePatches& p) {
  Impl& I = *impl_;
  G4_CHECK(I.vision, "image input needs the vision tower (--vision)");
  const VisionConfig& vc = I.vision->config();
  G4_CHECK(p.n_soft > 0 && p.n_soft <= I.vision->max_tokens(), "image of %d soft tokens (max %d)", p.n_soft,
           I.vision->max_tokens());
  // FNV-1a over the preprocessed pixels and grid, seeded with the tower file's key.
  uint64_t h = 1469598103934665603ull ^ I.vision->key();
  auto mix = [&](const uint8_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ d[i]) * 1099511628211ull;
  };
  const int32_t dims[4] = {p.ph, p.pw, p.resized.w, p.resized.h};
  mix((const uint8_t*)dims, sizeof dims);
  mix(p.resized.px.data(), p.resized.px.size());
  const int id = kImageIdBase | (int)(h & (uint64_t)(kImageIdBase - 1));
  // Drop images neither in the cache nor added for the coming forward().
  std::vector<uint8_t> in_cache;
  for (auto it = I.images.begin(); it != I.images.end();) {
    const bool keep = it->second.gen == I.forward_gen ||
                      std::find(I.hist.begin(), I.hist.end(), it->first) != I.hist.end();
    it = keep ? std::next(it) : I.images.erase(it);
  }
  Impl::Image& im = I.images[id];
  if (im.n_soft == 0) {
    im.patches = p;
    im.n_soft = p.n_soft;
  }
  G4_CHECK(im.n_soft == p.n_soft, "image id collision");
  im.gen = I.forward_gen;
  std::vector<int> run;
  run.reserve((size_t)p.n_soft + 2);
  run.push_back(vc.boi_token);
  run.insert(run.end(), (size_t)p.n_soft, id);
  run.push_back(vc.eoi_token);
  return run;
}

void Engine::Impl::prepare_images(const int* toks, int n) {
  ++forward_gen;
  last_vision = 0;
  for (int i = 0; i < n;) {
    const int t = toks[i];
    if (!Engine::is_image_id(t)) {
      G4_CHECK(t >= 0 && t < hdr.cfg.vocab, "token id %d out of range", t);
      ++i;
      continue;
    }
    auto it = images.find(t);
    G4_CHECK(it != images.end(), "image token %d: image not added (Engine::add_image)", t);
    G4_CHECK(!(i == 0 && !hist.empty() && hist.back() == t),
             "an image's soft tokens must be computed in one forward() (cache split inside an image)");
    int j = i;
    while (j < n && toks[j] == t) ++j;
    G4_CHECK(j - i == it->second.n_soft, "image run of %d tokens; the image has %d soft tokens", j - i,
             it->second.n_soft);
    Image& im = it->second;
    if (im.feat.empty()) {
      double s = 0;
      vision->encode(im.patches, &s);
      last_vision += s;
      im.feat = vision->features();
      im.patches = ImagePatches();
    }
    i = j;
  }
}

int Engine::Impl::chunk_len(const int* toks, int i, int n) const {
  int T = std::min(C, n - i);
  if (i + T < n && Engine::is_image_id(toks[i + T]) && toks[i + T] == toks[i + T - 1]) {
    int s = i + T - 1;  // an image run crosses the chunk end: end the chunk before it
    while (s > i && toks[s - 1] == toks[s]) --s;
    G4_CHECK(s > i, "image run longer than the prefill chunk");
    T = s - i;
  }
  return T;
}

void Engine::Impl::stage_chunk(const int* toks, int T) {
  uint32_t* tb = (uint32_t*)tokens.contents;
  chunk_img = false;
  for (int k = 0; k < T; ++k) {
    tb[k] = Engine::is_image_id(toks[k]) ? 0x80000000u : (uint32_t)toks[k];
    chunk_img |= Engine::is_image_id(toks[k]);
  }
  if (!chunk_img) return;
  G4_CHECK(use_mpp && tc_attn, "image input needs the tensor-op prefill path (unset G4_NO_MPP / G4_NO_TC_ATTN)");
  const size_t H = (size_t)hdr.cfg.hidden;
  float* f = (float*)img_feat.contents;
  uint32_t* lim = (uint32_t*)qlim.contents;
  for (int k = 0; k < T;) {
    if (!Engine::is_image_id(toks[k])) {
      lim[k] = (uint32_t)(pos + k);
      ++k;
      continue;
    }
    int e = k;
    while (e < T && toks[e] == toks[k]) ++e;
    const Image& im = images.at(toks[k]);
    G4_CHECK(e - k == im.n_soft && !im.feat.empty(), "image run split across chunks");
    memcpy(f + (size_t)k * H, im.feat.data(), (size_t)im.n_soft * H * 4);
    for (int q = k; q < e; ++q) lim[q] = (uint32_t)(pos + e - 1);
    k = e;
  }
}

Engine::LoadInfo Engine::load_info() const {
  const Impl& I = *impl_;
  LoadInfo li;
  li.seconds = I.load_s;
  li.read_gbps = I.read_gbps;
  li.weight_bytes = I.weight_bytes;
  li.gpu_bytes = I.gpu.total_allocated();
  li.gpu_budget = I.gpu.budget();
  li.provenance = I.hdr.provenance.dump();
  return li;
}

std::vector<float> Engine::act_stats() const {
  const Impl& I = *impl_;
  G4_CHECK(I.astats, "act_stats: engine built without EngineOptions::act_stats");
  const float* p = (const float*)I.astats.contents;
  return std::vector<float>(p, p + I.astats_n);
}
int Engine::chunk() const { return impl_->C; }

const float* Engine::forward_rows(const int* toks, int n) {
  Impl& I = *impl_;
  G4_CHECK(n >= 1 && n <= kTcMaxT, "forward_rows takes 1..%d tokens", kTcMaxT);
  G4_CHECK(n == 1 || I.tc_mv, "forward_rows needs the tensor-op matvec (unset G4_NO_MPP / G4_NO_TC_MV)");
  for (int i = 0; i < n; ++i) G4_CHECK(!is_image_id(toks[i]), "forward_rows takes text tokens only");
  const float* l = forward(toks, n, true);
  return n == 1 ? l : (const float*)I.logits.contents;  // rows 0 .. n - 1
}

const float* Engine::forward_all(const int* toks, int n) {
  Impl& I = *impl_;
  G4_CHECK(I.logits_all, "forward_all requires EngineOptions::all_logits");
  G4_CHECK(n > 0 && n <= I.C, "forward_all: 1..chunk tokens");
  G4_CHECK(I.pos + n <= I.opt.max_ctx, "context full");
  I.last_gpu = 0;
  I.prepare_images(toks, n);
  G4_CHECK(I.chunk_len(toks, 0, n) == n, "forward_all: an image run crosses the end of the chunk");
  I.stage_chunk(toks, n);
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [I.gpu.queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    I.encode_chunk(enc, n, false, true);
    I.chunk_img = false;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU error");
  }
  I.after_forward(toks, n);
  return (const float*)I.logits_all.contents;
}

// ---- speculative decoding ----------------------------------------------------------------------

// Quantise rows from the drafter checkpoint (names stacked: e.g. gate then up) into buf at cursor
// as q4a_g64 (fill = false: only advance the cursor, to size the buffer). q4 vs q8 drafter on 6
// roleplay prompts: 3.19 vs 3.12 tokens per step (noise), drafting 8.6 vs 11.4 ms per step.
QW Engine::Impl::pack_qw(id<MTLBuffer> buf, uint64_t& cursor, const SafetensorsModel& m,
                         const std::vector<std::string>& names, int rows_each, int cols, bool fill) {
  QW w;
  w.spec = QuantSpec{4, 64, false};
  w.rows = rows_each * (int)names.size();
  w.cols = cols;
  auto carve = [&](uint64_t n) {
    const uint64_t off = align_up(cursor, 256);
    cursor = off + n;
    return off;
  };
  const uint64_t oq = carve(w.spec.q_bytes(w.rows, cols)), os = carve(w.spec.s_bytes(w.rows, cols)),
                 ob = carve(w.spec.b_bytes(w.rows, cols));
  if (!fill) return w;
  w.q = {buf, oq};
  w.s = {buf, os};
  w.b = {buf, ob};
  uint8_t* base = (uint8_t*)buf.contents;
  std::vector<float> f((size_t)rows_each * cols);
  for (size_t k = 0; k < names.size(); ++k) {
    const TensorView& t = m.get(names[k]);
    G4_CHECK(t.numel() == (int64_t)rows_each * cols, "drafter %s: %lld values, expected %d x %d", names[k].c_str(),
             (long long)t.numel(), rows_each, cols);
    t.to_f32(0, t.numel(), f.data());
    const uint64_t r0 = (uint64_t)k * rows_each;
    quantize_rows(f.data(), rows_each, cols, w.spec, base + oq + w.spec.q_bytes(r0, cols),
                  (uint16_t*)(base + os + w.spec.s_bytes(r0, cols)), (uint16_t*)(base + ob + w.spec.b_bytes(r0, cols)));
  }
  qw_pipes(w);
  return w;
}

void Engine::Impl::load_drafter(const std::string& dir) {
  const ModelConfig& c = hdr.cfg;
  G4_CHECK(tc_mv, "speculative decoding needs the tensor-op matvec (unset G4_NO_MPP / G4_NO_TC_MV)");
  std::ifstream f(dir + "/config.json");
  G4_CHECK(f, "drafter: %s/config.json not found", dir.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  const Json cfg = Json::parse(ss.str());
  G4_CHECK(cfg.str_or("model_type", "") == "gemma4_assistant", "drafter %s is not a Gemma 4 assistant (model_type %s)",
           dir.c_str(), cfg.str_or("model_type", "?").c_str());
  G4_CHECK(!cfg.has("use_ordered_embeddings") || !cfg["use_ordered_embeddings"].boolean(),
           "drafters with ordered (centroid) embeddings are not supported");
  const Json& tc = cfg["text_config"];
  auto d = std::make_unique<Drafter>();
  d->D = (int)tc["hidden_size"].i64();
  d->F = (int)tc["intermediate_size"].i64();
  d->B = (int)cfg["backbone_hidden_size"].i64();
  const int n_layers = (int)tc["num_hidden_layers"].i64();
  const Json& rp = tc["rope_parameters"];
  // The drafter's attention runs on the target's kernels and K/V: everything that shapes it must match.
  G4_CHECK(d->B == c.hidden && (int)tc["vocab_size"].i64() == c.vocab, "drafter is for another backbone (hidden %d, vocab %lld)",
           d->B, (long long)tc["vocab_size"].i64());
  G4_CHECK((int)tc["num_attention_heads"].i64() == c.n_heads && (int)tc["head_dim"].i64() == c.swa_head_dim &&
               (int)tc["global_head_dim"].i64() == c.full_head_dim && (int)tc["sliding_window"].i64() == c.swa_window &&
               (int)tc["num_kv_shared_layers"].i64() == n_layers,
           "drafter attention does not match the target model");
  G4_CHECK((float)rp["sliding_attention"].num_or("rope_theta", 1e4) == c.swa_rope_theta &&
               (float)rp["full_attention"].num_or("rope_theta", 1e6) == c.full_rope_theta &&
               (int)(rp["full_attention"].num_or("partial_rotary_factor", 1.0) * c.full_head_dim) / 2 == c.full_rope_pairs(),
           "drafter RoPE does not match the target model");
  G4_CHECK(d->D % 128 == 0 && d->F % 128 == 0 && d->D <= 8192, "drafter shape");
  int ls = -1, lf = -1;
  for (int l = 0; l < c.n_layers; ++l) (c.is_full(l) ? lf : ls) = l;

  SafetensorsModel m(dir);
  auto layer_name = [](int l, const char* n) { return strf("model.layers.%d.%s", l, n); };
  // Two passes: size everything, then allocate and quantise into place.
  id<MTLBuffer> wbuf = nil;
  for (int pass = 0; pass < 2; ++pass) {
    const bool fill = pass == 1;
    uint64_t cur = 0;
    d->pre = pack_qw(wbuf, cur, m, {"pre_projection.weight"}, d->D, 2 * d->B, fill);
    d->post = pack_qw(wbuf, cur, m, {"post_projection.weight"}, d->B, d->D, fill);
    d->head = pack_qw(wbuf, cur, m, {"model.embed_tokens.weight"}, c.vocab, d->D, fill);
    d->layers.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
      DLayer& L = d->layers[l];
      L.full = tc["layer_types"][(size_t)l].str() == "full_attention";
      L.hd = L.full ? c.full_head_dim : c.swa_head_dim;
      L.qdim = c.n_heads * L.hd;
      L.target = L.full ? lf : ls;
      L.q = pack_qw(wbuf, cur, m, {layer_name(l, "self_attn.q_proj.weight")}, L.qdim, d->D, fill);
      L.o = pack_qw(wbuf, cur, m, {layer_name(l, "self_attn.o_proj.weight")}, d->D, L.qdim, fill);
      L.gate_up = pack_qw(wbuf, cur, m, {layer_name(l, "mlp.gate_proj.weight"), layer_name(l, "mlp.up_proj.weight")}, d->F,
                          d->D, fill);
      L.down = pack_qw(wbuf, cur, m, {layer_name(l, "mlp.down_proj.weight")}, d->D, d->F, fill);
      d->qmax = std::max(d->qmax, L.qdim);
    }
    if (!fill) wbuf = gpu.alloc("drafter_weights_q4", cur);
  }
  // Norm weights and layer scalars (fp32).
  {
    uint64_t n = (uint64_t)d->D + 1;  // final norm, one
    for (const DLayer& L : d->layers) n += 4 * (uint64_t)d->D + L.hd + 1;
    d->small = gpu.alloc("drafter_norms", n * 4);
    float* base = (float*)d->small.contents;
    uint64_t off = 0;
    auto put = [&](const std::string& name, int64_t numel, float dflt) {
      WRef r{d->small, off * 4};
      if (m.has(name)) {
        const TensorView& t = m.get(name);
        G4_CHECK(t.numel() == numel, "drafter %s: %lld values, expected %lld", name.c_str(), (long long)t.numel(),
                 (long long)numel);
        t.to_f32(0, numel, base + off);
      } else {
        G4_CHECK(dflt != 0.0f, "drafter tensor %s missing", name.c_str());
        std::fill(base + off, base + off + numel, dflt);
      }
      off += (uint64_t)numel;
      return r;
    };
    d->norm = put("model.norm.weight", d->D, 0.0f);
    for (int l = 0; l < n_layers; ++l) {
      DLayer& L = d->layers[l];
      L.in_norm = put(layer_name(l, "input_layernorm.weight"), d->D, 0.0f);
      L.q_norm = put(layer_name(l, "self_attn.q_norm.weight"), L.hd, 0.0f);
      L.post_attn_norm = put(layer_name(l, "post_attention_layernorm.weight"), d->D, 0.0f);
      L.pre_ffn_norm = put(layer_name(l, "pre_feedforward_layernorm.weight"), d->D, 0.0f);
      L.post_ffn_norm = put(layer_name(l, "post_feedforward_layernorm.weight"), d->D, 0.0f);
      L.scalar = put(layer_name(l, "layer_scalar"), 1, 1.0f);
    }
  }
  const uint64_t R = kTcMaxT;
  d->in = gpu.alloc("drafter_in", R * 2 * d->B * 4);
  d->in16 = gpu.alloc("drafter_in_bf16", R * 2 * d->B * 2);
  d->x = gpu.alloc("drafter_x", R * d->D * 4);
  d->xn = gpu.alloc("drafter_xn", R * d->D * 4);
  d->xn16 = gpu.alloc("drafter_xn_bf16", R * d->D * 2);
  d->q = gpu.alloc("drafter_q", R * d->qmax * 4);
  d->att = gpu.alloc("drafter_attn", R * d->qmax * 4);
  d->att16 = gpu.alloc("drafter_attn_bf16", R * d->qmax * 2);
  d->br = gpu.alloc("drafter_branch", R * d->D * 4);
  d->h = gpu.alloc("drafter_ffn", R * d->F * 4);
  d->h16 = gpu.alloc("drafter_ffn_bf16", R * d->F * 2);
  d->logits = gpu.alloc("drafter_logits", R * c.vocab * 4);
  d->tree = gpu.alloc("drafter_tree_info", sizeof(TreeInfo));
  for (int i = 0; i < 2; ++i) d->hid[i] = gpu.alloc(strf("drafter_hidden[%d]", i), R * d->B * 4);
  // Rows >= n of the bf16 inputs feed discarded matrix-unit columns: they must be finite.
  for (id<MTLBuffer> b : {d->in16, d->xn16, d->att16, d->h16}) memset(b.contents, 0, b.length);
  if (opt.memory_detail)
    log_info("drafter: %s (%d layers, hidden %d, q4: %.2f GB)", dir.c_str(), n_layers, d->D, wbuf.length / kGiB);
  drafter = std::move(d);
}

// One drafter pass over n rows (inputs staged in drafter->in / in16, TreeInfo in drafter->tree).
void Engine::Impl::encode_draft(id<MTLComputeCommandEncoder> enc, const int n) {
  const ModelConfig& c = hdr.cfg;
  Drafter& d = *drafter;
  const uint32_t D = (uint32_t)d.D, want16 = n >= 2 ? 2u : 0u;
  encode_matmul(enc, d.pre, d.in, 0, 2 * d.B, d.x, 0, d.D, n, 0, d.in16);
  {
    NormParams np{(uint32_t)n, D, c.rms_eps, 1.0f, D, want16};
    [enc setComputePipelineState:p_rmsnorm];
    [enc setBuffer:d.x offset:0 atIndex:0];
    bindw(enc, d.layers[0].in_norm, 1);
    [enc setBuffer:d.xn offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof np atIndex:3];
    [enc setBuffer:d.xn16 offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  }
  for (size_t l = 0; l < d.layers.size(); ++l) {
    const DLayer& L = d.layers[l];
    const Layer& T = layers[L.target];
    id<MTLBuffer> kvb = T.full ? kv_full : kv_swa;
    encode_matmul(enc, L.q, d.xn, 0, d.D, d.q, 0, d.qmax, n, 0, d.xn16);

    AttnParams ap{};
    ap.T = (uint32_t)n;
    ap.pos0 = (uint32_t)pos;
    ap.n_heads = (uint32_t)c.n_heads;
    ap.kv_heads = (uint32_t)T.kvh;
    ap.head_dim = (uint32_t)T.hd;
    ap.cap = T.cap;
    ap.window = T.full ? 0 : (uint32_t)c.swa_window;
    ap.ring = T.full ? 0 : 1;
    ap.derive_k = T.full ? 1 : 0;
    ap.rope_pairs = (uint32_t)(T.full ? c.full_rope_pairs() : T.hd / 2);
    ap.rope_theta = T.full ? c.full_rope_theta : c.swa_rope_theta;
    ap.eps = c.rms_eps;
    ap.qkv_stride = (uint32_t)d.qmax;
    ap.out_stride = (uint32_t)d.qmax;
    ap.tree = 1;
    const int nkeys = T.full ? pos : std::min(pos, c.swa_window);
    const int len = split_target > 0 ? split_target : decode_split_len(nkeys);
    const int n_splits = std::clamp((nkeys + len - 1) / len, 1, kMaxSplits / n);
    ap.split_len = (uint32_t)((nkeys + n_splits - 1) / n_splits);
    ap.n_splits = (uint32_t)n_splits;

    // q norm + RoPE at the query position (Q head slots only: grid x = n_heads).
    [enc setComputePipelineState:T.full ? p_prep_full : p_prep_swa];
    [enc setBuffer:d.q offset:0 atIndex:0];
    bindw(enc, L.q_norm, 1);
    bindw(enc, T.k_norm, 2);
    [enc setBuffer:kvb offset:T.k_data atIndex:4];
    [enc setBuffer:kvb offset:T.k_scale atIndex:5];
    [enc setBuffer:kvb offset:T.v_data atIndex:6];
    [enc setBuffer:kvb offset:T.v_scale atIndex:7];
    [enc setBytes:&ap length:sizeof ap atIndex:8];
    [enc setBuffer:d.tree offset:0 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:T.full ? p_attn_full : p_attn_swa];
    [enc setBuffer:d.q offset:0 atIndex:0];
    [enc setBuffer:kvb offset:T.k_data atIndex:1];
    [enc setBuffer:kvb offset:T.k_scale atIndex:2];
    [enc setBuffer:kvb offset:T.v_data atIndex:3];
    [enc setBuffer:kvb offset:T.v_scale atIndex:4];
    bindw(enc, T.k_norm, 5);
    [enc setBuffer:rope offset:0 atIndex:6];
    [enc setBuffer:d.att offset:0 atIndex:7];
    [enc setBuffer:part offset:0 atIndex:8];
    [enc setBytes:&ap length:sizeof ap atIndex:9];
    [enc setBuffer:d.tree offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(T.kvh, n_splits, n) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (n_splits > 1) {
      [enc setComputePipelineState:p_reduce];
      [enc setBuffer:part offset:0 atIndex:0];
      [enc setBuffer:d.att offset:0 atIndex:1];
      [enc setBytes:&ap length:sizeof ap atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (want16) {
      NormParams cp{(uint32_t)n, (uint32_t)L.qdim, 0, 0, (uint32_t)d.qmax, 2u};
      [enc setComputePipelineState:p_to_bf16];
      [enc setBuffer:d.att offset:0 atIndex:0];
      [enc setBuffer:d.att16 offset:0 atIndex:1];
      [enc setBytes:&cp length:sizeof cp atIndex:2];
      [enc dispatchThreads:MTLSizeMake(L.qdim, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    encode_matmul(enc, L.o, d.att, 0, d.qmax, d.br, 0, d.D, n, 0, d.att16);
    NormParams np{(uint32_t)n, D, c.rms_eps, 1.0f, D, want16};
    auto add_norm = [&](const WRef& wb, const WRef& wn, id<MTLBuffer> sb, uint64_t soff) {
      [enc setComputePipelineState:p_add_norm];
      [enc setBuffer:d.x offset:0 atIndex:0];
      [enc setBuffer:d.br offset:0 atIndex:1];
      bindw(enc, wb, 2);
      bindw(enc, wn, 3);
      [enc setBuffer:d.xn offset:0 atIndex:4];
      [enc setBuffer:sb offset:soff atIndex:5];
      [enc setBytes:&np length:sizeof np atIndex:6];
      [enc setBuffer:d.xn16 offset:0 atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    };
    add_norm(L.post_attn_norm, L.pre_ffn_norm, one, 0);
    encode_matmul(enc, L.gate_up, d.xn, 0, d.D, d.h, 0, d.F, n, 1, d.xn16, d.h16);
    encode_matmul(enc, L.down, d.h, 0, d.F, d.br, 0, d.D, n, 0, d.h16);
    add_norm(L.post_ffn_norm, l + 1 < d.layers.size() ? d.layers[l + 1].in_norm : d.norm, L.scalar.buf, L.scalar.off);
  }
  encode_matmul(enc, d.head, d.xn, 0, d.D, d.logits, 0, c.vocab, n, 0, d.xn16);
  encode_matmul(enc, d.post, d.xn, 0, d.D, d.hid[d.cur ^ 1], 0, d.B, n, 0, d.xn16);
}

bool Engine::has_drafter() const { return impl_->drafter != nullptr; }

const float* Engine::draft(const int* toks, const int* src, int n) {
  Impl& I = *impl_;
  G4_CHECK(I.drafter, "draft: no drafter loaded");
  G4_CHECK(n >= 1 && n <= kTcMaxT && I.pos > 0, "draft: 1..%d rows after at least one token", kTcMaxT);
  Drafter& d = *I.drafter;
  const ModelConfig& c = I.hdr.cfg;
  const size_t B = (size_t)d.B, K = 2 * B;
  float* in = (float*)d.in.contents;
  uint16_t* in16 = (uint16_t*)d.in16.contents;
  const float* th = (const float*)I.xn.contents + (size_t)(I.last_T - 1) * c.hidden;  // target hidden of pos - 1
  const float* dh = (const float*)d.hid[d.cur].contents;
  TreeInfo* tr = (TreeInfo*)d.tree.contents;
  for (int r = 0; r < n; ++r) {
    G4_CHECK(toks[r] >= 0 && toks[r] < c.vocab, "draft: token %d", toks[r]);
    float* row = in + r * K;
    embed_row(toks[r], row);
    memcpy(row + B, src[r] < 0 ? th : dh + (size_t)src[r] * B, B * 4);
    if (n >= 2)
      for (size_t i = 0; i < K; ++i) in16[r * K + tc_perm((uint32_t)i)] = f32_to_bf16(row[i]);
    tr->tpos[r] = (uint32_t)I.pos;
    tr->mask[r] = 0;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [I.gpu.queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    I.encode_draft(enc, n);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU error (drafter): %s",
             cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
    I.last_gpu = cb.GPUEndTime - cb.GPUStartTime;
  }
  d.cur ^= 1;
  return (const float*)d.logits.contents;
}

const float* Engine::verify_tree(const int* toks, const int* parents, int n) {
  Impl& I = *impl_;
  G4_CHECK(n >= 2 && n <= kTcMaxT && I.tc_mv, "verify_tree: 2..%d tokens on the tensor-op matvec", kTcMaxT);
  G4_CHECK(I.pos + n <= I.opt.max_ctx, "context full: %d + %d > --ctx %d", I.pos, n, I.opt.max_ctx);
  G4_CHECK(parents[0] < 0, "verify_tree: node 0 is the root");
  TreeInfo* tr = (TreeInfo*)I.tree.contents;
  std::vector<int> depth(n, 0);
  for (int i = 0; i < n; ++i) {
    G4_CHECK(toks[i] >= 0 && toks[i] < I.hdr.cfg.vocab, "verify_tree: token %d", toks[i]);
    G4_CHECK(i == 0 || (parents[i] >= 0 && parents[i] < i), "verify_tree: parent of node %d", i);
    depth[i] = i == 0 ? 0 : depth[parents[i]] + 1;
    tr->tpos[i] = (uint32_t)(I.pos + depth[i]);
    tr->mask[i] = (i == 0 ? 0u : tr->mask[parents[i]]) | (1u << i);
  }
  I.last_gpu = 0;
  I.stage_chunk(toks, n);
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [I.gpu.queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    I.tree_mode = true;
    I.encode_chunk(enc, n, true);
    I.tree_mode = false;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    G4_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GPU error: %s",
             cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
    I.last_gpu = cb.GPUEndTime - cb.GPUStartTime;
  }
  I.tree_toks.assign(toks, toks + n);
  return (const float*)I.logits.contents;
}

void Engine::accept_tree(const int* path, int len) {
  Impl& I = *impl_;
  const int n = (int)I.tree_toks.size();
  G4_CHECK(n > 0 && len >= 1 && len <= n && path[0] == 0, "accept_tree: no verified tree / bad path");
  for (int j = 1; j < len; ++j) G4_CHECK(path[j] > path[j - 1] && path[j] < n, "accept_tree: bad path");
  const bool q8 = I.opt.kv == KvType::Q8;
  // Move the path's K/V from chunk slots pos + path[j] to pos + j (path[j] >= j: never overwrites a
  // source still to be read). Sliding layers: K and V in the ring; full layers: V only (linear).
  for (int j = 1; j < len; ++j) {
    if (path[j] == j) continue;
    const uint64_t ps = (uint64_t)(I.pos + path[j]), pd = (uint64_t)(I.pos + j);
    for (const Layer& L : I.layers) {
      uint8_t* base = (uint8_t*)(L.full ? I.kv_full : I.kv_swa).contents;
      const uint64_t ss = L.full ? ps : ps % L.cap, sd = L.full ? pd : pd % L.cap;
      const uint64_t drow = (uint64_t)L.hd * I.kv_elt, srow = (uint64_t)(L.hd / 32) * 2;
      for (int h = 0; h < L.kvh; ++h) {
        const uint64_t vs = (uint64_t)h * L.cap + ss, vd = (uint64_t)h * L.cap + sd;
        auto mv = [&](uint64_t data, uint64_t scale) {
          memcpy(base + data + vd * drow, base + data + vs * drow, drow);
          if (q8) memcpy(base + scale + vd * srow, base + scale + vs * srow, srow);
        };
        mv(L.v_data, L.v_scale);
        if (!L.full) mv(L.k_data, L.k_scale);
      }
    }
  }
  const int pos0 = I.pos;
  for (int j = 0; j < len; ++j) I.hist.push_back(I.tree_toks[path[j]]);
  I.pos += len;
  I.last_T = path[len - 1] + 1;  // xn row path[len - 1] holds the final hidden of position pos - 1
  I.swa_lo = std::max(I.swa_lo, pos0 + n - I.ring);  // the tree wrote ring slots up to pos0 + n - 1
  I.tree_toks.clear();
}

std::vector<float> Engine::last_hidden() const {
  // xn holds the final-normed hidden states of the last chunk.
  const int H = impl_->hdr.cfg.hidden;
  const float* p = (const float*)impl_->xn.contents + (size_t)(impl_->last_T - 1) * H;
  return std::vector<float>(p, p + H);
}

}  // namespace g4
