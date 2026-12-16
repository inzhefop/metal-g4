#include "convert/convert.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "convert/hf.h"
#include "convert/safetensors.h"
#include "model/format.h"
#include "model/imatrix.h"
#include "model/vision.h"
#include "model/tokenizer.h"
#include "util/common.h"

namespace fs = std::filesystem;

namespace g4 {

namespace {

std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  G4_CHECK(f, "cannot read %s", p.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

class Writer {
 public:
  explicit Writer(const std::string& path, uint64_t data_offset = kDataOffset)
      : path_(path), tmp_(path + ".part"), data_off_(data_offset) {
    f_ = fopen(tmp_.c_str(), "wb");
    G4_CHECK(f_, "cannot create %s", tmp_.c_str());
    pos_ = 0;
  }
  ~Writer() {
    if (f_) fclose(f_);
  }
  // Append bytes to the data section at the next aligned offset; returns the relative offset.
  uint64_t put(const void* p, uint64_t n) {
    uint64_t off = align_up(pos_, kTensorAlign);
    G4_CHECK(fseeko(f_, (off_t)(data_off_ + off), SEEK_SET) == 0, "seek");
    G4_CHECK(fwrite(p, 1, n, f_) == n, "write failed (disk full?)");
    pos_ = off + n;
    return off;
  }
  uint64_t data_len() const { return align_up(pos_, kTensorAlign); }
  void finish(G4mHeader& h, const std::string& tok_blob) {
    h.data_len = data_len();
    h.tok_offset = kDataOffset + h.data_len;
    h.tok_len = tok_blob.size();
    fseeko(f_, (off_t)h.tok_offset, SEEK_SET);
    G4_CHECK(fwrite(tok_blob.data(), 1, tok_blob.size(), f_) == tok_blob.size(), "write tokenizer");
    finish_header("G4MODEL\0", kG4mVersion, h.to_json().dump());
  }
  void finish(G4vHeader& h) {
    h.data_len = data_len();
    if (pos_ < h.data_len) {  // nothing follows the data section: extend the file to its aligned end
      G4_CHECK(fseeko(f_, (off_t)(data_off_ + h.data_len - 1), SEEK_SET) == 0 && fputc(0, f_) == 0, "pad");
    }
    finish_header("G4VISN\0\0", kG4vVersion, h.to_json().dump());
  }

 private:
  void finish_header(const char* magic8, uint32_t ver, const std::string& meta) {
    G4_CHECK(meta.size() + 24 <= data_off_, "metadata too large");
    fseeko(f_, 0, SEEK_SET);
    uint32_t rsv = 0;
    uint64_t mlen = meta.size();
    fwrite(magic8, 1, 8, f_);
    fwrite(&ver, 4, 1, f_);
    fwrite(&rsv, 4, 1, f_);
    fwrite(&mlen, 8, 1, f_);
    fwrite(meta.data(), 1, meta.size(), f_);
    G4_CHECK(fflush(f_) == 0, "flush");
    fclose(f_);
    f_ = nullptr;
    fs::rename(tmp_, path_);
  }

  std::string path_, tmp_;
  uint64_t data_off_;
  FILE* f_;
  uint64_t pos_;
};

struct Converter {
  const ConvertOptions& opt;
  SafetensorsModel& st;
  Writer& w;
  G4mHeader& h;
  std::string pre;  // tensor-name prefix of the text model
  ActStats imat;    // empty unless --imatrix
  bool qat = false;
  std::vector<float> buf;
  double sum_bytes = 0, sum_params = 0;

  const TensorView& src(const std::string& n) { return st.get(pre + n); }

  // rows = 0: a vector (rows 1, cols numel); else a [rows][numel / rows] matrix.
  void put_f32(const std::string& name, const std::string& srcname, int64_t rows = 0) {
    const TensorView& t = src(srcname);
    std::vector<float> v(t.numel());
    t.to_f32(0, t.numel(), v.data());
    TensorRec r;
    r.name = name;
    r.rows = rows ? rows : 1;
    G4_CHECK(t.numel() % r.rows == 0, "%s: %lld values in %lld rows", srcname.c_str(), (long long)t.numel(),
             (long long)r.rows);
    r.cols = t.numel() / r.rows;
    r.off_q = w.put(v.data(), v.size() * 4);
    h.tensors[name] = r;
  }

  // Quantize the row-concatenation of the given source matrices as one tensor. part_rows / cols_to
  // (vision tower) zero-pad each part to that many rows and every row to that many columns.
  void put_q(const std::string& name, const std::vector<std::string>& parts, int bits, bool is_embed = false,
             const float* col_weight = nullptr, int64_t part_rows = 0, int64_t cols_to = 0) {
    int64_t rows = 0, src_cols = -1;
    for (auto& p : parts) {
      const TensorView& t = src(p);
      G4_CHECK(t.shape.size() == 2, "%s: expected matrix", p.c_str());
      if (src_cols < 0) src_cols = t.shape[1];
      G4_CHECK(t.shape[1] == src_cols, "%s: column mismatch", p.c_str());
      G4_CHECK(!part_rows || t.shape[0] <= part_rows, "%s: more rows than the padded size", p.c_str());
      rows += part_rows ? part_rows : t.shape[0];
    }
    G4_CHECK(!cols_to || cols_to >= src_cols, "%s: more columns than the padded size", name.c_str());
    const int64_t cols = cols_to ? cols_to : src_cols;
    buf.assign((size_t)(rows * cols), 0.0f);
    int64_t r0 = 0;
    std::vector<float> row;
    for (auto& p : parts) {
      const TensorView& t = src(p);
      if (cols == src_cols) {
        t.to_f32(0, t.numel(), buf.data() + r0 * cols);
      } else {
        row.resize((size_t)src_cols);
        for (int64_t i = 0; i < t.shape[0]; ++i) {
          t.to_f32(i * src_cols, src_cols, row.data());
          std::copy(row.begin(), row.end(), buf.begin() + (r0 + i) * cols);
        }
      }
      t.release();
      r0 += part_rows ? part_rows : t.shape[0];
    }

    QuantSpec sp;
    sp.bits = bits;
    sp.group = opt.group ? opt.group : 64;
    sp.sym = false;
    if (opt.kquant && bits == 4 && !is_embed && opt.group == 0) sp.group = 256;
    bool exact_grid = false;
    if (qat && bits == 4 && (opt.group == 0 || opt.group == 32)) {
      exact_grid = detect_sym_grid(buf.data(), rows, cols, 4, 32);
      if (exact_grid) sp = QuantSpec{4, 32, true};
    }

    std::vector<uint8_t> q(sp.q_bytes(rows, cols));
    std::vector<uint16_t> s(sp.s_bytes(rows, cols) / 2), b(sp.b_bytes(rows, cols) / 2);
    QuantStats qs = quantize_rows(buf.data(), rows, cols, sp, q.data(), s.data(), b.data(),
                                  exact_grid ? nullptr : col_weight, !opt.legacy_search);

    TensorRec r;
    r.name = name;
    r.quantized = true;
    r.rows = rows;
    r.cols = cols;
    r.spec = sp;
    r.off_q = w.put(q.data(), q.size());
    r.off_s = w.put(s.data(), s.size() * 2);
    r.off_b = sp.sym ? 0 : w.put(b.data(), b.size() * 2);
    h.tensors[name] = r;
    sum_bytes += q.size() + s.size() * 2 + b.size() * 2;
    sum_params += (double)rows * cols;
    if (is_embed || name.rfind("L0.", 0) == 0 || name.rfind("V0.", 0) == 0 || name == "V.proj")
      log_info("  %-12s %6lld x %-6lld %-9s rel-rmse %.4f  exact %.1f%%", name.c_str(), (long long)rows,
               (long long)cols, sp.str().c_str(), std::sqrt(qs.sq_err / std::max(qs.sq_ref, 1e-30)),
               100.0 * qs.exact_groups / std::max<int64_t>(qs.groups, 1));
  }
};

}  // namespace

int ConvertOptions::bits_for(const std::string& cls, int layer) const {
  int b = bits;
  for (auto& [pat, ob] : overrides) {
    std::string name = pat;
    int lo = 0, hi = 1 << 30;
    if (auto at = pat.find('@'); at != std::string::npos) {
      name = pat.substr(0, at);
      std::string r = pat.substr(at + 1);
      auto dash = r.find('-');
      lo = std::stoi(r.substr(0, dash));
      hi = dash == std::string::npos ? lo : std::stoi(r.substr(dash + 1));
    }
    if (name == cls && layer >= lo && layer <= hi) b = ob;
  }
  return b;
}

bool has_vision_tower(const std::string& source) {
  fs::path dir = hf_resolve(source);
  SafetensorsModel st(dir.string());
  return st.has("model.vision_tower.patch_embedder.input_proj.weight");
}

void convert_vision(const std::string& source, const std::string& output) {
  double t0 = now_s();
  fs::path dir = hf_resolve(source);
  Json hfcfg = Json::parse(read_file(dir / "config.json"));
  Json proc;
  const bool has_proc = fs::exists(dir / "processor_config.json");
  if (has_proc) proc = Json::parse(read_file(dir / "processor_config.json"));
  G4vHeader h;
  h.cfg = VisionConfig::from_hf(hfcfg, has_proc ? &proc : nullptr);
  const VisionConfig& c = h.cfg;

  SafetensorsModel st(dir.string());
  const std::string V = "model.vision_tower.";
  G4_CHECK(st.has(V + "patch_embedder.input_proj.weight"), "%s has no vision tower (model.vision_tower.*)",
           source.c_str());
  fs::create_directories(fs::path(output).parent_path());
  Writer w(output, kG4vDataOffset);
  ConvertOptions qo;  // q8 affine g32 for every vision matrix (~0.65 GB)
  qo.bits = 8;
  qo.group = 32;
  qo.allow_qat = false;
  G4mHeader tmp;
  Converter cv{qo, st, w, tmp};
  log_info("converting vision tower (%s -> %s), q8a_g32", source.c_str(), output.c_str());

  cv.put_q("V.patch_embed", {V + "patch_embedder.input_proj.weight"}, 8);
  cv.put_f32("V.pos_table", V + "patch_embedder.position_embedding_table", 2 * c.pos_size);
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string L = V + strf("encoder.layers.%d.", l);
    cv.put_f32(tn_vlayer(l, "attn_norm"), L + "input_layernorm.weight");
    cv.put_q(tn_vlayer(l, "qkv"),
             {L + "self_attn.q_proj.linear.weight", L + "self_attn.k_proj.linear.weight",
              L + "self_attn.v_proj.linear.weight"}, 8);
    cv.put_f32(tn_vlayer(l, "q_norm"), L + "self_attn.q_norm.weight");
    cv.put_f32(tn_vlayer(l, "k_norm"), L + "self_attn.k_norm.weight");
    cv.put_q(tn_vlayer(l, "o"), {L + "self_attn.o_proj.linear.weight"}, 8);
    cv.put_f32(tn_vlayer(l, "post_attn_norm"), L + "post_attention_layernorm.weight");
    cv.put_f32(tn_vlayer(l, "pre_ffn_norm"), L + "pre_feedforward_layernorm.weight");
    cv.put_q(tn_vlayer(l, "gate_up"), {L + "mlp.gate_proj.linear.weight", L + "mlp.up_proj.linear.weight"}, 8, false,
             nullptr, c.ffn_pad);
    cv.put_q(tn_vlayer(l, "down"), {L + "mlp.down_proj.linear.weight"}, 8, false, nullptr, 0, c.ffn_pad);
    cv.put_f32(tn_vlayer(l, "post_ffn_norm"), L + "post_feedforward_layernorm.weight");
    fprintf(stderr, "\r  vision layer %2d/%d  %.0fs   ", l + 1, c.n_layers, now_s() - t0);
  }
  fprintf(stderr, "\n");
  if (c.standardize) {
    cv.put_f32("V.std_bias", V + "std_bias");
    cv.put_f32("V.std_scale", V + "std_scale");
  }
  cv.put_q("V.proj", {"model.embed_vision.embedding_projection.weight"}, 8);
  h.tensors = tmp.tensors;

  Json prov = Json::object();
  prov.set("source", Json::from(source));
  prov.set("format", Json::from(std::string("q8a_g32")));
  prov.set("converter", Json::from(std::string("metal-g4 0.1")));
  h.provenance = prov;
  w.finish(h);
  h.validate(fs::file_size(output));
  log_info("wrote %s: %.2f GB, %.0fs", output.c_str(), w.data_len() / kGiB, now_s() - t0);
}

void convert_model(const ConvertOptions& opt) {
  G4_CHECK(opt.bits == 4 || opt.bits == 5 || opt.bits == 6 || opt.bits == 8, "--quant must be q4, q5, q6 or q8");
  for (auto& [p, b] : opt.overrides)
    G4_CHECK(b == 4 || b == 5 || b == 6 || b == 8, "override %s: bits must be 4/5/6/8", p.c_str());
  G4_CHECK(opt.group == 0 || opt.group == 32 || opt.group == 64 || opt.group == 128, "--group must be 32/64/128");
  double t0 = now_s();
  fs::path dir = hf_resolve(opt.source);

  Json hfcfg = Json::parse(read_file(dir / "config.json"));
  G4mHeader h;
  h.cfg = ModelConfig::from_hf(hfcfg);
  if (fs::exists(dir / "generation_config.json")) {
    Json gc = Json::parse(read_file(dir / "generation_config.json"));
    if (const Json* e = gc.find("eos_token_id"); e && e->is_array())
      for (size_t i = 0; i < e->size() && i < 3; ++i) h.cfg.eos_ids[i] = (int)(*e)[i].i64();
  }
  if (fs::exists(dir / "chat_template.jinja")) h.chat_template = read_file(dir / "chat_template.jinja");

  Tokenizer tok;
  std::string tok_blob = Tokenizer::build_blob(read_file(dir / "tokenizer.json"));
  tok.load_blob((const uint8_t*)tok_blob.data(), tok_blob.size());
  G4_CHECK(tok.vocab_size() == h.cfg.vocab, "tokenizer vocab %d != model vocab %d", tok.vocab_size(), h.cfg.vocab);

  SafetensorsModel st(dir.string());
  Writer w(opt.output);
  Converter cv{opt, st, w, h};
  for (const char* p : {"model.language_model.", "model.", "language_model.model.", ""})
    if (st.has(std::string(p) + "embed_tokens.weight")) {
      cv.pre = p;
      break;
    }
  G4_CHECK(st.has(cv.pre + "embed_tokens.weight"), "cannot find embed_tokens.weight in checkpoint");

  if (opt.allow_qat && opt.bits == 4) {
    const TensorView& t = cv.src("layers.0.mlp.down_proj.weight");
    std::vector<float> v(t.numel());
    t.to_f32(0, t.numel(), v.data());
    cv.qat = detect_sym_grid(v.data(), t.shape[0], t.shape[1], 4, 32);
    log_info(cv.qat ? "QAT q4_0 grid detected: storing exact-grid tensors losslessly as q4s/g32"
                    : "no QAT grid detected: affine quantization");
  }

  const ModelConfig& c = h.cfg;
  if (!opt.imatrix.empty()) {
    cv.imat = ActStats::load(opt.imatrix);
    G4_CHECK(cv.imat.n_layers == (uint32_t)c.n_layers && cv.imat.hidden == (uint32_t)c.hidden &&
                 cv.imat.ffn == (uint32_t)c.ffn,
             "%s was made for a different model shape", opt.imatrix.c_str());
    for (int l = 0; l < c.n_layers; ++l) G4_CHECK(cv.imat.q_dim[l] == (uint32_t)c.q_dim(l), "imatrix q_dim layer %d", l);
    log_info("activation-aware quantization with %s (%llu calibration tokens)", opt.imatrix.c_str(),
             (unsigned long long)cv.imat.tokens);
  }
  auto iw = [&](const char* cls, int l) { return cv.imat.input(cls, l); };
  int ebits = opt.embed_bits ? opt.embed_bits : (cv.qat ? 4 : std::max(opt.bits, 6));
  log_info("converting %d layers (%s -> %s)", c.n_layers, opt.source.c_str(), opt.output.c_str());
  cv.put_q("embed", {"embed_tokens.weight"}, ebits, true, iw("embed", -1));
  cv.put_f32("final_norm", "norm.weight");
  for (int l = 0; l < c.n_layers; ++l) {
    std::string L = strf("layers.%d.", l);
    cv.put_f32(tn_layer(l, "attn_norm"), L + "input_layernorm.weight");
    std::vector<std::string> qkv = {L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight"};
    if (!c.is_full(l)) qkv.push_back(L + "self_attn.v_proj.weight");
    else G4_CHECK(!st.has(cv.pre + L + "self_attn.v_proj.weight"), "full layer %d unexpectedly has v_proj", l);
    cv.put_q(tn_layer(l, "qkv"), qkv, opt.bits_for("qkv", l), false, iw("qkv", l));
    G4_CHECK(cv.h.tensors[tn_layer(l, "qkv")].rows == c.qkv_rows(l), "layer %d qkv rows", l);
    cv.put_f32(tn_layer(l, "q_norm"), L + "self_attn.q_norm.weight");
    cv.put_f32(tn_layer(l, "k_norm"), L + "self_attn.k_norm.weight");
    cv.put_q(tn_layer(l, "o"), {L + "self_attn.o_proj.weight"}, opt.bits_for("o", l), false, iw("o", l));
    cv.put_f32(tn_layer(l, "post_attn_norm"), L + "post_attention_layernorm.weight");
    cv.put_f32(tn_layer(l, "pre_ffn_norm"), L + "pre_feedforward_layernorm.weight");
    cv.put_q(tn_layer(l, "gate_up"), {L + "mlp.gate_proj.weight", L + "mlp.up_proj.weight"},
             opt.bits_for("gate_up", l), false, iw("gate_up", l));
    cv.put_q(tn_layer(l, "down"), {L + "mlp.down_proj.weight"}, opt.bits_for("down", l), false, iw("down", l));
    cv.put_f32(tn_layer(l, "post_ffn_norm"), L + "post_feedforward_layernorm.weight");
    if (st.has(cv.pre + L + "layer_scalar")) {
      cv.put_f32(tn_layer(l, "scalar"), L + "layer_scalar");
    } else {
      float one = 1.0f;
      TensorRec r;
      r.name = tn_layer(l, "scalar");
      r.rows = r.cols = 1;
      r.off_q = w.put(&one, 4);
      h.tensors[r.name] = r;
    }
    fprintf(stderr, "\r  layer %2d/%d  %.0fs   ", l + 1, c.n_layers, now_s() - t0);
  }
  fprintf(stderr, "\n");

  Json prov = Json::object();
  prov.set("source", Json::from(opt.source));
  prov.set("bits", Json::from((int64_t)opt.bits));
  if (opt.kquant) prov.set("format", Json::from(std::string("q4k")));
  prov.set("embed_bits", Json::from((int64_t)ebits));
  prov.set("qat", Json::from(cv.qat));
  prov.set("imatrix", Json::from(opt.imatrix.empty() ? std::string("none")
                                                     : strf("%llu tokens", (unsigned long long)cv.imat.tokens)));
  prov.set("search", Json::from(std::string(opt.legacy_search ? "minmax" : "lsq")));
  prov.set("converter", Json::from(std::string("metal-g4 0.1")));
  h.provenance = prov;
  w.finish(h, tok_blob);
  log_info("wrote %s: %.2f GB data, %.3f bits/weight, %.0fs", opt.output.c_str(), w.data_len() / kGiB,
           8.0 * cv.sum_bytes / cv.sum_params, now_s() - t0);
}

}  // namespace g4
