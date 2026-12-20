#include "model/drafter.h"

#include <fcntl.h>
#include <unistd.h>

#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "convert/hf.h"
#include "convert/safetensors.h"
#include "util/common.h"

namespace g4 {

namespace fs = std::filesystem;

DrafterConfig drafter_config(const Json& cfg) {
  G4_CHECK(cfg.str_or("model_type", "") == "gemma4_assistant", "not a Gemma 4 assistant drafter (model_type %s)",
           cfg.str_or("model_type", "?").c_str());
  G4_CHECK(!cfg.has("use_ordered_embeddings") || !cfg["use_ordered_embeddings"].boolean(),
           "drafters with ordered (centroid) embeddings are not supported");
  const Json& tc = cfg["text_config"];
  DrafterConfig c;
  c.D = (int)tc["hidden_size"].i64();
  c.F = (int)tc["intermediate_size"].i64();
  c.B = (int)cfg["backbone_hidden_size"].i64();
  c.vocab = (int)tc["vocab_size"].i64();
  c.n_heads = (int)tc["num_attention_heads"].i64();
  c.n_layers = (int)tc["num_hidden_layers"].i64();
  c.swa_hd = (int)tc["head_dim"].i64();
  c.full_hd = (int)tc["global_head_dim"].i64();
  c.window = (int)tc["sliding_window"].i64();
  c.eps = (float)tc.num_or("rms_norm_eps", 1e-6);
  const Json& rp = tc["rope_parameters"];
  c.swa_theta = (float)rp["sliding_attention"].num_or("rope_theta", 1e4);
  c.full_theta = (float)rp["full_attention"].num_or("rope_theta", 1e6);
  c.full_partial = (float)rp["full_attention"].num_or("partial_rotary_factor", 1.0);
  G4_CHECK((int)tc["num_kv_shared_layers"].i64() == c.n_layers, "drafter layers must all share the target's K/V");
  G4_CHECK(c.D % 128 == 0 && c.F % 128 == 0 && c.D <= 8192 && c.B % 128 == 0, "drafter shape (hidden %d, ffn %d)", c.D,
           c.F);
  for (int l = 0; l < c.n_layers; ++l) c.full.push_back(tc["layer_types"][(size_t)l].str() == "full_attention");
  return c;
}

DrafterLayout drafter_layout(const DrafterConfig& c) {
  DrafterLayout l;
  uint64_t cur = 0, sm = 0;
  auto mat = [&](int rows, int cols) {
    auto carve = [&](uint64_t n) {
      const uint64_t off = align_up(cur, 256);
      cur = off + n;
      return off;
    };
    DMat m;
    m.rows = rows;
    m.cols = cols;
    m.q = carve(kDrafterSpec.q_bytes(rows, cols));
    m.s = carve(kDrafterSpec.s_bytes(rows, cols));
    m.b = carve(kDrafterSpec.b_bytes(rows, cols));
    return m;
  };
  auto vec = [&](int n) {
    const uint64_t off = sm;
    sm += (uint64_t)n;
    return off;
  };
  l.pre = mat(c.D, 2 * c.B);
  l.post = mat(c.B, c.D);
  l.head = mat(c.vocab, c.D);
  l.norm = vec(c.D);
  for (int i = 0; i < c.n_layers; ++i) {
    DLayerLayout L;
    L.full = c.full[i];
    L.hd = L.full ? c.full_hd : c.swa_hd;
    L.qdim = c.n_heads * L.hd;
    L.q = mat(L.qdim, c.D);
    L.o = mat(c.D, L.qdim);
    L.gate_up = mat(2 * c.F, c.D);
    L.down = mat(c.D, c.F);
    L.in_norm = vec(c.D);
    L.q_norm = vec(L.hd);
    L.post_attn_norm = vec(c.D);
    L.pre_ffn_norm = vec(c.D);
    L.post_ffn_norm = vec(c.D);
    L.scalar = vec(1);
    l.layers.push_back(L);
  }
  l.w_bytes = align_up(cur, 256);
  l.small_floats = sm;
  return l;
}

void drafter_quantize(const std::string& dir, const DrafterConfig& c, const DrafterLayout& l, uint8_t* w,
                      float* small) {
  SafetensorsModel m(dir);
  std::vector<float> f;
  auto quant = [&](const DMat& d, const std::vector<std::string>& names) {
    const int rows_each = d.rows / (int)names.size();
    f.resize((size_t)rows_each * d.cols);
    for (size_t k = 0; k < names.size(); ++k) {
      const TensorView& t = m.get(names[k]);
      G4_CHECK(t.numel() == (int64_t)rows_each * d.cols, "drafter %s: %lld values, expected %d x %d", names[k].c_str(),
               (long long)t.numel(), rows_each, d.cols);
      t.to_f32(0, t.numel(), f.data());
      const uint64_t r0 = (uint64_t)k * rows_each;
      quantize_rows(f.data(), rows_each, d.cols, kDrafterSpec, w + d.q + kDrafterSpec.q_bytes(r0, d.cols),
                    (uint16_t*)(w + d.s + kDrafterSpec.s_bytes(r0, d.cols)),
                    (uint16_t*)(w + d.b + kDrafterSpec.b_bytes(r0, d.cols)));
    }
  };
  auto put = [&](uint64_t off, const std::string& name, int64_t numel, bool optional) {
    if (!m.has(name)) {
      G4_CHECK(optional, "drafter tensor %s missing", name.c_str());
      std::fill(small + off, small + off + numel, 1.0f);
      return;
    }
    const TensorView& t = m.get(name);
    G4_CHECK(t.numel() == numel, "drafter %s: %lld values, expected %lld", name.c_str(), (long long)t.numel(),
             (long long)numel);
    t.to_f32(0, numel, small + off);
  };
  quant(l.pre, {"pre_projection.weight"});
  quant(l.post, {"post_projection.weight"});
  quant(l.head, {"model.embed_tokens.weight"});
  put(l.norm, "model.norm.weight", c.D, false);
  for (int i = 0; i < c.n_layers; ++i) {
    const DLayerLayout& L = l.layers[i];
    auto n = [&](const char* s) { return strf("model.layers.%d.%s", i, s); };
    quant(L.q, {n("self_attn.q_proj.weight")});
    quant(L.o, {n("self_attn.o_proj.weight")});
    quant(L.gate_up, {n("mlp.gate_proj.weight"), n("mlp.up_proj.weight")});
    quant(L.down, {n("mlp.down_proj.weight")});
    put(L.in_norm, n("input_layernorm.weight"), c.D, false);
    put(L.q_norm, n("self_attn.q_norm.weight"), L.hd, false);
    put(L.post_attn_norm, n("post_attention_layernorm.weight"), c.D, false);
    put(L.pre_ffn_norm, n("pre_feedforward_layernorm.weight"), c.D, false);
    put(L.post_ffn_norm, n("post_feedforward_layernorm.weight"), c.D, false);
    put(L.scalar, n("layer_scalar"), 1, true);
  }
}

G4dFile read_g4d(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  G4_CHECK(in.good(), "cannot open %s", path.c_str());
  G4dHeader h{};
  in.read((char*)&h, sizeof h);
  G4_CHECK(in.good() && memcmp(h.magic, "G4DR", 4) == 0, "%s is not a .g4d drafter file", path.c_str());
  G4_CHECK(h.version == kG4dVersion, "%s: .g4d version %u, this build reads %u (convert-drafter again)", path.c_str(),
           h.version, kG4dVersion);
  std::string js(h.json_len, '\0');
  in.read(js.data(), (std::streamsize)js.size());
  G4_CHECK(in.good(), "%s: truncated header", path.c_str());
  const Json j = Json::parse(js);
  G4dFile f;
  f.config = j["config"];
  if (j.has("provenance")) f.provenance = j["provenance"];
  f.data_offset = h.data_offset;
  f.w_bytes = h.w_bytes;
  f.small_bytes = h.small_bytes;
  const DrafterLayout l = drafter_layout(drafter_config(f.config));
  G4_CHECK(f.w_bytes == l.w_bytes && f.small_bytes == l.small_floats * 4, "%s: data sizes do not match its config",
           path.c_str());
  G4_CHECK(fs::file_size(path) >= f.data_offset + f.w_bytes + f.small_bytes, "%s is truncated", path.c_str());
  return f;
}

std::string default_drafter_path(const std::string& source) {
  std::string name = source;
  while (!name.empty() && name.back() == '/') name.pop_back();
  if (size_t at = name.find('@'); at != std::string::npos) name = name.substr(0, at);
  if (size_t sl = name.rfind('/'); sl != std::string::npos) name = name.substr(sl + 1);
  return data_path("models/" + name + ".g4d");
}

void convert_drafter(const std::string& source, const std::string& output) {
  const double t0 = now_s();
  const std::string dir = hf_resolve(source);
  std::ifstream cf(dir + "/config.json");
  G4_CHECK(cf.good(), "%s/config.json not found", dir.c_str());
  std::stringstream ss;
  ss << cf.rdbuf();
  const Json cfg = Json::parse(ss.str());
  const DrafterConfig c = drafter_config(cfg);
  const DrafterLayout l = drafter_layout(c);
  log_info("converting drafter (%s -> %s), %d layers, hidden %d, %s", source.c_str(), output.c_str(), c.n_layers, c.D,
           std::string("q4a_g64").c_str());
  std::vector<uint8_t> w(l.w_bytes, 0);
  std::vector<float> small(l.small_floats, 0.0f);
  drafter_quantize(dir, c, l, w.data(), small.data());

  Json prov = Json::object();
  prov.set("source", Json::from(source));
  prov.set("format", Json::from(std::string("q4a_g64")));
  prov.set("created", Json::from((int64_t)time(nullptr)));
  Json j = Json::object();
  j.set("config", cfg);
  j.set("provenance", prov);
  const std::string js = j.dump();
  G4dHeader h{};
  memcpy(h.magic, "G4DR", 4);
  h.version = kG4dVersion;
  h.json_len = (uint32_t)js.size();
  h.data_offset = align_up(sizeof h + js.size(), 4096);
  h.w_bytes = l.w_bytes;
  h.small_bytes = l.small_floats * 4;

  if (fs::path(output).has_parent_path()) fs::create_directories(fs::path(output).parent_path());
  const std::string tmp = output + ".part";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    G4_CHECK(out.good(), "cannot write %s", tmp.c_str());
    out.write((const char*)&h, sizeof h);
    out.write(js.data(), (std::streamsize)js.size());
    const std::string pad(h.data_offset - sizeof h - js.size(), '\0');
    out.write(pad.data(), (std::streamsize)pad.size());
    out.write((const char*)w.data(), (std::streamsize)w.size());
    out.write((const char*)small.data(), (std::streamsize)(small.size() * 4));
    G4_CHECK(out.good(), "write %s failed", tmp.c_str());
  }
  fs::rename(tmp, output);
  log_info("wrote %s (%.2f GB) in %.1fs", output.c_str(), fs::file_size(output) / kGiB, now_s() - t0);
}

}  // namespace g4
