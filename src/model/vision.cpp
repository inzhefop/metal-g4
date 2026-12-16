#include "model/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "util/common.h"

namespace fs = std::filesystem;

namespace g4 {

namespace {

void expect(const Json& t, const char* key, int want) {
  const Json* v = t.find(key);
  G4_CHECK(v && v->is_number(), "vision config: missing %s", key);
  G4_CHECK(v->i64() == want, "vision config: %s=%lld but this engine is built for %d (Gemma 4 vision tower)", key,
           (long long)v->i64(), want);
}

}  // namespace

bool valid_soft_tokens(int n) { return n == 70 || n == 140 || n == 280 || n == 560 || n == 1120; }

VisionConfig VisionConfig::from_hf(const Json& cfg, const Json* proc) {
  G4_CHECK(cfg.has("vision_config") && cfg["vision_config"].is_object(),
           "config.json has no vision_config: this checkpoint has no vision tower");
  const Json& v = cfg["vision_config"];
  VisionConfig c;
  expect(v, "hidden_size", c.hidden);
  expect(v, "intermediate_size", c.ffn);
  expect(v, "num_hidden_layers", c.n_layers);
  expect(v, "num_attention_heads", c.n_heads);
  expect(v, "num_key_value_heads", c.n_heads);
  expect(v, "head_dim", c.head_dim);
  expect(v, "patch_size", c.patch);
  expect(v, "pooling_kernel_size", c.pool);
  expect(v, "position_embedding_size", c.pos_size);
  std::string act = v.str_or("hidden_activation", "gelu_pytorch_tanh");
  G4_CHECK(act == "gelu_pytorch_tanh", "vision config: activation %s not supported", act.c_str());
  const Json* clip = v.find("use_clipped_linears");
  G4_CHECK(!clip || !clip->boolean(), "vision config: clipped linears not supported");
  const Json* bias = v.find("attention_bias");
  G4_CHECK(!bias || !bias->boolean(), "vision config: attention bias not supported");
  c.rms_eps = (float)v.num_or("rms_norm_eps", 1e-6);
  if (const Json* rp = v.find("rope_parameters")) c.rope_theta = (float)rp->num_or("rope_theta", c.rope_theta);
  if (const Json* s = v.find("standardize")) c.standardize = s->boolean();

  const Json& t = cfg.has("text_config") ? cfg["text_config"] : cfg;
  expect(t, "hidden_size", c.text_hidden);
  G4_CHECK(t.str_or("use_bidirectional_attention", "") == "vision",
           "text config: use_bidirectional_attention must be \"vision\" (image block mask)");
  c.image_token = (int)cfg.num_or("image_token_id", c.image_token);
  c.boi_token = (int)cfg.num_or("boi_token_id", c.boi_token);
  c.eoi_token = (int)cfg.num_or("eoi_token_id", c.eoi_token);

  if (proc && proc->has("image_processor")) {
    const Json& ip = (*proc)["image_processor"];
    expect(ip, "patch_size", c.patch);
    expect(ip, "pooling_kernel_size", c.pool);
    G4_CHECK((int)ip.num_or("resample", 3) == 3, "image processor: only bicubic resampling is supported");
    G4_CHECK(std::fabs(ip.num_or("rescale_factor", 1.0 / 255) - 1.0 / 255) < 1e-12, "image processor: rescale");
    const Json* norm = ip.find("do_normalize");
    G4_CHECK(!norm || !norm->boolean(), "image processor: normalization not supported (Gemma 4 has none)");
    c.default_soft_tokens = (int)ip.num_or("max_soft_tokens", c.default_soft_tokens);
    G4_CHECK(valid_soft_tokens(c.default_soft_tokens), "image processor: max_soft_tokens %d",
             c.default_soft_tokens);
  } else {
    log_info("no processor_config.json: using Gemma 4's image preprocessing defaults (280 soft tokens)");
  }
  return c;
}

Json VisionConfig::to_json() const {
  Json j = Json::object();
  auto I = [&](const char* k, int v) { j.set(k, Json::from((int64_t)v)); };
  I("hidden", hidden);
  I("ffn", ffn);
  I("ffn_pad", ffn_pad);
  I("n_layers", n_layers);
  I("n_heads", n_heads);
  I("head_dim", head_dim);
  I("patch", patch);
  I("pool", pool);
  I("pos_size", pos_size);
  j.set("rope_theta", Json::from((double)rope_theta));
  j.set("rms_eps", Json::from((double)rms_eps));
  j.set("standardize", Json::from(standardize));
  I("text_hidden", text_hidden);
  I("image_token", image_token);
  I("boi_token", boi_token);
  I("eoi_token", eoi_token);
  I("default_soft_tokens", default_soft_tokens);
  return j;
}

VisionConfig VisionConfig::from_json(const Json& j) {
  VisionConfig c;
  auto I = [&](const char* k, int def) {
    const int v = (int)j.num_or(k, def);
    G4_CHECK(v == def, "g4v: %s=%d, this engine is built for %d", k, v, def);
    return v;
  };
  I("hidden", c.hidden);
  I("ffn", c.ffn);
  I("ffn_pad", c.ffn_pad);
  I("n_layers", c.n_layers);
  I("n_heads", c.n_heads);
  I("head_dim", c.head_dim);
  I("patch", c.patch);
  I("pool", c.pool);
  I("pos_size", c.pos_size);
  I("text_hidden", c.text_hidden);
  c.rope_theta = (float)j["rope_theta"].num();
  c.rms_eps = (float)j["rms_eps"].num();
  c.standardize = j["standardize"].boolean();
  c.image_token = (int)j["image_token"].i64();
  c.boi_token = (int)j["boi_token"].i64();
  c.eoi_token = (int)j["eoi_token"].i64();
  c.default_soft_tokens = (int)j["default_soft_tokens"].i64();
  return c;
}

std::string tn_vlayer(int l, const char* what) { return strf("V%d.%s", l, what); }

const TensorRec& G4vHeader::t(const std::string& name) const {
  auto it = tensors.find(name);
  G4_CHECK(it != tensors.end(), "g4v: missing tensor %s", name.c_str());
  return it->second;
}

Json G4vHeader::to_json() const {
  Json j = Json::object();
  j.set("vision_config", cfg.to_json());
  j.set("tensors", tensors_to_json(tensors));
  j.set("data_len", Json::from((int64_t)data_len));
  j.set("provenance", provenance);
  return j;
}

G4vHeader G4vHeader::from_json(const Json& j) {
  G4vHeader h;
  h.cfg = VisionConfig::from_json(j["vision_config"]);
  h.tensors = tensors_from_json(j["tensors"]);
  h.data_len = j["data_len"].i64();
  if (j.has("provenance")) h.provenance = j["provenance"];
  return h;
}

G4vHeader G4vHeader::read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  G4_CHECK(f, "cannot open %s", path.c_str());
  char magic[8];
  uint32_t ver, rsv;
  uint64_t mlen;
  f.read(magic, 8);
  f.read((char*)&ver, 4);
  f.read((char*)&rsv, 4);
  f.read((char*)&mlen, 8);
  G4_CHECK(f && memcmp(magic, "G4VISN\0", 8) == 0, "%s is not a .g4v file", path.c_str());
  G4_CHECK(ver == kG4vVersion, "%s: version %u, expected %u (re-run convert-vision)", path.c_str(), ver,
           kG4vVersion);
  G4_CHECK(mlen + 24 <= kG4vDataOffset, "g4v: metadata too large");
  std::string meta(mlen, '\0');
  f.read(meta.data(), mlen);
  G4_CHECK(f, "g4v: truncated header");
  G4vHeader h = from_json(Json::parse(meta));
  h.validate(fs::file_size(path));
  return h;
}

void G4vHeader::validate(uint64_t file_size) const {
  const VisionConfig& c = cfg;
  G4_CHECK(file_size >= kG4vDataOffset + data_len, "g4v: file truncated (%llu < %llu bytes)",
           (unsigned long long)file_size, (unsigned long long)(kG4vDataOffset + data_len));
  auto chk = [&](const std::string& n, int64_t rows, int64_t cols, bool quant) {
    const TensorRec& r = t(n);
    G4_CHECK(r.rows == rows && r.cols == cols, "g4v: %s is %lld x %lld, expected %lld x %lld", n.c_str(),
             (long long)r.rows, (long long)r.cols, (long long)rows, (long long)cols);
    G4_CHECK(r.quantized == quant, "g4v: %s should be %s", n.c_str(), quant ? "quantized" : "f32");
    G4_CHECK(r.end() <= data_len, "g4v: %s extends past the data section", n.c_str());
    if (quant) G4_CHECK(r.rows % 128 == 0 && r.cols % r.spec.group == 0, "g4v: %s shape vs block layout", n.c_str());
  };
  chk("V.patch_embed", c.hidden, c.patch_values(), true);
  chk("V.pos_table", 2 * c.pos_size, c.hidden, false);
  for (int l = 0; l < c.n_layers; ++l) {
    for (const char* n : {"attn_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm"})
      chk(tn_vlayer(l, n), 1, c.hidden, false);
    chk(tn_vlayer(l, "qkv"), 3 * c.n_heads * c.head_dim, c.hidden, true);
    chk(tn_vlayer(l, "q_norm"), 1, c.head_dim, false);
    chk(tn_vlayer(l, "k_norm"), 1, c.head_dim, false);
    chk(tn_vlayer(l, "o"), c.hidden, c.n_heads * c.head_dim, true);
    chk(tn_vlayer(l, "gate_up"), 2 * c.ffn_pad, c.hidden, true);
    chk(tn_vlayer(l, "down"), c.hidden, c.ffn_pad, true);
  }
  if (c.standardize) {
    chk("V.std_bias", 1, c.hidden, false);
    chk("V.std_scale", 1, c.hidden, false);
  }
  chk("V.proj", c.text_hidden, c.hidden, true);
}

std::string default_vision_path(const std::string& source) {
  std::string name = source;
  while (!name.empty() && name.back() == '/') name.pop_back();
  if (size_t at = name.find('@'); at != std::string::npos) name = name.substr(0, at);
  if (size_t sl = name.rfind('/'); sl != std::string::npos) name = name.substr(sl + 1);
  return data_path("models/" + name + ".g4v");
}

std::string find_vision_file(const std::string& g4m_path, const G4mHeader& h, std::string* note) {
  if (note) note->clear();
  fs::path p(g4m_path);
  fs::path own = p.parent_path() / (p.stem().string() + ".g4v");
  if (fs::exists(own)) return own.string();
  const std::string src = h.provenance.is_object() ? h.provenance.str_or("source", "") : "";
  if (!src.empty()) {
    const std::string d = default_vision_path(src);
    if (fs::exists(d)) return d;
  }
  // 3. The base model's tower.
  std::vector<std::string> dirs = {p.parent_path().empty() ? std::string(".") : p.parent_path().string()};
  const std::string models = data_path("models");
  std::error_code ec;
  if (!fs::equivalent(dirs[0], models, ec)) dirs.push_back(models);
  std::vector<std::pair<std::string, std::string>> found;  // (path, source repo)
  for (const std::string& d : dirs)
    for (auto it = fs::directory_iterator(d, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
      if (it->path().extension() != ".g4v") continue;
      try {
        G4vHeader vh = G4vHeader::read(it->path().string());
        found.emplace_back(it->path().string(), vh.provenance.is_object() ? vh.provenance.str_or("source", "") : "");
      } catch (const std::exception&) {  // unreadable: not a candidate
      }
    }
  std::sort(found.begin(), found.end());
  const std::string base = "google/gemma-4-31B-it";
  for (auto& [path, s] : found)
    if (s == base || s.rfind(base + "@", 0) == 0) {
      if (note) *note = "Google's base-model tower; this model has no tower file of its own";
      return path;
    }
  if (found.size() == 1) {
    if (note) *note = "the only tower in models/, from " + found[0].second + "; this model has none of its own";
    return found[0].first;
  }
  return "";
}

uint64_t g4v_key(const std::string& path, uint64_t data_len) {
  return file_key(path, kG4vDataOffset, data_len, 0x56495331u /* "VIS1" */);
}

}  // namespace g4
