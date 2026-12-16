#include "model/format.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <vector>

#include <fstream>

#include "util/common.h"

namespace g4 {

uint64_t TensorRec::end() const {
  if (!quantized) return off_q + (uint64_t)rows * cols * 4;
  if (spec.sym) return off_s + spec.s_bytes(rows, cols);
  return off_b + spec.b_bytes(rows, cols);
}

std::string tn_layer(int l, const char* what) { return strf("L%d.%s", l, what); }

const TensorRec& G4mHeader::t(const std::string& name) const {
  auto it = tensors.find(name);
  G4_CHECK(it != tensors.end(), "g4m: missing tensor %s", name.c_str());
  return it->second;
}

Json tensors_to_json(const std::map<std::string, TensorRec>& tensors) {
  Json ts = Json::array();
  for (auto& [name, t] : tensors) {
    Json r = Json::object();
    r.set("name", Json::from(name));
    r.set("rows", Json::from(t.rows));
    r.set("cols", Json::from(t.cols));
    r.set("off_q", Json::from((int64_t)t.off_q));
    if (t.quantized) {
      r.set("bits", Json::from((int64_t)t.spec.bits));
      r.set("group", Json::from((int64_t)t.spec.group));
      r.set("sym", Json::from(t.spec.sym));
      r.set("off_s", Json::from((int64_t)t.off_s));
      r.set("off_b", Json::from((int64_t)t.off_b));
    }
    ts.push(r);
  }
  return ts;
}

std::map<std::string, TensorRec> tensors_from_json(const Json& ts) {
  std::map<std::string, TensorRec> out;
  for (auto& r : ts.arr()) {
    TensorRec t;
    t.name = r["name"].str();
    t.rows = r["rows"].i64();
    t.cols = r["cols"].i64();
    t.off_q = r["off_q"].i64();
    if (r.has("bits")) {
      t.quantized = true;
      t.spec.bits = (int)r["bits"].i64();
      t.spec.group = (int)r["group"].i64();
      t.spec.sym = r["sym"].boolean();
      t.off_s = r["off_s"].i64();
      t.off_b = r["off_b"].i64();
    }
    out[t.name] = t;
  }
  return out;
}

Json G4mHeader::to_json() const {
  Json j = Json::object();
  j.set("config", cfg.to_json());
  j.set("tensors", tensors_to_json(tensors));
  j.set("data_len", Json::from((int64_t)data_len));
  j.set("tok_offset", Json::from((int64_t)tok_offset));
  j.set("tok_len", Json::from((int64_t)tok_len));
  j.set("chat_template", Json::from(chat_template));
  j.set("provenance", provenance);
  return j;
}

G4mHeader G4mHeader::from_json(const Json& j) {
  G4mHeader h;
  h.cfg = ModelConfig::from_json(j["config"]);
  h.tensors = tensors_from_json(j["tensors"]);
  h.data_len = j["data_len"].i64();
  h.tok_offset = j["tok_offset"].i64();
  h.tok_len = j["tok_len"].i64();
  h.chat_template = j.str_or("chat_template", "");
  if (j.has("provenance")) h.provenance = j["provenance"];
  return h;
}

G4mHeader G4mHeader::read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  G4_CHECK(f, "cannot open %s", path.c_str());
  char magic[8];
  uint32_t ver, rsv;
  uint64_t mlen;
  f.read(magic, 8);
  f.read((char*)&ver, 4);
  f.read((char*)&rsv, 4);
  f.read((char*)&mlen, 8);
  G4_CHECK(f && memcmp(magic, "G4MODEL", 8) == 0, "%s is not a .g4m file", path.c_str());
  G4_CHECK(ver == kG4mVersion, "%s: version %u, expected %u (re-run convert)", path.c_str(), ver, kG4mVersion);
  G4_CHECK(mlen + 24 <= kDataOffset, "g4m: metadata too large");
  std::string meta(mlen, '\0');
  f.read(meta.data(), mlen);
  G4_CHECK(f, "g4m: truncated header");
  return from_json(Json::parse(meta));
}

uint64_t g4m_model_key(const std::string& path, uint64_t data_len, uint32_t kv_type) {
  return file_key(path, kDataOffset, data_len, kv_type);
}

uint64_t file_key(const std::string& path, uint64_t data_offset, uint64_t data_len, uint32_t salt) {
  int fd = open(path.c_str(), O_RDONLY);
  struct stat st {};
  G4_CHECK(fd >= 0 && fstat(fd, &st) == 0, "stat %s", path.c_str());
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](const void* p, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
  };
  mix(&st.st_size, sizeof st.st_size);
  mix(&salt, sizeof salt);
  std::vector<uint8_t> buf(1 << 20);
  for (uint64_t off : {(uint64_t)0, data_offset, data_offset + data_len / 2, data_offset + data_len - buf.size()}) {
    ssize_t r = pread(fd, buf.data(), buf.size(), (off_t)off);
    if (r > 0) mix(buf.data(), (size_t)r);
  }
  close(fd);
  return h;
}

}  // namespace g4
