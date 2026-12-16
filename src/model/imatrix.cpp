#include "model/imatrix.h"

#include <cstdio>
#include <cstring>

#include "util/common.h"

namespace g4 {

const float* ActStats::input(const std::string& cls, int l) const {
  if (data.empty()) return nullptr;
  if (cls == "embed") return data.data() + (data.size() - hidden);
  if (l < 0 || l >= (int)n_layers) return nullptr;
  uint64_t off = 0;
  for (int i = 0; i < l; ++i) off += 2ull * hidden + q_dim[i] + ffn;
  if (cls == "qkv") return data.data() + off;
  if (cls == "o") return data.data() + off + hidden;
  if (cls == "gate_up") return data.data() + off + hidden + q_dim[l];
  if (cls == "down") return data.data() + off + 2ull * hidden + q_dim[l];
  return nullptr;
}

void ActStats::save(const std::string& path) const {
  FILE* f = fopen(path.c_str(), "wb");
  G4_CHECK(f, "cannot write %s", path.c_str());
  const uint32_t ver = 1, rsv = 0;
  fwrite("G4IM", 1, 4, f);
  fwrite(&ver, 4, 1, f);
  fwrite(&n_layers, 4, 1, f);
  fwrite(&hidden, 4, 1, f);
  fwrite(&ffn, 4, 1, f);
  fwrite(&rsv, 4, 1, f);
  fwrite(&tokens, 8, 1, f);
  fwrite(q_dim.data(), 4, q_dim.size(), f);
  G4_CHECK(fwrite(data.data(), 4, data.size(), f) == data.size(), "write %s", path.c_str());
  fclose(f);
}

ActStats ActStats::load(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  G4_CHECK(f, "cannot read %s", path.c_str());
  char magic[4];
  uint32_t ver = 0, rsv = 0;
  ActStats a;
  bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "G4IM", 4) == 0 && fread(&ver, 4, 1, f) == 1 && ver == 1 &&
            fread(&a.n_layers, 4, 1, f) == 1 && fread(&a.hidden, 4, 1, f) == 1 && fread(&a.ffn, 4, 1, f) == 1 &&
            fread(&rsv, 4, 1, f) == 1 && fread(&a.tokens, 8, 1, f) == 1 && a.n_layers > 0 && a.n_layers < 1024;
  if (ok) {
    a.q_dim.resize(a.n_layers);
    ok = fread(a.q_dim.data(), 4, a.n_layers, f) == a.n_layers;
  }
  uint64_t n = a.hidden;
  for (uint32_t i = 0; ok && i < a.n_layers; ++i) n += 2ull * a.hidden + a.q_dim[i] + a.ffn;
  if (ok) {
    a.data.resize(n);
    ok = fread(a.data.data(), 4, n, f) == n;
  }
  fclose(f);
  G4_CHECK(ok, "%s is not a valid .g4im activation-statistics file", path.c_str());
  return a;
}

}  // namespace g4
