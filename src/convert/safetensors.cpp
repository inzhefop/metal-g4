#include "convert/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>

#include "util/common.h"
#include "util/json.h"

namespace fs = std::filesystem;

namespace g4 {

static size_t dtype_size(DType d) { return d == DType::F32 ? 4 : 2; }

void TensorView::to_f32(int64_t begin, int64_t count, float* out) const {
  switch (dtype) {
    case DType::BF16: {
      const uint16_t* p = (const uint16_t*)data + begin;
      for (int64_t i = 0; i < count; ++i) out[i] = bf16_to_f32(p[i]);
      break;
    }
    case DType::F16: {
      const uint16_t* p = (const uint16_t*)data + begin;
      for (int64_t i = 0; i < count; ++i) out[i] = f16_to_f32(p[i]);
      break;
    }
    case DType::F32: memcpy(out, (const float*)data + begin, count * 4); break;
  }
}

void TensorView::release() const {
  uintptr_t page = (uintptr_t)getpagesize();
  uintptr_t b = (uintptr_t)data & ~(page - 1);
  uintptr_t e = ((uintptr_t)data + nbytes + page - 1) & ~(page - 1);
  madvise((void*)b, e - b, MADV_DONTNEED);
}

SafetensorsModel::SafetensorsModel(const std::string& dir) {
  std::vector<std::string> files;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  G4_CHECK(!files.empty(), "no .safetensors files in %s", dir.c_str());

  for (auto& path : files) {
    Shard sh;
    sh.path = path;
    sh.fd = open(path.c_str(), O_RDONLY);
    G4_CHECK(sh.fd >= 0, "open %s", path.c_str());
    struct stat st;
    fstat(sh.fd, &st);
    sh.size = (size_t)st.st_size;
    sh.map = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    G4_CHECK(sh.map != MAP_FAILED, "mmap %s", path.c_str());
    madvise(sh.map, sh.size, MADV_SEQUENTIAL);

    const uint8_t* base = (const uint8_t*)sh.map;
    uint64_t hlen;
    memcpy(&hlen, base, 8);
    G4_CHECK(hlen + 8 <= sh.size, "corrupt safetensors header in %s (incomplete download?)", path.c_str());
    Json h = Json::parse(std::string_view((const char*)base + 8, hlen));
    const uint8_t* data0 = base + 8 + hlen;
    for (auto& [name, v] : h.obj()) {
      if (name == "__metadata__") continue;
      TensorView t;
      t.name = name;
      const std::string& dt = v["dtype"].str();
      if (dt == "BF16") t.dtype = DType::BF16;
      else if (dt == "F16") t.dtype = DType::F16;
      else if (dt == "F32") t.dtype = DType::F32;
      else die("%s: unsupported dtype %s", name.c_str(), dt.c_str());
      for (auto& d : v["shape"].arr()) t.shape.push_back(d.i64());
      uint64_t b = v["data_offsets"][0].i64(), e = v["data_offsets"][1].i64();
      G4_CHECK(data0 + e <= base + sh.size, "%s: data past end of %s (incomplete download?)", name.c_str(),
               path.c_str());
      G4_CHECK((int64_t)(e - b) == t.numel() * (int64_t)dtype_size(t.dtype), "%s: size mismatch", name.c_str());
      t.data = data0 + b;
      t.nbytes = e - b;
      tensors_[name] = std::move(t);
    }
    shards_.push_back(sh);
  }
}

SafetensorsModel::~SafetensorsModel() {
  for (auto& s : shards_) {
    if (s.map) munmap(s.map, s.size);
    if (s.fd >= 0) close(s.fd);
  }
}

const TensorView& SafetensorsModel::get(const std::string& name) const {
  auto it = tensors_.find(name);
  G4_CHECK(it != tensors_.end(), "checkpoint is missing tensor %s", name.c_str());
  return it->second;
}

}  // namespace g4
