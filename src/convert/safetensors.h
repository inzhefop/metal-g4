// mmap-backed reader for (sharded) safetensors checkpoints. Tensors are read lazily so a 62 GB
// bf16 checkpoint can be converted on a 48 GB machine: pages are touched once and dropped.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace g4 {

enum class DType { BF16, F16, F32 };

struct TensorView {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
  // Convert element range [begin, begin+count) to fp32.
  void to_f32(int64_t begin, int64_t count, float* out) const;
  // Advise the kernel that the pages of this tensor are no longer needed.
  void release() const;
};

class SafetensorsModel {
 public:
  explicit SafetensorsModel(const std::string& dir);  // dir holds *.safetensors (+ optional index)
  ~SafetensorsModel();
  SafetensorsModel(const SafetensorsModel&) = delete;
  SafetensorsModel& operator=(const SafetensorsModel&) = delete;

  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorView& get(const std::string& name) const;
  const std::map<std::string, TensorView>& all() const { return tensors_; }

 private:
  struct Shard {
    std::string path;
    int fd = -1;
    void* map = nullptr;
    size_t size = 0;
  };
  std::vector<Shard> shards_;
  std::map<std::string, TensorView> tensors_;
};

}  // namespace g4
