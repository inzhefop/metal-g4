// Thin Metal layer (Objective-C++ only). All GPU memory is allocated through Gpu::alloc during
// engine init and recorded in a ledger; after init() completes nothing else is allocated.
#pragma once
#ifndef __OBJC__
#error "metal.h is Objective-C++ only"
#endif
#import <Metal/Metal.h>

#include <map>
#include <string>
#include <vector>

namespace g4 {

struct Allocation {
  std::string name;
  uint64_t bytes;
};

class Gpu {
 public:
  Gpu();
  ~Gpu();  // ends residency; ARC then frees every buffer (serve's resource saver relies on this)
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;

  // Allocate a shared-storage buffer (Apple Silicon: no penalty for GPU access) and add it to the
  // ledger and the residency set. Fails loudly if over budget.
  id<MTLBuffer> alloc(const std::string& name, uint64_t bytes);
  id<MTLComputePipelineState> pipeline(const std::string& name);  // cached; created at init
  // Make every allocation resident for the lifetime of the queue (no paging during inference).
  void make_resident();

  uint64_t total_allocated() const { return total_; }
  uint64_t budget() const { return budget_; }
  const std::vector<Allocation>& ledger() const { return ledger_; }
  void print_ledger() const;

 private:
  std::vector<id<MTLBuffer>> buffers_;
  std::vector<Allocation> ledger_;
  std::map<std::string, id<MTLComputePipelineState>> pipes_;
  id<MTLResidencySet> residency_ = nil;
  uint64_t total_ = 0, budget_ = 0;
};

}  // namespace g4
