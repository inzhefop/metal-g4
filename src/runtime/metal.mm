#include "runtime/metal.h"

#include <mach-o/dyld.h>

#include <filesystem>

#include "util/common.h"

namespace fs = std::filesystem;

namespace g4 {

static std::string metallib_path() {
  if (const char* e = getenv("G4_METALLIB")) return e;
  // Prefer a metallib next to the executable, fall back to the build-tree path.
  char buf[4096];
  uint32_t n = sizeof buf;
  if (_NSGetExecutablePath(buf, &n) == 0) {
    fs::path p = fs::path(buf).parent_path() / "metal-g4.metallib";
    if (fs::exists(p)) return p.string();
  }
  return G4_METALLIB_PATH;
}

Gpu::Gpu() {
  device = MTLCreateSystemDefaultDevice();
  G4_CHECK(device, "no Metal device");
  queue = [device newCommandQueue];
  NSError* err = nil;
  std::string lib = metallib_path();
  library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(lib.c_str())] error:&err];
  G4_CHECK(library, "cannot load %s: %s", lib.c_str(), err ? err.localizedDescription.UTF8String : "?");
  budget_ = device.recommendedMaxWorkingSetSize;
}

Gpu::~Gpu() {
  if (keeper_.joinable()) {
    {
      std::lock_guard<std::mutex> l(keeper_mu_);
      keeper_stop_ = true;
    }
    keeper_cv_.notify_all();
    keeper_.join();
  }
  if (residency_) {
    [queue removeResidencySet:residency_];
    [residency_ endResidency];
    [residency_ removeAllAllocations];
    [residency_ commit];
  }
}

id<MTLBuffer> Gpu::alloc(const std::string& name, uint64_t bytes) {
  bytes = std::max<uint64_t>(align_up(bytes, 16384), 16384);
  G4_CHECK(bytes <= device.maxBufferLength, "%s: %.2f GB exceeds max buffer length %.2f GB", name.c_str(),
           bytes / kGiB, device.maxBufferLength / kGiB);
  G4_CHECK(total_ + bytes <= budget_,
           "memory plan exceeds GPU working set: %s needs %.2f GB, %.2f of %.2f GB already planned "
           "(lower --ctx / use --kv q8, or raise iogpu.wired_limit_mb)",
           name.c_str(), bytes / kGiB, total_ / kGiB, budget_ / kGiB);
  id<MTLBuffer> b = [device newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
  G4_CHECK(b, "allocation of %s (%.2f GB) failed", name.c_str(), bytes / kGiB);
  b.label = @(name.c_str());
  buffers_.push_back(b);
  ledger_.push_back({name, bytes});
  total_ += bytes;
  return b;
}

id<MTLComputePipelineState> Gpu::pipeline(const std::string& name) {
  auto it = pipes_.find(name);
  if (it != pipes_.end()) return it->second;
  id<MTLFunction> fn = [library newFunctionWithName:@(name.c_str())];
  G4_CHECK(fn, "kernel %s not found in metallib", name.c_str());
  NSError* err = nil;
  id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&err];
  G4_CHECK(ps, "pipeline %s: %s", name.c_str(), err.localizedDescription.UTF8String);
  pipes_[name] = ps;
  return ps;
}

void Gpu::make_resident() {
  MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
  d.label = @"metal-g4";
  d.initialCapacity = buffers_.size();
  NSError* err = nil;
  residency_ = [device newResidencySetWithDescriptor:d error:&err];
  G4_CHECK(residency_, "residency set: %s", err.localizedDescription.UTF8String);
  for (id<MTLBuffer> b : buffers_) [residency_ addAllocation:b];
  [residency_ commit];
  [residency_ requestResidency];
  [queue addResidencySet:residency_];
  if (getenv("G4_NO_KEEP_RESIDENT")) return;
  keeper_ = std::thread([this] {
    std::unique_lock<std::mutex> l(keeper_mu_);
    while (!keeper_cv_.wait_for(l, std::chrono::seconds(1), [this] { return keeper_stop_; })) {
      @autoreleasepool {
        [residency_ requestResidency];
      }
    }
  });
}

void Gpu::print_ledger() const {
  log_info("memory plan (all allocated at init):");
  for (auto& a : ledger_) log_info("  %-22s %10.1f MB", a.name.c_str(), a.bytes / kMiB);
  log_info("  %-22s %10.1f MB   (GPU working-set budget %.1f GB)", "TOTAL", total_ / kMiB, budget_ / kGiB);
}

}  // namespace g4
