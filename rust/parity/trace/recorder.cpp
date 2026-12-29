// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// Records every kernel and copy the cards run, with NVIDIA's CUPTI (Phase 9,
// building block 1). A measuring tool: no part of the port and not in the
// runtime image. CUDA loads this library itself into any process that has
// CUDA_INJECTION64_PATH set to it, so the traced program is the shipped one.
//
// Each process writes to the directory RUSTPORT_TRACE_OUT:
//   <pid>.rec    records of 64 bytes, struct Record below, in no fixed order
//   <pid>.names  one line per name: number, tab, mangled kernel name
//   <pid>.lost   number of records CUPTI had to drop, only if there are any
// Times are nanoseconds of the system clock (CLOCK_REALTIME).
//
// Kernels inside a CUDA graph are recorded one by one as well. That makes
// graphs a little slower: use the times of the kernels, not the throughput.

#include <cupti.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>

namespace {

struct Record {
  uint64_t start;
  uint64_t end;
  uint32_t name;
  uint32_t correlation;
  uint32_t grid[3];   // blocks; copies: bytes, low and high half
  uint32_t block[3];  // threads per block
  uint32_t stream;
  uint32_t device;
  uint32_t graph;     // 0 outside of graphs
  uint32_t node;      // number of the node inside its graph, low half
};
static_assert(sizeof(Record) == 64, "the reader expects 64 bytes");

constexpr size_t kBufferBytes = 8 << 20;

std::mutex mutex;
std::string base;
FILE* records = nullptr;
FILE* names = nullptr;
std::unordered_map<std::string, uint32_t> numbers;
uint64_t lost = 0;

uint64_t now() {
  timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

void check(CUptiResult result, const char* what) {
  if (result == CUPTI_SUCCESS) return;
  const char* text = nullptr;
  cuptiGetResultString(result, &text);
  fprintf(stderr, "trace: %s: %s\n", what, text ? text : "unknown error");
}

uint32_t number_of(const char* name) {
  auto [it, added] = numbers.try_emplace(name ? name : "?", uint32_t(numbers.size()));
  if (added) {
    fprintf(names, "%u\t%s\n", it->second, it->first.c_str());
    fflush(names);
  }
  return it->second;
}

void write(const Record& r) { fwrite(&r, sizeof r, 1, records); }

void copy(uint64_t start, uint64_t end, const char* name, uint32_t correlation, uint64_t bytes,
          uint32_t stream, uint32_t device, uint32_t graph, uint64_t node) {
  write({start, end, number_of(name), correlation,
         {uint32_t(bytes), uint32_t(bytes >> 32), 0}, {0, 0, 0},
         stream, device, graph, uint32_t(node)});
}

const char* copy_name(uint8_t kind) {
  switch (kind) {
    case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "memcpy host to device";
    case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "memcpy device to host";
    case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "memcpy on the device";
    case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: return "memcpy between devices";
    default: return "memcpy, other";
  }
}

void CUPTIAPI requested(uint8_t** buffer, size_t* size, size_t* max_records) {
  *buffer = static_cast<uint8_t*>(aligned_alloc(8, kBufferBytes));
  *size = *buffer ? kBufferBytes : 0;
  *max_records = 0;
}

void CUPTIAPI completed(CUcontext context, uint32_t stream, uint8_t* buffer, size_t, size_t valid) {
  std::lock_guard<std::mutex> lock(mutex);
  CUpti_Activity* a = nullptr;
  while (cuptiActivityGetNextRecord(buffer, valid, &a) == CUPTI_SUCCESS) {
    switch (a->kind) {
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        auto* k = reinterpret_cast<CUpti_ActivityKernel10*>(a);
        write({k->start, k->end, number_of(k->name), k->correlationId,
               {uint32_t(k->gridX), uint32_t(k->gridY), uint32_t(k->gridZ)},
               {uint32_t(k->blockX), uint32_t(k->blockY), uint32_t(k->blockZ)},
               k->streamId, k->deviceId, k->graphId, uint32_t(k->graphNodeId)});
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY: {
        auto* c = reinterpret_cast<CUpti_ActivityMemcpy6*>(a);
        copy(c->start, c->end, copy_name(c->copyKind), c->correlationId, c->bytes, c->streamId,
             c->deviceId, c->graphId, c->graphNodeId);
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY2: {
        auto* c = reinterpret_cast<CUpti_ActivityMemcpyPtoP4*>(a);
        copy(c->start, c->end, "memcpy between devices", c->correlationId, c->bytes, c->streamId,
             c->deviceId, c->graphId, c->graphNodeId);
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMSET: {
        auto* c = reinterpret_cast<CUpti_ActivityMemset4*>(a);
        copy(c->start, c->end, "memset", c->correlationId, c->bytes, c->streamId, c->deviceId,
             c->graphId, c->graphNodeId);
        break;
      }
      default: break;
    }
  }
  size_t dropped = 0;
  if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) == CUPTI_SUCCESS && dropped) {
    lost += dropped;
    if (FILE* f = fopen((base + ".lost").c_str(), "w")) {
      fprintf(f, "%llu\n", static_cast<unsigned long long>(lost));
      fclose(f);
    }
  }
  fflush(records);
  free(buffer);
}

}  // namespace

// Called by CUDA when it starts in a process.
extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
  const char* out = getenv("RUSTPORT_TRACE_OUT");
  if (!out) {
    fprintf(stderr, "trace: RUSTPORT_TRACE_OUT is not set, nothing is recorded\n");
    return 1;
  }
  base = std::string(out) + "/" + std::to_string(getpid());
  records = fopen((base + ".rec").c_str(), "wb");
  names = fopen((base + ".names").c_str(), "w");
  if (!records || !names) {
    fprintf(stderr, "trace: cannot write to %s\n", out);
    return 1;
  }
  check(cuptiActivityRegisterTimestampCallback(now), "clock");
  check(cuptiActivityRegisterCallbacks(requested, completed), "callbacks");
  for (CUpti_ActivityKind kind : {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
                                  CUPTI_ACTIVITY_KIND_MEMCPY2, CUPTI_ACTIVITY_KIND_MEMSET})
    check(cuptiActivityEnable(kind), "enable");
  // The rank processes may end without running exit handlers.
  check(cuptiActivityFlushPeriod(500), "flush period");
  atexit([] { cuptiActivityFlushAll(1); });
  return 1;
}
