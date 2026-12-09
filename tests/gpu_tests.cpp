// GPU correctness tests. Exit code 77 (= skipped in CTest) when no GPU is available.
#include <cstdio>
#include <iostream>

#include "gpux/autotuner.hpp"
#include "gpux/benchmark.hpp"
#include "gpux/cost_model.hpp"
#include "gpux/device.hpp"
#include "gpux/error.hpp"
#include "gpux/memory.hpp"
#include "gpux/reference.hpp"
#include "gpux/streaming.hpp"
#include "test_framework.hpp"

using namespace gpux;

static DeviceInfo& dev() {
  static DeviceInfo d = queryDevice(0);
  return d;
}

static std::vector<size_t> edgeSizes(const Workload& w) {
  if (w.name() == "matmul" || w.name() == "transpose") return {1, 2, 7, 31, 33, 64, 100, 257};
  return {1, 2, 31, 255, 257, 1000, 4097, (size_t{1} << 18) + 7, size_t{1} << 20};
}

// Every feasible configuration of every workload must match the CPU reference,
// including sizes that are not multiples of any tile or block size.
TEST(all_configurations_correct_on_edge_sizes) {
  for (const auto& name : workloadNames()) {
    auto w = makeWorkload(name);
    for (size_t n : edgeSizes(*w)) {
      w->setup(n, 1000 + n, dev());
      Stream s;
      for (const auto& c : w->candidates()) {
        if (!predict(*w, c, dev()).feasible) continue;
        Validation v = runAndValidate(*w, c, s);
        if (!v.ok) std::cerr << "  " << name << " n=" << n << " " << c.str() << ": " << v.detail << "\n";
        CHECK(v.ok);
      }
      w->release();
    }
  }
}

// Poisoned outputs must fail validation: proves the check cannot pass on stale data.
TEST(validation_detects_missing_results) {
  for (const auto& name : workloadNames()) {
    auto w = makeWorkload(name);
    w->setup(w->name() == "matmul" ? 64 : 4096, 5, dev());
    Stream s;
    CHECK(runAndValidate(*w, w->baseline(), s).ok);
    w->poisonOutputs(s);
    GPUX_CUDA_CHECK(cudaStreamSynchronize(s));
    const Validation v = w->validate();
    if (v.ok) std::cerr << "  " << name << " accepted poisoned output\n";
    CHECK(!v.ok);
    w->release();
  }
}

TEST(invalid_configurations_rejected) {
  auto w = makeWorkload("matmul");
  w->setup(64, 1, dev());
  Stream s;
  CHECK_THROWS(w->run({"tiled", 256, 12}, s), UsageError);
  CHECK_THROWS(w->run({"bogus", 256, 16}, s), UsageError);
  CHECK(!predict(*w, {"tiled", 256, 12}, dev()).feasible);
  CHECK_THROWS(w->setup(0, 1, dev()), UsageError);
  CHECK_THROWS(w->setup(w->maxSize() + 1, 1, dev()), UsageError);
}

TEST(cost_model_predictions_sane) {
  for (const auto& name : workloadNames()) {
    auto w = makeWorkload(name);
    w->setup(w->name() == "matmul" ? 512 : (w->name() == "transpose" ? 1024 : (1u << 20)), 1, dev());
    int feasible = 0;
    for (const auto& c : w->candidates()) {
      auto p = predict(*w, c, dev());
      if (!p.feasible) continue;
      ++feasible;
      CHECK(p.ms > 0);
      CHECK(p.occupancy > 0 && p.occupancy <= 1.0);
      CHECK(p.waveEfficiency > 0 && p.waveEfficiency <= 1.0);
    }
    CHECK(feasible > 0);
  }
}

TEST(autotune_strategies_return_valid_results) {
  for (const auto& name : {"matmul", "reduction", "scan"}) {
    auto w = makeWorkload(name);
    w->setup(std::string(name) == "matmul" ? 256 : (1u << 20), 3, dev());
    Stream s;
    for (Strategy st : {Strategy::Adaptive, Strategy::Exhaustive, Strategy::Random, Strategy::Fixed}) {
      TuneOptions o;
      o.strategy = st;
      o.finalIterations = 6;
      TuneResult r = autotune(*w, dev(), o, s);
      CHECK(r.bestResult.validation.ok);
      CHECK(r.bestResult.ms.median > 0);
      CHECK(r.baselineResult.ms.median > 0);
      CHECK(r.evaluations >= 1);
      if (st == Strategy::Exhaustive) CHECK_EQ(r.evaluations, r.feasibleCandidates);
      if (st == Strategy::Adaptive) CHECK(r.evaluations < r.feasibleCandidates || r.feasibleCandidates <= 3);
    }
  }
}

TEST(timing_and_end_to_end) {
  auto w = makeWorkload("saxpy");
  w->setup(1u << 20, 1, dev());
  Stream s;
  auto t = timeRuns(*w, w->baseline(), 2, 1.0, 10, s);
  CHECK_EQ(t.size(), size_t(10));
  for (double x : t) CHECK(x > 0);
  auto e = timeEndToEnd(*w, w->baseline(), 3, s);
  CHECK_EQ(e.size(), size_t(3));
  CHECK(summarize(e).median >= summarize(t).median);
}

TEST(device_pool_reuses_memory) {
  DevicePool pool;
  void* a = pool.allocate(1000);
  pool.release(a);
  void* b = pool.allocate(900);  // same size class -> same block
  CHECK(a == b);
  void* c = pool.allocate(3u << 20);
  CHECK(c != nullptr);
  pool.release(b);
  pool.release(c);
  auto st = pool.stats();
  CHECK_EQ(st.cacheHits, size_t(1));
  CHECK_EQ(st.bytesInUse, size_t(0));
  CHECK_THROWS(pool.release(reinterpret_cast<void*>(0x1234)), Error);
  pool.trim();
  CHECK_EQ(pool.stats().bytesCached, size_t(0));
}

TEST(out_of_core_streaming_verifies) {
  for (bool pinned : {true, false}) {
    StreamOptions o;
    o.totalBytes = (96ull << 20) + 12345;  // not a multiple of the chunk size
    o.chunkBytes = 16ull << 20;
    o.streams = pinned ? 3 : 1;
    o.pinned = pinned;
    auto r = streamProcess(dev(), o);
    CHECK(r.correct);
    CHECK_EQ(r.bytesProcessed, o.totalBytes);
    CHECK_EQ(r.chunks, size_t(7));
  }
  const std::string path = "gpux_stream_test.bin";
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    for (int i = 0; i < 5000000; ++i) std::fputc((i * 31) & 0xFF, f);
    std::fclose(f);
  }
  StreamOptions fo;
  fo.filePath = path;
  fo.chunkBytes = 1u << 20;
  auto r = streamProcess(dev(), fo);
  CHECK(r.correct);
  CHECK_EQ(r.bytesProcessed, 5000000ull);
  std::remove(path.c_str());
}

TEST(library_references_agree) {
  for (const auto& name : workloadNames()) {
    auto w = makeWorkload(name);
    w->setup(w->name() == "matmul" ? 256 : (w->name() == "transpose" ? 512 : (1u << 20)), 9, dev());
    Stream s;
    CHECK(runAndValidate(*w, w->baseline(), s).ok);
    auto ref = benchmarkReference(*w, 1, 3);
    if (!ref.available) { std::cout << "  (no reference for " << name << ": " << ref.note << ")\n"; continue; }
    CHECK(ref.ms.median > 0);
    CHECK(ref.validated && ref.validation.ok);
  }
}

TEST(transfer_measurement) {
  auto r = measureTransfers(8u << 20, 3);
  CHECK_EQ(r.size(), size_t(5));
  for (const auto& x : r) CHECK(x.gbps > 0);
}

int main() {
  int n = 0;
  try {
    n = deviceCount();
  } catch (const std::exception& e) {
    std::cout << "SKIP: " << e.what() << std::endl;
    return 77;
  }
  if (n == 0) {
    std::cout << "SKIP: no CUDA device available" << std::endl;
    return 77;
  }
  selectDevice(0);
  std::cout << "Running GPU tests on " << dev().name << std::endl;
  return t::runAll("gpux_gpu_tests");
}
