#include <algorithm>

#include "core/format.hpp"
#include "kernels/common.hpp"

namespace gpux {

std::string LaunchConfig::str() const {
  return variant + ":" + std::to_string(block) + ":" + std::to_string(param);
}

LaunchConfig LaunchConfig::parse(const std::string& s) {
  std::string t = s;
  std::replace(t.begin(), t.end(), ',', ':');
  auto parts = split(t, ':');
  if (parts.empty() || parts.size() > 3)
    throw UsageError("invalid configuration '" + s + "' (expected variant:block:param, e.g. tiled:256:16)");
  LaunchConfig c;
  c.variant = parts[0];
  try {
    if (parts.size() > 1) c.block = std::stoi(parts[1]);
    if (parts.size() > 2) c.param = std::stoi(parts[2]);
  } catch (const std::exception&) {
    throw UsageError("invalid configuration '" + s + "' (block and param must be integers)");
  }
  return c;
}

namespace {
size_t clampSize(const Workload& w, size_t n) {
  if (n < w.minSize()) return w.minSize();
  if (n > w.maxSize()) return w.maxSize();
  return n;
}
}  // namespace

std::vector<size_t> Workload::testSizes() const {
  std::vector<size_t> out;
  for (size_t n : {size_t{1}, size_t{2}, size_t{31}, size_t{255}, size_t{257}, size_t{1000}, size_t{4097},
                   (size_t{1} << 18) + 7, size_t{1} << 20}) {
    const size_t c = clampSize(*this, n);
    if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
  }
  return out;
}
size_t Workload::quickSize() const { return clampSize(*this, 4096); }
size_t Workload::testSize() const { return clampSize(*this, size_t{1} << 20); }

namespace {

using Factory = std::unique_ptr<Workload> (*)();

struct Entry {
  const char* name;
  std::vector<const char*> aliases;
  Factory make;
};

// Every workload GPUX knows. A factory that returns nullptr is a workload that is
// declared but not implemented in this build; it is hidden from every listing.
const std::vector<Entry>& registry() {
  static const std::vector<Entry> r = {
      // linear algebra
      {"matmul", {"gemm", "sgemm"}, &makeMatmulWorkload},
      {"gemv", {"sgemv", "matvec"}, &makeGemvWorkload},
      {"transpose", {}, &makeTransposeWorkload},
      // parallel primitives
      {"reduction", {"reduce", "sum"}, &makeReductionWorkload},
      {"scan", {"prefix-sum", "prefixsum"}, &makeScanWorkload},
      {"histogram", {"hist"}, &makeHistogramWorkload},
      // sorting
      {"radixsort", {"radix-sort", "sort"}, &makeRadixSortWorkload},
      {"bitonicsort", {"bitonic-sort", "bitonic"}, &makeBitonicSortWorkload},
      // memory operations
      {"saxpy", {"axpy", "elementwise"}, &makeSaxpyWorkload},
      {"gather", {}, &makeGatherWorkload},
      {"scatter", {}, &makeScatterWorkload},
      // image processing
      {"conv2d", {"convolution", "conv"}, &makeConv2dWorkload},
      {"sobel", {"edge", "edge-detection"}, &makeSobelWorkload},
      // stencils, solvers and physics
      {"jacobi", {}, &makeJacobiWorkload},
      {"heat3d", {"heat", "heat-diffusion"}, &makeHeat3dWorkload},
      {"nbody", {"n-body"}, &makeNbodyWorkload},
      // sparse
      {"spmv", {"csr-spmv"}, &makeSpmvWorkload},
      {"cg", {"conjugate-gradient"}, &makeCgWorkload},
      // graph
      {"bfs", {}, &makeBfsWorkload},
      {"pagerank", {"page-rank"}, &makePagerankWorkload},
      {"sssp", {"shortest-path", "bellman-ford"}, &makeSsspWorkload},
      // spectral and numerical
      {"fft", {}, &makeFftWorkload},
      {"integrate", {"integration", "simpson"}, &makeIntegrateWorkload},
  };
  return r;
}

bool implemented(const Entry& e) { return e.make() != nullptr; }

}  // namespace

std::vector<std::string> workloadNames() {
  std::vector<std::string> v;
  for (const auto& e : registry())
    if (implemented(e)) v.push_back(e.name);
  return v;
}

std::unique_ptr<Workload> makeWorkload(const std::string& name) {
  const std::string n = toLower(name);
  for (const auto& e : registry()) {
    bool match = n == e.name;
    for (const char* a : e.aliases) match = match || n == a;
    if (!match) continue;
    auto w = e.make();
    if (!w) throw UsageError("kernel '" + std::string(e.name) + "' is not implemented in this build");
    return w;
  }
  std::string known;
  for (const auto& w : workloadNames()) known += (known.empty() ? "" : ", ") + w;
  throw UsageError("unknown kernel '" + name + "' (available: " + known + ")");
}

}  // namespace gpux
