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

std::vector<std::string> workloadNames() {
  return {"matmul", "reduction", "transpose", "saxpy", "histogram", "scan"};
}

std::unique_ptr<Workload> makeWorkload(const std::string& name) {
  const std::string n = toLower(name);
  if (n == "matmul" || n == "gemm" || n == "sgemm") return makeMatmulWorkload();
  if (n == "reduction" || n == "reduce" || n == "sum") return makeReductionWorkload();
  if (n == "transpose") return makeTransposeWorkload();
  if (n == "saxpy" || n == "axpy" || n == "elementwise") return makeSaxpyWorkload();
  if (n == "histogram" || n == "hist") return makeHistogramWorkload();
  if (n == "scan" || n == "prefix-sum" || n == "prefixsum") return makeScanWorkload();
  std::string known;
  for (const auto& w : workloadNames()) known += (known.empty() ? "" : ", ") + w;
  throw UsageError("unknown kernel '" + name + "' (available: " + known + ")");
}

}  // namespace gpux
