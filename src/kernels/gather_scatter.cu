// Placeholder: not implemented yet (the factory returns nullptr, which hides the workload).
#include "kernels/common.hpp"

namespace gpux {

std::unique_ptr<Workload> makeGatherWorkload() { return nullptr; }
std::unique_ptr<Workload> makeScatterWorkload() { return nullptr; }

}  // namespace gpux
