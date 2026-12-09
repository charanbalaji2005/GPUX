#pragma once
#include <string>

namespace gpux {
/// True if this binary contains code the current device can execute.
bool probeKernelImage(std::string& err);
/// Allocate, copy, run a vector add on 1M elements and verify the result.
bool smokeTest(std::string& err);
}  // namespace gpux
