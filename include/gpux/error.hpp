#pragma once
#include "gpux/gpu_runtime.hpp"

#include <stdexcept>
#include <string>

namespace gpux {

/// Base class for all GPUX errors.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Invalid user input (bad CLI argument, out-of-range size, ...).
class UsageError : public Error {
 public:
  using Error::Error;
};

/// A GPU runtime call (CUDA or HIP) failed.
class GpuError : public Error {
 public:
  GpuError(gpuError_t code, const std::string& msg) : Error(msg), code_(code) {}
  gpuError_t code() const noexcept { return code_; }
  /// True for errors that leave the GPU context unusable (e.g. illegal address).
  bool sticky() const noexcept;

 private:
  gpuError_t code_;
};

/// Name kept for SDK code written against GPUX 1.x.
using CudaError = GpuError;

[[noreturn]] void throwCuda(gpuError_t err, const char* expr, const char* file, int line);

}  // namespace gpux

/// Check a GPU runtime call and throw gpux::GpuError on failure.
#define GPUX_GPU_CHECK(expr)                                               \
  do {                                                                     \
    const gpuError_t gpux_err_ = (expr);                                   \
    if (gpux_err_ != gpuSuccess)                                           \
      ::gpux::throwCuda(gpux_err_, #expr, __FILE__, __LINE__);             \
  } while (0)

/// Name kept for SDK code written against GPUX 1.x.
#define GPUX_CUDA_CHECK(expr) GPUX_GPU_CHECK(expr)

/// Check for kernel launch errors (invalid configuration, missing image, ...).
#define GPUX_CHECK_LAUNCH() GPUX_GPU_CHECK(gpuGetLastError())
