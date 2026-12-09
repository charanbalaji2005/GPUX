#pragma once
#include <cuda_runtime.h>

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

/// A CUDA runtime call failed.
class CudaError : public Error {
 public:
  CudaError(cudaError_t code, const std::string& msg) : Error(msg), code_(code) {}
  cudaError_t code() const noexcept { return code_; }
  /// True for errors that leave the CUDA context unusable (e.g. illegal address).
  bool sticky() const noexcept;

 private:
  cudaError_t code_;
};

[[noreturn]] void throwCuda(cudaError_t err, const char* expr, const char* file, int line);

}  // namespace gpux

/// Check a CUDA runtime call and throw gpux::CudaError on failure.
#define GPUX_CUDA_CHECK(expr)                                              \
  do {                                                                     \
    const cudaError_t gpux_err_ = (expr);                                  \
    if (gpux_err_ != cudaSuccess)                                          \
      ::gpux::throwCuda(gpux_err_, #expr, __FILE__, __LINE__);             \
  } while (0)

/// Check for kernel launch errors (invalid configuration, missing image, ...).
#define GPUX_CHECK_LAUNCH() GPUX_CUDA_CHECK(cudaGetLastError())
