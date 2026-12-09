#include "gpux/error.hpp"

#include <sstream>

namespace gpux {

bool CudaError::sticky() const noexcept {
  switch (code_) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorAssert:
      return true;
    default:
      return false;
  }
}

void throwCuda(cudaError_t err, const char* expr, const char* file, int line) {
  // Clear the (non-sticky) per-thread error state so callers can recover,
  // e.g. after cudaErrorMemoryAllocation.
  (void)cudaGetLastError();
  std::ostringstream os;
  os << "CUDA error " << static_cast<int>(err) << " (" << cudaGetErrorName(err)
     << "): " << cudaGetErrorString(err) << "\n  at " << expr << "\n  in " << file << ":" << line;
  if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorUnsupportedPtxVersion)
    os << "\n  hint: this binary was not compiled for your GPU architecture; rebuild with"
          " -DCMAKE_CUDA_ARCHITECTURES=<cc> (e.g. 89 for RTX 40-series) or update the driver.";
  if (err == cudaErrorInsufficientDriver)
    os << "\n  hint: the NVIDIA driver is older than this CUDA runtime; update the driver.";
  throw CudaError(err, os.str());
}

}  // namespace gpux
