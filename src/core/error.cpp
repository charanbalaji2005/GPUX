#include "gpux/error.hpp"

#include <sstream>

namespace gpux {

bool GpuError::sticky() const noexcept {
  switch (code_) {
    case gpuErrorIllegalAddress:
    case gpuErrorLaunchFailure:
    case gpuErrorAssert:
#if !defined(GPUX_BACKEND_HIP)
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
#endif
      return true;
    default:
      return false;
  }
}

void throwCuda(gpuError_t err, const char* expr, const char* file, int line) {
  // Clear the (non-sticky) per-thread error state so callers can recover,
  // e.g. after gpuErrorMemoryAllocation.
  (void)gpuGetLastError();
  std::ostringstream os;
  os << GPUX_BACKEND_NAME << " error " << static_cast<int>(err) << " (" << gpuGetErrorName(err)
     << "): " << gpuGetErrorString(err) << "\n  at " << expr << "\n  in " << file << ":" << line;
  if (err == gpuErrorNoKernelImageForDevice || err == gpuErrorUnsupportedPtxVersion) {
#if defined(GPUX_BACKEND_HIP)
    os << "\n  hint: this binary was not compiled for your GPU architecture; rebuild with"
          " -DCMAKE_HIP_ARCHITECTURES=<gfx> (e.g. gfx1100 for Radeon RX 7900).";
#else
    os << "\n  hint: this binary was not compiled for your GPU architecture; rebuild with"
          " -DCMAKE_CUDA_ARCHITECTURES=<cc> (e.g. 89 for RTX 40-series) or update the driver.";
#endif
  }
  if (err == gpuErrorInsufficientDriver)
    os << "\n  hint: the " << GPUX_VENDOR_NAME << " driver is older than this runtime; update the driver.";
  throw GpuError(err, os.str());
}

}  // namespace gpux
