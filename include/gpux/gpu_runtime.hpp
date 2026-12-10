#pragma once
// GPUX backend abstraction.
//
// All GPUX code uses one spelling - gpuMalloc, gpuStream_t, gpuDevAttrWarpSize, ... -
// and this header maps it to the CUDA runtime (NVIDIA, default) or the HIP runtime
// (AMD ROCm, build with -DGPUX_BACKEND=HIP). Kernels are single-source: the same
// .cu files are compiled by nvcc or by the HIP compiler.
//
// Status: the CUDA mapping is built and tested on every build. The HIP mapping
// follows the HIP runtime API (ROCm >= 6) but has not been validated on AMD
// hardware; see docs/BACKENDS.md.

#if defined(GPUX_BACKEND_HIP)

#include <hip/hip_runtime.h>

#define GPUX_BACKEND_NAME "HIP"
#define GPUX_VENDOR_NAME "AMD"
#define GPUX_API_PREFIX "hip"

using gpuError_t = hipError_t;
using gpuStream_t = hipStream_t;
using gpuEvent_t = hipEvent_t;
using gpuFuncAttributes = hipFuncAttributes;
using gpuMemcpyKind = hipMemcpyKind;
using gpuMemPool_t = hipMemPool_t;
using gpuDeviceProp = hipDeviceProp_t;
using gpuDeviceAttr = hipDeviceAttribute_t;

// Errors
#define gpuSuccess hipSuccess
#define gpuErrorMemoryAllocation hipErrorOutOfMemory
#define gpuErrorInsufficientDriver hipErrorInsufficientDriver
#define gpuErrorNoDevice hipErrorNoDevice
#define gpuErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define gpuErrorUnsupportedPtxVersion hipErrorUnsupportedPtxVersion
#define gpuErrorIllegalAddress hipErrorIllegalAddress
#define gpuErrorLaunchFailure hipErrorLaunchFailure
#define gpuErrorAssert hipErrorAssert
#define gpuGetLastError hipGetLastError
#define gpuGetErrorString hipGetErrorString
#define gpuGetErrorName hipGetErrorName

// Devices
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuSetDevice hipSetDevice
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceGetAttribute hipDeviceGetAttribute
#define gpuDeviceGetPCIBusId hipDeviceGetPCIBusId
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuDriverGetVersion hipDriverGetVersion
#define gpuRuntimeGetVersion hipRuntimeGetVersion
#define gpuMemGetInfo hipMemGetInfo
#define gpuFuncGetAttributes(attr, fn) hipFuncGetAttributes((attr), reinterpret_cast<const void*>(fn))
#define gpuOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

#define gpuDevAttrWarpSize hipDeviceAttributeWarpSize
#define gpuDevAttrUnifiedAddressing hipDeviceAttributeUnifiedAddressing
#define gpuDevAttrTccDriver hipDeviceAttributeTccDriver
#define gpuDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define gpuDevAttrMemoryPoolsSupported hipDeviceAttributeMemoryPoolsSupported
#define gpuDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define gpuDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define gpuDevAttrMaxThreadsPerBlock hipDeviceAttributeMaxThreadsPerBlock
#define gpuDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define gpuDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define gpuDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define gpuDevAttrMaxRegistersPerMultiprocessor hipDeviceAttributeMaxRegistersPerMultiprocessor
#define gpuDevAttrMaxRegistersPerBlock hipDeviceAttributeMaxRegistersPerBlock
#define gpuDevAttrMaxGridDimX hipDeviceAttributeMaxGridDimX
#define gpuDevAttrMaxGridDimY hipDeviceAttributeMaxGridDimY
#define gpuDevAttrMaxGridDimZ hipDeviceAttributeMaxGridDimZ
#define gpuDevAttrMaxBlocksPerMultiprocessor hipDeviceAttributeMaxBlocksPerMultiProcessor
#define gpuDevAttrMaxBlockDimX hipDeviceAttributeMaxBlockDimX
#define gpuDevAttrMaxBlockDimY hipDeviceAttributeMaxBlockDimY
#define gpuDevAttrMaxBlockDimZ hipDeviceAttributeMaxBlockDimZ
#define gpuDevAttrManagedMemory hipDeviceAttributeManagedMemory
#define gpuDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define gpuDevAttrIntegrated hipDeviceAttributeIntegrated
#define gpuDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define gpuDevAttrEccEnabled hipDeviceAttributeEccEnabled
#define gpuDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define gpuDevAttrConcurrentManagedAccess hipDeviceAttributeConcurrentManagedAccess
#define gpuDevAttrConcurrentKernels hipDeviceAttributeConcurrentKernels
#define gpuDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define gpuDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define gpuDevAttrClockRate hipDeviceAttributeClockRate
#define gpuDevAttrAsyncEngineCount hipDeviceAttributeAsyncEngineCount

// Memory
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMallocHost(ptr, bytes) hipHostMalloc((ptr), (bytes), hipHostMallocDefault)
#define gpuFreeHost hipHostFree
#define gpuMallocAsync hipMallocAsync
#define gpuFreeAsync hipFreeAsync
#define gpuMemcpy hipMemcpy
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemset hipMemset
#define gpuMemsetAsync hipMemsetAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define gpuMemPoolSetAttribute hipMemPoolSetAttribute
#define gpuMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define gpuMemPoolTrimTo hipMemPoolTrimTo

// Streams and events
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuEventCreateWithFlags hipEventCreateWithFlags
#define gpuEventDestroy hipEventDestroy
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuEventDefault hipEventDefault
#define gpuEventDisableTiming hipEventDisableTiming

#else  // CUDA (default)

#include <cuda_runtime.h>

#define GPUX_BACKEND_NAME "CUDA"
#define GPUX_VENDOR_NAME "NVIDIA"
#define GPUX_API_PREFIX "cuda"

using gpuError_t = cudaError_t;
using gpuStream_t = cudaStream_t;
using gpuEvent_t = cudaEvent_t;
using gpuFuncAttributes = cudaFuncAttributes;
using gpuMemcpyKind = cudaMemcpyKind;
using gpuMemPool_t = cudaMemPool_t;
using gpuDeviceProp = cudaDeviceProp;
using gpuDeviceAttr = cudaDeviceAttr;

// Errors
#define gpuSuccess cudaSuccess
#define gpuErrorMemoryAllocation cudaErrorMemoryAllocation
#define gpuErrorInsufficientDriver cudaErrorInsufficientDriver
#define gpuErrorNoDevice cudaErrorNoDevice
#define gpuErrorNoKernelImageForDevice cudaErrorNoKernelImageForDevice
#define gpuErrorUnsupportedPtxVersion cudaErrorUnsupportedPtxVersion
#define gpuErrorIllegalAddress cudaErrorIllegalAddress
#define gpuErrorLaunchFailure cudaErrorLaunchFailure
#define gpuErrorAssert cudaErrorAssert
#define gpuGetLastError cudaGetLastError
#define gpuGetErrorString cudaGetErrorString
#define gpuGetErrorName cudaGetErrorName

// Devices
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuSetDevice cudaSetDevice
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceGetAttribute cudaDeviceGetAttribute
#define gpuDeviceGetPCIBusId cudaDeviceGetPCIBusId
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuDriverGetVersion cudaDriverGetVersion
#define gpuRuntimeGetVersion cudaRuntimeGetVersion
#define gpuMemGetInfo cudaMemGetInfo
#define gpuFuncGetAttributes cudaFuncGetAttributes
#define gpuOccupancyMaxActiveBlocksPerMultiprocessor cudaOccupancyMaxActiveBlocksPerMultiprocessor

#define gpuDevAttrWarpSize cudaDevAttrWarpSize
#define gpuDevAttrUnifiedAddressing cudaDevAttrUnifiedAddressing
#define gpuDevAttrTccDriver cudaDevAttrTccDriver
#define gpuDevAttrMultiProcessorCount cudaDevAttrMultiProcessorCount
#define gpuDevAttrMemoryPoolsSupported cudaDevAttrMemoryPoolsSupported
#define gpuDevAttrMemoryClockRate cudaDevAttrMemoryClockRate
#define gpuDevAttrMaxThreadsPerMultiProcessor cudaDevAttrMaxThreadsPerMultiProcessor
#define gpuDevAttrMaxThreadsPerBlock cudaDevAttrMaxThreadsPerBlock
#define gpuDevAttrMaxSharedMemoryPerMultiprocessor cudaDevAttrMaxSharedMemoryPerMultiprocessor
#define gpuDevAttrMaxSharedMemoryPerBlockOptin cudaDevAttrMaxSharedMemoryPerBlockOptin
#define gpuDevAttrMaxSharedMemoryPerBlock cudaDevAttrMaxSharedMemoryPerBlock
#define gpuDevAttrMaxRegistersPerMultiprocessor cudaDevAttrMaxRegistersPerMultiprocessor
#define gpuDevAttrMaxRegistersPerBlock cudaDevAttrMaxRegistersPerBlock
#define gpuDevAttrMaxGridDimX cudaDevAttrMaxGridDimX
#define gpuDevAttrMaxGridDimY cudaDevAttrMaxGridDimY
#define gpuDevAttrMaxGridDimZ cudaDevAttrMaxGridDimZ
#define gpuDevAttrMaxBlocksPerMultiprocessor cudaDevAttrMaxBlocksPerMultiprocessor
#define gpuDevAttrMaxBlockDimX cudaDevAttrMaxBlockDimX
#define gpuDevAttrMaxBlockDimY cudaDevAttrMaxBlockDimY
#define gpuDevAttrMaxBlockDimZ cudaDevAttrMaxBlockDimZ
#define gpuDevAttrManagedMemory cudaDevAttrManagedMemory
#define gpuDevAttrL2CacheSize cudaDevAttrL2CacheSize
#define gpuDevAttrIntegrated cudaDevAttrIntegrated
#define gpuDevAttrGlobalMemoryBusWidth cudaDevAttrGlobalMemoryBusWidth
#define gpuDevAttrEccEnabled cudaDevAttrEccEnabled
#define gpuDevAttrCooperativeLaunch cudaDevAttrCooperativeLaunch
#define gpuDevAttrConcurrentManagedAccess cudaDevAttrConcurrentManagedAccess
#define gpuDevAttrConcurrentKernels cudaDevAttrConcurrentKernels
#define gpuDevAttrComputeCapabilityMajor cudaDevAttrComputeCapabilityMajor
#define gpuDevAttrComputeCapabilityMinor cudaDevAttrComputeCapabilityMinor
#define gpuDevAttrClockRate cudaDevAttrClockRate
#define gpuDevAttrAsyncEngineCount cudaDevAttrAsyncEngineCount

// Memory
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMallocHost cudaMallocHost
#define gpuFreeHost cudaFreeHost
#define gpuMallocAsync cudaMallocAsync
#define gpuFreeAsync cudaFreeAsync
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemset cudaMemset
#define gpuMemsetAsync cudaMemsetAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuDeviceGetDefaultMemPool cudaDeviceGetDefaultMemPool
#define gpuMemPoolSetAttribute cudaMemPoolSetAttribute
#define gpuMemPoolAttrReleaseThreshold cudaMemPoolAttrReleaseThreshold
#define gpuMemPoolTrimTo cudaMemPoolTrimTo

// Streams and events
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuEventCreateWithFlags cudaEventCreateWithFlags
#define gpuEventDestroy cudaEventDestroy
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuEventDefault cudaEventDefault
#define gpuEventDisableTiming cudaEventDisableTiming

#endif

namespace gpux {
/// "CUDA" or "HIP" - the backend this binary was compiled for.
inline const char* backendName() { return GPUX_BACKEND_NAME; }
/// "NVIDIA" or "AMD".
inline const char* backendVendor() { return GPUX_VENDOR_NAME; }
}  // namespace gpux
