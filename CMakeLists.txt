cmake_minimum_required(VERSION 3.20)

project(GPUX
  VERSION 2.0.0
  DESCRIPTION "GPUX - Adaptive GPU Computing Framework (CUDA and HIP)"
  HOMEPAGE_URL "https://github.com/your-org/gpux"
  LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(GPUX_BACKEND "CUDA" CACHE STRING "GPU backend: CUDA (NVIDIA) or HIP (AMD ROCm)")
set_property(CACHE GPUX_BACKEND PROPERTY STRINGS CUDA HIP)
string(TOUPPER "${GPUX_BACKEND}" GPUX_BACKEND)
if(NOT GPUX_BACKEND MATCHES "^(CUDA|HIP)$")
  message(FATAL_ERROR "GPUX_BACKEND must be CUDA or HIP (got '${GPUX_BACKEND}')")
endif()
option(GPUX_WITH_CUBLAS        "Build vendor library reference comparisons (cuBLAS/CUB/cuFFT or hipBLAS/hipCUB/hipFFT)" ON)
option(GPUX_WITH_OPENMP        "Use OpenMP to parallelise CPU reference checks"      ON)
option(GPUX_BUILD_TESTS        "Build unit and GPU correctness tests"              ON)
option(GPUX_BUILD_EXAMPLES     "Build the SDK example"                             OFF)
option(GPUX_STATIC_CUDART      "Link the CUDA runtime statically (portable binary)" ON)
option(GPUX_NATIVE_ARCH        "Compile only for the GPU(s) in this machine"        OFF)
option(GPUX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors"                  OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(GPUX_BACKEND STREQUAL "HIP")
  # AMD ROCm. Kernels are the same .cu files, compiled as HIP. Default targets cover
  # CDNA 2/3 (Instinct MI200/MI300) and RDNA 2/3/4 (Radeon RX 6000/7000/9000, Radeon PRO).
  cmake_minimum_required(VERSION 3.21)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx90a;gfx942;gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201")
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(GPUX_GPU_LANG HIP)
else()
  # NVIDIA. Respect a user-chosen architecture list, otherwise pick a portable
  # fat-binary list for the installed toolkit (see cmake/GpuxCudaArch.cmake).
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(GPUX_AUTO_CUDA_ARCH ON)
  endif()
  enable_language(CUDA)
  include(cmake/GpuxCudaArch.cmake)
  gpux_select_cuda_architectures()
  # C++20 device code needs CUDA 12; older toolkits build the kernels as C++17.
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0)
    set(CMAKE_CUDA_STANDARD 20)
  else()
    set(CMAKE_CUDA_STANDARD 17)
  endif()
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  set(GPUX_GPU_LANG CUDA)
endif()

find_package(Threads REQUIRED)
if(GPUX_WITH_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
endif()

# ---------------------------------------------------------------------------
# Version header (with git revision for reproducibility records)
# ---------------------------------------------------------------------------
set(GPUX_GIT_REVISION "unknown")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  OUTPUT_VARIABLE GPUX_GIT_REVISION
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
configure_file(include/gpux/version.hpp.in
               ${CMAKE_CURRENT_BINARY_DIR}/generated/gpux/version.hpp @ONLY)

# ---------------------------------------------------------------------------
# Core library (everything except main) - also the C++ SDK for integrators
# ---------------------------------------------------------------------------
set(GPUX_CORE_SOURCES
  src/core/error.cpp
  src/core/json.cpp
  src/core/stats.cpp
  src/core/platform.cpp
  src/core/format.cpp
  src/device/device.cpp
  src/device/nvml.cpp
  src/device/probe.cu
  src/telemetry/sampler.cpp
  src/memory/pool.cpp
  src/memory/transfer.cu
  src/memory/streaming.cu
  src/kernels/matmul.cu
  src/kernels/reduction.cu
  src/kernels/transpose.cu
  src/kernels/saxpy.cu
  src/kernels/histogram.cu
  src/kernels/scan.cu
  src/kernels/gemv.cu
  src/kernels/radixsort.cu
  src/kernels/bitonicsort.cu
  src/kernels/gather_scatter.cu
  src/kernels/conv2d.cu
  src/kernels/sobel.cu
  src/kernels/jacobi.cu
  src/kernels/heat3d.cu
  src/kernels/nbody.cu
  src/kernels/spmv.cu
  src/kernels/cg.cu
  src/kernels/fft.cu
  src/kernels/integrate.cu
  src/kernels/bfs.cu
  src/kernels/pagerank.cu
  src/kernels/sssp.cu
  src/kernels/registry.cpp
  src/benchmark/runner.cpp
  src/optimizer/cost_model.cpp
  src/optimizer/autotuner.cpp
  src/optimizer/cache.cpp
  src/storage/history.cpp
  src/visualization/terminal.cpp
  src/visualization/heatmap.cpp
  src/reference/reference.cu
)

set(GPUX_GPU_SOURCES ${GPUX_CORE_SOURCES})
list(FILTER GPUX_GPU_SOURCES INCLUDE REGEX "\\.cu$")
if(GPUX_BACKEND STREQUAL "HIP")
  set_source_files_properties(${GPUX_GPU_SOURCES} PROPERTIES LANGUAGE HIP)
endif()

add_library(gpux_core STATIC ${GPUX_CORE_SOURCES})
add_library(gpux::core ALIAS gpux_core)
target_include_directories(gpux_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(GPUX_BACKEND STREQUAL "HIP")
  target_compile_definitions(gpux_core PUBLIC GPUX_BACKEND_HIP=1)
  target_link_libraries(gpux_core PUBLIC hip::host)
  if(GPUX_WITH_CUBLAS)
    find_package(hipblas QUIET)
    find_package(hipcub QUIET)
    find_package(rocthrust QUIET)
    find_package(hipfft QUIET)
    if(TARGET roc::hipblas AND TARGET hip::hipcub AND TARGET roc::rocthrust)
      target_link_libraries(gpux_core PRIVATE roc::hipblas hip::hipcub roc::rocthrust)
      target_compile_definitions(gpux_core PUBLIC GPUX_HAVE_CUBLAS=1 GPUX_HAVE_VENDOR_PRIM=1)
      message(STATUS "GPUX: hipBLAS / hipCUB / rocThrust reference enabled")
    else()
      message(STATUS "GPUX: hipBLAS/hipCUB/rocThrust not found - vendor reference disabled")
    endif()
    if(TARGET hip::hipfft)
      target_link_libraries(gpux_core PRIVATE hip::hipfft)
      target_compile_definitions(gpux_core PUBLIC GPUX_HAVE_VENDOR_FFT=1)
    endif()
  endif()
else()
  if(GPUX_STATIC_CUDART AND TARGET CUDA::cudart_static)
    target_link_libraries(gpux_core PUBLIC CUDA::cudart_static)
  else()
    target_link_libraries(gpux_core PUBLIC CUDA::cudart)
  endif()
  # CUB and Thrust ship with every CUDA toolkit.
  target_compile_definitions(gpux_core PUBLIC GPUX_HAVE_VENDOR_PRIM=1)
  if(GPUX_WITH_CUBLAS AND TARGET CUDA::cublas)
    target_link_libraries(gpux_core PRIVATE CUDA::cublas)
    target_compile_definitions(gpux_core PUBLIC GPUX_HAVE_CUBLAS=1)
    message(STATUS "GPUX: cuBLAS reference enabled")
  else()
    message(STATUS "GPUX: cuBLAS reference disabled")
  endif()
  if(GPUX_WITH_CUBLAS AND TARGET CUDA::cufft)
    target_link_libraries(gpux_core PRIVATE CUDA::cufft)
    target_compile_definitions(gpux_core PUBLIC GPUX_HAVE_VENDOR_FFT=1)
    message(STATUS "GPUX: cuFFT reference enabled")
  endif()
endif()
target_link_libraries(gpux_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# OpenMP for CPU reference checks. Host code inside .cu files is compiled by the
# host compiler through nvcc, so the flag is forwarded with -Xcompiler.
if(GPUX_WITH_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(gpux_core PUBLIC OpenMP::OpenMP_CXX)
  if(GPUX_BACKEND STREQUAL "CUDA")
    if(MSVC)
      target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>)
    else()
      target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    endif()
  else()
    target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fopenmp>)
  endif()
  message(STATUS "GPUX: OpenMP CPU reference enabled")
endif()

set_target_properties(gpux_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON)

# Warnings & platform flags
if(MSVC)
  target_compile_definitions(gpux_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  target_compile_options(gpux_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /Zc:__cplusplus /utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3,/Zc:__cplusplus,/utf-8>)
  if(GPUX_WARNINGS_AS_ERRORS)
    target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/WX>)
  endif()
else()
  target_compile_options(gpux_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
  if(GPUX_WARNINGS_AS_ERRORS)
    target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
  endif()
endif()
# -lineinfo keeps Nsight Compute / compute-sanitizer source correlation in release builds.
target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
# Large switch-heavy host code in .cu files: keep nvcc from warning about every unused branch.
target_compile_options(gpux_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=177>)

# ---------------------------------------------------------------------------
# CLI executable
# ---------------------------------------------------------------------------
add_executable(gpux
  src/main.cpp
  src/cli/args.cpp
  src/cli/app.cpp
  src/cli/cmd_system.cpp
  src/cli/cmd_monitor.cpp
  src/cli/cmd_benchmark.cpp
  src/cli/cmd_optimize.cpp
  src/cli/cmd_memory.cpp
  src/cli/cmd_visual.cpp
  src/cli/cmd_research.cpp
  src/cli/cmd_profile.cpp)
target_include_directories(gpux PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(gpux PRIVATE gpux_core)
if(MSVC)
  target_compile_options(gpux PRIVATE /W4 /permissive- /utf-8)
else()
  target_compile_options(gpux PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(GPUX_BUILD_TESTS)
  enable_testing()
  add_executable(gpux_unit_tests tests/unit_tests.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/cli/args.cpp)
  target_include_directories(gpux_unit_tests PRIVATE src tests)
  target_link_libraries(gpux_unit_tests PRIVATE gpux_core)
  add_test(NAME unit COMMAND gpux_unit_tests)

  add_executable(gpux_gpu_tests tests/gpu_tests.cpp)
  target_include_directories(gpux_gpu_tests PRIVATE src tests)
  target_link_libraries(gpux_gpu_tests PRIVATE gpux_core)
  add_test(NAME gpu_correctness COMMAND gpux_gpu_tests)
  # Exit code 77 = no CUDA device available -> test reported as skipped (CPU-only CI).
  set_tests_properties(gpu_correctness PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(GPUX_BUILD_EXAMPLES)
  add_executable(gpux_sdk_example examples/sdk_example.cpp)
  target_link_libraries(gpux_sdk_example PRIVATE gpux_core)
endif()

# ---------------------------------------------------------------------------
# Install / packaging
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS gpux RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS gpux_core ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/gpux DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.hpp")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/generated/gpux/version.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gpux)
install(FILES README.md LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR})

set(CPACK_PACKAGE_NAME "gpux")
set(CPACK_PACKAGE_VENDOR "GPUX contributors")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
if(WIN32)
  set(CPACK_GENERATOR "ZIP")
else()
  set(CPACK_GENERATOR "TGZ")
endif()
include(CPack)

if(GPUX_BACKEND STREQUAL "HIP")
  message(STATUS "GPUX ${PROJECT_VERSION} | backend HIP ${hip_VERSION} | targets: ${CMAKE_HIP_ARCHITECTURES}")
else()
  message(STATUS "GPUX ${PROJECT_VERSION} | backend CUDA ${CUDAToolkit_VERSION} | archs: ${CMAKE_CUDA_ARCHITECTURES}")
endif()
