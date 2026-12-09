cmake_minimum_required(VERSION 3.20)

project(GPUX
  VERSION 0.5.0
  DESCRIPTION "GPUX - Adaptive GPU Performance Extension Framework"
  HOMEPAGE_URL "https://github.com/your-org/gpux"
  LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(GPUX_WITH_CUBLAS        "Build cuBLAS/CUB reference comparisons"            ON)
option(GPUX_BUILD_TESTS        "Build unit and GPU correctness tests"              ON)
option(GPUX_BUILD_EXAMPLES     "Build the SDK example"                             OFF)
option(GPUX_STATIC_CUDART      "Link the CUDA runtime statically (portable binary)" ON)
option(GPUX_NATIVE_ARCH        "Compile only for the GPU(s) in this machine"        OFF)
option(GPUX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors"                  OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# CUDA architectures: respect user choice, otherwise pick a portable fat-binary
# list that matches the installed toolkit (see cmake/GpuxCudaArch.cmake).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(GPUX_AUTO_CUDA_ARCH ON)
endif()
enable_language(CUDA)
include(cmake/GpuxCudaArch.cmake)
gpux_select_cuda_architectures()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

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

add_library(gpux_core STATIC ${GPUX_CORE_SOURCES})
add_library(gpux::core ALIAS gpux_core)
target_include_directories(gpux_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(GPUX_STATIC_CUDART AND TARGET CUDA::cudart_static)
  target_link_libraries(gpux_core PUBLIC CUDA::cudart_static)
else()
  target_link_libraries(gpux_core PUBLIC CUDA::cudart)
endif()
target_link_libraries(gpux_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(GPUX_WITH_CUBLAS AND TARGET CUDA::cublas)
  target_link_libraries(gpux_core PRIVATE CUDA::cublas)
  target_compile_definitions(gpux_core PUBLIC GPUX_HAVE_CUBLAS=1)
  message(STATUS "GPUX: cuBLAS reference enabled")
else()
  message(STATUS "GPUX: cuBLAS reference disabled")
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
  src/cli/cmd_research.cpp)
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

message(STATUS "GPUX ${PROJECT_VERSION} | CUDA ${CUDAToolkit_VERSION} | archs: ${CMAKE_CUDA_ARCHITECTURES}")
