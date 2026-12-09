# Selects a CUDA architecture list appropriate for the installed toolkit when the
# user did not pass -DCMAKE_CUDA_ARCHITECTURES. Each entry builds native SASS
# ("-real"); the newest also embeds PTX ("-virtual") so future GPUs can JIT it.
#
# Legacy GPUs: Kepler (sm_35/37) requires CUDA 11.x; Maxwell/Pascal/Volta were
# removed in CUDA 13. Build with an older toolkit and set the list explicitly,
# e.g. -DCMAKE_CUDA_ARCHITECTURES=35 using CUDA 11.8.
function(gpux_select_cuda_architectures)
  if(GPUX_NATIVE_ARCH)
    if(CMAKE_VERSION VERSION_LESS 3.24)
      message(FATAL_ERROR "GPUX_NATIVE_ARCH requires CMake >= 3.24")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES native PARENT_SCOPE)
    return()
  endif()
  if(NOT GPUX_AUTO_CUDA_ARCH)
    return()
  endif()
  set(v ${CMAKE_CUDA_COMPILER_VERSION})
  if(v VERSION_GREATER_EQUAL 13.0)
    set(archs 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
  elseif(v VERSION_GREATER_EQUAL 12.8)
    set(archs 61-real 70-real 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
  elseif(v VERSION_GREATER_EQUAL 11.8)
    set(archs 52-real 61-real 70-real 75-real 80-real 86-real 89-real 90-real 90-virtual)
  elseif(v VERSION_GREATER_EQUAL 11.1)
    set(archs 52-real 61-real 70-real 75-real 80-real 86-real 86-virtual)
  else()
    set(archs 35-real 52-real 61-real 70-real 75-real 75-virtual)
  endif()
  set(CMAKE_CUDA_ARCHITECTURES ${archs} PARENT_SCOPE)
endfunction()
