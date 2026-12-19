# Derived from qwengine / cinference (Apache-2.0). See NOTICE.
cmake_minimum_required(VERSION 3.28)

# Validate CMAKE_CUDA_ARCHITECTURES before CUDA compiler detection.
# Supported targets: Ampere (80, 86 / RTX 3090), Ada (89 / RTX 4090), Hopper (90),
# Blackwell (100, 100a, 120, 120a / RTX 5090, 121, 121a / DGX Spark GB10), optional -real/-virtual
# suffixes, or semicolon-separated multi-arch lists (e.g. "86;89;120a").
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(_me_default_arch 120a)
  find_program(_me_nvidia_smi nvidia-smi)
  if(_me_nvidia_smi)
    execute_process(
      COMMAND "${_me_nvidia_smi}" --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _me_gpu_cap
      RESULT_VARIABLE _me_smi_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_me_smi_rc EQUAL 0)
      string(REGEX REPLACE "\n.*" "" _me_gpu_cap "${_me_gpu_cap}")
      string(STRIP "${_me_gpu_cap}" _me_gpu_cap)
      if(_me_gpu_cap STREQUAL "12.1")
        set(_me_default_arch 121a)
      elseif(_me_gpu_cap STREQUAL "12.0")
        set(_me_default_arch 120a)
      elseif(_me_gpu_cap STREQUAL "9.0")
        set(_me_default_arch 90)
      elseif(_me_gpu_cap STREQUAL "8.9")
        set(_me_default_arch 89)
      elseif(_me_gpu_cap STREQUAL "8.6")
        set(_me_default_arch 86)
      elseif(_me_gpu_cap STREQUAL "8.0")
        set(_me_default_arch 80)
      endif()
    endif()
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${_me_default_arch}" CACHE STRING "CUDA architectures to build")
endif()

set(_me_enable_sm90 0)
set(_me_has_pre_sm90 0)
set(_me_enable_fp8_mma 0)
set(_me_enable_nvfp4_mma 0)
foreach(_me_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _me_arch MATCHES "^(80|86|89|90|90a|100|100a|120|120a|121|121a)(-(real|virtual))?$")
    message(FATAL_ERROR
      "Unsupported CMAKE_CUDA_ARCHITECTURES entry '${_me_arch}' in '${CMAKE_CUDA_ARCHITECTURES}'. "
      "Supported architectures: 80, 86, 89, 90, 90a, 100, 100a, 120, 120a, 121, 121a (with optional -real/-virtual).")
  endif()
  string(REGEX REPLACE "^([0-9]+).*$" "\\1" _me_arch_num "${_me_arch}")
  if(_me_arch_num GREATER_EQUAL 90)
    set(_me_enable_sm90 1)
  else()
    set(_me_has_pre_sm90 1)
  endif()
  if(_me_arch_num GREATER_EQUAL 89)
    set(_me_enable_fp8_mma 1)
  endif()
  if(_me_arch_num GREATER_EQUAL 100)
    set(_me_enable_nvfp4_mma 1)
  endif()
endforeach()

project(mengine LANGUAGES C CXX CUDA)

add_compile_definitions(
  MENGINE_ENABLE_SM90_FEATURES=${_me_enable_sm90}
  MENGINE_HAS_PRE_SM90=${_me_has_pre_sm90}
  MENGINE_ENABLE_FP8_MMA=${_me_enable_fp8_mma}
  MENGINE_ENABLE_NVFP4_MMA=${_me_enable_nvfp4_mma}
)

option(MENGINE_BUILD_TESTS "Build mengine tests" OFF)
option(MENGINE_BUILD_BENCH "Build mengine-bench" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS mengine_link=1)
  set(CMAKE_JOB_POOL_LINK mengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)
if(MENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
