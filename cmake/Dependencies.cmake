# Derived from qwengine / cinference (Apache-2.0). See NOTICE.
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:C,CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:C,CXX>:/permissive->
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler=/Zc:preprocessor,/Zc:__cplusplus,/utf-8,/EHsc,/bigobj>")
endif()

# Repository-pinned dependencies. No configure-time downloads.
add_library(mengine::json INTERFACE IMPORTED GLOBAL)
target_include_directories(mengine::json INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

add_library(mengine::httplib INTERFACE IMPORTED GLOBAL)
target_include_directories(mengine::httplib INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
add_subdirectory(third_party/spdlog EXCLUDE_FROM_ALL)

function(mengine_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
endfunction()

function(mengine_cuda_target target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
endfunction()

if(MSVC)
  set(MENGINE_ORACLE_FLAGS /fp:precise)
else()
  set(MENGINE_ORACLE_FLAGS -fno-fast-math -ffp-contract=off)
endif()
