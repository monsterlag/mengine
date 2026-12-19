# Executables for mengine (CLI, OpenAI+Anthropic HTTP server, benchmark, micro-profiler).

add_executable(mengine cli/main.cpp)
mengine_internal_includes(mengine)
target_link_libraries(mengine PRIVATE mengine_serve)

add_executable(mengine-serve serve/main.cpp)
mengine_internal_includes(mengine-serve)
target_link_libraries(mengine-serve PRIVATE mengine_serve)

if(MENGINE_BUILD_BENCH)
  add_executable(mengine-bench bench/main.cpp)
  mengine_internal_includes(mengine-bench)
  target_link_libraries(mengine-bench PRIVATE mengine_serve CUDA::cudart)
endif()

add_executable(mengine-profile profile/main.cpp)
mengine_internal_includes(mengine-profile)
target_link_libraries(mengine-profile PRIVATE mengine_serve mengine_model CUDA::cudart)

add_executable(mengine-ablate ablate/main.cpp ablate/ablate_kernels.cu)
mengine_internal_includes(mengine-ablate)
mengine_cuda_target(mengine-ablate)
target_link_libraries(mengine-ablate PRIVATE mengine_serve mengine_model mengine_text CUDA::cudart CUDA::cublas)
