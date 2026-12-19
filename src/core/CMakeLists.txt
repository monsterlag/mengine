add_library(mengine_core STATIC
  arena.cu
  decode_graph.cpp
  device.cu
  dtype.cpp
  host_memory.cpp
  safetensors.cpp
  sysio.cpp
  tensor.cpp
)
mengine_cuda_target(mengine_core)
mengine_internal_includes(mengine_core)
target_include_directories(mengine_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(mengine_core PUBLIC CUDA::cudart Threads::Threads mengine::json spdlog::spdlog)
