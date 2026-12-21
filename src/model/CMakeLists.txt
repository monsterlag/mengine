add_library(mengine_model STATIC
  config.cpp
  weights.cpp
  dflash_weights.cpp
  vision_encoder.cpp
  state.cpp
  workspace.cpp
  forward.cpp
  step_kernels.cu
  runtime.cpp
  step_graph.cpp
)
mengine_cuda_target(mengine_model)
target_include_directories(mengine_model PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mengine_model PUBLIC mengine_core mengine_kernels)
