add_library(mengine_kernels_head STATIC
  argmax.cu
  sampling.cu
  speculative_round.cu
)
mengine_cuda_target(mengine_kernels_head)
mengine_internal_includes(mengine_kernels_head)
target_link_libraries(mengine_kernels_head PUBLIC mengine_core)
