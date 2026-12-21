add_library(mengine_kernels_vision STATIC
  vision.cu
)
mengine_cuda_target(mengine_kernels_vision)
mengine_internal_includes(mengine_kernels_vision)
target_link_libraries(mengine_kernels_vision PUBLIC mengine_core CUDA::cudart CUDA::cublasLt)
