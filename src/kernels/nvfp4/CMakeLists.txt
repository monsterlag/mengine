add_library(mengine_kernels_nvfp4 STATIC
  nvfp4_embed.cu
  nvfp4_decode.cu
  nvfp4_prefill.cu
)
mengine_cuda_target(mengine_kernels_nvfp4)
mengine_internal_includes(mengine_kernels_nvfp4)
target_link_libraries(mengine_kernels_nvfp4 PUBLIC mengine_core CUDA::cuda_driver)
