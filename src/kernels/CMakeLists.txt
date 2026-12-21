add_subdirectory(nvfp4)
add_subdirectory(norm)
add_subdirectory(attention)
add_subdirectory(head)
add_subdirectory(dflash)
add_subdirectory(vision)

add_library(mengine_kernels INTERFACE)
target_link_libraries(mengine_kernels INTERFACE
  mengine_kernels_nvfp4
  mengine_kernels_norm
  mengine_kernels_attention
  mengine_kernels_head
  mengine_kernels_dflash
  mengine_kernels_vision
)
