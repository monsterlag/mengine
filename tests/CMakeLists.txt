add_executable(test_kernels test_kernels.cu)
target_link_libraries(test_kernels PRIVATE mengine_kernels mengine_core)
target_include_directories(test_kernels PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
set_target_properties(test_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
add_test(NAME test_kernels COMMAND test_kernels)

add_executable(test_model_smoke test_model_smoke.cpp)
target_link_libraries(test_model_smoke PRIVATE mengine_model)
target_include_directories(test_model_smoke PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)

add_executable(test_text test_text.cpp)
target_link_libraries(test_text PRIVATE mengine_text mengine_core)
target_include_directories(test_text PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_text COMMAND test_text)

add_executable(test_vision test_vision.cpp)
target_link_libraries(test_vision PRIVATE mengine_model mengine_text mengine_core)
target_include_directories(test_vision PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_vision COMMAND test_vision)

add_executable(test_session test_session.cpp)
target_link_libraries(test_session PRIVATE mengine_engine)
target_include_directories(test_session PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_session COMMAND test_session)
