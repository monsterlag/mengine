add_library(mengine_engine STATIC
  session.cpp
  speculation.cpp
  engine.cpp
)
target_include_directories(mengine_engine PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mengine_engine PUBLIC mengine_model mengine_text)
