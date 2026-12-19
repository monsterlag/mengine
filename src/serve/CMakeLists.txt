add_library(mengine_serve STATIC
  cli_common.cpp
  serve_options.cpp
  http_server.cpp
)
mengine_internal_includes(mengine_serve)
target_include_directories(mengine_serve PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(mengine_serve PUBLIC mengine_engine mengine::httplib mengine::json spdlog::spdlog Threads::Threads)
