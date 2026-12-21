add_library(mengine_unicode STATIC
  unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
mengine_internal_includes(mengine_unicode)
target_compile_definitions(mengine_unicode PUBLIC UTF8PROC_STATIC)

mengine_internal_includes(ninfer_jinja)
target_link_libraries(ninfer_jinja PRIVATE mengine_unicode mengine::json)

add_library(mengine_text STATIC
  jinja.cpp
  tokenizer.cpp
  chat_template.cpp
  tool_call_parser.cpp
  output_session.cpp
  prompt_lookup.cpp
  image_processor.cpp
  frontend.cpp
)
mengine_internal_includes(mengine_text)
target_include_directories(mengine_text PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(mengine_text PUBLIC mengine_unicode ninfer_jinja mengine::json ${CMAKE_DL_LIBS})
