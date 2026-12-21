#pragma once
// Windows shim: upstream's vision code (src/text/image_processor.cpp) includes
// <dlfcn.h> and dlopens "libwebp.so.7"/"libwebp.so". MSVC has no dlfcn.h, so
// this maps the three entry points to the Win32 loader. The .so names never
// resolve on Windows, so WebP input decoding degrades to "unsupported"
// instead of failing the build. Placed in the src/ include root so it is
// found before any system headers; nothing else in the tree includes dlfcn.h.
#ifdef _WIN32
#include <windows.h>
#define RTLD_LAZY 0x00001
#define RTLD_LOCAL 0x00002
#define RTLD_NOW 0x00004
inline void* dlopen(const char* path, int) { return LoadLibraryA(path); }
inline void* dlsym(void* handle, const char* name) { return GetProcAddress((HMODULE)handle, name); }
inline int dlclose(void* handle) { return FreeLibrary((HMODULE)handle) ? 0 : -1; }
#endif