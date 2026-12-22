include(FetchContent)

# Optional sibling reuse of Caelovista_Engine's already-fetched dependency sources
# so local builds start immediately without re-downloading. Standalone clones fall
# back to the pinned URL + SHA-256 archives below.
if(WIN32)
    set(CAELOSPH_DEFAULT_LOCAL_DEPS_ROOT "F:/Caelovista_Engine/.deps/build")
else()
    set(CAELOSPH_DEFAULT_LOCAL_DEPS_ROOT "")
endif()
set(CAELOSPH_LOCAL_DEPS_ROOT "${CAELOSPH_DEFAULT_LOCAL_DEPS_ROOT}" CACHE PATH
    "Optional existing sibling FetchContent source root (read-only)")

function(caelosph_dependency name src_folder url digest)
    set(local_src "${CAELOSPH_LOCAL_DEPS_ROOT}/${src_folder}")
    set(archive "${PROJECT_SOURCE_DIR}/.deps/downloads/${name}.tar.gz")
    if(CAELOSPH_LOCAL_DEPS_ROOT AND EXISTS "${local_src}")
        message(STATUS "CaeloSPH: reusing local source for ${name} from ${local_src}")
        FetchContent_Declare(${name} SOURCE_DIR "${local_src}" ${ARGN})
        return()
    endif()
    if(EXISTS "${archive}")
        set(url "${archive}")
    endif()
    FetchContent_Declare(${name} URL "${url}" URL_HASH "SHA256=${digest}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE ${ARGN})
endfunction()

caelosph_dependency(json "json-src"
    "https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0"
    4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(json)

caelosph_dependency(Vulkan-Headers "vulkan-headers-src"
    "https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/v1.4.341"
    8876aad926b2e72bdefddc34885472d5332e2d20aa3ed57313466f0bc982cf3f)
set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(Vulkan-Headers)

caelosph_dependency(volk "volk-src"
    "https://codeload.github.com/zeux/volk/tar.gz/d979819fd03de3a7606d6e23d6ff4968942599da"
    ff6facfca90161325a1f817c08c7edb6f892bd3bf4745449b735d7e13585ec4c)
set(VOLK_PULL_IN_VULKAN OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(volk)
target_link_libraries(volk PUBLIC Vulkan::Headers)

caelosph_dependency(SDL "sdl-src"
    "https://codeload.github.com/libsdl-org/SDL/tar.gz/829a65d769d935c4852f8159e964312c0957260a"
    48e15cf1a6928453d77afa955d1fdfbbca9169e2bc3d76d111acb9b8bb076d66)
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
set(SDL_AUDIO OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
set(SDL_JOYSTICK OFF CACHE BOOL "" FORCE)
set(SDL_HAPTIC OFF CACHE BOOL "" FORCE)
set(SDL_SENSOR OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
if(MSVC)
    set(SDL_FORCE_STATIC_VCRT ON CACHE BOOL "" FORCE)
endif()
set(SDL_REVISION "SDL-3.4.18-829a65d769d935c4852f8159e964312c0957260a" CACHE STRING "" FORCE)
FetchContent_MakeAvailable(SDL)

caelosph_dependency(imgui "imgui-src"
    "https://codeload.github.com/ocornut/imgui/tar.gz/refs/tags/v1.92.9b"
    21d8a0a565e85dce943e375db00812c2f3f0ab21f3f0f7964e364a63422d7f99)
FetchContent_MakeAvailable(imgui)

caelosph_dependency(freetype "freetype-src"
    "https://codeload.github.com/freetype/freetype/tar.gz/refs/tags/VER-2-13-3"
    bc5c898e4756d373e0d991bab053036c5eb2aa7c0d5c67e8662ddc6da40c4103)
foreach(feature IN ITEMS ZLIB BZIP2 PNG HARFBUZZ BROTLI)
    set(FT_DISABLE_${feature} ON CACHE BOOL "" FORCE)
endforeach()
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(SKIP_INSTALL_ALL ON)
FetchContent_MakeAvailable(freetype)

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/misc/freetype/imgui_freetype.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
    ${imgui_SOURCE_DIR}/misc/freetype)
target_compile_definitions(imgui PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK IMGUI_ENABLE_FREETYPE)
target_link_libraries(imgui PUBLIC SDL3::SDL3-static volk::volk freetype)

caelosph_dependency(imgui-node-editor "imgui-node-editor-src"
    "https://codeload.github.com/thedmd/imgui-node-editor/tar.gz/27bcacec350a37db43e3afb8d37223237912577c"
    293cb219c0993e0c1ba0845875ce070a92c0652c24ee29bce40d3e56a214fced)
FetchContent_MakeAvailable(imgui-node-editor)
add_library(imgui_node_editor STATIC
    ${imgui-node-editor_SOURCE_DIR}/crude_json.cpp
    ${imgui-node-editor_SOURCE_DIR}/imgui_canvas.cpp
    ${imgui-node-editor_SOURCE_DIR}/imgui_node_editor.cpp
    ${imgui-node-editor_SOURCE_DIR}/imgui_node_editor_api.cpp)
target_include_directories(imgui_node_editor SYSTEM PUBLIC ${imgui-node-editor_SOURCE_DIR})
target_link_libraries(imgui_node_editor PUBLIC imgui)

caelosph_dependency(zlib "zlib-src"
    "https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.3.2"
    b99a0b86c0ba9360ec7e78c4f1e43b1cbdf1e6936c8fa0f6835c0cd694a495a1
    SOURCE_SUBDIR caelosph-sources-only)
FetchContent_MakeAvailable(zlib)
add_library(caelosph_zlib STATIC
    ${zlib_SOURCE_DIR}/adler32.c ${zlib_SOURCE_DIR}/compress.c ${zlib_SOURCE_DIR}/crc32.c
    ${zlib_SOURCE_DIR}/deflate.c ${zlib_SOURCE_DIR}/infback.c ${zlib_SOURCE_DIR}/inffast.c
    ${zlib_SOURCE_DIR}/inflate.c ${zlib_SOURCE_DIR}/inftrees.c ${zlib_SOURCE_DIR}/trees.c
    ${zlib_SOURCE_DIR}/uncompr.c ${zlib_SOURCE_DIR}/zutil.c)
target_include_directories(caelosph_zlib SYSTEM PUBLIC ${zlib_SOURCE_DIR})
target_compile_definitions(caelosph_zlib PRIVATE _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE)

caelosph_dependency(spng "spng-src"
    "https://codeload.github.com/randy408/libspng/tar.gz/refs/tags/v0.7.4"
    47ec02be6c0a6323044600a9221b049f63e1953faf816903e7383d4dc4234487
    SOURCE_SUBDIR caelosph-sources-only)
FetchContent_MakeAvailable(spng)
add_library(caelosph_spng STATIC ${spng_SOURCE_DIR}/spng/spng.c)
target_include_directories(caelosph_spng SYSTEM PUBLIC ${spng_SOURCE_DIR}/spng)
target_compile_definitions(caelosph_spng PUBLIC SPNG_STATIC PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(caelosph_spng PUBLIC caelosph_zlib)
