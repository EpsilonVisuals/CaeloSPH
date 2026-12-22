cmake_minimum_required(VERSION 3.25)
project(CaeloSPH VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/MP>)
endif()

include(CTest)
option(CAELOSPH_BUILD_APP "Build the SDL/Vulkan desktop application" ON)

# Pure C++20 scientific core (zero Vulkan/SDL/UI dependencies).
add_library(sph_core STATIC
    sph_core/src/initial_conditions.cpp
    sph_core/src/cpu_reference.cpp
    sph_core/src/cpu_sph_solver.cpp)
target_include_directories(sph_core PUBLIC sph_core/include)
target_compile_features(sph_core PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(sph_core PUBLIC Threads::Threads)

add_executable(CaeloSPH_CPU cli/cpu_sph_main.cpp)
target_link_libraries(CaeloSPH_CPU PRIVATE sph_core)
if(MSVC)
    target_compile_options(sph_core PRIVATE /W4 /WX /utf-8 /permissive-)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        target_compile_options(sph_core PRIVATE /arch:AVX2)
    endif()
else()
    target_compile_options(sph_core PRIVATE -Wall -Wextra -Wpedantic)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        target_compile_options(sph_core PRIVATE -mavx2 -mfma)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(sph_core_tests tests/sph_core_tests.cpp)
    target_link_libraries(sph_core_tests PRIVATE sph_core)
    if(MSVC)
        target_compile_options(sph_core_tests PRIVATE /W4 /WX /utf-8 /permissive-)
    endif()
    add_test(NAME sph_core_tests COMMAND sph_core_tests)
    add_executable(cpu_sph_tests tests/cpu_sph_tests.cpp)
    target_link_libraries(cpu_sph_tests PRIVATE sph_core)
    add_test(NAME cpu_sph_tests COMMAND cpu_sph_tests)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(fatal_error_posix_tests
            tests/fatal_error_posix_tests.cpp src/platform/fatal_error_posix.cpp)
        target_include_directories(fatal_error_posix_tests PRIVATE src)
        add_test(NAME fatal_error_posix_tests
            COMMAND fatal_error_posix_tests "${PROJECT_BINARY_DIR}/diagnostics-test")
    endif()
endif()

if(NOT CAELOSPH_BUILD_APP)
    return()
endif()

set(FETCHCONTENT_BASE_DIR "${PROJECT_SOURCE_DIR}/.deps/build" CACHE PATH "Dependency workspace")
include(cmake/Dependencies.cmake)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(CAELOSPH_GLSLC NAMES glslc REQUIRED)

set(CAELOSPH_SPIRV)
function(caelosph_add_shader list_var source output_name)
    set(output "${PROJECT_BINARY_DIR}/generated/${output_name}")
    set(depfile "${output}.d")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${PROJECT_BINARY_DIR}/generated"
        COMMAND "${CAELOSPH_GLSLC}" --target-env=vulkan1.3 -O ${ARGN}
            -MD -MF "${depfile}" "${PROJECT_SOURCE_DIR}/shaders/${source}" -o "${output}"
        DEPENDS "${PROJECT_SOURCE_DIR}/shaders/${source}"
        DEPFILE "${depfile}"
        VERBATIM)
    set(updated "${${list_var}}")
    list(APPEND updated "${output}")
    set(${list_var} "${updated}" PARENT_SCOPE)
endfunction()

# Render shaders
caelosph_add_shader(CAELOSPH_SPIRV "render/skybox.vert"       "skybox.vert.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/skybox.frag"       "skybox.frag.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_depth.vert"   "surf_depth.vert.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_depth.frag"   "surf_depth.frag.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_splat.vert"   "surf_splat.vert.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_splat.frag"   "surf_splat.frag.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_bilateral.comp" "surf_bilateral.comp.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_resolve.vert" "surf_resolve.vert.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/surf_resolve.frag" "surf_resolve.frag.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/particles.vert"      "particles.vert.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/particles.frag"      "particles.frag.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/bh_voxel_splat.comp"   "bh_voxel_splat.comp.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/bh_voxel_resolve.comp" "bh_voxel_resolve.comp.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/blackhole_kerr.frag"   "blackhole_kerr.frag.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/grid.vert"           "grid.vert.spv")
caelosph_add_shader(CAELOSPH_SPIRV "render/grid.frag"         "grid.frag.spv")

# Phase 1 GPU Compute solver shaders (LBVH + Barnes-Hut + SPH + KDK)
foreach(sim_shader IN ITEMS
        kdk_drift.comp
        bounds_reduce.comp
        morton_code.comp
        radix_hist.comp
        radix_scan.comp
        radix_scatter.comp
        reorder_particles.comp
        lbvh_build.comp
        lbvh_multipole.comp
        gravity_bh.comp
        sph_density.comp
        sph_forces.comp
        kdk_kick_stats.comp)
    caelosph_add_shader(CAELOSPH_SPIRV "sim/${sim_shader}" "${sim_shader}.spv")
endforeach()

set(CAELOSPH_SHADER_HEADER "${PROJECT_BINARY_DIR}/generated/scene_spirv.hpp")
set(CAELOSPH_SHADER_SOURCE "${PROJECT_BINARY_DIR}/generated/scene_spirv.cpp")
if(MSVC)
    set_source_files_properties("${CAELOSPH_SHADER_SOURCE}" PROPERTIES COMPILE_OPTIONS "/Od")
endif()
add_custom_command(OUTPUT "${CAELOSPH_SHADER_HEADER}" "${CAELOSPH_SHADER_SOURCE}"
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/embed_spirv.py"
        --split "${CAELOSPH_SHADER_SOURCE}" "${CAELOSPH_SHADER_HEADER}" ${CAELOSPH_SPIRV}
    DEPENDS ${CAELOSPH_SPIRV} "${PROJECT_SOURCE_DIR}/tools/embed_spirv.py"
    VERBATIM)

set(CAELOSPH_LOGO_HEADER "${PROJECT_BINARY_DIR}/generated/embedded_logo.hpp")
set(CAELOSPH_LOGO_SOURCE "${PROJECT_BINARY_DIR}/generated/embedded_logo.cpp")
if(MSVC)
    set_source_files_properties("${CAELOSPH_LOGO_SOURCE}" PROPERTIES COMPILE_OPTIONS "/Od")
endif()
add_custom_command(OUTPUT "${CAELOSPH_LOGO_HEADER}" "${CAELOSPH_LOGO_SOURCE}"
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/embed_logo.py"
        "${CAELOSPH_LOGO_HEADER}" "${CAELOSPH_LOGO_SOURCE}"
        logo_64 "${PROJECT_SOURCE_DIR}/assets/CaeloSPH_64.png"
        logo_256 "${PROJECT_SOURCE_DIR}/assets/CaeloSPH_256.png"
    DEPENDS
        "${PROJECT_SOURCE_DIR}/tools/embed_logo.py"
        "${PROJECT_SOURCE_DIR}/assets/CaeloSPH_64.png"
        "${PROJECT_SOURCE_DIR}/assets/CaeloSPH_256.png"
    VERBATIM)

add_custom_target(caelosph_generated DEPENDS
    "${CAELOSPH_SHADER_HEADER}" "${CAELOSPH_SHADER_SOURCE}"
    "${CAELOSPH_LOGO_HEADER}" "${CAELOSPH_LOGO_SOURCE}")

set(CAELOSPH_EXE_SOURCES
    src/main.cpp
    src/render/gpu_allocator.cpp
    src/render/descriptor_pools.cpp
    src/render/vulkan_context.cpp
    src/render/particle_preview.cpp
    src/gpu/sph_solver.cpp
    src/app/controls.cpp
    src/app/i18n.cpp
    src/app/ui.cpp
    "${CAELOSPH_SHADER_SOURCE}"
    "${CAELOSPH_LOGO_SOURCE}")
if(WIN32)
    list(APPEND CAELOSPH_EXE_SOURCES assets/app.rc src/platform/fatal_error.cpp)
else()
    list(APPEND CAELOSPH_EXE_SOURCES src/platform/fatal_error_posix.cpp)
endif()

add_executable(CaeloSPH WIN32 ${CAELOSPH_EXE_SOURCES})
add_dependencies(CaeloSPH caelosph_generated)
target_include_directories(CaeloSPH PRIVATE src "${PROJECT_BINARY_DIR}/generated")
target_link_libraries(CaeloSPH PRIVATE
    sph_core
    SDL3::SDL3-static
    volk::volk
    imgui
    imgui_node_editor
    nlohmann_json::nlohmann_json
    caelosph_spng)
target_compile_definitions(CaeloSPH PRIVATE CAELOSPH_VERSION_STRING="${PROJECT_VERSION}")
if(WIN32)
    target_compile_definitions(CaeloSPH PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    target_compile_options(CaeloSPH PRIVATE /W4 /WX /utf-8 /permissive-)
endif()

add_custom_command(TARGET CaeloSPH POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:CaeloSPH>/assets"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/starmap_2020_2k.png" "$<TARGET_FILE_DIR:CaeloSPH>/assets/starmap_2020_2k.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/NOTICE_STARMAP.txt"  "$<TARGET_FILE_DIR:CaeloSPH>/assets/NOTICE_STARMAP.txt"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/earth_2k.png"        "$<TARGET_FILE_DIR:CaeloSPH>/assets/earth_2k.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/mercury_2k.png"      "$<TARGET_FILE_DIR:CaeloSPH>/assets/mercury_2k.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/mars_2k.png"         "$<TARGET_FILE_DIR:CaeloSPH>/assets/mars_2k.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/moon_2k.png"         "$<TARGET_FILE_DIR:CaeloSPH>/assets/moon_2k.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/jupiter_2k.png"      "$<TARGET_FILE_DIR:CaeloSPH>/assets/jupiter_2k.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/NOTICE_PLANETS.txt"  "$<TARGET_FILE_DIR:CaeloSPH>/assets/NOTICE_PLANETS.txt"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/NOTICE_BLACKHOLE.txt" "$<TARGET_FILE_DIR:CaeloSPH>/assets/NOTICE_BLACKHOLE.txt"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:CaeloSPH>/assets/fonts"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/fonts/Montserrat-Medium.ttf"    "$<TARGET_FILE_DIR:CaeloSPH>/assets/fonts/Montserrat-Medium.ttf"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/fonts/JetBrainsMono-Medium.ttf" "$<TARGET_FILE_DIR:CaeloSPH>/assets/fonts/JetBrainsMono-Medium.ttf"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/fonts/NotoSansSC-Medium.ttf"    "$<TARGET_FILE_DIR:CaeloSPH>/assets/fonts/NotoSansSC-Medium.ttf"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/assets/fonts/NOTICE_FONTS.txt"         "$<TARGET_FILE_DIR:CaeloSPH>/assets/fonts/NOTICE_FONTS.txt"
    VERBATIM)
