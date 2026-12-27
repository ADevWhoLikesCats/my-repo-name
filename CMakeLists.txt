cmake_minimum_required(VERSION 3.20)
project(VulkanPbrCube LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Dependencies ------------------------------------------------------------
find_package(Vulkan REQUIRED)
find_package(glfw3 3.3 REQUIRED)

# glm ships CMake config files on most distros; fall back to pkg-config.
find_package(glm QUIET)
if(NOT glm_FOUND)
    list(APPEND CMAKE_PREFIX_PATH "/usr/share/cmake/glm")
    find_package(glm QUIET)
endif()
if(NOT glm_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GLM REQUIRED IMPORTED_TARGET glm)
    add_library(glm::glm INTERFACE IMPORTED)
    set_target_properties(glm::glm PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${GLM_INCLUDE_DIRS}")
endif()

# Bullet physics (installed 3.24; headers under /usr/include/bullet).
find_package(PkgConfig REQUIRED)
pkg_check_modules(BULLET REQUIRED IMPORTED_TARGET bullet)

# --- tinygltf (header-only glTF 2.0 loader) ----------------------------------
include(FetchContent)
FetchContent_Declare(tinygltf
    URL "https://raw.githubusercontent.com/syoyo/tinygltf/v2.9.6/tiny_gltf.h"
    URL_HASH SHA256=770167ec1f4cd7e74535cfcd5e28ad341c8692120eaf73e6ad2691aab6494364
    DOWNLOAD_NO_EXTRACT TRUE
)
FetchContent_Declare(tinygltf_json
    URL "https://raw.githubusercontent.com/syoyo/tinygltf/v2.9.6/json.hpp"
    URL_HASH SHA256=c9ac7589260f36ea7016d4d51a6c95809803298c7caec9f55830a0214c5f9140
    DOWNLOAD_NO_EXTRACT TRUE
)
FetchContent_MakeAvailable(tinygltf tinygltf_json)
find_path(STB_IMAGE_INCLUDE_DIR NAMES stb_image.h PATH_SUFFIXES stb REQUIRED)
add_library(tinygltf INTERFACE)
target_include_directories(tinygltf INTERFACE
    "${tinygltf_SOURCE_DIR}"
    "${tinygltf_json_SOURCE_DIR}"
    "${STB_IMAGE_INCLUDE_DIR}"
)

# --- Shader compilation (GLSL -> SPIR-V via glslc) ---------------------------
find_program(GLSLC NAMES glslc REQUIRED)

set(SHADER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_BINARY_DIR}")

set(SHADER_SOURCES
    "${SHADER_SOURCE_DIR}/gbuffer.vert"
    "${SHADER_SOURCE_DIR}/gbuffer.frag"
    "${SHADER_SOURCE_DIR}/hzb.comp"
    "${SHADER_SOURCE_DIR}/gtao.comp"
    "${SHADER_SOURCE_DIR}/contact_shadows.comp"
    "${SHADER_SOURCE_DIR}/pbr_direct.comp"
    "${SHADER_SOURCE_DIR}/ssr.comp"
    "${SHADER_SOURCE_DIR}/ssgi.comp"
    "${SHADER_SOURCE_DIR}/raytrace.comp"
    "${SHADER_SOURCE_DIR}/obb.comp"
    "${SHADER_SOURCE_DIR}/fullscreen.vert"
    "${SHADER_SOURCE_DIR}/display.frag"
)
set(SHADER_BINARIES)
foreach(SHADER IN LISTS SHADER_SOURCES)
    get_filename_component(SHADER_NAME "${SHADER}" NAME)
    set(SPV "${SHADER_BINARY_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SPV}"
        COMMAND "${GLSLC}" "${SHADER}" -o "${SPV}"
        DEPENDS "${SHADER}"
        COMMENT "Compiling shader ${SHADER_NAME}"
        VERBATIM
    )
    list(APPEND SHADER_BINARIES "${SPV}")
endforeach()
add_custom_target(shaders ALL DEPENDS ${SHADER_BINARIES})

# --- Platform abstraction library (window, input, Vulkan surface) -----------
add_library(vkplatform STATIC
    src/platform/glfw_platform.cpp
)
target_include_directories(vkplatform PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(vkplatform PUBLIC Vulkan::Vulkan glfw)
if(MSVC)
    target_compile_options(vkplatform PRIVATE /W4)
else()
    target_compile_options(vkplatform PRIVATE -Wall -Wextra -Wpedantic)
endif()

# --- Application -------------------------------------------------------------
option(VKENGINE_ENABLE_VALIDATION "Enable VK_LAYER_KHRONOS_validation" OFF)

add_executable(vulkan_pbr_cube
    src/main.cpp
    src/gltf_loader.cpp
    ${SHADER_BINARIES}
)
add_dependencies(vulkan_pbr_cube shaders)

target_link_libraries(vulkan_pbr_cube PRIVATE
    vkplatform
    Vulkan::Vulkan
    glm::glm
    tinygltf
    PkgConfig::BULLET
)

target_compile_definitions(vulkan_pbr_cube PRIVATE
    SHADER_BINARY_DIR="${SHADER_BINARY_DIR}"
    ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
    $<$<BOOL:${VKENGINE_ENABLE_VALIDATION}>:VKENGINE_ENABLE_VALIDATION>
)

if(MSVC)
    target_compile_options(vulkan_pbr_cube PRIVATE /W4)
else()
    target_compile_options(vulkan_pbr_cube PRIVATE -Wall -Wextra -Wpedantic)
endif()

# --- Editor bridge shared library (C ABI used by the Rust/GPUI editor) -------
add_library(vkengine_bridge SHARED
    src/main.cpp
    src/gltf_loader.cpp
    ${SHADER_BINARIES}
)
add_dependencies(vkengine_bridge shaders)
target_link_libraries(vkengine_bridge PRIVATE
    vkplatform
    Vulkan::Vulkan
    glm::glm
    tinygltf
    PkgConfig::BULLET
)
target_compile_definitions(vkengine_bridge PRIVATE
    VKENGINE_NO_MAIN
    SHADER_BINARY_DIR="${SHADER_BINARY_DIR}"
    ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
    $<$<BOOL:${VKENGINE_ENABLE_VALIDATION}>:VKENGINE_ENABLE_VALIDATION>
)
if(MSVC)
    target_compile_options(vkengine_bridge PRIVATE /W4)
else()
    target_compile_options(vkengine_bridge PRIVATE -Wall -Wextra -Wpedantic)
endif()
