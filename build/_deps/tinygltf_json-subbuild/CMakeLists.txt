# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file LICENSE.rst or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION 4.2.3)

# Reject any attempt to use a toolchain file. We must not use one because
# we could be downloading it here. If the CMAKE_TOOLCHAIN_FILE environment
# variable is set, the cache variable will have been initialized from it.
unset(CMAKE_TOOLCHAIN_FILE CACHE)
unset(ENV{CMAKE_TOOLCHAIN_FILE})

# We name the project and the target for the ExternalProject_Add() call
# to something that will highlight to the user what we are working on if
# something goes wrong and an error message is produced.

project(tinygltf_json-populate NONE)



include(ExternalProject)
ExternalProject_Add(tinygltf_json-populate
                     "UPDATE_DISCONNECTED" "False" "EXTERNALPROJECT_INTERNAL_ARGUMENT_SEPARATOR" "URL" "https://raw.githubusercontent.com/syoyo/tinygltf/v2.9.6/json.hpp" "URL_HASH" "SHA256=c9ac7589260f36ea7016d4d51a6c95809803298c7caec9f55830a0214c5f9140" DOWNLOAD_NO_EXTRACT YES
                    SOURCE_DIR          "/home/hrishikesh/vkengine/build/_deps/tinygltf_json-src"
                    BINARY_DIR          "/home/hrishikesh/vkengine/build/_deps/tinygltf_json-build"
                    CONFIGURE_COMMAND   ""
                    BUILD_COMMAND       ""
                    INSTALL_COMMAND     ""
                    TEST_COMMAND        ""
                    USES_TERMINAL_DOWNLOAD  YES
                    USES_TERMINAL_UPDATE    YES
                    USES_TERMINAL_PATCH     YES
)


ExternalProject_Get_Property(tinygltf_json-populate DOWNLOADED_FILE)
get_filename_component(dlFileName "${DOWNLOADED_FILE}" NAME)

ExternalProject_Add_Step(tinygltf_json-populate copyfile
  COMMAND    "/usr/bin/cmake" -E copy_if_different
             "<DOWNLOADED_FILE>" "/home/hrishikesh/vkengine/build/_deps/tinygltf_json-src"
  DEPENDEES  patch
  DEPENDERS  configure
  BYPRODUCTS "/home/hrishikesh/vkengine/build/_deps/tinygltf_json-src/${dlFileName}"
  COMMENT    "Copying file to SOURCE_DIR"
)

