cmake_minimum_required(VERSION 3.25)

project(
  vaultgate_vision
  VERSION 0.1.0
  DESCRIPTION "VaultGate vision service: acquisition, detection, embedding and liveness evidence"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VAULTGATE_BUILD_TESTS "Build the unit tests" ON)
option(VAULTGATE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
option(VAULTGATE_ENABLE_CLANG_TIDY "Run clang-tidy on the library sources" OFF)

# --- library ------------------------------------------------------------------
add_library(vaultgate_vision src/version.cpp)
add_library(vaultgate::vision ALIAS vaultgate_vision)
target_include_directories(vaultgate_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(vaultgate_vision PUBLIC cxx_std_20)
target_compile_definitions(vaultgate_vision PRIVATE VAULTGATE_VISION_VERSION="${PROJECT_VERSION}")

if(MSVC)
  target_compile_options(vaultgate_vision PRIVATE /W4 /permissive- /utf-8
                                                  $<$<BOOL:${VAULTGATE_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(
    vaultgate_vision PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
                             $<$<BOOL:${VAULTGATE_WARNINGS_AS_ERRORS}>:-Werror>)
endif()

if(VAULTGATE_ENABLE_CLANG_TIDY)
  find_program(VAULTGATE_CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)
  set_target_properties(vaultgate_vision PROPERTIES CXX_CLANG_TIDY "${VAULTGATE_CLANG_TIDY_EXE}")
endif()

# --- tests --------------------------------------------------------------------
if(VAULTGATE_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)
  add_executable(vaultgate_vision_tests tests/version_test.cpp)
  target_link_libraries(vaultgate_vision_tests PRIVATE vaultgate::vision GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(vaultgate_vision_tests DISCOVERY_MODE PRE_TEST)
endif()
