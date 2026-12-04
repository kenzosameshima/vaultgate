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
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs videoio photo calib3d dnn
                                                  objdetect)
find_package(yaml-cpp CONFIG REQUIRED)
find_path(PICOSHA2_INCLUDE_DIRS "picosha2.h" REQUIRED)

add_library(vaultgate_vision src/version.cpp src/geometry.cpp src/models.cpp
                                    src/preprocessing.cpp src/acquisition.cpp src/face_pipeline.cpp
                                    src/config.cpp)
add_library(vaultgate::vision ALIAS vaultgate_vision)
target_include_directories(vaultgate_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(vaultgate_vision PUBLIC cxx_std_20)
target_compile_definitions(vaultgate_vision PRIVATE VAULTGATE_VISION_VERSION="${PROJECT_VERSION}")
# picosha2 is a header-only port with no imported target; SYSTEM keeps our strict
# warnings (and -Werror) away from its headers, as imported targets already get.
target_include_directories(vaultgate_vision SYSTEM PRIVATE ${PICOSHA2_INCLUDE_DIRS})
target_link_libraries(
  vaultgate_vision PUBLIC opencv_core opencv_imgproc opencv_imgcodecs opencv_videoio opencv_photo
                          opencv_calib3d opencv_dnn opencv_objdetect)
target_link_libraries(vaultgate_vision PRIVATE yaml-cpp::yaml-cpp)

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
  find_package(nlohmann_json CONFIG REQUIRED)
  add_executable(vaultgate_vision_tests tests/version_test.cpp tests/pipeline_test.cpp
                                        tests/preprocessing_test.cpp tests/acquisition_test.cpp
                                        tests/face_pipeline_test.cpp tests/config_test.cpp)
  target_link_libraries(vaultgate_vision_tests PRIVATE vaultgate::vision GTest::gtest_main
                                                       nlohmann_json::nlohmann_json)
  # The tests read the shared vectors and the pinned models from the repository.
  get_filename_component(VAULTGATE_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
  target_compile_definitions(vaultgate_vision_tests PRIVATE VAULTGATE_REPO_ROOT="${VAULTGATE_REPO_ROOT}")
  include(GoogleTest)
  gtest_discover_tests(vaultgate_vision_tests DISCOVERY_MODE PRE_TEST)
endif()
