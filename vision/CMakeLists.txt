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
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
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

# Strict warnings, and clang-tidy when enabled, for the project's own targets only.
function(vaultgate_strict target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8
                                             $<$<BOOL:${VAULTGATE_WARNINGS_AS_ERRORS}>:/WX>)
  else()
    target_compile_options(
      ${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
                        $<$<BOOL:${VAULTGATE_WARNINGS_AS_ERRORS}>:-Werror>)
  endif()
  if(VAULTGATE_ENABLE_CLANG_TIDY)
    set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${VAULTGATE_CLANG_TIDY_EXE}")
  endif()
endfunction()

if(VAULTGATE_ENABLE_CLANG_TIDY)
  find_program(VAULTGATE_CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)
endif()
vaultgate_strict(vaultgate_vision)

# --- contract -----------------------------------------------------------------
# C++ bindings of proto/, generated at build time (never committed). Generated code is
# compiled without the strict warnings and its headers are SYSTEM includes.
get_filename_component(VAULTGATE_PROTO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../proto" ABSOLUTE)
set(VAULTGATE_PROTO_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${VAULTGATE_PROTO_OUT}")
add_library(vaultgate_proto STATIC "${VAULTGATE_PROTO_ROOT}/vaultgate/v1/evidence.proto"
                                   "${VAULTGATE_PROTO_ROOT}/vaultgate/v1/vision_service.proto")
target_include_directories(vaultgate_proto SYSTEM PUBLIC "${VAULTGATE_PROTO_OUT}")
target_link_libraries(vaultgate_proto PUBLIC protobuf::libprotobuf gRPC::grpc++)
protobuf_generate(TARGET vaultgate_proto LANGUAGE cpp IMPORT_DIRS "${VAULTGATE_PROTO_ROOT}"
                  PROTOC_OUT_DIR "${VAULTGATE_PROTO_OUT}")
protobuf_generate(
  TARGET vaultgate_proto
  LANGUAGE grpc
  GENERATE_EXTENSIONS .grpc.pb.h .grpc.pb.cc
  PLUGIN "protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>"
  IMPORT_DIRS "${VAULTGATE_PROTO_ROOT}"
  PROTOC_OUT_DIR "${VAULTGATE_PROTO_OUT}")

# gRPC 1.81 marks IdentityKeyCertPair deprecated, and MSVC reports its destructor from
# inside <xmemory>, outside any external header: silence C4996 for gRPC consumers only.
if(MSVC)
  target_compile_options(vaultgate_proto INTERFACE /wd4996)
endif()

# --- service ------------------------------------------------------------------
find_package(nlohmann_json CONFIG REQUIRED)
add_library(vaultgate_vision_service src/service.cpp src/evidence.cpp src/challenge.cpp)
target_link_libraries(vaultgate_vision_service PUBLIC vaultgate::vision vaultgate_proto
                                               PRIVATE nlohmann_json::nlohmann_json)
if(WIN32)
  target_link_libraries(vaultgate_vision_service PRIVATE ws2_32)
endif()
vaultgate_strict(vaultgate_vision_service)

add_executable(vaultgate-vision src/main.cpp)
target_link_libraries(vaultgate-vision PRIVATE vaultgate_vision_service nlohmann_json::nlohmann_json)
vaultgate_strict(vaultgate-vision)

# Evaluation only: the parity check with the Python reference (scripts/vision_parity.py).
add_executable(vaultgate-vision-embed src/embed_main.cpp)
target_link_libraries(vaultgate-vision-embed PRIVATE vaultgate::vision nlohmann_json::nlohmann_json)
vaultgate_strict(vaultgate-vision-embed)

# --- tests --------------------------------------------------------------------
if(VAULTGATE_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)
  add_executable(vaultgate_vision_tests tests/version_test.cpp tests/pipeline_test.cpp
                                        tests/preprocessing_test.cpp tests/acquisition_test.cpp
                                        tests/face_pipeline_test.cpp tests/config_test.cpp
                                        tests/service_test.cpp tests/challenge_test.cpp)
  target_link_libraries(vaultgate_vision_tests PRIVATE vaultgate_vision_service GTest::gtest_main
                                                       nlohmann_json::nlohmann_json)
  # The tests read the shared vectors and the pinned models from the repository.
  get_filename_component(VAULTGATE_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
  target_compile_definitions(vaultgate_vision_tests PRIVATE VAULTGATE_REPO_ROOT="${VAULTGATE_REPO_ROOT}")
  include(GoogleTest)
  gtest_discover_tests(vaultgate_vision_tests DISCOVERY_MODE PRE_TEST)
endif()
