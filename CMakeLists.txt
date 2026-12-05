# Modified for qwengine from cinference:CMakeLists.txt @ 383e5db. See NOTICE.
cmake_minimum_required(VERSION 3.28)

# qwengine supports sm_120a (RTX 5090) and experimental sm_86 (RTX 3090). Set and
# validate the architecture before CUDA compiler detection.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures to build")
endif()
if(NOT (CMAKE_CUDA_ARCHITECTURES STREQUAL "120a" OR CMAKE_CUDA_ARCHITECTURES STREQUAL "86"))
  message(FATAL_ERROR
    "qwengine supports CMAKE_CUDA_ARCHITECTURES=120a or 86; got "
    "'${CMAKE_CUDA_ARCHITECTURES}'")
endif()
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "86")
  add_compile_definitions(QWENGINE_SM86=1)
endif()

project(qwengine LANGUAGES C CXX CUDA)

option(QWENGINE_BUILD_TESTS "Build qwengine tests" OFF)
option(QWENGINE_BUILD_BENCH "Build qwengine-bench" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwengine_link=1)
  set(CMAKE_JOB_POOL_LINK qwengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)
if(QWENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
