# tools/remote_worker - basalt-expert-worker on its own: the CUDA-free build a peer machine runs, so the worker can
# be built and iterated on any PC (x86-64 or Arm64, Linux or Windows) without the engine's GPU side:
#
#   cmake -S tools/remote_worker -B build-worker -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-worker --target basalt-expert-worker
#
# It reuses the root project's files - target_arch.cmake (the architecture), isa_flags.cmake (the kernels' vector
# extension flags), platform.cmake (the OS seam), cpu_kernels.cmake (kernels_cpu and the extracted ggml parts) and
# remote_worker.cmake (the worker's targets) - all root-path spelled, so there is one copy of each. The tests stay
# in the root build: the parity test links the client, which the worker does not need, and BUILD_TESTING stays off
# here.
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(basalt_remote_worker C CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  endif()
  option(BUILD_TESTING "Build the test programs (the root build's; off here)" OFF)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/target_arch.cmake)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/isa_flags.cmake)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/platform.cmake)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/cpu_kernels.cmake)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/remote_worker.cmake)
endif()
