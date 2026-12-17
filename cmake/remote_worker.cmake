# cmake/remote_worker.cmake - the remote expert worker's targets: its server library and the CUDA-free executable
# a peer machine runs. The root project (cmake/remote_libs.cmake) and the standalone tools/remote_worker build both
# include it, so there is one definition of what ships. Needs BASALT_CMAKE_ROOT (platform.cmake) and kernels_cpu.

add_library(remote_worker STATIC ${BASALT_CMAKE_ROOT}/src/remote/worker_server.cpp)
target_include_directories(remote_worker PUBLIC ${BASALT_CMAKE_ROOT}/include)
target_link_libraries(remote_worker PUBLIC kernels_cpu platform warnings)

add_executable(basalt-expert-worker ${BASALT_CMAKE_ROOT}/src/remote/worker_main.cpp)
target_link_libraries(basalt-expert-worker PRIVATE remote_worker)
basalt_ship_to_bin(basalt-expert-worker)
# the root project gives its programs the manifest (UTF-8 code page, long paths); the standalone build has no such
# helper, and the worker's arguments are host:port and numbers, so it ships without one there.
if(COMMAND basalt_embed_manifest)
  basalt_embed_manifest(basalt-expert-worker)
endif()
