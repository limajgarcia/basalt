# cmake/remote_libs.cmake - the remote expert peers (BSRP) in the root build: the host-side client library the
# expert tier drives, the worker's targets (cmake/remote_worker.cmake), and the parity test. Included after
# cpu_kernels.cmake: the client and the worker build on kernels_cpu.

add_library(remote_net STATIC ${BASALT_CMAKE_ROOT}/src/remote/client.cpp)
target_include_directories(remote_net PUBLIC ${BASALT_CMAKE_ROOT}/include)
target_link_libraries(remote_net PUBLIC kernels_cpu platform warnings)

# The expert tier drives the client: expert_tier links it (core_libs.cmake defines expert_tier above).
target_link_libraries(expert_tier PUBLIC remote_net)

include(${CMAKE_CURRENT_LIST_DIR}/remote_worker.cmake)

if(BUILD_TESTING)
  add_executable(remote_expert_parity_test ${BASALT_CMAKE_ROOT}/tests/remote/remote_expert_parity_test.cpp)
  target_link_libraries(remote_expert_parity_test PRIVATE remote_net remote_worker)
  basalt_embed_manifest(remote_expert_parity_test)
  basalt_cpu_test(NAME remote_expert_parity_test COMMAND remote_expert_parity_test)
  set_tests_properties(remote_expert_parity_test PROPERTIES TIMEOUT 300)

  add_executable(remote_tier_policy_test ${BASALT_CMAKE_ROOT}/tests/remote/remote_tier_policy_test.cpp)
  target_include_directories(remote_tier_policy_test PRIVATE ${BASALT_CMAKE_ROOT}/include)
  basalt_embed_manifest(remote_tier_policy_test)
  basalt_cpu_test(NAME remote_tier_policy_test COMMAND remote_tier_policy_test)
  set_tests_properties(remote_tier_policy_test PROPERTIES TIMEOUT 60)

  # the GPU expert tier on a synthetic pack served by an in-process worker: the peers' experts compute bitwise equal
  add_executable(remote_tier_test ${BASALT_CMAKE_ROOT}/tests/core/remote_tier_test.cpp)
  target_include_directories(remote_tier_test PRIVATE ${BASALT_CMAKE_ROOT}/include ${_gpu_include_directories})
  target_compile_definitions(remote_tier_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(remote_tier_test PRIVATE expert_tier remote_worker ${_gpu_runtime_target})
  basalt_embed_manifest(remote_tier_test)
  basalt_gpu_test(NAME remote_tier_test COMMAND remote_tier_test)
  set_tests_properties(remote_tier_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
