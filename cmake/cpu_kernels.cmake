# cmake/cpu_kernels.cmake - kernels_cpu and the extracted ggml parts: the CPU expert kernels, the pool and the
# prompt path's row dot products, with no GPU side. The root project includes it before cpu_prefill_libs.cmake
# (whose MMQ products link ggml_quants), and tools/remote_worker builds the CUDA-free expert worker on it alone.
# Like platform.cmake, every path is spelled from BASALT_CMAKE_ROOT so both configurations read the one copy.

# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
add_library(kernels_cpu STATIC ${BASALT_CMAKE_ROOT}/src/kernels/cpu/expert.cpp
            ${BASALT_CMAKE_ROOT}/src/kernels/cpu/pool.cpp ${BASALT_CMAKE_ROOT}/src/kernels/cpu/cpu_quota.cpp
            ${BASALT_CMAKE_ROOT}/src/kernels/cpu/expert_layout.cpp ${BASALT_CMAKE_ROOT}/src/kernels/cpu/q2_avx2.cpp
            ${BASALT_CMAKE_ROOT}/src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC ${BASALT_CMAKE_ROOT}/include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/q2_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/q2_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC ${BASALT_CMAKE_ROOT}/src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC ${BASALT_CMAKE_ROOT}/include
                           PRIVATE ${BASALT_CMAKE_ROOT}/src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The reference quantizers round with nearest_int(), a float add of 1.5 * 2^23 to the scaled value. GNU C contracts
# that product and add into one FMA (-ffp-contract=fast) wherever the compile flags carry FMA (-march=native, x86-64-v3),
# and the single rounding gives other ties than the build without it: the Q8_K reference then differs from the AVX2
# quantizer it is the parity reference for (native_expert_parity_q8k_quant). Keep the rounding of the baseline build.
target_compile_options(ggml_quants PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT ${BASALT_CMAKE_ROOT}/src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa}
                             PRIVATE ${BASALT_CMAKE_ROOT}/include ${BASALT_CMAKE_ROOT}/src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu PRIVATE ${BASALT_CMAKE_ROOT}/src/kernels/cpu/native_expert.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx512.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx512.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/mxfp4_avx512.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/mxfp4_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq1_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq1_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/kq_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/kq_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/kq_avx1.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_cpu.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_avx512.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_cpu.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_avx2.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_avx2_vnni.cpp
                                   ${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_avx512.cpp
                                   $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it). MSVC compiles the
# intrinsics without a switch.
if(MSVC)
  set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx512.cpp
                              PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
else()
  set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx512.cpp
                              PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
endif()
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/mxfp4_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq1_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/iq1_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/mxfp4_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/mxfp4_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/kq_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/kq_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
# the router lookahead's AVX1 dot (called behind cpu_avx1_ok)
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/kq_avx1.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
# the EXL3 experts' AVX2, AVX-VNNI and AVX-512 rows (called behind cpu_avx2_ok / cpu_avxvnni_ok / cpu_avx512_ok)
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/exl3_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_avx2_vnni.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(${BASALT_CMAKE_ROOT}/src/kernels/cpu/stq_pair_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(BASALT_ARM64)
  basalt_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of the configuration, when every target and test exists: the x86 kernels' own tests are
  # not built
  cmake_language(DEFER CALL basalt_arm64_disable avx_bench exl3_cpu_parity exl3_gpu_parity iq_avx2_test iq1_avx2_test iq_avx512_test nvfp4_cpu_rows_test kq_cpu_rows_test router_dot_parity)
endif()
if(BUILD_TESTING)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity ${BASALT_CMAKE_ROOT}/tests/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE kernels_cpu)
  basalt_gpu_test(NAME router_dot_parity COMMAND router_dot_parity)
endif()
