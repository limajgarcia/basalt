# cmake/arm64.cmake - what an Arm64 build changes in the targets the root CMakeLists.txt defines for x86-64.
#
# The root file lists the AVX2 / AVX-512 kernels where it always has; on Arm64 the functions below, called right after
# each target is complete, take those sources out and put the NEON ones in. Keeping the edits here leaves the root file
# the x86 build's text plus one call per target. Included by cmake/target_arch.cmake users after project().

# -ffp-contract=off on GCC and Clang: Arm64 always has FMA, so the default (fast) would fuse a*b+c wherever the
# optimizer likes, and a kernel's scalar reference would no longer round like the x86 build's (which is compiled
# without FMA outside its AVX files) nor like MSVC's Arm64 output. The kernels ask for the FMAs they want (vfmaq).
function(basalt_arm64_global_flags)
  if(NOT MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffp-contract=off> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
  endif()
endfunction()

# The repository root: this file is read from the root project and from tools/remote_worker alike, and the paths
# below are spelled from here so both configurations find the same sources.
set(_basalt_arm64_root "${CMAKE_CURRENT_LIST_DIR}/..")

# The NEON kernels use the Armv8.2 dot product (sdot) by default; BASALT_ARM64_NO_DOTPROD builds for baseline
# Armv8.0-A CPUs (e.g. Cortex-A73/A53 phones) using bit-identical NEON emulation of sdot.
option(BASALT_ARM64_NO_DOTPROD "Build Arm64 NEON kernels for Armv8.0-A without dotprod (sdot)" OFF)
if(MSVC)
  set(BASALT_NEON_FLAGS "")
elseif(BASALT_ARM64_NO_DOTPROD)
  set(BASALT_NEON_FLAGS "-march=armv8-a")
  add_compile_definitions(BASALT_ARM64_NO_DOTPROD=1)
else()
  set(BASALT_NEON_FLAGS "-march=armv8.2-a+dotprod")
endif()

# Removes from `target` every source whose path matches `regex` (generator expressions included).
function(basalt_drop_sources target regex)
  get_target_property(_src ${target} SOURCES)
  list(FILTER _src EXCLUDE REGEX "${regex}")
  set_property(TARGET ${target} PROPERTY SOURCES ${_src})
endfunction()

# kernels_cpu: the x86 kernels and the two x86 builds of the ggml dot products out; the NEON kernels, the NEON build of
# the dot products, and the x86 kernels' names (probes that say no) in.
function(basalt_arm64_kernels_cpu)
  # the AVX kernels carry a tier suffix past the ISA: `_vnni` (AVX-VNNI-INT8) and `_dpbusd` (the NVFP4 rows' AVX-VNNI rung)
  basalt_drop_sources(kernels_cpu "(_avx[0-9]*(_vnni|_dpbusd)?\\.cpp$|/expert\\.cpp$|f16c_scalar_msvc\\.c$|TARGET_OBJECTS:ggml_dots_avx)")
  set_target_properties(ggml_dots_avx2 ggml_dots_avx512 PROPERTIES EXCLUDE_FROM_ALL ON)
  add_library(ggml_dots_neon OBJECT ${_basalt_arm64_root}/src/kernels/cpu/ggml/ggml_cpu_dots_neon.c)
  target_include_directories(ggml_dots_neon PRIVATE ${_basalt_arm64_root}/include ${_basalt_arm64_root}/src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_neon PRIVATE ${BASALT_NEON_FLAGS})
  target_compile_definitions(ggml_dots_neon PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_neon
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_neon
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_neon ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_neon)
  set_target_properties(ggml_dots_neon PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
  target_sources(kernels_cpu PRIVATE ${_basalt_arm64_root}/src/kernels/cpu/q2_neon.cpp
                                     ${_basalt_arm64_root}/src/kernels/cpu/mxfp4_neon.cpp
                                     ${_basalt_arm64_root}/src/kernels/cpu/stq_pair_neon.cpp
                                     ${_basalt_arm64_root}/src/kernels/cpu/x86_absent.cpp
                                     $<TARGET_OBJECTS:ggml_dots_neon>)
  set_source_files_properties(${_basalt_arm64_root}/src/kernels/cpu/q2_neon.cpp
                              ${_basalt_arm64_root}/src/kernels/cpu/mxfp4_neon.cpp
                              PROPERTIES COMPILE_OPTIONS "${BASALT_NEON_FLAGS}")
endfunction()

# Tests and benches of the x86 kernels alone: not built, and their ctest entries disabled.
function(basalt_arm64_disable)
  foreach(_t IN LISTS ARGN)
    if(TARGET ${_t})
      set_target_properties(${_t} PROPERTIES EXCLUDE_FROM_ALL ON)
    endif()
    if(TEST ${_t})
      set_tests_properties(${_t} PROPERTIES DISABLED ON)
    endif()
  endforeach()
endfunction()
