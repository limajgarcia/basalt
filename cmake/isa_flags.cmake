# cmake/isa_flags.cmake - the vector-extension flags per kernel file, in each compiler's spelling. The root project
# and the standalone tools/remote_worker build both include it before the kernel files are declared.
#
# MSVC has no per-feature ISA switches: /arch: turns on the whole rung (and a TU built with it may use those
# instructions anywhere in itself, exactly as the GNU flags do), so the run-time probe still decides which of these
# objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
  # -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
  # only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx")
endif()
