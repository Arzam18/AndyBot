# AndyBot Android ARM64 port changelog

## Added
- GitHub Actions workflow for Android ARM64 Bionic, API 24, using NDK r27c.
- Baseline ARMv8-A + NEON build and a separate ARMv8.2-A + DotProd build.
- Build script that fetches the upstream `andybot-1.0.nnue` only when the uploaded source archive omitted it, then validates the `AB21` header and minimum feature-table size.
- ELF, Android interpreter, 16 KiB PT_LOAD, C++ runtime, SIMD instruction, and UCI readiness checks.

## Source changes
- `src/main.cpp`: select `<arm_neon.h>` on AArch64 rather than including x86 `<immintrin.h>`; define the MSVC-only `__forceinline` spelling for portable Clang builds.
- `src/network.inc`: make fp16-to-fp32 conversion architecture-neutral without changing binary16 interpretation.
- `src/network_eval.inc`: add NEON incremental accumulator and fused-delta operations; add a NEON second dense-layer kernel and portable scalar fallback.
- `src/network_projection.inc`: add widening-multiply NEON first-layer projection and an SDOT implementation when `__ARM_FEATURE_DOTPROD` is enabled.

## Preserved
- Board representation, move generation, search, hash table, UCI options, time management, NNUE file format, trained weights, quantisation scales, and evaluation semantics.
- Default Threads option remains 1.
