# AndyBot 1.1 Android ARM64 merge notes

## Source basis
- The newer AndyBot 1.1 source is the merge base.
- The Android port was based on AndyBot 1.0. Its engine/search changes were not copied over the newer source.
- The `networks/andybot-1.0.nnue` file is intentionally not included in this archive. The fork's copy is embedded at compile time by `src/main.cpp` and is validated by `scripts/build-android.sh`.

## Android changes carried forward
- ARM64 builds include `arm_neon.h` instead of x86 `immintrin.h`.
- The fp16 model reader now uses an architecture-neutral IEEE-754 binary16 conversion.
- The current 1.1 accumulator refresh, incremental move delta, pairwise activation, sparse first projection, and dense output head each have AArch64 NEON implementations.
- The sparse first projection uses `vdotq_s32` / SDOT only when `__ARM_FEATURE_DOTPROD` is enabled; the ARMv8-A baseline uses widening multiply and pairwise additions.
- TT prefetch uses `__builtin_prefetch`, which maps to the target architecture.
- Android API 24, NDK r27c, PIE, static libc++ linkage, and 16 KiB ELF load alignment are configured.
- The workflow produces distinct NEON and DotProd artifacts.

## Validation boundary
- The host x86-64 source build passes using a temporary 4-byte `AB21` placeholder solely to satisfy the assembler `.incbin` directive. That placeholder was removed and is not included in the output.
- Full Android NDK compilation, actual model loading, and UCI runtime testing must be confirmed by the fork's GitHub Actions/device run. The network file was absent from the supplied ZIP, so these checks cannot be completed against the real NNUE locally.
