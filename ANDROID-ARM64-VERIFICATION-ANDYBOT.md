# AndyBot Android ARM64 verification record

## Source inspection
- The provided archive contains the C++ source but omits the `networks/andybot-1.0.nnue` model referenced by `src/main.cpp`'s `.incbin` directive.
- The build script therefore fetches that exact model path from the upstream `hc2985/AndyBot` repository if it is absent, and rejects a file without the `AB21` magic header or with a size smaller than the full 24576 x 1024 fp16 feature table.
- No alternate model is substituted.

## Architecture paths
- Baseline: `-march=armv8-a+simd`; `project_l1()` uses `vmull_s8`, widening pairwise reduction, and NEON vector accumulators.
- DotProd: `-march=armv8.2-a+dotprod`; `project_l1()` uses `vdotq_s32`, expected to lower to SDOT.
- Incremental accumulator updates and the 64 x 32 dense layer use explicit NEON operations on AArch64.
- The two variants are separate artifacts. Baseline compilation does not enable DotProd.

## Validation attempted in this workspace
- Source-level review of the original AVX2/AVX-512 conditional paths and the new AArch64 branches.
- Cross-target instruction probe: Clang 17 generated `smull` / `saddlp` for the baseline widening-multiply sequence and `sdot` for the DotProd sequence.
- Full Android NDK link and on-device DroidFish/runtime tests are not available in this workspace. GitHub Actions performs the full API-24 build, ELF and UCI smoke checks.
