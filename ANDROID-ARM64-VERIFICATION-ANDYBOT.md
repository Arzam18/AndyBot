# AndyBot 1.1 Android ARM64 verification checklist

| Check | Status |
|---|---|
| Newer AndyBot 1.1 source preserved | Reviewed |
| Android-specific NEON code adapted to current NNUE kernels | Source adapted |
| DotProd path guarded by `__ARM_FEATURE_DOTPROD` | Source adapted |
| x86-only headers/intrinsics excluded from AArch64 paths | Source reviewed |
| Host x86-64 compile/link | Passed |
| Host UCI handshake and depth-3 search with a synthetic AB21 test model | Passed |
| AArch64 ARMv8-A intrinsic probe | Passed; NEON instructions present, no SDOT |
| AArch64 ARMv8.2-A DotProd intrinsic probe | Passed; SDOT present |
| Full Android NDK NEON build | Pending fork GitHub Actions |
| Full Android NDK DotProd build and final-binary SDOT check | Pending fork GitHub Actions |
| Real fork model header and size validation | Pending fork GitHub Actions |
| UCI handshake and search on Android ARM64 | Pending device test |

The supplied ZIP did not include `networks/andybot-1.0.nnue`. The host runtime test used a temporary, structurally valid synthetic AB21 network to exercise loading and search; it was removed before packaging and is not a substitute for the real network. The Android workflow checks out Git LFS content and the build script validates the real model in the fork before compiling.
