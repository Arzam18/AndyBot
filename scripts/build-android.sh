#!/usr/bin/env bash
set -euo pipefail

variant="${1:-neon}"
case "$variant" in
  neon) march="armv8-a+simd" ;;
  dotprod) march="armv8.2-a+dotprod" ;;
  *) echo "usage: $0 neon|dotprod" >&2; exit 2 ;;
esac

: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the installed Android NDK directory}"
TOOLCHAIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
CXX="$TOOLCHAIN/clang++"
OBJDUMP="$TOOLCHAIN/llvm-objdump"
READELF="$TOOLCHAIN/llvm-readelf"
for tool in "$CXX" "$OBJDUMP" "$READELF"; do
  [[ -x "$tool" ]] || { echo "Missing Android NDK tool: $tool" >&2; exit 1; }
done

# The model is intentionally not bundled in this source archive. It must already be
# checked into the user's fork at the path used by main.cpp's .incbin directive.
MODEL="networks/andybot-1.0.nnue"
if [[ ! -s "$MODEL" ]]; then
  echo "Missing AndyBot NNUE model: $MODEL" >&2
  echo "Ensure the model is present in your fork and that checkout downloads Git LFS files." >&2
  exit 1
fi
python3 - "$MODEL" <<'PY'
import os
import struct
import sys

path = sys.argv[1]
size = os.path.getsize(path)
with open(path, "rb") as f:
    header = f.read(52)
if len(header) != 52 or header[:4] != b"AB21":
    raise SystemExit("Invalid model header: expected 52-byte AB21 header")
values = struct.unpack("<12I", header[4:])
expected = (1, 24576, 1024, 1024, 32, 64, 32, 0, 0, 128, 1, 8)
if values != expected:
    raise SystemExit(f"Unsupported AB21 model header: {values!r}")
feature_table = 24576 * 1024 * 2
shared_scales = 1024 * 4
one_head = (32 * 1024 * 2) + (32 * 4) + (32 * 64 * 2) + (32 * 4) + (128 * 2) + 4
minimum = 52 + feature_table + shared_scales + 8 * one_head
if size < minimum:
    raise SystemExit(f"Truncated model: {size} bytes; expected at least {minimum}")
print(f"Validated {path}: {size} bytes, AB21 version 1, eight 32-wide heads")
PY

mkdir -p dist
OUT="dist/andybot-1.1-android-arm64-${variant}"
COMMON=(
  --target=aarch64-linux-android24
  -std=c++17 -O3 -DNDEBUG
  -march="$march"
  -fPIE -ffunction-sections -fdata-sections
  -ffp-contract=off
  -pthread
  -DANDYBOT_DEFAULT_THREADS=1
  -Wl,-pie -Wl,--gc-sections -Wl,--no-undefined
  -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384
  -static-libstdc++
)
"$CXX" "${COMMON[@]}" src/main.cpp -o "$OUT"

HEADER="$(mktemp)"
PROGRAM_HEADERS="$(mktemp)"
DYNAMIC="$(mktemp)"
DISASSEMBLY="$(mktemp)"
trap 'rm -f "$HEADER" "$PROGRAM_HEADERS" "$DYNAMIC" "$DISASSEMBLY"' EXIT
"$READELF" -h "$OUT" > "$HEADER"
"$READELF" -lW "$OUT" > "$PROGRAM_HEADERS"
"$READELF" -d "$OUT" > "$DYNAMIC"
"$OBJDUMP" -d "$OUT" > "$DISASSEMBLY"

grep -q 'AArch64' "$HEADER" || { echo "Output is not AArch64" >&2; exit 1; }
grep -Eq 'Type:[[:space:]]+DYN' "$HEADER" || { echo "Output is not a PIE (ET_DYN)" >&2; exit 1; }
grep -Fq '/system/bin/linker64' "$PROGRAM_HEADERS" || { echo "Wrong Android interpreter" >&2; exit 1; }
python3 - "$PROGRAM_HEADERS" <<'PY'
import re
import sys
text = open(sys.argv[1], encoding="utf-8").read()
aligns = []
for line in text.splitlines():
    if re.match(r"\s*LOAD\s", line):
        fields = line.split()
        try:
            aligns.append(int(fields[-1], 0))
        except (ValueError, IndexError):
            pass
if not aligns:
    raise SystemExit("No PT_LOAD program headers found")
if min(aligns) < 16384:
    raise SystemExit(f"PT_LOAD alignment below 16 KiB: {aligns}")
print("PT_LOAD alignments:", [hex(x) for x in aligns])
PY
if grep -qi 'libc++_shared\.so' "$DYNAMIC"; then
  echo "Unexpected libc++_shared.so dependency" >&2
  exit 1
fi
if [[ "$variant" == "dotprod" ]]; then
  grep -Eq '[[:space:]]sdot[[:space:]]' "$DISASSEMBLY" || {
    echo "DotProd artifact contains no SDOT instruction" >&2; exit 1;
  }
else
  grep -Eq '[[:space:]](smull|saddlp|saddp|fmla|sqrdmulh)[[:space:]]' "$DISASSEMBLY" || {
    echo "Baseline artifact contains no expected NEON instructions" >&2; exit 1;
  }
  if grep -Eq '[[:space:]]sdot[[:space:]]' "$DISASSEMBLY"; then
    echo "Baseline artifact unexpectedly contains SDOT" >&2
    exit 1
  fi
fi

echo "Built and statically verified $OUT"
echo "The Android ARM64 binary must be UCI-tested on an ARM64 Android device or emulator."
