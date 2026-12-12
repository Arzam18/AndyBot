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
[[ -x "$CXX" ]] || { echo "Missing NDK clang++: $CXX" >&2; exit 1; }
[[ -x "$OBJDUMP" ]] || { echo "Missing NDK llvm-objdump: $OBJDUMP" >&2; exit 1; }
[[ -x "$READELF" ]] || { echo "Missing NDK llvm-readelf: $READELF" >&2; exit 1; }

MODEL="networks/andybot-1.0.nnue"
mkdir -p networks dist
if [[ ! -s "$MODEL" ]]; then
  echo "Fetching AndyBot's upstream 1.0 NNUE model..."
  if ! curl --fail --location --retry 3 --connect-timeout 30 \
      "https://raw.githubusercontent.com/hc2985/AndyBot/main/networks/andybot-1.0.nnue" \
      --output "$MODEL"; then
    rm -f "$MODEL"
  fi
fi
if [[ -s "$MODEL" ]] && ! head -c 4 "$MODEL" | cmp -s - <(printf 'AB21'); then
  echo "Raw GitHub returned a non-model object; trying the Git LFS media endpoint..."
  rm -f "$MODEL"
fi
if [[ ! -s "$MODEL" ]]; then
  curl --fail --location --retry 3 --connect-timeout 30 \
    "https://media.githubusercontent.com/media/hc2985/AndyBot/main/networks/andybot-1.0.nnue" \
    --output "$MODEL"
fi
python3 - "$MODEL" <<'PY'
import os, sys
path = sys.argv[1]
with open(path, "rb") as f:
    magic = f.read(4)
size = os.path.getsize(path)
if magic != b"AB21":
    raise SystemExit(f"Invalid AndyBot model header: {magic!r}; expected b'AB21'")
# The file must at least contain its full fp16 feature table (24576 * 1024 * 2 bytes).
minimum = 24576 * 1024 * 2
if size < minimum:
    raise SystemExit(f"Model is truncated: {size} bytes, expected at least {minimum}")
print(f"Validated model {path}: {size} bytes, AB21 format")
PY

out="dist/andybot-1.0-android-arm64-${variant}"
report_dir=".build/reports"
mkdir -p "$report_dir"
common=(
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
"$CXX" "${common[@]}" src/main.cpp -o "$out"

"$READELF" -h "$out" > "$report_dir/andybot-${variant}.elf-header.txt"
"$READELF" -lW "$out" > "$report_dir/andybot-${variant}.program-headers.txt"
"$READELF" -d "$out" > "$report_dir/andybot-${variant}.dynamic.txt"
"$OBJDUMP" -d "$out" > "$report_dir/andybot-${variant}.disassembly.txt"

header="$report_dir/andybot-${variant}.elf-header.txt"
program_headers="$report_dir/andybot-${variant}.program-headers.txt"
dynamic="$report_dir/andybot-${variant}.dynamic.txt"
disassembly="$report_dir/andybot-${variant}.disassembly.txt"
grep -q 'AArch64' "$header" || { echo "Output is not AArch64" >&2; exit 1; }
grep -Eq 'Type:[[:space:]]+DYN' "$header" || { echo "Output is not a PIE (ET_DYN)" >&2; exit 1; }
grep -Fq '/system/bin/linker64' "$program_headers" || { echo "Wrong Android interpreter" >&2; exit 1; }
python3 - "$program_headers" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
aligns = []
for line in text.splitlines():
    if re.match(r"\s*LOAD\s", line):
        fields = line.split()
        if fields:
            try: aligns.append(int(fields[-1], 0))
            except ValueError: pass
if not aligns:
    raise SystemExit("No PT_LOAD program headers found")
if min(aligns) < 16384:
    raise SystemExit(f"PT_LOAD alignment below 16 KiB: {aligns}")
print(f"PT_LOAD alignments: {[hex(x) for x in aligns]}")
PY
if grep -qi 'libc++_shared\.so' "$dynamic"; then
  echo "Unexpected libc++_shared.so dependency" >&2; exit 1
fi
if [[ "$variant" == "dotprod" ]]; then
  grep -Eq '[[:space:]]sdot[[:space:]]' "$disassembly" || { echo "DotProd build has no SDOT instruction" >&2; exit 1; }
else
  grep -Eq '[[:space:]](smull|saddlp|addp|saddw|saddw2|fmla)[[:space:]]' "$disassembly" || {
    echo "Baseline build has no expected NEON instructions" >&2; exit 1;
  }
  if grep -Eq '[[:space:]]sdot[[:space:]]' "$disassembly"; then
    echo "Baseline build unexpectedly contains SDOT" >&2; exit 1
  fi
fi

# This is a cross-compiled Android ARM64 executable. GitHub's ubuntu-latest
# runner is x86_64, so attempting to execute the target binary here fails with
# "Exec format error". Keep this job to static ELF/SIMD validation; run the UCI
# smoke test on an ARM64 Android device or ARM64 emulator after downloading it.
echo "Skipping UCI runtime smoke test: Android ARM64 binary cannot run on this x86_64 runner."
echo "Built and statically verified $out"
