#!/usr/bin/env bash
# Build llama.cpp (vendor/llama.cpp, CPU backend only) into one static library per SDK, with xcrun clang.
# It needs no CMake: the sources and defines follow llama.cpp's CMakeLists.txt files by hand:
# ggml-base, ggml, ggml-cpu (ARM sources, Accelerate, llamafile sgemm), ggml-blas (Accelerate) and llama. No Metal,
# no KleidiAI, no OpenMP.
# Four changes to llama.cpp, made in copies in vendor/build/gen/, so that vendor/llama.cpp stays as fetched:
# - ggml-blas.cpp: the BLAS backend takes a matrix product only when its weights are f32. Otherwise it would convert
#   8-bit weights to f32 in a buffer of the matrix's size (113 MB for SmolLM2 135M's output layer), which counts
#   against the keyboard's memory limit.
# - src/llama-cparams.h: LLAMA_MAX_SEQ goes from 256 to 1024. The judge has one llama.cpp sequence per row, and the
#   decoder uses up to 1,023 rows (kb/judge.py). With 255, one touch-by-touch decode of a long message did not fit.
# - src/llama-context.cpp: output_reserve keeps logits rows for one call's outputs only, not one row per sequence
#   (196 KB each with a 49,152-token vocabulary: 200 MB for 1,024 sequences). The context starts with one row, and
#   each call grows the buffer to its outputs.
# - ggml-cpu/ggml-cpu.c: ggml_barrier spins for kb_barrier_spins turns (10,000), then yields the core at each turn. A pure
#   spin collapses when another process takes a core that a judge thread needs: the other threads spin until that one
#   runs again. With 16 threads on 16 cores and 2 busy threads the judge was 83 times slower (kbcheck contend). On the
#   phone, a screen recording stopped all decodes.
#   scripts/build_llama.sh [macosx] [iphoneos] [iphonesimulator] [judge]     (default: the three SDKs)
# Out: vendor/build/<sdk>/libllama.a, vendor/build/macosx/libjudge.dylib, and the generated version headers in
# vendor/build/gen/.
# The keyboard's judge probe (ios/Probe/) links it.
set -euo pipefail
cd "$(dirname "$0")/.."
L=vendor/llama.cpp
OUT=vendor/build
[ -d "$L" ] || { echo "no $L: git clone --depth 1 https://github.com/ggml-org/llama.cpp $L" >&2; exit 1; }
commit=$(git -C "$L" rev-parse --short HEAD)
mkdir -p "$OUT/gen"
sed -e "s/@GGML_VERSION@/0.0.0/" -e "s/@GGML_BUILD_COMMIT@/$commit/" "$L/ggml/src/ggml-version.h.in" > "$OUT/gen/ggml-version.h"
sed -e "s/@LLAMA_VERSION@/0.0.0/" -e "s/@LLAMA_BUILD_COMMIT@/$commit/" "$L/src/llama-version.h.in" > "$OUT/gen/llama-version.h"
blas_from='(src0->type == GGML_TYPE_F32 || ggml_get_type_traits(src0->type)->to_float != NULL);'
# The test occurs twice: MUL_MAT, then OUT_PROD (which already needs f32). Both get the change.
[ "$(grep -cF "$blas_from" "$L/ggml/src/ggml-blas/ggml-blas.cpp")" = 2 ] || { echo "ggml-blas.cpp changed upstream" >&2; exit 1; }
python3 -c 'import sys; p, f, t, o = sys.argv[1:]; open(o, "w").write(open(p).read().replace(f, t))' \
  "$L/ggml/src/ggml-blas/ggml-blas.cpp" "$blas_from" "src0->type == GGML_TYPE_F32;  // keyboard: f32 weights only" \
  "$OUT/gen/ggml-blas.cpp"

rm -rf "$OUT/gen/src"
cp -R "$L/src" "$OUT/gen/src"
patch_once() {  # FILE FROM TO: FROM must occur exactly once
  python3 - "$@" <<'PY'
import sys
p, f, t = sys.argv[1:]
s = open(p).read()
if s.count(f) != 1:
    sys.exit(f"{p}: changed upstream ({s.count(f)} matches)")
open(p, "w").write(s.replace(f, t))
PY
}
patch_once "$OUT/gen/src/llama-cparams.h" "#define LLAMA_MAX_SEQ 256" \
  "#define LLAMA_MAX_SEQ 1024  // keyboard: one sequence per judge row"
patch_once "$OUT/gen/src/llama-context.cpp" \
  "const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());" \
  "const int64_t n_outputs_max = std::max<int64_t>(n_outputs, 1);  // keyboard: no logits row per sequence"
patch_once "$OUT/gen/src/llama-context.cpp" \
  "if (output_reserve(params.n_seq_max) < params.n_seq_max) {" \
  "if (output_reserve(1) < 1) {  // keyboard: no logits row per sequence"
cp "$L/ggml/src/ggml-cpu/ggml-cpu.c" "$OUT/gen/ggml-cpu.c"
patch_once "$OUT/gen/ggml-cpu.c" \
  "    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }" \
  "    // wait for other threads. keyboard: spin, then yield, so that a thread that lost its core can run again
    for (int spins = 0; atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed;) {
        if (spins < kb_barrier_spins) { spins++; ggml_thread_cpu_relax(); } else { sched_yield(); }
    }"
patch_once "$OUT/gen/ggml-cpu.c" "void ggml_barrier(struct ggml_threadpool * tp) {" \
  "int kb_barrier_spins = KB_BARRIER_SPINS;  // keyboard: lj_set_barrier_spins sets it; INT_MAX gives llama.cpp's spin
void ggml_barrier(struct ggml_threadpool * tp) {"

G=$L/ggml/src
C=$G/ggml-cpu
srcs=(
  # ggml-base and ggml
  $G/ggml.c $G/ggml.cpp $G/ggml-alloc.c $G/ggml-backend.cpp $G/ggml-backend-meta.cpp $G/ggml-opt.cpp
  $G/ggml-threading.cpp $G/ggml-quants.c $G/gguf.cpp $G/ggml-backend-reg.cpp $G/ggml-backend-dl.cpp
  # ggml-cpu, ARM
  $OUT/gen/ggml-cpu.c $C/ggml-cpu.cpp $C/repack.cpp $C/hbm.cpp $C/quants.c $C/traits.cpp $C/amx/amx.cpp $C/amx/mmq.cpp
  $C/tiled/tiled.cpp $C/tiled/tiled-kernel.cpp $C/binary-ops.cpp $C/unary-ops.cpp $C/vec.cpp $C/ops.cpp
  $C/llamafile/sgemm.cpp $C/arch/arm/quants.c $C/arch/arm/repack.cpp
  # ggml-blas, from the changed copy
  $OUT/gen/ggml-blas.cpp
)
srcs+=($OUT/gen/src/*.cpp $OUT/gen/src/models/*.cpp)

defs=(-DNDEBUG -DGGML_SCHED_MAX_COPIES=4 -D_XOPEN_SOURCE=600 -D_DARWIN_C_SOURCE -DGGML_USE_CPU -DGGML_USE_BLAS
      -DGGML_BLAS_USE_ACCELERATE -DGGML_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -DACCELERATE_LAPACK_ILP64
      -DGGML_USE_LLAMAFILE -DKB_BARRIER_SPINS=${KB_BARRIER_SPINS:-10000})
incs=(-I$L/ggml/include -I$G -I$C -I$L/include -I$OUT/gen/src -I$OUT/gen)

build() {
  local sdk=$1 target cpu
  case $sdk in
    macosx) target=arm64-apple-macos26.0; cpu=apple-m4 ;;
    iphoneos) target=arm64-apple-ios27.0; cpu=apple-a18 ;;  # the iPhone 16 Pro has the A18 Pro
    iphonesimulator) target=arm64-apple-ios27.0-simulator; cpu=apple-m4 ;;
    *) echo "unknown SDK $sdk" >&2; exit 1 ;;
  esac
  local obj=$OUT/$sdk/obj sysroot
  sysroot=$(xcrun --sdk "$sdk" --show-sdk-path)
  rm -rf "$obj"  # object names follow the source paths, so an old object would be linked too
  mkdir -p "$obj"
  local flags=(-target "$target" -isysroot "$sysroot" -mcpu=$cpu -O3 -fPIC "${defs[@]}" "${incs[@]}")
  echo "llama.cpp $commit for $sdk ($cpu): ${#srcs[@]} files"
  # xargs adds one source file after the fixed arguments: the object folder, the SDK and the flags.
  printf '%s\n' "${srcs[@]}" | xargs -P 12 -n 1 bash -c '
    obj=$1 sdk=$2 f=${@: -1}; flags=("${@:3:$#-3}"); o="$obj/$(echo "$f" | tr / _).o"
    case "$f" in *.c) xcrun --sdk "$sdk" clang -std=c11 "${flags[@]}" -c "$f" -o "$o" ;;
                 *) xcrun --sdk "$sdk" clang++ -std=c++17 "${flags[@]}" -c "$f" -o "$o" ;; esac' \
    _ "$obj" "$sdk" "${flags[@]}"
  rm -f "$OUT/$sdk/libllama.a"
  xcrun --sdk "$sdk" libtool -static -o "$OUT/$sdk/libllama.a" "$obj"/*.o 2>&1 | grep -v "has no symbols" || true
  ls -lh "$OUT/$sdk/libllama.a"
  [ "$sdk" = macosx ] && judge_dylib
  return 0
}

# The judge on llama.cpp (ios/Judge/llama_judge.c) as one shared library, for the Python decoder
# (kb/judge_llama.py). `scripts/build_llama.sh judge` makes only this, from the macOS library.
judge_dylib() {
  xcrun clang -target arm64-apple-macos26.0 -O2 -Wall -dynamiclib -I$L/include -I$L/ggml/include \
    ios/Judge/llama_judge.c "$OUT/macosx/libllama.a" -framework Accelerate -lc++ -o "$OUT/macosx/libjudge.dylib"
  ls -lh "$OUT/macosx/libjudge.dylib"
}

for sdk in "${@:-macosx iphoneos iphonesimulator}"; do
  for s in $sdk; do
    if [ "$s" = judge ]; then judge_dylib; else build "$s"; fi
  done
done
