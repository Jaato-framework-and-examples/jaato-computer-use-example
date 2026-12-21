#!/usr/bin/env bash
# Cross-compile the on-device benchmarks for Android arm64.
#   ANDROID_NDK=/path/to/ndk ./build.sh        (NDK r27 or later)
# Binaries are written next to this script; push them with
#   adb push <binary> /data/local/tmp/
set -euo pipefail
: "${ANDROID_NDK:?set ANDROID_NDK to the Android NDK directory}"
cd "$(dirname "$0")"
BIN="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
CC="$BIN/aarch64-linux-android31-clang"
NN_FLAGS=(-O2 -Wall -Wno-deprecated-declarations -Wno-misleading-indentation)
"$CC" "${NN_FLAGS[@]}" -o nnapi_probe nnapi_probe.c -lneuralnetworks -lm
"$CC" "${NN_FLAGS[@]}" -o attn_nnapi attn_nnapi.c -lneuralnetworks -lm
"$CC" "${NN_FLAGS[@]}" -o layer_nnapi layer_nnapi.c -lneuralnetworks -landroid -lm
"$CC" -O3 -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp -Wall -o gemv_q4 gemv_q4.c -lm
echo "built: nnapi_probe attn_nnapi layer_nnapi gemv_q4"
