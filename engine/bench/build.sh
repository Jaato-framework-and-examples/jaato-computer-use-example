#!/usr/bin/env bash
# Cross-compile the on-device benchmarks for Android arm64.
#   ANDROID_NDK=/path/to/ndk ./build.sh        (NDK r27 or later; needs xxd)
set -euo pipefail
: "${ANDROID_NDK:?set ANDROID_NDK to the Android NDK directory}"
cd "$(dirname "$0")"
BIN="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
GLSLC="$ANDROID_NDK/shader-tools/linux-x86_64/glslc"
CC="$BIN/aarch64-linux-android31-clang"
NN_FLAGS=(-O2 -Wall -Wno-deprecated-declarations -Wno-misleading-indentation)
"$CC" "${NN_FLAGS[@]}" -o nnapi_probe nnapi_probe.c -lneuralnetworks -lm
"$CC" "${NN_FLAGS[@]}" -o attn_nnapi attn_nnapi.c -lneuralnetworks -lm
"$CC" "${NN_FLAGS[@]}" -o layer_nnapi layer_nnapi.c -lneuralnetworks -landroid -lm
"$CC" -O3 -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp -Wall -o gemv_q4 gemv_q4.c -lm

# Vulkan compute shaders -> SPIR-V -> embedded in vk_probe via build/vk_spv.h
mkdir -p build
spv() { "$GLSLC" --target-env=vulkan1.1 -O "${@:3}" "shaders/$1.comp" -o "build/$2.spv"; }
spv gemm_naive gemm_naive
spv gemm_tile gemm_t4x4 -DTM=4 -DTN=4
spv gemm_tile gemm_t8x4 -DTM=8 -DTN=4
spv gemm_tile_t gemm_t4x4_t -DTM=4 -DTN=4
spv gemm_tile_t gemm_t4x8_t -DTM=4 -DTN=8
spv gemm_tile_t gemm_t8x4_t -DTM=8 -DTN=4
spv gemm_reg gemm_reg_4x4 -DTM=4 -DTN=4 -DBK=32
spv gemm_reg gemm_reg_4x8 -DTM=4 -DTN=8 -DBK=32
spv gemm_reg gemm_reg_8x4 -DTM=8 -DTN=4 -DBK=32
spv gemm_reg gemm_reg_8x8 -DTM=8 -DTN=8 -DBK=32
spv gemm_reg gemm_reg_4x4_mf -DTM=4 -DTN=4 -DBK=32 -DM_FAST
spv gemm_reg gemm_reg_4x8_mf -DTM=4 -DTN=8 -DBK=32 -DM_FAST
spv gemm_reg gemm_reg_8x4_mf -DTM=8 -DTN=4 -DBK=32 -DM_FAST
spv gemm_reg gemm_reg_8x8_mf -DTM=8 -DTN=8 -DBK=32 -DM_FAST
spv gemm_reg_flat gemm_reg_flat -DBK=32
spv gemm_splitk gemm_splitk_8x4 -DTM=8 -DTN=4 -DBK=32
spv gemm_splitk gemm_splitk_8x4_q8 -DTM=8 -DTN=4 -DBK=32 -DWQ8
spv gemm_reg gemm_reg_8x4_mf_q8 -DTM=8 -DTN=4 -DBK=32 -DM_FAST -DWQ8
spv reduce_splitk reduce_splitk
spv rmsnorm_t rmsnorm_t
spv rmsnorm_t rmsnorm_t_add -DADD
spv qkv_post qkv_post
spv softmax softmax
spv softmax softmax_stats -DSTATS
spv softmax_tp softmax_tp
spv softmax softmax_reads -DREADS_ONLY
spv softmax softmax_t_writes -DT_WRITES_ONLY
spv softmax softmax_t -DT_OUT
spv gemm_reg gemm_reg_8x4_mf_f32 -DTM=8 -DTN=4 -DBK=32 -DM_FAST -DOUT_F32
spv reduce_splitk reduce_splitk_t -DOUT_T
spv swiglu_t swiglu_t
spv attn_decode attn_decode
spv add add
spv gemm_reg_flat gemm_reg_flat_once -DBK=32 -DLOADS_ONCE
spv gemm_sh gemm_sh_32x64_4x4 -DBM=32 -DBN=64 -DTM=4 -DTN=4 -DBK=32
spv gemm_sh gemm_sh_64x64_4x4 -DBM=64 -DBN=64 -DTM=4 -DTN=4 -DBK=32
spv gemm_sh gemm_sh_64x64_8x4 -DBM=64 -DBN=64 -DTM=8 -DTN=4 -DBK=32
spv gemm_sh gemm_sh_64x64_4x8 -DBM=64 -DBN=64 -DTM=4 -DTN=8 -DBK=32
spv gemm_sh gemm_sh_64x128_4x8 -DBM=64 -DBN=128 -DTM=4 -DTN=8 -DBK=32
spv gemm_sh gemm_sh_128x64_8x4 -DBM=128 -DBN=64 -DTM=8 -DTN=4 -DBK=32
spv gemv gemv
spv gemv_t gemv_t
spv gemv_kn gemv_kn_16x16 -DNT=16 -DKS=16
spv gemv_kn gemv_kn_32x8 -DNT=32 -DKS=8
spv gemv_kn gemv_kn_64x4 -DNT=64 -DKS=4
spv gemv_kn gemv_kn_8x32 -DNT=8 -DKS=32
spv gemv_q gemv_q8_64x4 -DNT=64 -DKS=4
spv gemv_q gemv_q8_32x8 -DNT=32 -DKS=8
spv gemv_q gemv_q8_32x8_u4 -DNT=32 -DKS=8 -DUNROLL=4
spv gemv_q gemv_q8_32x8_u32 -DNT=32 -DKS=8 -DUNROLL=32
spv gemv_q gemv_q8_64x4_u4 -DNT=64 -DKS=4 -DUNROLL=4
spv gemv_q gemv_q8_64x4_u32 -DNT=64 -DKS=4 -DUNROLL=32
spv gemv_q gemv_q8_64x8_u32 -DNT=64 -DKS=8 -DUNROLL=32
spv gemv_q gemv_q8_64x16_u32 -DNT=64 -DKS=16 -DUNROLL=32
spv gemv_q gemv_q8_128x2_u32 -DNT=128 -DKS=2 -DUNROLL=32
spv gemv_q gemv_q8_256x1_u32 -DNT=256 -DKS=1 -DUNROLL=32
# M rows at once (speculative check passes), one build per row count: layers 64x4, lm_head 256x1
for m in 2 3 4 5 6 7 8; do
  spv gemv_qm gemv_qm8_64x4_m$m -DNT=64 -DKS=4 -DUNROLL=32 -DMR=$m
  spv gemv_qm gemv_qm8_256x1_m$m -DNT=256 -DKS=1 -DUNROLL=32 -DMR=$m
done
spv gemv_q gemv_q4_64x4 -DNT=64 -DKS=4 -DQ4
spv gemv_q gemv_q4_32x8 -DNT=32 -DKS=8 -DQ4
spv peak peak
spv stream stream
(cd build && for f in *.spv; do xxd -i -n "${f%.spv}_spv" "$f"; done) > build/vk_spv.h
"$CC" -O2 -Wall -Ibuild -o vk_probe vk_probe.c -lvulkan -lm
"$CC" -O2 -Wall -Ibuild -o layer_vk layer_vk.c -lvulkan -lm
echo "built: nnapi_probe attn_nnapi layer_nnapi gemv_q4 vk_probe layer_vk"
