#!/usr/bin/env bash
# Build the Mali engine app: the engine library with the NDK (from ../bench/layer_vk.c,
# -DENGINE_LIB, plus the JNI glue) into the app module's jniLibs, then the APK with Gradle
# (the build android-bridge uses; signed with the debug key). The page and the weights are
# not in the APK: deploy.sh pushes them to the app's files directory.
#   ANDROID_NDK=... ./build.sh        (needs ../bench/build.sh run first for the shaders;
#                                      local.properties names the SDK)
set -euo pipefail
: "${ANDROID_NDK:?set ANDROID_NDK}"
cd "$(dirname "$0")"
CC="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang"
[ -f ../bench/build/vk_spv.h ] || { echo "run ../bench/build.sh first (shaders)"; exit 1; }
LIBS=app/src/main/jniLibs/arm64-v8a
mkdir -p "$LIBS" build
# 16 KB page alignment: Android 15+ devices may use 16 KB pages (NDK 27 links for 4 KB by default)
"$CC" -O2 -Wall -Wno-unused-function -shared -fPIC -Wl,-z,max-page-size=16384 -DENGINE_LIB \
  -I../bench -I../bench/build -o "$LIBS/libmaliengine.so" ../bench/layer_vk.c jni/engine_jni.c -lvulkan -lm
./gradlew -q :app:assembleDebug
cp app/build/outputs/apk/debug/app-debug.apk build/maliengine.apk
echo "built: build/maliengine.apk"
