#!/usr/bin/env bash
# Build the tablet engine app without Gradle: the engine library (from
# ../bench/layer_vk.c, -DENGINE_LIB) plus JNI glue, the Java activity, an APK
# signed with the debug key. The page and the weights are not in the APK: they
# are pushed to the app's files directory (see README.md).
#   ANDROID_NDK=... ANDROID_SDK=... ./build.sh     (needs ../bench/build.sh run first for the shaders)
set -euo pipefail
: "${ANDROID_NDK:?set ANDROID_NDK}" "${ANDROID_SDK:?set ANDROID_SDK}"
cd "$(dirname "$0")"
BT="$ANDROID_SDK/build-tools/35.0.0"
JAR="$ANDROID_SDK/platforms/android-35/android.jar"
CC="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang"
[ -f ../bench/build/vk_spv.h ] || { echo "run ../bench/build.sh first (shaders)"; exit 1; }
rm -rf build && mkdir -p build/lib/arm64-v8a build/classes build/dex
# 16 KB page alignment: Android 15+ devices may use 16 KB pages (NDK 27 links for 4 KB by default)
"$CC" -O2 -Wall -Wno-unused-function -shared -fPIC -Wl,-z,max-page-size=16384 -DENGINE_LIB -I../bench -I../bench/build -o build/lib/arm64-v8a/libtabletengine.so \
  ../bench/layer_vk.c jni/engine_jni.c -lvulkan -lm
javac -source 11 -target 11 -Xlint:-options -classpath "$JAR" -d build/classes src/com/jaato/tabletengine/*.java
"$BT/d8" --lib "$JAR" --min-api 31 --output build/dex build/classes/com/jaato/tabletengine/*.class
"$BT/aapt2" link --manifest AndroidManifest.xml -I "$JAR" --min-sdk-version 31 --target-sdk-version 35 \
  -o build/unsigned.apk
(cd build && zip -q -j unsigned.apk dex/classes.dex && zip -q -r unsigned.apk lib)
"$BT/zipalign" -p -f 4 build/unsigned.apk build/aligned.apk
KS="$HOME/.android/debug.keystore"
[ -f "$KS" ] || keytool -genkeypair -keystore "$KS" -storepass android -alias androiddebugkey -keypass android \
  -keyalg RSA -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --out build/tabletengine.apk \
  build/aligned.apk
echo "built: build/tabletengine.apk"
