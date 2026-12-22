// The Mali engine app: the GPU engine (libmaliengine.so, built by ../build.sh with the NDK into
// src/main/jniLibs), the WebView that runs jaato in Pyodide, and android-bridge's accessibility
// code copied in (see ../README.md). Based on android-bridge's app/build.gradle.kts.
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "com.jaato.maliengine"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.jaato.maliengine"
        minSdk = 31
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += "arm64-v8a" }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        buildConfig = true
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.6.4")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    implementation("androidx.core:core-ktx:1.15.0")
    // okio.ByteString for android-bridge's binary frames (it came with OkHttp there; the
    // in-app LocalChannel needs no OkHttp)
    implementation("com.squareup.okio:okio:3.6.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
}
