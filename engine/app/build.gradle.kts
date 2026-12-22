// Root build script, from android-bridge's (same plugin versions: the locally cached
// AGP 8.7.3 + Kotlin 2.0.21).
plugins {
    id("com.android.application") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.serialization") version "2.0.21" apply false
}
