#!/usr/bin/env bash
# How the app's copy of android-bridge's code differs from android-bridge (which stays untouched).
# Copied from android-bridge at commit 193a6f8. Removed: transport/WsClient.kt (replaced by
# transport/LocalChannel.kt), BridgeForegroundService.kt (the app's EngineForegroundService holds
# the process), MainActivity.kt (its operator console; the app's MainActivity has a control bar).
set -uo pipefail
cd "$(dirname "$0")/../../.."
SRC=android-bridge/app/src
DST=engine/app/app/src
diff -ru "$SRC/main/java/com/jaato/a11ybridge" "$DST/main/java/com/jaato/a11ybridge" \
  -x MainActivity.kt -x WsClient.kt -x LocalChannel.kt -x BridgeForegroundService.kt
diff -ru "$SRC/test" "$DST/test"
diff -ru "$SRC/main/res" "$DST/main/res"
exit 0
