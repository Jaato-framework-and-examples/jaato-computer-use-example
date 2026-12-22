#!/usr/bin/env bash
# Install the app and fill its files directory on the tablet (adb):
#   web/           this folder's web/ + Pyodide 0.28.3 (downloaded once into build/pyodide)
#   web/probe_ids.json  the probe's prompt ids (PROMPT_IDS: gen_check.py encode output)
#   q8real/        the 8-bit weights (WEIGHTS: a directory on the TABLET, e.g. /data/local/tmp/q8real)
# The app creates web/ and q8real/ itself: folders adb's shell user creates are
# closed to the app, and files `cp` creates are not world-readable, hence chmod.
#   PROMPT_IDS=... WEIGHTS=/data/local/tmp/q8real ./deploy.sh
set -euo pipefail
: "${PROMPT_IDS:?set PROMPT_IDS to a gen_check.py encode file}" "${WEIGHTS:?set WEIGHTS to the weights directory on the tablet}"
cd "$(dirname "$0")"
PKG=com.jaato.tabletengine
F=/sdcard/Android/data/$PKG/files
PYO=0.28.3
mkdir -p build/pyodide
for f in pyodide.js pyodide.asm.js pyodide.asm.wasm python_stdlib.zip pyodide-lock.json; do
  [ -f "build/pyodide/$f" ] || curl -sSf -o "build/pyodide/$f" "https://cdn.jsdelivr.net/pyodide/v$PYO/full/$f"
done
python3 -c "import json,sys,array; a=array.array('i'); a.frombytes(open(sys.argv[1],'rb').read()); \
assert a[0]==len(a)-1; json.dump(list(a[1:]),open('build/probe_ids.json','w'))" "$PROMPT_IDS"
adb install -r build/tabletengine.apk
adb shell am start -S -W -n $PKG/.MainActivity >/dev/null   # creates web/ and q8real/
adb shell am force-stop $PKG
adb push web/. $F/web/
adb push build/probe_ids.json $F/web/
adb shell "mkdir -p $F/web/pyodide && chmod 777 $F/web/pyodide"
adb push build/pyodide/. $F/web/pyodide/
adb shell "[ -f $F/q8real/head.bin ] || cp $WEIGHTS/* $F/q8real/; chmod a+r $F/q8real/* $F/web/*.* $F/web/pyodide/*"
echo "deployed; run: adb shell am start -S -n $PKG/.MainActivity   (keep the screen on: adb shell svc power stayon usb)"
