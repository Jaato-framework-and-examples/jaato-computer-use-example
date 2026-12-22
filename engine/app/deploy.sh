#!/usr/bin/env bash
# Install the app and fill its files directory on the tablet (adb):
#   q8real/            the 8-bit weights (WEIGHTS: a directory on the TABLET, e.g. /data/local/tmp/q8real)
#   web/               this folder's web/, plus:
#     pyodide/         Pyodide 0.28.3 with the spike's packages (SPIKE_BUILD: jaato's
#                      examples/wasm_spike/build after fetch_deps.py) and tiktoken
#     bundle.zip, shims.zip   the spike's jaato bundle
#     <plugin wheel>, jaato_files.json   jaato-provider-mali-g720 (built here)
#     agent.zip        the device operator (agent/: the repository controller's code, copied in)
#     models/tokenizer.json   Qwen2.5's tokenizer (TOKENIZER)
#     probe_ids.json   the probe page's prompt (PROMPT_IDS: gen_check.py encode output)
# The app creates web/ and q8real/ itself: folders adb's shell user creates are
# closed to the app (hence chmod 777 on every folder adb makes under web/), and files `cp`
# creates are not world-readable (hence chmod a+r).
#   WEIGHTS=/data/local/tmp/q8real SPIKE_BUILD=... TOKENIZER=.../tokenizer.json PROMPT_IDS=... ./deploy.sh
set -euo pipefail
: "${WEIGHTS:?}" "${SPIKE_BUILD:?}" "${TOKENIZER:?}" "${PROMPT_IDS:?}"
cd "$(dirname "$0")"
PKG=com.jaato.maliengine
F=/sdcard/Android/data/$PKG/files
PYO=0.28.3
PDIR="$SPIKE_BUILD/node_modules/pyodide"
# tiktoken and its dependencies, from Pyodide's lock file, next to the spike's packages
python3 - "$PDIR" "$PYO" <<'PY'
import json, os, subprocess, sys
pdir, ver = sys.argv[1:]
lock = json.load(open(os.path.join(pdir, "pyodide-lock.json")))["packages"]
seen = set()
def walk(n):
    n = n.lower().replace("_", "-")
    if n not in seen:
        seen.add(n)
        for d in lock[n]["depends"]:
            walk(d)
walk("tiktoken")
for n in sorted(seen):
    f = lock[n]["file_name"]
    if not os.path.exists(os.path.join(pdir, f)):
        subprocess.run(["curl", "-sSfL", "-o", os.path.join(pdir, f), f"https://cdn.jsdelivr.net/pyodide/v{ver}/full/{f}"], check=True)
PY
rm -rf build/plugin && uv build -q --wheel --out-dir build/plugin ../jaato-provider-mali-g720
WHEEL=$(basename build/plugin/*.whl)
CONFIG=$(cd web/jaato_ws && find .jaato -type f | sort | python3 -c "import json,sys; print(json.dumps([l.strip() for l in sys.stdin]))")
(cd agent && rm -f ../build/agent.zip && zip -q -r ../build/agent.zip . -x '*/__pycache__/*')
printf '{"plugin": "%s", "config": %s, "agent": "agent.zip"}\n' "$WHEEL" "$CONFIG" > build/jaato_files.json
python3 -c "import json,sys,array; a=array.array('i'); a.frombytes(open(sys.argv[1],'rb').read()); \
assert a[0]==len(a)-1; json.dump(list(a[1:]),open('build/probe_ids.json','w'))" "$PROMPT_IDS"

adb install -r build/maliengine.apk
adb shell am start -W -n $PKG/.MainActivity >/dev/null   # creates web/ and q8real/
adb push web/. $F/web/
adb shell "mkdir -p $F/web/pyodide $F/web/models"
adb push build/probe_ids.json build/jaato_files.json build/agent.zip build/plugin/"$WHEEL" "$SPIKE_BUILD"/bundle.zip "$SPIKE_BUILD"/shims.zip $F/web/
adb push "$TOKENIZER" $F/web/models/tokenizer.json
adb push "$PDIR"/. $F/web/pyodide/
adb shell "[ -f $F/q8real/head.bin ] || cp $WEIGHTS/* $F/q8real/; chmod a+r $F/q8real/*"
# open the folders adb created under web/ to the app (web/ itself is the app's)
adb shell "find $F/web -mindepth 1 -type d -exec chmod 777 {} +"
echo "deployed. Open a page: adb shell am start -n $PKG/.MainActivity --es page <index|jaato|device|bg>.html"
echo "(keep the screen on: adb shell svc power stayon usb. Do not force-stop the app: that unbinds its"
echo " accessibility service until it is switched off and on again in Settings.)"
