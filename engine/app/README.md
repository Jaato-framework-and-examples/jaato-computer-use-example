# Tablet engine app (Android)

The GPU engine (`../bench/layer_vk.c`, built as `libtabletengine.so` with
`-DENGINE_LIB`, interface in `../bench/engine.h`) inside an app whose WebView
runs Python (Pyodide) that calls it **synchronously**, the way a jaato model
provider's `complete()` must. Next step: the jaato provider plugin on top of
`web/engine_client.js`.

```
 Pyodide worker                     page (main thread)              app (Java, JNI)          GPU
 run_sync(engineGenerate(ids)) ─postMessage─► TabletEngine.generate ─► engine thread ─► engine_generate
   (JSPI: the Python stack        ◄─postMessage─ engineToken/Done ◄─ evaluateJavascript ◄─ per-token callback
    suspends until it resolves)
```

| File | What it is |
|---|---|
| `jni/engine_jni.c` | `Engine.nativeOpen` / `nativeGenerate` over `engine.h`; the engine's log goes to `files/engine.log` |
| `src/.../Engine.java`, `MainActivity.java` | WebView serving `files/web/` at `https://appassets.androidplatform.net/`; the `TabletEngine` JavaScript interface (`open`, `generate`), one engine thread, token callbacks back to the page |
| `web/engine_bridge.js` | page side: relays the worker's requests to `TabletEngine` and its callbacks back |
| `web/engine_client.js` | worker side: `engineOpen()`, `engineGenerate(ids, maxNew, stop, onToken)` as promises |
| `web/index.html`, `probe_worker.js` | the probe: Pyodide in a worker, a synchronous Python function blocking on the engine with `pyodide.ffi.run_sync` |
| `build.sh` | APK without Gradle: NDK clang, javac, d8, aapt2, zipalign, apksigner (debug key) |
| `deploy.sh` | installs the APK, fills `files/web` (plus Pyodide 0.28.3) and `files/q8real` (weights from `export_q8.py`) |

```bash
(cd ../bench && ANDROID_NDK=... ./build.sh)          # shaders first
ANDROID_NDK=... ANDROID_SDK=... ./build.sh
PROMPT_IDS=<gen_check.py encode output> WEIGHTS=/data/local/tmp/q8real ./deploy.sh
adb shell svc power stayon usb                        # screen on while plugged in (see below)
adb shell am start -S -n com.jaato.tabletengine/.MainActivity
adb logcat -s TabletEngine                            # page console lines
```

## Findings (`results/run_jspi_probe.txt`)

- **The probe generates the same tokens as `layer_vk gen`**: the agent-step
  prompt (`../bench/prompts/agent_wifi.txt`, 341 tokens) gives the same 13 tokens,
  `{"tool": "tap", "index": 4}<|im_end|>`, in two runs. A call takes 3.4-3.8 s:
  the prompt 2.2-2.5 s, 13 tokens 1.21-1.28 s (91-93 ms GPU per step). Pyodide
  loads in 1.4-3.5 s, the weights in 1.8-2.4 s.
- **SharedArrayBuffer is not available in Android WebView** (the first design:
  the worker blocking in `Atomics.wait`). With COOP/COEP headers on every
  response the page still reports `crossOriginIsolated=false` and no
  `SharedArrayBuffer` (WebView 159). A Chromium thread from 2020 says WebView
  does not support COOP and that SharedArrayBuffer never worked in it.
- **JSPI is available** in this WebView (`WebAssembly.Suspending`, `promising`,
  in workers too), and Pyodide 0.28.3's `run_sync` blocks a synchronous Python
  call on a promise, provided the call runs under `runPythonAsync` (the jaato
  WASM spike enters jaato that way; its inline thread-pool shim keeps provider
  calls on the same stack).
- **File access, measured** (`EACCES` from the app): folders the adb shell user
  creates in the app's `Android/data` directory are `drwxrws--- shell`, closed
  to the app, so the app creates `web/` and `q8real/` itself; files `cp`
  creates are `-rw-rw----` and need `chmod a+r` (`adb push` makes them
  `-rw-rw-rw-`). `deploy.sh` does both.
- **With the screen off nothing runs**: logcat showed the activity stopped and
  Samsung's process freezer freezing the app (`FreecessController: FZ`).
- **16 KB pages**: Android 17 warned that `libtabletengine.so` was not 16 KB
  aligned (NDK 27 links for 4 KB); linked with `-Wl,-z,max-page-size=16384`
  its LOAD segments are 0x4000-aligned and the warning is gone.
- **Edge to edge** (targetSdk 35): the page started under the status and title
  bars, hiding the first log lines. A WebView ignores its own padding, so the
  app pads a container by the system-bar insets, and has no title bar.
- `am start -S` right after `adb install -r` can deliver the intent to the
  still-running old activity ("intent has been delivered to currently running
  top-most instance") instead of restarting it: `am force-stop` first.
