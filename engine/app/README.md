# Mali engine app (Android)

The GPU engine (`../bench/layer_vk.c`, built as `libmaliengine.so` with
`-DENGINE_LIB`, interface in `../bench/engine.h`) inside an app whose WebView
runs Python (Pyodide) that calls it **synchronously**, the way a jaato model
provider's `complete()` must. Next step: the jaato provider plugin on top of
`web/engine_client.js`.

```
 Pyodide worker                     page (main thread)              app (Java, JNI)          GPU
 run_sync(engineGenerate(ids)) ─postMessage─► MaliEngine.generate ─► engine thread ─► engine_generate
   (JSPI: the Python stack        ◄─postMessage─ engineToken/Done ◄─ evaluateJavascript ◄─ per-token callback
    suspends until it resolves)
```

| File | What it is |
|---|---|
| `jni/engine_jni.c` | `Engine.nativeOpen` / `nativeGenerate` over `engine.h`; the engine's log goes to `files/engine.log` |
| `app/src/main/java/.../Engine.java`, `MainActivity.java` | WebView serving `files/web/` at `https://appassets.androidplatform.net/`; the `MaliEngine` JavaScript interface (`open`, `generate`), one engine thread, token callbacks back to the page |
| `web/engine_bridge.js` | page side: relays the worker's requests to `MaliEngine` and its callbacks back |
| `web/engine_client.js` | worker side: `engineOpen()`, `engineGenerate(ids, maxNew, stop, onToken)` as promises |
| `web/index.html`, `probe_worker.js` | the probe: Pyodide in a worker, a synchronous Python function blocking on the engine with `pyodide.ffi.run_sync` |
| `web/jaato.html`, `jaato_worker.js`, `jaato_session.py` | a real jaato session in the worker (the WASM spike's bundle), its model the engine through `../jaato-provider-mali-g720` |
| `web/bg.html`, `bg_worker.js` | background probe: worker ticks and back-to-back engine generations while another app is in front |
| `app/src/main/java/.../EngineForegroundService.java` | keeps the process from being frozen while another app is in front |
| `app/src/main/java/com/jaato/a11ybridge/`, `app/src/test/...`, `app/src/main/res/` | **android-bridge's code, copied in** (from commit 193a6f8; android-bridge itself is untouched): the accessibility service, command router, observe / act / settle / screenshot, consent gate and its 26 unit tests. The WebSocket (`WsClient`) is replaced by `transport/LocalChannel.kt`, an in-app channel to this app's page; `BridgeForegroundService` is not copied (`EngineForegroundService` holds the process); its console screen (`MainActivity`) is not copied either: `MainActivity`'s control bar replaces it (status, Stop / Allow control on the bridge's persisted connect desire, Revoke app access, the overlay grant). `tools/bridge_diff.sh` shows every difference. |
| `web/device_client.js`, `device.html`, `device_worker.js` | the worker's side of the device channel (android-bridge's protocol as promises), and a probe: hello, ping, windows, an observe with an empty scope |
| `web/act.html`, `act_worker.js` | a scripted real action, no model: Settings approved, tap the Bluetooth switch with the controller's recovery chain, settle, verify, withdraw the scope |
| `agent/` | **the repository controller's agent, copied in** (from controller/ at commit 382e45f; controller/ is untouched): `a11y/` (grounding, settle policy, act / settle / recover cycle, approval policy, label redaction, fast path, the Android `screen_*` tools, `tree_text`), `a11y-bridge.yaml` (scope, redaction, approval, loop limits). New: `a11y/local_session.py` (the controller's `DeviceSession` over the in-app channel: no WebSocket, no background pump, text only) and `a11y/approval_overlay.py` (approvals asked on the device). Not copied: the console, the WebSocket registry and device selection, screenshot framing and set-of-marks drawing, step dumps. `tools/controller_diff.sh` shows every difference. |
| `web/agent_session.py`, `web/jaato_ws/.jaato/agents/a11y-operator.md`, `.../profiles/mali-g720/operator.yaml` | the agent in the app (from `run_controller.py`): connects the app's own device, opens a jaato session per task (jaato #2796), and gives the model the task, the Android guide and the screen; its persona is the controller's, trimmed for a 4096-token context and naming no tools (the model picks them from their descriptions) |
| `web/runsync_check.py`, `.../profiles/checks/echo-tool.yaml` | check: a synchronous client-tool handler blocks on a coroutine with `run_sync` inside a jaato turn (echo provider, no model) |
| `build.sh`, `build.gradle.kts`, `app/build.gradle.kts` | the engine library with the NDK into `app/src/main/jniLibs`, then the APK with Gradle (android-bridge's build: AGP 8.7.3, Kotlin 2.0.21; debug key) |
| `deploy.sh` | installs the APK, fills `files/web` (plus Pyodide 0.28.3) and `files/q8real` (weights from `export_q8.py`) |

```bash
(cd ../bench && ANDROID_NDK=... ./build.sh)          # shaders first
ANDROID_NDK=... ./build.sh                            # local.properties: sdk.dir
WEIGHTS=/data/local/tmp/q8real SPIKE_BUILD=<jaato>/examples/wasm_spike/build \
  TOKENIZER=<Qwen2.5>/tokenizer.json PROMPT_IDS=<gen_check.py encode output> ./deploy.sh
adb shell svc power stayon usb                        # screen on while plugged in (see below)
adb shell am start -n com.jaato.maliengine/.MainActivity --es page jaato.html   # also while running
adb logcat -s MaliEngine                              # page console lines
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
- **16 KB pages**: Android 17 warned that `libmaliengine.so` was not 16 KB
  aligned (NDK 27 links for 4 KB); linked with `-Wl,-z,max-page-size=16384`
  its LOAD segments are 0x4000-aligned and the warning is gone.
- **Edge to edge** (targetSdk 35): the page started under the status and title
  bars, hiding the first log lines. A WebView ignores its own padding, so the
  app pads a container by the system-bar insets, and has no title bar.
- `am start -S` right after `adb install -r` can deliver the intent to the
  still-running old activity ("intent has been delivered to currently running
  top-most instance") instead of restarting it. The app now loads the requested page in
  its running WebView (`onNewIntent`). **Do not force-stop it**: a force-stop unbinds its
  accessibility service, which the system does not rebind until the user switches it off and
  on again (observed: the setting still listed it, `dumpsys accessibility` showed it unbound).
- **Another app in front freezes the app unless it runs a foreground service**
  (`results/run_background.txt`). Without one, Android froze the process
  (`ActivityManager: freezing …`, then Samsung's `FreecessController: FZ`)
  about 10 s after Settings came to the front, and the engine stopped
  mid-generation until the app came back (a 4.5 s generation took 55 s). With
  `EngineForegroundService` (type `specialUse`, ported from android-bridge) and
  the WebView renderer kept important while hidden, generation continued at
  the same pace through the minute Settings was in front (16 generations of
  ~5.3 s, 90 worker ticks in ~90 s), and the freezer gave up ("skipping
  freeze"). Being merely hidden stopped nothing: the page was `hidden` from the
  start of run 1, and five generations ran at full speed before the freeze.
- **The device half runs inside the app.** android-bridge's accessibility service talks to
  this app's page through `LocalChannel` and the `MaliBridge` JavaScript interface instead of a
  WebSocket, so nothing outside the process can reach it (no socket, and the app has no
  `INTERNET` permission). The WebView refuses any origin but the app's own, since its page can
  control the device. The service must be enabled by the user under Accessibility ("Mali
  engine device control"); the protocol's fail-closed scope and the consent gate (every app
  must be approved on the device) are unchanged. One screen: a native control bar above the
  page shows the status and holds the kill switch (Stop control, which also revokes every
  approved app), so it works whatever the page or the model does.
- **The channel works** (`results/run_device_probe.txt`): the service's `hello` reaches the
  page's worker when the service binds; a `ping` round trip (worker, page, Java, Kotlin
  service and back) takes 9.8 ms; `windows` reports the apps on screen (metadata only); an
  `observe` with no app approved returns no nodes (fail-closed); `window_changed` events
  arrive unprompted.
- **A real action works end to end** (`results/run_act_probe.txt`): Settings approved on the
  tablet (6.6 s), the Bluetooth page observed (86 nodes), the switch tapped, the screen settled
  (1.3 s), and a fresh observe showed it changed. Real screens needed the controller's whole
  recovery chain: the page refreshes while scanning (`STALE`, retried by view id), and Samsung's
  switch does not take clicks itself (`NOT_ACTIONABLE`, tapped by gesture at its centre). The
  same tap raised a "turn Bluetooth off?" dialog in one run and turned Bluetooth off directly
  in the next: the agent must observe after every action. (Bluetooth was off for about 10 s
  in that run and was restored from adb.)
- **The agent runs in the app** (step A, in progress). A synchronous tool handler can block on
  the controller's coroutines with `run_sync` inside a jaato turn (checked with the echo
  provider: a device ping through the in-app bridge in 42 ms). Approvals for risky actions use
  android-bridge's consent card over the app being operated (`ActionApprovals`), or a heads-up
  notification without the overlay grant. Because the controller now shares the bridge's
  package, the copied router strips the app's own package from every scope and refuses
  coordinate gestures while an approval is open or while the app itself is in front, so the
  model can neither read nor tap the app's own control bar, page or approval cards.
- **First runs:** the model reads a ~2,100-token first prompt (persona 446, tools 1,063, posture
  blocks 361, guide 138, task and screen) in 13-14 s. With tools named in the persona, it called
  them by name, which jaato's text-call reader refuses (only offered wire ids count, so markup
  merely quoted cannot run); the persona now names no tool. To "Hello, what can you do?" it
  looked and waited three times before replying (88 s): every call re-reads the whole prompt.
- **Prompt-cache reuse** (`results/run_prefix_reuse.txt`): the engine keeps its KV cache between
  calls and reads only the tokens after the common prefix with what it holds (rounded down to a
  128-token chunk). Every agent call shares the system prompt and tools, so after the first call
  of the app's life a call reads only its new tokens: 0.9-2.8 s instead of 13-18 s. The greeting
  task took 31.8 s instead of 88 s, with the same model calls and reply; `layer_vk reuse` checks
  that a prompt read with reuse gives the same tokens as read whole.
- **Where a task's time goes** (`results/run_task_timing.txt`, the greeting, 31.9 s): model calls
  20.6 s (prompt reading 7.2, generation 13.4); the two waits the model chose 10.2 s, each the
  settle detector's full 5 s hard timeout (it measures quiet from the first in-scope event, and
  with the app itself in front none arrives); every other device request 10-60 ms; jaato under
  1 s in all. The bridge and jaato cost next to nothing: the time is the model's and its choices.
- **The hidden-screen note and a Back guard** (`results/run_hidden_screen.txt`). Told plainly that
  its screen is hidden while the app itself is in front and that waiting will not change it, the
  model answered the greeting in 12.1 s instead of 31.9 s (no waits). Asked to go Home, it
  pressed Back instead, which closed the app's own page, the agent's host; the copied router now
  refuses Back while the app is in front ("go to the Home screen instead"), as it refuses
  gestures. The model then replied instead of going Home: choosing between similar tools is
  this 3B model's weak point.
- **Consent timing and a pinned scope** (`results/run_consent_scope.txt`). The model had been
  given an app's empty screen while its consent question was still open, and wandered (it
  opened Spotify). The copied router now reports in `configure` which apps await the
  operator's answer and sends a `consent` event with the decision; the copied controller
  waits for it before observing, and tells the model plainly when an app was refused. A page
  can pin its scope (`&scope=pkg,pkg`): only those apps are readable or actionable and the
  controller stops following the foreground app. In the lottery task (launcher and Chrome
  pinned) the agent waited for approval at startup and stayed within them; the third screen
  then filled the 4096-token context, which only one step per turn with jaato's GC (#2796)
  will fix.
- **Compact screen text** (`results/run_compact_screen.txt`): no bounds, view ids without their
  package prefix, short class names: a real Settings screen of 22 elements takes 474 tokens
  instead of 1017.
- **Speculative decoding by prompt lookup** (`../bench/results/run_spec_vk.txt`). Each generation
  pass feeds the chosen token plus up to 3 tokens copied from where the last tokens appeared
  earlier in the prompt; the model checks them in the same weight read and keeps those it agrees
  with (greedy: identical tokens, checked; sampling: the same distribution, `tools/check_sampling.py`).
  The matrix-vector kernel has one build per row count (`gemv_qm.comp`), so 2 tokens cost what 1
  does; attention still reads the cache once per row, which is why more proposals do not pay. On
  an agent prompt: 2.25 tokens per pass, about half the generation time; free text gains nothing.

