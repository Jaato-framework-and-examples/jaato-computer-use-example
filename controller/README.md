# jaato-android-a11y-controller — the daemon-side "mind"

The Python controller half of **jaato-a11y-bridge**. The device
(`jaato-a11y-bridge`, a Kotlin `AccessibilityService`) is a dumb, configurable
mechanism that dials out over a WebSocket; this controller is the mind
(`03-DAEMON_DESIGN.md`): it grounds a vision LLM over a set-of-marks screenshot +
pruned node tree and drives the device through the `observe → plan → act →
settle` loop.

Built on the **jaato SDK** — the LLM rides the jaato daemon, and the device is
driven through client-provided (**host**) tools rather than a bespoke runtime.

## Architecture

```
 ┌───────────────── this process (run_controller.py) ─────────────────┐
 │                                                                    │
 │   IPCClient ──► jaato daemon ──► doubleword / Qwen3-VL              │
 │      ▲   │         (profile: a11y-controller, env-var key)         │
 │      │   │                                                          │
 │  TURN_   │ register_client_tools([screen_tap, screen_type, ...])    │
 │  COMPLETED   send_message(tree + set-of-marks PNG)                  │
 │      │   ▼         (host-tool handler, async, same loop)            │
 │   Controller ──► DeviceSession (req/res mux, event pump, binary)    │
 │                        │                                            │
 └────────────────────────┼───────────────────────────────────────────┘
                          │  wss://…/a11y  (device dials IN)
                    ┌─────▼─────┐
                    │  Android  │  com.jaato.a11ybridge
                    │  device   │  (AccessibilityService)
                    └───────────┘
```

The loop is **computer-use**: each turn the controller pushes a set-of-marks image
+ tree, and the agent drives a full multi-action sequence — every `screen.*` tool
executes on the device (act → await settle → recover → re-observe) and returns the
*fresh* set-of-marks screenshot as its own tool result, so the model sees the effect
of each action and acts again within the same turn until the task is done. Images
reach the model both via `send_message(attachments=)` and as multimodal tool results
(base64-encoded to cross the IPC boundary as JSON).

All policy is daemon-side: selector grounding + recovery (`grounding.py`),
set-of-marks (`annotate.py`), settle authoring + adaptive tuning
(`settle_policy.py`), audit (`audit.py`). The device owns none of it.

## Layout

| path | role |
|------|------|
| `a11y/wire.py` | protocol version, error taxonomy, `DeviceError` (01 §3/§7) |
| `a11y/framing.py` | binary screenshot frame parsing (01 §4) |
| `a11y/protocol.py` | Snapshot/Node/Selector/SettleConfig/Action (01 §8–§11) |
| `a11y/device_session.py` | WS listener + `DeviceSession` req/res mux (03 §2) |
| `a11y/grounding.py` | ref → Selector + recovery (03 §4) |
| `a11y/annotate.py` | set-of-marks + tree text (03 §5) |
| `a11y/settle_policy.py` | SettleConfig authoring + tuner (03 §6) |
| `a11y/audit.py` | append-only action log (03 §9) |
| `a11y/controller.py` | the act→settle→reobserve cycle + loop state |
| `a11y/host_tools.py` | the `screen.*` tool surface (03 §8) |
| `a11y/fastpath.py` | local fast path: simple operator commands run without the model |
| `a11y/redact.py` | label redaction: jaato-premium's analyzer or built-in patterns decide what on-screen text the model doesn't see |
| `a11y/approval.py` | human approval for the model's risky actions |
| `a11y/stepdump.py` | `--dump-steps`: saves each step as the model gets it, for `tools/time_model.py` |
| `a11y/config.py` | loads `a11y-bridge.yaml` (workspace root) |
| `run_controller.py` | entrypoint: listener + jaato client + loop |

## Config

Two files, deliberately separate — one the jaato daemon reads, one only the
controller reads:

- **`.jaato/profiles/a11y-controller.yaml`** — the LLM (jaato *profile*, read by
  the daemon): provider `doubleword`, model `Qwen/Qwen3-VL-235B-A22B-Instruct-FP8`,
  key via `plugin_configs.doubleword.api_key: "${JAATO_DOUBLEWORD_API_KEY}"`
  (env-var interpolation). Set that var in `controller/.env` (git-ignored; copy
  `controller/.env.example`) — `run_controller.py` forwards it to the daemon via
  `env_file`. Lives in `.jaato/` because the framework owns the profile.

  > ⚠️ **`pass://` needs jaato-premium.** This profile used to reference the key
  > as `api_key: "pass://jaato/doubleword/api-key"`. That secret-URI scheme is
  > served by a resolver registered through the `jaato.premium` entry point,
  > which ships only in the private **jaato-premium** package. On a public
  > checkout it fails **silently**: jaato logs a warning and then sends the
  > literal `pass://…` string to the provider *as the API key*, so you get an
  > auth error that never mentions secret resolution (and `jaato-scaffold
  > validate` still passes). The `${JAATO_DOUBLEWORD_API_KEY}` form above avoids
  > that; if you have jaato-premium, `pass://` keeps the key out of the workspace
  > entirely. See the
  > [org-wide note](https://github.com/Jaato-framework-and-examples/.github/blob/main/profile/README.md#-providers-and-api-keys-in-these-examples--read-this-first).
- **`a11y-bridge.yaml`** (workspace root) — the controller's OWN config, read only
  by `a11y/config.py`: the device-facing listener host/port/path, bearer auth,
  **`device.package_scope`** (REQUIRED non-empty — an empty scope keeps the device
  fail-closed), screenshot + redaction policy, loop bounds. NOT in `.jaato/` — that
  directory is reserved for daemon-consumed assets (profiles, agents).

## Run

```bash
PY="$HOME/.local/share/jaato/venv/bin/python"   # your jaato daemon venv

# 1. set device.package_scope in a11y-bridge.yaml (or pass --scope)
# 2. start the controller (autostarts its own daemon on a fresh socket):
$PY run_controller.py "Open Settings and turn Wi-Fi off" \
    --scope com.android.settings -v

# 3. in the device app: set Daemon URL = ws://<this-host>:8765/a11y, enable the
#    AccessibilityService. It dials in; the loop begins.
```

The audit trail lands in `.jaato/logs/a11y-audit.jsonl`.

### Timing a model on real steps

How long one agent step takes depends mostly on the model: how fast it reads
the prompt (screenshot + tree + system prompt) and how fast it writes the tool
call. To measure that on the hardware you care about (a tablet, a laptop, a
cloud API), first save some real steps, then replay them.

**1. Save steps** while driving a device as usual:

```bash
python run_controller.py --dump-steps captures/steps
```

Every `screen_*` result is written to `captures/steps/step-NNN/` exactly as the
model receives it:
- `screen.png`: the set-of-marks screenshot;
- `result.txt`: the tree text, after label redaction;
- `system.txt`: the persona plus the platform guide;
- `tools.json`: the tool definitions;
- `meta.json`.

These are real screenshots, so keep them local. `captures/` is git-ignored.

**2. Replay them** against any OpenAI-compatible server with
[`tools/time_model.py`](../tools/time_model.py). It uses only Python's standard
library, so it runs in Termux too:

```bash
python3 tools/time_model.py captures/steps --url http://127.0.0.1:8080/v1
```

For each step it prints how long the model took to read the prompt, how fast
it wrote, the whole step, and which tool it called. It uses llama.cpp's own
server-side timings when the server reports them. Two modes:
- **`cold`:** nothing reused; e.g. the first step of a session.
- **`warm`:** the system prompt is already cached, as llama.cpp does by
  default; the steady-state cost of a step.

Other options:
- `--no-image`: a tree-only step, no screenshot;
- `--no-tools`: leave the tool definitions out;
- `--runs N`: repeat each measurement;
- `--json FILE`: one JSON line per run.

**On an Android tablet**, a vision model under llama.cpp in Termux is the
quickest test (Termux packages llama.cpp; otherwise build it). It needs a GGUF
model plus its `mmproj` projector file, and `--jinja` for tool calls:

```bash
llama-server -m model.gguf --mmproj mmproj.gguf --jinja --port 8080
python3 time_model.py steps --url http://127.0.0.1:8080/v1
```

Copy `tools/time_model.py` and the `steps` folder to the tablet; nothing else
is needed.

### Local fast path

Once a device is connected, an idle operator line that is **exactly one simple
command** runs straight on the device — no screenshot upload, no model turn:

| platform | commands |
|---|---|
| both | `scroll down/up/left/right`, `page down/up`, `tap <label>` / `click <label>` |
| Android | `back` / `go back`, `home`, `recents` / `recent apps` |
| Windows | `start menu`, `close window`, `switch window` / `alt tab`, `press enter` |

Leading `please` / `can you` and trailing punctuation are ignored; anything else
(compound or fuzzy requests, questions) goes to the model unchanged. Commands
that need a target resolve against a **fresh** observation, and the fast path
**defers rather than guesses**: `tap OK` with two OK buttons on screen, or
`scroll down` with nothing that can scroll down, is handed to the model.
`scroll` picks the largest on-screen container that can move that way; `tap`
matches a label exactly (text or content-description, case-insensitive) and
clicks it or its nearest clickable ancestor. Every local action goes through the
same act → settle → re-observe cycle and audit log as the model's tools. If the
device errors mid-action the outcome is reported, never retried through the
model. The model is told what ran locally at the start of its next turn.

### Label redaction

`packageScope` decides *which* apps the model may see; label redaction decides
what text from an in-scope app it reads. That text reaches the model in two
forms, and each has an owner:

| | with **jaato-premium** (pseudonymization) | without |
|---|---|---|
| **text**: tree, acks, window titles, fast-path notes | the **daemon** swaps sensitive values for reversible placeholders (`<PERSON_1>`), detected by Presidio + spaCy NER | the controller's built-in patterns replace matches with `[redacted:<kind>]` |
| **pixels** of the set-of-marks screenshot | the controller blanks the nodes **premium's own analyzer** flags (premium never touches image bytes) | the controller blanks the nodes the patterns flag |

In premium mode the controller builds premium's analyzer with the same settings
a session gets: `JAATO_REDACTION_LANGUAGE`, `_SPACY_MODEL`, `_ENTITIES`,
`_EXCLUDED_ENTITIES` and `_HELPERS`, taken from the profile `env:`, then
`controller/.env`, then the environment, plus `.jaato/redaction.json`. That
way what is hidden in the text is also hidden in the image.
`jaato-scaffold explain pseudonymization` documents every setting.

- **Choosing the mode:** `redaction.detector` in `a11y-bridge.yaml`.
  - `auto` (default): premium when `jaato-premium[pseudonymization]` is
    installed and `JAATO_REDACTION_ENABLED` isn't false, else the patterns.
  - `premium`: refuse to start without it.
  - `patterns`, or `off`.

  The startup line `[redaction] …` says which mode is active.
- **Fails closed:** if premium is active but its analyzer can't be built (e.g.
  the spaCy model isn't installed), the controller won't start. The daemon
  would refuse the session for the same reason.
- **Pinned on:** the profile sets `JAATO_REDACTION_ENABLED: "true"` in its
  `env:` (validator advice `redaction_not_pinned`), so a session can't switch
  it off through `.env`. Set it to `"false"` there to opt out. Without premium
  installed the setting has no effect.
- **`.jaato/redaction.json`** adds the recognizers premium lacks: `API_KEY`
  (`sk-…`, `ghp_…`, `xoxb-…`, `AKIA…`, `Bearer …`) and `ONE_TIME_CODE` (4–8
  digits, only near a word like *code*, *OTP*, *verification*, *PIN*). Check it
  with `jaato-scaffold validate controller`.
- **Built-in patterns** (`redaction.labels`, used without premium): `secret`,
  `email`, `number` (6+ digits; ISO dates kept) and `url` (off by default).
  Only the matching span is replaced, so the control stays visible and tappable.
  The patterns don't know names or addresses; premium does.
- **What keeps raw labels:** grounding, the fast path's `tap <label>` and the
  audit log, because none of them reach the model.
- **Large containers:** a flagged node covering more than a quarter of the
  screen keeps its pixels, because the text can't be located inside it. Its
  text is still redacted.

**Dates, times and places are readable.** Out of the box premium hides every
entity it supports, including `DATE_TIME` ("12:30", "Today", "Alarm 7:00 AM")
and `LOCATION` ("Paris"). A device agent has to read those, so the profile
excludes both: `JAATO_REDACTION_EXCLUDED_ENTITIES: "DATE_TIME,LOCATION"` in its
`env:`. The text and pixel sides both follow that setting. Remove it if your
use case treats times or places as sensitive. Name detection depends on the
spaCy model: the small `en_core_web_sm` missed "Lucía Navarro" in testing, so
use the default `en_core_web_lg` (or `es_core_news_lg` with `JAATO_REDACTION_LANGUAGE=es`).

### Approving risky actions

The model can be steered by what is on screen (a web page, a message) as easily
as by you. So when it asks for an action that looks irreversible or
outward-facing, the action pauses and the console asks you:

```
[approval needed] the agent wants to tap 'Send' (ref 12) — its label contains 'send'.
Type y to allow once, n to refuse, or anything else to refuse with that as feedback.
```

- **`y`** allows that one action. **`n`**, no answer within `timeout_s`, or quitting
  refuses it. Any other text refuses it and goes to the agent as your feedback
  ("no, reply to Sam instead"), passed through label redaction first.
- **What counts as risky** (mode `risky`, the default):
  - A tap whose target, or a label inside it, contains a word like *send, pay, buy,
    order, delete, remove, uninstall, reset, discard, sign out, allow, accept,
    install, share, post, call*. Add your own with `approval.extra_words`.
  - An *OK / Yes / Continue / Proceed* that confirms such a thing elsewhere on
    screen ("Delete 3 photos?").
  - Submitting a field that isn't a search (a chat box's submit is a send).
  - Unknown targets: a raw-coordinate tap on nothing identifiable, or Enter with
    nothing focused.
  - Mode `all` asks about every action that changes the device; `off` asks about
    nothing.
- **It holds against the model:**
  - Only your console answers, and nothing in a tool call can mark an action
    approved.
  - The question is asked inside the act lock, so actions the model batched after
    it wait their turn.
  - An approval covers the exact target you were shown. If the screen moved while
    you decided, the act fails as STALE instead of being re-resolved, and the agent
    has to ask again.
  - The agent is told not to retry a refused action or reach the same result
    another way.
- **Your own fast-path commands** are not put back to you.
- **With `--once`** there is no console, so anything that needs approval is refused.
- Refusals are recorded in the audit log (`settled_reason: "refused: …"`).
- **Settings:** the `approval` block in `a11y-bridge.yaml` (`mode`, `timeout_s`,
  `extra_words`), or `--approval risky|all|off`.

Classification is label-based, so a risky control with a bland label ("Next" at
the end of a checkout flow) won't trigger it. Use `--approval all` when the stakes
call for it.

Lines typed while the agent is working still steer the running turn. Disable the
fast path with `--no-fast-path` or `loop.fast_path: false` in `a11y-bridge.yaml`.

## Verification status

- **Protocol/policy unit tests** — `pytest tests/` (28 tests: framing, snapshot,
  selector, settle, action, grounding, recovery, annotate, follow-foreground,
  viewport clip, reconnect recovery, single-device, STALE-retry).
- **Device-side end-to-end (mock device)** — `python tools/mock_device_smoke.py`:
  handshake + `pv`, configure, observe + binary-screenshot reunion, set-of-marks,
  act → settle → re-observe, SET_TEXT, audit trail.
- **jaato/LLM side** — `python tools/jaato_connect_smoke.py`: fresh-daemon
  autostart, `a11y-controller` profile + `${JAATO_DOUBLEWORD_API_KEY}` key
  resolution, host-tool dispatch by the vision model.
- **Real hardware** — validated end-to-end: driven a physical Samsung tablet
  (Android 16 / sdk 36) through the computer-use loop over the live WS bridge —
  e.g. locating and opening an app nested inside a home-screen folder, each action
  feeding the fresh set-of-marks screenshot back to the model.

## v1 scope

- Vision grounding uses the bundled screenshot (`format: png`); webp is a later
  bandwidth optimisation once the loop is proven on hardware.
- Settle tuning is adaptive from `settled` telemetry; predicted-consequence
  overrides (`opens_webview`, …) are a follow-up.
- The agent's operating manual is sent as the first message; a `.jaato/agents/`
  persona is a later refinement.
