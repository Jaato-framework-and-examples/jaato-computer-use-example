"""Two jaato sessions whose model is the GPU engine (one question; one task
with a client tool, tap): profile `chat` of
the set `mali-g720` (jaato_ws/.jaato/profiles/mali-g720/chat.yaml; provider
mali_g720, plugins: [] = jaato's core alone), run by jaato_worker.js under
runPythonAsync. Based on the WASM spike's web/probe.py (same shims, same
InProcessClient)."""
import os
import sys
import time
import traceback

sys.path[:0] = ["/shims", "/src"]
os.chdir("/ws")
os.environ["JAATO_PROFILE_SET"] = "mali-g720"
import wasm_http  # noqa: E402,F401 - patches httpx on import
import wasm_threads  # noqa: E402,F401 - patches threading on import
from jaato_embedded.client import InProcessClient  # noqa: E402


CHAT = "In one paragraph, explain how Bluetooth differs from Wi-Fi for someone who is not technical."
SCREEN_LINES = ['[0] header "Connections"', '[1] button "Navigate up" tappable',
                '[2] switch "Wi-Fi" on tappable', '[3] switch "Bluetooth" {bt} tappable',
                '[4] switch "Flight mode" off tappable']
SCREEN = ("Task: turn on Bluetooth. Call the tap tool with the right element; when the tool result shows the "
          "new screen, answer in one sentence whether the task is done.\n\nScreen (app: Settings, page: "
          "Connections):\n" + "\n".join(SCREEN_LINES).format(bt="off"))
TAPS = []
STATE = {"bt": "off"}


def tap(args):
    """The device: a synchronous client tool, as in the WASM spike's probe. A made-up screen whose
    Bluetooth switch toggles on every tap of [3]; returns the whole new screen."""
    TAPS.append(args)
    if args.get("index") == 3:
        STATE["bt"] = "on" if STATE["bt"] == "off" else "off"
    return {"screen": "\n".join(SCREEN_LINES).format(bt=STATE["bt"])}


TAP_TOOL = {"name": "tap", "description": "Tap the screen element with the given index.",
            "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]},
            "handler": tap, "auto_approve": True}


async def scenario(label, prompt, client_tools=None):
    t = time.time()
    try:
        async with InProcessClient.session(profile="chat", workspace_path="/ws", config_root="/ws/.jaato",
                                           env_file=None, client_tools=client_tools) as s:
            print(f"[{label}] session opened in {time.time() - t:.1f} s")
            t = time.time()
            reply = await s.ask(prompt)
            print(f"[{label}] {time.time() - t:.1f} s; taps {TAPS}\n[{label}] reply: {reply}")
    except BaseException as e:
        print(f"[{label}] FAIL {type(e).__name__}: {e}")
        print("".join(traceback.format_exception(e)[-14:]))

await scenario("chat", CHAT)  # noqa: F704 - top-level await (runPythonAsync)
await scenario("tool", SCREEN, [TAP_TOOL])  # noqa: F704
