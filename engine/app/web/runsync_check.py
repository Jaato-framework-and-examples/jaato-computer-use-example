"""Check: inside a real jaato turn, a SYNCHRONOUS client-tool handler can block on a Python
coroutine with pyodide.ffi.run_sync (JSPI), the coroutine itself awaiting the device channel
(a ping through the in-app bridge). The controller's handlers are async and jaato's in-process
executor does not await handlers (WASM spike), so this is how they would be wrapped.
Profile checks/echo-tool: the echo provider calls `probe` once, no model."""
import os
import sys
import time
import traceback

sys.path[:0] = ["/shims", "/src"]
os.chdir("/ws")
os.environ["JAATO_PROFILE_SET"] = "checks"
import wasm_http  # noqa: E402,F401
import wasm_threads  # noqa: E402,F401
import js  # noqa: E402
from pyodide.ffi import run_sync  # noqa: E402
from jaato_embedded.client import InProcessClient  # noqa: E402

CALLS = []


async def probe_async(args):
    """What the controller's handlers are: a coroutine awaiting the device."""
    t = time.time()
    hello = await js.deviceConnect()
    pong = await js.deviceRequest("ping")
    return {"platform": str(hello.platform), "ping_t": int(pong.t), "ms": round((time.time() - t) * 1000)}


def probe(args):
    """The synchronous wrapper jaato's executor calls: blocks on the coroutine with run_sync."""
    r = run_sync(probe_async(args))
    CALLS.append(r)
    return r


TOOL = {"name": "probe", "description": "Ping the device.", "parameters": {"type": "object", "properties": {}},
        "handler": probe, "auto_approve": True}

t = time.time()
try:
    async with InProcessClient.session(profile="echo-tool", workspace_path="/ws", config_root="/ws/.jaato",  # noqa: F704
                                       env_file=None, client_tools=[TOOL]) as s:
        reply = await s.ask("go")  # noqa: F704
    ok = len(CALLS) == 1 and CALLS[0]["platform"] == "android"
    print(f"[runsync] {'OK' if ok else 'FAIL'} in {time.time() - t:.1f} s: handler results {CALLS}; reply {reply!r}")
except BaseException as e:
    print(f"[runsync] FAIL {type(e).__name__}: {e}")
    print("".join(traceback.format_exception(e)[-10:]))
