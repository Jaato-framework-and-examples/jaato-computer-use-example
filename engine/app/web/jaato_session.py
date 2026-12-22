"""A two-turn jaato session whose model is the GPU engine (provider mali_g720),
run by jaato_worker.js under runPythonAsync. Based on the WASM spike's
web/probe.py (same shims, same InProcessClient)."""
import os
import sys
import time
import traceback

sys.path[:0] = ["/shims", "/src"]
os.chdir("/ws")
import wasm_http  # noqa: E402,F401 - patches httpx on import
import wasm_threads  # noqa: E402,F401 - patches threading on import
from jaato_embedded.client import InProcessClient  # noqa: E402

from jaato_provider_mali_g720 import MODEL  # noqa: E402

PROMPTS = ["In one paragraph, explain how Bluetooth differs from Wi-Fi for someone who is not technical.",
           "Now say it in one sentence."]

t = time.time()
try:
    async with InProcessClient.session(  # noqa: F704 - top-level await (runPythonAsync)
            plugins=[], workspace_path="/ws", config_root="/ws/.jaato", env_file=None,
            suppress_base_instructions=True, system_instructions="You are a helpful assistant.",
            provider="mali_g720", model=MODEL,
            plugin_configs={"mali_g720": {"tokenizer": "/models/tokenizer.json", "max_new_tokens": 256}}) as s:
        print(f"[session] opened in {time.time() - t:.1f} s (engine weights included)")
        for p in PROMPTS:
            t = time.time()
            reply = await s.ask(p)  # noqa: F704
            print(f"[user] {p}\n[model, {time.time() - t:.1f} s] {reply}")
except BaseException as e:
    print(f"[session] FAIL {type(e).__name__}: {e}")
    print("".join(traceback.format_exception(e)[-14:]))
