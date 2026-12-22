"""The GPU engine as seen from the Pyodide worker: synchronous calls over the
worker's promise API (engine/app/web/engine_client.js), blocked on with
pyodide.ffi.run_sync. The calling stack must have been entered through
runPythonAsync (JSPI)."""
from typing import List, Tuple

import js
from pyodide.ffi import run_sync, to_js

_ctx = None  # the engine's context size, once open


def open_engine() -> int:
    """Loads the weights once per page; returns the engine's context size (tokens)."""
    global _ctx
    if _ctx is None:
        _ctx = int(run_sync(js.engineOpen()).ctx)
    return _ctx


def generate(ids: List[int], max_new: int, stop: List[int],
             sampling: List[float]) -> Tuple[List[int], float, float, int, int]:
    """Generation after ids; sampling = [temperature, top_k, top_p, repetition_penalty, seed] (engine.h).
    Returns (new tokens, prompt ms, generation ms, prompt tokens reused from the engine's cache,
    generation passes: fewer than the new tokens when speculative passes kept proposals)."""
    r = run_sync(js.engineGenerate(to_js(ids), max_new, to_js(stop), to_js(sampling)))
    return [int(t) for t in r.tokens], float(r.promptMs), float(r.genMs), int(r.promptReused), int(r.genPasses)
