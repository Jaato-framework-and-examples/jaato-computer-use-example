#!/usr/bin/env python3
"""Time a model on real agent steps saved by ``run_controller.py --dump-steps``.

Replays each saved step against an OpenAI-compatible chat endpoint (llama.cpp's
``llama-server``, MLC, vLLM, a cloud API) and reports what one agent step costs:
how long the model takes to read the prompt (time to first token), how fast it
writes, and the whole step. Standard library only, so it runs anywhere Python
does, Termux on a phone or tablet included.

    python3 tools/time_model.py captures/steps --url http://127.0.0.1:8080/v1 --model qwen

Each step is sent the way the controller's agent sees it: the system prompt
(operator persona + the platform guide), the operator's task, then the step's
tool result as a user message (tree text + set-of-marks screenshot), with the
``screen_*`` tools offered. A live run delivers the result as a tool message;
many local servers don't accept images in tool messages, and the tokens are the
same, so a user message is used here.

Two modes, because a model server can reuse what it already read:

- ``cold``: every run starts with a fresh line, so nothing is reused. The cost
  of a step when nothing is cached (the first step of a session, or a server
  without prefix caching).
- ``warm``: one unmeasured request first reads the system prompt and task; the
  measured runs then differ only after them. The steady-state cost of a step
  on a server that caches the common prefix, as llama.cpp does by default.

Prompt-processing numbers come from the server's own ``timings`` when it
reports them (llama.cpp does), otherwise from the time to first token, which
also includes the network and any queueing.

Options worth knowing: ``--no-image`` measures a tree-only step (no
screenshot), ``--no-tools`` leaves the tool definitions out, ``--runs`` repeats
each measurement, ``--json`` writes one JSON line per run.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_TASK = "Open the Settings app and turn on Wi-Fi."


# --- loading steps ------------------------------------------------------------

def find_steps(paths: Iterable[str]) -> List[Path]:
    """Step folders: each path is a step (has result.txt) or holds step-*/."""
    steps: List[Path] = []
    for p in map(Path, paths):
        if (p / "result.txt").is_file():
            steps.append(p)
        else:
            steps.extend(sorted(d for d in p.glob("step-*") if (d / "result.txt").is_file()))
    return steps


def load_step(step: Path) -> Dict[str, Any]:
    png = step / "screen.png"
    tools = step / "tools.json"
    meta = step / "meta.json"
    return {
        "name": step.name,
        "system": (step / "system.txt").read_text(encoding="utf-8")
        if (step / "system.txt").is_file() else "",
        "result": (step / "result.txt").read_text(encoding="utf-8"),
        "image_b64": base64.b64encode(png.read_bytes()).decode("ascii") if png.is_file() else None,
        "tools": json.loads(tools.read_text(encoding="utf-8")) if tools.is_file() else [],
        "meta": json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {},
    }


# --- building the request ---------------------------------------------------

def build_request(step: Dict[str, Any], *, model: str, task: str, max_tokens: int,
                  image: bool, tools: bool, salt: str = "", salt_at: str = "start",
                  stream: bool = True) -> Dict[str, Any]:
    """The chat request for one step. ``salt`` is a short unique line that
    stops a server from reusing an earlier, identical prompt: at the start
    (``cold``: nothing reusable) or at the step (``warm``: the system prompt
    and task stay reusable)."""
    system = step["system"]
    step_text = "Result of your last action:\n" + step["result"]
    if salt and salt_at == "start":
        system = f"[{salt}]\n{system}"
    elif salt:
        step_text = f"[{salt}]\n{step_text}"
    content: Any = step_text
    if image and step["image_b64"]:
        content = [{"type": "text", "text": step_text},
                   {"type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + step["image_b64"]}}]
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": task},
                     {"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if tools and step["tools"]:
        body["tools"] = step["tools"]
    return body


def priming_request(step: Dict[str, Any], *, model: str, task: str, tools: bool) -> Dict[str, Any]:
    """Reads the system prompt and task once (``warm`` mode), writes 1 token."""
    body = build_request(step, model=model, task=task, max_tokens=1, image=False,
                         tools=tools, stream=False)
    body["messages"] = body["messages"][:2]
    return body


# --- sending and measuring --------------------------------------------------

def post(url: str, body: Dict[str, Any], api_key: Optional[str], timeout: float):
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    return urllib.request.urlopen(req, timeout=timeout)


def measure(resp, t0: float) -> Dict[str, Any]:
    """Read a streamed (SSE) response and time it."""
    first: Optional[float] = None
    chunks = 0
    text: List[str] = []
    tool_names: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        timings = chunk.get("timings") or timings
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            got = False
            if delta.get("content"):
                text.append(delta["content"])
                got = True
            for call in delta.get("tool_calls") or []:
                name = (call.get("function") or {}).get("name")
                if name:
                    tool_names.append(name)
                got = True
            if got:
                chunks += 1
                if first is None:
                    first = time.monotonic()
    end = time.monotonic()
    first = first or end
    out: Dict[str, Any] = {
        "ttft_s": first - t0,
        "total_s": end - t0,
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
        "output_tokens": usage.get("completion_tokens") or timings.get("predicted_n") or chunks,
        "tool_calls": tool_names,
        "text": "".join(text)[:200],
    }
    gen_s = end - first
    if out["output_tokens"] and out["output_tokens"] > 1 and gen_s > 0:
        out["output_tok_s"] = (out["output_tokens"] - 1) / gen_s
    if out["prompt_tokens"] and out["ttft_s"] > 0:
        out["prompt_tok_s"] = out["prompt_tokens"] / out["ttft_s"]
    if timings:  # llama.cpp: the server's own clock, no network in it
        out["server"] = {k: timings.get(k) for k in
                         ("prompt_n", "prompt_ms", "prompt_per_second",
                          "predicted_n", "predicted_ms", "predicted_per_second")}
    return out


def run_once(args, body: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.monotonic()
    with post(args.url, body, args.api_key, args.timeout) as resp:
        return measure(resp, t0)


# --- reporting ------------------------------------------------------------------

def fmt(r: Dict[str, Any]) -> str:
    s = r.get("server")
    if s and s.get("prompt_ms") is not None:
        read = (f"read {s['prompt_n']} tok in {s['prompt_ms'] / 1000:.2f} s "
                f"({s['prompt_per_second']:.0f} tok/s, server)")
        write = (f"wrote {s['predicted_n']} tok at {s['predicted_per_second']:.1f} tok/s"
                 if s.get("predicted_per_second") else f"wrote {r['output_tokens']} tok")
    else:
        pt = r["prompt_tokens"]
        read = (f"first token after {r['ttft_s']:.2f} s"
                + (f" ({pt} tok, ~{r['prompt_tok_s']:.0f} tok/s)" if pt and "prompt_tok_s" in r else ""))
        write = (f"wrote {r['output_tokens']} tok"
                 + (f" at {r['output_tok_s']:.1f} tok/s" if "output_tok_s" in r else ""))
    act = ", ".join(r["tool_calls"]) or ("text: " + repr(r["text"][:40]) if r["text"] else "nothing")
    return f"{read}; {write}; step {r['total_s']:.2f} s; -> {act}"


def summarize(rows: List[Dict[str, Any]]) -> None:
    print("\nmedians")
    for mode in ("cold", "warm"):
        sel = [r for r in rows if r["mode"] == mode and "error" not in r]
        if not sel:
            continue
        med = lambda k: statistics.median(r[k] for r in sel)  # noqa: E731
        print(f"  {mode}: step {med('total_s'):.2f} s, first token {med('ttft_s'):.2f} s"
              + (f", writing {statistics.median(r['output_tok_s'] for r in sel if 'output_tok_s' in r):.1f} tok/s"
                 if any("output_tok_s" in r for r in sel) else "")
              + f"  ({len(sel)} runs)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", help="step folders, or folders holding step-*/")
    ap.add_argument("--url", required=True,
                    help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="local", help="model name to send (default: local)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"),
                    help="bearer key (default: $OPENAI_API_KEY; local servers need none)")
    ap.add_argument("--task", default=DEFAULT_TASK, help="the operator's task text")
    ap.add_argument("--mode", choices=["cold", "warm", "both"], default="both")
    ap.add_argument("--runs", type=int, default=2, help="measured runs per step and mode")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--no-image", action="store_true", help="tree only: leave the screenshot out")
    ap.add_argument("--no-tools", action="store_true", help="leave the tool definitions out")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per request")
    ap.add_argument("--json", metavar="FILE", help="append one JSON line per run")
    args = ap.parse_args(argv)

    steps = find_steps(args.steps)
    if not steps:
        print("no steps found (expected step folders with result.txt)", file=sys.stderr)
        return 2
    modes = ["cold", "warm"] if args.mode == "both" else [args.mode]
    image, tools = not args.no_image, not args.no_tools
    print(f"{len(steps)} step(s) -> {args.url} model={args.model} "
          f"image={'yes' if image else 'no'} tools={'yes' if tools else 'no'}")
    rows: List[Dict[str, Any]] = []
    out = open(args.json, "a", encoding="utf-8") if args.json else None
    try:
        for path in steps:
            step = load_step(path)
            m = step["meta"]
            print(f"\n{step['name']}  {m.get('platform', '?')} {m.get('pkg', '')}  "
                  f"{m.get('nodes', '?')} nodes, image {m.get('image_bytes', 0) // 1024} KB")
            for mode in modes:
                if mode == "warm":
                    try:
                        with post(args.url, priming_request(step, model=args.model,
                                  task=args.task, tools=tools), args.api_key, args.timeout) as r:
                            r.read()
                    except (urllib.error.URLError, OSError) as exc:
                        print(f"  warm  priming failed: {exc}")
                        continue
                for i in range(1, args.runs + 1):
                    salt = f"{mode} run {i} {time.time_ns() % 10**9}"
                    body = build_request(step, model=args.model, task=args.task,
                                         max_tokens=args.max_tokens, image=image, tools=tools,
                                         salt=salt, salt_at="start" if mode == "cold" else "step")
                    try:
                        r = run_once(args, body)
                        line = fmt(r)
                    except urllib.error.HTTPError as exc:
                        r = {"error": f"HTTP {exc.code}: {exc.read()[:300]!r}"}
                        line = r["error"]
                    except (urllib.error.URLError, OSError, ValueError) as exc:
                        r = {"error": str(exc)}
                        line = r["error"]
                    r.update(step=step["name"], mode=mode, run=i, image=image, tools=tools)
                    rows.append(r)
                    print(f"  {mode:4}  run {i}: {line}")
                    if out:
                        out.write(json.dumps(r) + "\n")
    finally:
        if out:
            out.close()
    summarize(rows)
    return 1 if rows and all("error" in r for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
