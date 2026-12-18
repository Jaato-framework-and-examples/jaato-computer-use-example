"""Save each agent step exactly as the model receives it, for offline timing.

``run_controller.py --dump-steps DIR`` turns this on. Every ``screen_*`` tool
result the model gets — the set-of-marks screenshot and the tree text, after
label redaction — is written to ``DIR/step-NNN/``, next to what the rest of the
request is made of (the system prompt, the tool definitions). Each step folder
is self-contained, so ``tools/time_model.py`` can replay it against any
OpenAI-compatible model server (llama.cpp on a tablet, a cloud API) without the
controller, the device or the jaato daemon.

What a step folder holds:

- ``screen.png`` — the set-of-marks image, byte for byte as sent;
- ``result.txt`` — the tool result text (ack + tree), as sent;
- ``system.txt`` — the operator persona followed by the device's platform guide
  (in a live run the guide arrives as ``connect_device``'s tool result; here it
  is folded into the system prompt, which costs the model the same tokens);
- ``tools.json`` — the ``screen_*`` tool definitions, in OpenAI function format;
- ``meta.json`` — platform, package, snapshot version, node count, image size,
  time.

These are screenshots of a real device. They go to the folder you name and
nowhere else; the default under ``captures/`` is git-ignored.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_CONTROLLER = Path(__file__).resolve().parent.parent
PERSONA = _CONTROLLER / ".jaato" / "agents" / "a11y-operator.md"
GUIDES = Path(__file__).resolve().parent / "guides"


class StepDump:
    """Writes numbered step folders under ``root``."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        existing = [int(p.name[5:]) for p in self.root.glob("step-*") if p.name[5:].isdigit()]
        self._next = max(existing, default=0) + 1

    def record(self, *, platform: str, result_text: str, image_png: Optional[bytes],
               tools: List[Dict[str, Any]], snapshot: Any = None) -> Path:
        step = self.root / f"step-{self._next:03d}"
        self._next += 1
        step.mkdir()
        (step / "result.txt").write_text(result_text, encoding="utf-8")
        if image_png is not None:
            (step / "screen.png").write_bytes(image_png)
        (step / "system.txt").write_text(system_prompt(platform), encoding="utf-8")
        (step / "tools.json").write_text(json.dumps(openai_tools(tools), indent=1),
                                         encoding="utf-8")
        meta: Dict[str, Any] = {
            "platform": platform,
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "image_bytes": len(image_png) if image_png is not None else 0,
            "result_chars": len(result_text),
        }
        if snapshot is not None:
            meta.update(pkg=snapshot.pkg, snapshot_version=snapshot.version,
                        nodes=len(snapshot.nodes), screen=snapshot.screen)
        (step / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return step


def system_prompt(platform: str) -> str:
    """Persona + the platform's operating guide, as one system prompt."""
    parts = [PERSONA.read_text(encoding="utf-8")] if PERSONA.is_file() else []
    guide = GUIDES / f"{platform}.md"
    if guide.is_file():
        parts.append(guide.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def openai_tools(specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Client-tool specs (name/description/parameters/handler) in OpenAI's
    ``tools`` format, handlers dropped."""
    return [{"type": "function", "function": {
        "name": s["name"], "description": s.get("description", ""),
        "parameters": s.get("parameters", {"type": "object", "properties": {}})}}
        for s in specs]

