"""Reading Qwen2.5's tool calls out of its text: <tool_call>{"name": ...,
"arguments": {...}}</tool_call> blocks, all or nothing (the rule of jaato's
_text_tool_calls: if any markup is left over or a block does not parse,
nothing is read, so a reply cut off mid-call never runs half a call)."""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

MARKERS = ("<tool_call>",)
_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse(text: str) -> Optional[Tuple[str, str, List[Tuple[str, Dict[str, Any]]]]]:
    """(text before the first call, other text outside the calls (stripped), [(name, arguments)])
    when text holds at least one complete, well-formed call and no stray markup; else None."""
    blocks = list(_BLOCK.finditer(text))
    if not blocks:
        return None
    calls = []
    for b in blocks:
        try:
            obj = json.loads(b.group(1))
        except json.JSONDecodeError:
            return None
        if not (isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict)
                and set(obj) == {"name", "arguments"}):
            return None
        calls.append((obj["name"], obj["arguments"]))
    rest = _BLOCK.sub("\x00", text)
    if "<tool_call>" in rest or "</tool_call>" in rest:
        return None
    before, _, after = rest.partition("\x00")
    return before, after.replace("\x00", "").strip(), calls
