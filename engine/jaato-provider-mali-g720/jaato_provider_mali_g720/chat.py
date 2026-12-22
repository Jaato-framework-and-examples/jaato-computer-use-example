"""Qwen2.5's chat template (its tokenizer_config.json Jinja template), written
out: system turn (with a "# Tools" section when tools are offered), user and
assistant turns, assistant tool calls as <tool_call> blocks, and tool results
as <tool_response> blocks inside a user turn. tools/check_template.py renders
the original Jinja template on the same inputs and compares."""
import json
from typing import Any, Dict, List, Optional

# The template's own system message when the conversation has none.
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _tojson(x: Any) -> str:
    """Hugging Face's `tojson` filter for chat templates: non-ASCII kept, keys in order."""
    return json.dumps(x, ensure_ascii=False)


def render(system: Optional[str], messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> str:
    """messages: {"role": "user" | "assistant" | "tool", "content": str, "tool_calls": [{"name", "arguments"}]}
    (tool_calls on assistant messages only). tools: OpenAI-style {"type": "function", "function": {...}}.
    Ends with an open assistant turn."""
    sys_text = system if system is not None else QWEN_DEFAULT_SYSTEM
    if tools:
        out = ["<|im_start|>system\n" + sys_text +
               "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"]
        out += ["\n" + _tojson(t) for t in tools]
        out.append("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                   "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
                   "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
    else:
        out = [f"<|im_start|>system\n{sys_text}<|im_end|>\n"]
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "user" or (role == "assistant" and not m.get("tool_calls")):
            out.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
        elif role == "assistant":
            out.append("<|im_start|>assistant" + ("\n" + m["content"] if m.get("content") else ""))
            for c in m["tool_calls"]:
                out.append('\n<tool_call>\n{"name": "' + c["name"] + '", "arguments": ' + _tojson(c["arguments"]) +
                           "}\n</tool_call>")
            out.append("<|im_end|>\n")
        elif role == "tool":
            if i == 0 or messages[i - 1]["role"] != "tool":
                out.append("<|im_start|>user")
            out.append("\n<tool_response>\n" + m["content"] + "\n</tool_response>")
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                out.append("<|im_end|>\n")
        else:
            raise ValueError(f"unknown role {role!r}")
    out.append("<|im_start|>assistant\n")
    return "".join(out)
