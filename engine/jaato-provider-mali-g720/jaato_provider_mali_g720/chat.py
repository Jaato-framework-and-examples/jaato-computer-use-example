"""Qwen2.5's chat template (text turns): what its tokenizer_config.json's Jinja
template renders for messages without tools."""
from typing import List, Optional, Tuple

# The template's own system message when the conversation has none.
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def render(system: Optional[str], turns: List[Tuple[str, str]]) -> str:
    """turns: (role, text) with role "user" or "assistant"; ends with an open assistant turn."""
    out = [f"<|im_start|>system\n{system if system is not None else QWEN_DEFAULT_SYSTEM}<|im_end|>\n"]
    for role, text in turns:
        assert role in ("user", "assistant"), role
        out.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    out.append("<|im_start|>assistant\n")
    return "".join(out)
