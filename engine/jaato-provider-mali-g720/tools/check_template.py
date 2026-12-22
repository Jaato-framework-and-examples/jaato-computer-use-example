"""Render Qwen2.5's own chat template (tokenizer_config.json, Jinja, with
Hugging Face's tojson: non-ASCII kept, keys in order) and chat.render on the
same conversations, and compare; then check qwen_tools.parse on good and bad
replies.

Usage: python -I tools/check_template.py TOKENIZER_CONFIG_JSON
"""
import json
import os
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jaato_provider_mali_g720"))
import chat  # noqa: E402
import qwen_tools  # noqa: E402

TAP = {"type": "function", "function": {"name": "t_1a2b3c", "description": "Toca el elemento «índice» en pantalla",
       "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]}}}
DONE = {"type": "function", "function": {"name": "t_9f8e7d", "description": "Finish.",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}}}}
CASES = [
    ("no tools, no system", None, [{"role": "user", "content": "Hello"}], None),
    ("no tools, turns", "Be terse.", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
                                      {"role": "user", "content": "Bluetooth vs Wi-Fi?"}], None),
    ("tools, no system", None, [{"role": "user", "content": "Turn on Bluetooth"}], [TAP, DONE]),
    ("tools, full loop", "You drive a tablet.", [
        {"role": "user", "content": "Turn on Bluetooth"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "t_1a2b3c", "arguments": {"index": 4}}]},
        {"role": "tool", "content": '{"ok": true, "screen": "Bluetooth: Off → On"}'},
        {"role": "assistant", "content": "Tapping both.", "tool_calls": [
            {"name": "t_1a2b3c", "arguments": {"index": 5}}, {"name": "t_9f8e7d", "arguments": {"summary": "done ✓"}}]},
        {"role": "tool", "content": "ok"}, {"role": "tool", "content": "finished"},
        {"role": "user", "content": "Thanks"}], [TAP, DONE]),
]


def main():
    cfg = json.load(open(sys.argv[1]))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    tpl = env.from_string(cfg["chat_template"])
    bad = 0
    for label, system, msgs, tools in CASES:
        jmsgs = ([{"role": "system", "content": system}] if system is not None else []) + [
            dict(m, tool_calls=[{"type": "function", "function": c} for c in m["tool_calls"]]) if m.get("tool_calls")
            else m for m in msgs]
        ref = tpl.render(messages=jmsgs, tools=tools, add_generation_prompt=True)
        ours = chat.render(system, msgs, tools)
        same = ref == ours
        bad += not same
        print(f"template, {label}: {'identical' if same else 'DIFFERENT'}")
        if not same:
            i = next(i for i in range(min(len(ref), len(ours))) if ref[i] != ours[i]) if ref[:len(ours)] != ours[:len(ref)] else min(len(ref), len(ours))
            print(f"  first difference at {i}: ref {ref[i-40:i+40]!r}\n  ours {ours[i-40:i+40]!r}")
    reads = [
        ('<tool_call>\n{"name": "t_1a2b3c", "arguments": {"index": 4}}\n</tool_call>', ("", "", [("t_1a2b3c", {"index": 4})])),
        ('Sure.\n<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call>\n<tool_call>\n{"name": "b", "arguments": {"x": "ñ"}}\n</tool_call>',
         ("Sure.\n", "", [("a", {}), ("b", {"x": "ñ"})])),
        ("plain text, no call", None),
        ('<tool_call>\n{"name": "a", "arguments": {"x": 1}', None),                    # cut off
        ('<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n<tool_call>\n{"name"', None),  # second cut off
        ('<tool_call>\n{"name": "a", "arguments": "x=1"}\n</tool_call>', None),       # arguments not an object
        ('<tool_call>\nnot json\n</tool_call>', None),
    ]
    for text, want in reads:
        got = qwen_tools.parse(text)
        ok = got == want
        bad += not ok
        print(f"parse {text[:45]!r}...: {'as expected' if ok else f'UNEXPECTED {got!r}'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
