"""Compare the plugin's tiktoken tokenizer with Hugging Face ``tokenizers`` on
real texts: same ids, and decoding gives the text back.

Usage: python -I tools/check_tokenizer.py TOKENIZER_JSON TEXT_FILE [TEXT_FILE ...]
"""
import os
import sys

from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jaato_provider_mali_g720.tokenizer import QwenTokenizer  # noqa: E402


def main():
    tok_json, *texts = sys.argv[1:]
    ours, ref = QwenTokenizer(tok_json), Tokenizer.from_file(tok_json)
    bad = 0
    for path in texts:
        text = open(path, encoding="utf-8", errors="replace").read()
        a, b = ours.encode(text), ref.encode(text).ids
        first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        same = a == b
        round_trip = ours.decode(a) == text
        bad += not (same and round_trip)
        print(f"{os.path.basename(path)}: {len(b)} tokens; ids {'identical' if same else f'DIFFER (first at {first}, {len(a)} vs {len(b)})'}; "
              f"decode {'gives the text back' if round_trip else 'DIFFERS'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
