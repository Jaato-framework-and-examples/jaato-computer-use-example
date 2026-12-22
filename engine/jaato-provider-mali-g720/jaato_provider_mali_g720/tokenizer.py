"""Qwen2.5's tokenizer on tiktoken (which Pyodide ships compiled).

Qwen2.5 tokenizes with a byte-level BPE (Hugging Face ``tokenizer.json``):
NFC normalisation, one split regex, GPT-2's byte-to-unicode mapping for the
vocabulary, and 22 added special tokens. tiktoken expresses the same thing as
mergeable ranks (token bytes -> id) plus the split regex; for Qwen's
vocabulary the merge order equals the id order. ``tools/check_tokenizer.py``
compares the ids with ``tokenizers`` on real texts.
"""
import json
import unicodedata
from typing import Dict, List

import tiktoken


def _byte_decoder() -> Dict[str, int]:
    """GPT-2's mapping from the printable characters in the vocabulary to bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class QwenTokenizer:
    """Encode / decode Qwen2.5 token ids from its ``tokenizer.json``."""

    def __init__(self, tokenizer_json: str):
        with open(tokenizer_json, encoding="utf-8") as f:
            spec = json.load(f)
        assert spec["normalizer"]["type"] == "NFC", spec["normalizer"]
        split = spec["pre_tokenizer"]["pretokenizers"][0]
        assert split["type"] == "Split" and split["behavior"] == "Isolated", split
        dec = _byte_decoder()
        ranks = {bytes(dec[ch] for ch in tok): i for tok, i in spec["model"]["vocab"].items()}
        self.special: Dict[str, int] = {a["content"]: a["id"] for a in spec["added_tokens"]}
        self._enc = tiktoken.Encoding(name="qwen2.5", pat_str=split["pattern"]["Regex"],
                                      mergeable_ranks=ranks, special_tokens=self.special)

    def encode(self, text: str) -> List[int]:
        """Token ids of text; special tokens written in it (``<|im_start|>`` ...) become their ids."""
        return self._enc.encode(unicodedata.normalize("NFC", text), allowed_special="all")

    def decode(self, ids: List[int]) -> str:
        """Text of ids (special tokens included as their text)."""
        return self._enc.decode(ids)
