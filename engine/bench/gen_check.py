"""Prompt ids for `layer_vk gen`, and a check of what it generated against the
float model.

encode: the prompt file's token ids (the file carries its own chat template) as
        int32 count + ids, the input of `layer_vk gen`.
check:  runs the float model (q_eval.py's numpy implementation) over prompt +
        generated tokens and, at every generated position, compares the
        engine's token with the float model's most likely one; where they
        differ, prints the float model's logit gap between the two (a near-tie
        is a rounding difference, a large gap a bug). Prints the decoded text.

Usage: python -I gen_check.py encode TOKENIZER_JSON PROMPT_TXT IDS_OUT
       python -I gen_check.py check WEIGHTS_DIR TOKENIZER_JSON PROMPT_IDS GEN_IDS
"""
import os
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_eval import L, Weights, bf16_to_f32, layer_forward, logits, rmsnorm  # noqa: E402


def read_ids(path):
    a = np.fromfile(path, dtype=np.int32)
    assert a[0] == len(a) - 1, path
    return a[1:]


def main():
    mode = sys.argv[1]
    if mode == "encode":
        tok_path, prompt, out = sys.argv[2:5]
        ids = Tokenizer.from_file(tok_path).encode(open(prompt, encoding="utf-8").read()).ids
        np.array([len(ids)] + ids, dtype=np.int32).tofile(out)
        print(f"{len(ids)} prompt tokens -> {out}")
        return
    wdir, tok_path, pid_path, gid_path = sys.argv[2:6]
    tok = Tokenizer.from_file(tok_path)
    prompt, gen = read_ids(pid_path), read_ids(gid_path)
    n, g = len(prompt), len(gen)
    print(f"engine output ({g} tokens):\n{tok.decode(gen.tolist(), skip_special_tokens=False)}\n")
    W = Weights(wdir)
    seq = np.concatenate([prompt, gen[:-1]])  # positions n-1 .. n+g-2 predict the generated tokens
    hs = {"S0": {"x": bf16_to_f32(W.raw("model.embed_tokens.weight")[seq])}}
    for i in range(L):
        layer_forward(i, W, hs, ["S0"], {})
    normed = rmsnorm(hs["S0"]["x"], W.get("model.norm.weight"))
    lg = logits(W, normed[n - 1:], "S0", {}, {})
    ref = lg.argmax(axis=1)
    same = int((ref == gen).sum())
    first = next((i for i in range(g) if ref[i] != gen[i]), None)
    print(f"float model's top-1 == engine's token at {same} of {g} generated positions"
          + ("" if first is None else f"; first difference at position {first}"))
    for i in np.nonzero(ref != gen)[0][:10]:
        print(f"  position {i}: engine {tok.decode([int(gen[i])])!r}, float {tok.decode([int(ref[i])])!r},"
              f" float logit gap {lg[i, ref[i]] - lg[i, gen[i]]:.3f}")


if __name__ == "__main__":
    main()
