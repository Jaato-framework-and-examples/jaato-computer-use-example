"""Write the real Qwen2.5-3B weights in the GPU engine's 8-bit format, plus one
text's token embeddings, for `layer_vk real`.

Format (layer_vk quantise(), q_eval.py S8): for each projection, int8 weights
Wq[K][N] (K inputs, N outputs; byte n of a row is output n, so every 4 bytes
are the uint the kernels read) and fp16 scales Sc[K/32][N], one per 32 inputs
and output, symmetric, scale = fp16(max |w| / 127).

OUT_DIR/L<i>.bin, in order: qkv (q|k|v fused, 2048 -> 2560) Wq, Sc, bias (fp16
[2560]); o Wq, Sc; gate Wq, Sc; up Wq, Sc; down Wq, Sc; input norm (fp16 [2048]);
post-attention norm (fp16 [2048]).
OUT_DIR/head.bin: final norm (fp16 [2048]); lm_head (the tied embedding) Wq, Sc.
OUT_DIR/emb.bin: int32 token count n, then the n tokens' embeddings, fp16 [n][2048].
The tokens are the LAST n of the text, as q_eval.py evaluates them.

Usage: python -I export_q8.py WEIGHTS_DIR TOKENIZER_JSON TEXT N OUT_DIR
"""
import os
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_eval import D, L, V, Weights, bf16_to_f32  # noqa: E402


def q8(W):
    """W [N][K] float32 -> (Wq int8 [K][N], Sc fp16 [K/32][N])."""
    n, k = W.shape
    B = W.reshape(n, k // 32, 32)
    sc = (np.abs(B).max(axis=2) / 127.0).astype(np.float16)  # [N][K/32]
    s32 = sc.astype(np.float32)[:, :, None]
    inv = np.divide(1.0, s32, out=np.zeros_like(s32), where=s32 != 0)
    Q = np.clip(np.round(B * inv), -127, 127).astype(np.int8).reshape(n, k)
    return np.ascontiguousarray(Q.T), np.ascontiguousarray(sc.T)


def main():
    wdir, tok_path, text, n, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    os.makedirs(out, exist_ok=True)
    W = Weights(wdir)
    ids = Tokenizer.from_file(tok_path).encode(open(text, encoding="utf-8", errors="replace").read()).ids[-n:]
    E = W.raw("model.embed_tokens.weight")
    with open(os.path.join(out, "emb.bin"), "wb") as f:
        f.write(np.int32(len(ids)).tobytes())
        f.write(bf16_to_f32(E[np.array(ids)]).astype(np.float16).tobytes())
    print(f"{len(ids)} tokens of {os.path.basename(text)}")

    for i in range(L):
        p = f"model.layers.{i}."
        g = lambda name: W.get(p + name)  # noqa: E731
        with open(os.path.join(out, f"L{i}.bin"), "wb") as f:
            qkv = np.concatenate([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")])
            for a in q8(qkv):
                f.write(a.tobytes())
            bias = np.concatenate([g("self_attn.q_proj.bias"), g("self_attn.k_proj.bias"), g("self_attn.v_proj.bias")])
            f.write(bias.astype(np.float16).tobytes())
            for name in ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                for a in q8(g(name + ".weight")):
                    f.write(a.tobytes())
            f.write(g("input_layernorm.weight").astype(np.float16).tobytes())
            f.write(g("post_attention_layernorm.weight").astype(np.float16).tobytes())
        print(f"layer {i + 1}/{L}", flush=True)

    # lm_head: the tied embedding [V][D], quantised in blocks of outputs to bound memory
    Wq = np.empty((D, V), dtype=np.int8)
    Sc = np.empty((D // 32, V), dtype=np.float16)
    for a in range(0, V, 16384):
        b = min(a + 16384, V)
        Wq[:, a:b], Sc[:, a:b] = q8(bf16_to_f32(E[a:b]))
    with open(os.path.join(out, "head.bin"), "wb") as f:
        f.write(W.get("model.norm.weight").astype(np.float16).tobytes())
        f.write(Wq.tobytes())
        f.write(Sc.tobytes())
    print("head written")


if __name__ == "__main__":
    main()
