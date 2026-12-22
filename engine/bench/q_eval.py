"""How much does each quantization scheme damage Qwen2.5-3B's predictions?

Runs the real Qwen2.5-3B-Instruct weights (bf16 safetensors, memory-mapped)
through a plain numpy implementation of the model, one layer at a time, so only
one layer's weights are in RAM. Every scheme's hidden states go through each
layer before the next layer is loaded.

Schemes (applied to every projection: q, k, v, o, gate, up, down and lm_head):
  S0  float32 reference
  S1  int8 weights, one scale per matrix (NNAPI FULLY_CONNECTED); float activations
  S2  int8 weights, one scale per output channel (1x1 CONV_2D route); float activations
  S3  S1 + int8 activations, one static scale per tensor, at the projection's input
      and output (exactly what the NPU graph does)
  S4  S2 + the same static int8 activations
  S5  4-bit weights in blocks of 32 + int8 activations per block of 32 (the CPU
      generation kernel)
  S8  the GPU engine's 8-bit format: int8 weights, one fp16 scale per 32 inputs and
      output, symmetric, converted to fp16 as loaded; fp16 activations, RMSNorm
      sums in fp32 (layer_vk q8)
Static activation ranges (S3, S4) are calibrated on separate text with the float model.

Metrics vs S0, per evaluation text: mean KL divergence of the next-token
distribution, top-1 agreement, and perplexity on the text itself.

Usage: python -I q_eval.py WEIGHTS_DIR TOKENIZER_JSON CALIB_TXT EVAL_TXT [EVAL_TXT ...]
With ENGINE_LOGITS=<eval file name>=<path>[,...], logits computed by the tablet
engine (layer_vk real, fp16 [n][151936]) are compared with the float model too.
"""
import json
import os
import sys
import time

import numpy as np
from tokenizers import Tokenizer

D, L, NH, NKV, HD, FF, V = 2048, 36, 16, 2, 128, 11008, 151936
EPS, THETA = 1e-6, 1e6
SCHEMES = ["S0", "S1", "S2", "S3", "S4", "S5"]
if os.environ.get("SCHEMES"):
    SCHEMES = os.environ["SCHEMES"].split(",")
F16 = {"S6", "S7", "S8"}  # fp16 through the graph (S6 naive RMSNorm, S7 overflow-safe RMSNorm, S8 GPU engine)
RESID_MAX = {}  # scheme -> largest |residual| seen
MAX_TOK = {"calib": 384, "eval": 512}
CHUNK = 64  # tokens per logits chunk


# ---- safetensors (bf16) ---------------------------------------------------------
class Weights:
    def __init__(self, wdir):
        idx = json.load(open(os.path.join(wdir, "model.safetensors.index.json")))
        self.loc, self.maps = {}, {}
        for fname in sorted(set(idx["weight_map"].values())):
            path = os.path.join(wdir, fname)
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self.maps[fname] = mm
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                assert meta["dtype"] == "BF16", (name, meta["dtype"])
                a, b = meta["data_offsets"]
                self.loc[name] = (fname, 8 + n + a, 8 + n + b, meta["shape"])

    def raw(self, name):  # uint16 view, no copy
        fname, a, b, shape = self.loc[name]
        return self.maps[fname][a:b].view(np.uint16).reshape(shape)

    def get(self, name):  # float32 copy
        return bf16_to_f32(self.raw(name))


def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


# ---- quantizers -------------------------------------------------------------------
# Each quantizer makes one working copy and works in place (memory is tight).
def wq_tensor(W):  # asymmetric int8, one scale for the whole matrix
    mn, mx = min(float(W.min()), 0.0), max(float(W.max()), 0.0)
    s = np.float32((mx - mn) / 255.0)
    zp = np.float32(np.round(-mn / s))
    Q = W / s
    np.round(Q, out=Q); Q += zp; np.clip(Q, 0, 255, out=Q); Q -= zp; Q *= s
    return Q


def wq_channel(W):  # symmetric int8 per output row
    s = (np.abs(W).max(axis=1, keepdims=True) / 127.0).astype(np.float32)
    s[s == 0] = 1.0
    Q = W / s
    np.round(Q, out=Q); np.clip(Q, -127, 127, out=Q); Q *= s
    return Q


def wq_q4(W):  # 4-bit, blocks of 32 along the input dimension, values in [-8, 7]
    r, c = W.shape
    d = (np.abs(W.reshape(r, c // 32, 32)).max(axis=2, keepdims=True) / 7.0).astype(np.float32)
    d[d == 0] = 1.0
    Q = W.reshape(r, c // 32, 32) / d
    np.round(Q, out=Q); np.clip(Q, -8, 7, out=Q); Q *= d
    return Q.reshape(r, c)


def wq_q8_32(W):  # the GPU engine's 8-bit format (layer_vk quantise()): symmetric, blocks of 32 inputs
    r, c = W.shape
    d = to16(np.abs(W.reshape(r, c // 32, 32)).max(axis=2, keepdims=True) / 127.0)  # fp16 scale
    inv = np.where(d == 0, 0.0, 1.0 / np.where(d == 0, 1.0, d)).astype(np.float32)
    Q = W.reshape(r, c // 32, 32) * inv
    np.round(Q, out=Q); np.clip(Q, -127, 127, out=Q); Q *= d
    return to16(Q.reshape(r, c))  # the kernel's fp16 product q * scale


def aq_static(x, rng):  # asymmetric int8, one static scale for the tensor
    mn, mx = min(rng[0], 0.0), max(rng[1], 0.0)
    s = (mx - mn) / 255.0
    zp = np.round(-mn / s)
    return ((np.clip(np.round(x / s) + zp, 0, 255) - zp) * s).astype(np.float32)


def aq_block(x):  # int8 per block of 32 along the last dimension, dynamic
    n, c = x.shape
    B = x.reshape(n, c // 32, 32)
    d = np.abs(B).max(axis=2, keepdims=True) / 127.0
    d[d == 0] = 1.0
    return (np.clip(np.round(B / d), -127, 127) * d).reshape(n, c).astype(np.float32)


def to16(a):  # round to fp16 and back (fp16 storage, values as the NPU sees them)
    return a.astype(np.float16).astype(np.float32)


WQ = {"S1": wq_tensor, "S2": wq_channel, "S3": wq_tensor, "S4": wq_channel, "S5": wq_q4, "S6": to16, "S7": to16, "S8": wq_q8_32}


def proj(x, Wq, b, scheme, key, calib):
    if scheme in ("S3", "S4"):
        x = aq_static(x, calib[key + ".in"])
    elif scheme == "S5":
        x = aq_block(x)
    y = x @ Wq.T
    if b is not None:
        y += b
    if scheme in ("S3", "S4"):
        y = aq_static(y, calib[key + ".out"])
    if scheme in F16:
        y = to16(y)
    return y


# ---- model pieces -----------------------------------------------------------------
def rmsnorm(x, w):
    return x / np.sqrt((x * x).mean(axis=1, keepdims=True) + EPS) * w


def rmsnorm16(x, w, prescale):
    """RMSNorm as the NPU graph computes it, every step in fp16. With prescale,
    the squares are taken of x/prescale so they stay below fp16's 65504."""
    h = x.astype(np.float16)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        hs = h / np.float16(prescale) if prescale != 1 else h
        sq = hs * hs  # fp16: overflows to inf above ~256 when prescale == 1
        ms = sq.astype(np.float32).mean(axis=1, keepdims=True).astype(np.float16)  # NNAPI MEAN in fp16
        r = (np.float16(1.0) / np.sqrt(ms + np.float16(EPS) / np.float16(prescale * prescale)))
        y = (hs * r) * w.astype(np.float16)
    return y.astype(np.float32)


def norm_for(sc, x, w):
    if sc == "S6":
        return rmsnorm16(x, w, 1)
    if sc == "S7":
        return rmsnorm16(x, w, 64)
    return rmsnorm(x, w)


def rope_tables(n):
    inv = THETA ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
    ang = np.arange(n)[:, None] * inv[None, :]
    ang = np.concatenate([ang, ang], axis=1)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rope(t, cos, sin):  # t [n, H, HD]
    h = HD // 2
    rot = np.concatenate([-t[..., h:], t[..., :h]], axis=-1)
    return t * cos[:, None, :] + rot * sin[:, None, :]


def attention(q, k, v):  # q [n,NH,HD], k/v [n,NKV,HD], causal
    n = q.shape[0]
    out = np.empty_like(q)
    mask = np.triu(np.full((n, n), -np.inf, dtype=np.float32), 1)
    for h in range(NH):
        kv = h // (NH // NKV)
        s = q[:, h, :] @ k[:, kv, :].T / np.sqrt(HD) + mask
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out[:, h, :] = p @ v[:, kv, :]
    return out


PROJS = [("q", "self_attn.q_proj", True), ("k", "self_attn.k_proj", True), ("v", "self_attn.v_proj", True),
         ("o", "self_attn.o_proj", False), ("gate", "mlp.gate_proj", False), ("up", "mlp.up_proj", False),
         ("down", "mlp.down_proj", False)]


def layer_forward(i, W, hs, schemes, calib, record=None):
    """Apply layer i to every scheme's hidden states. hs: {scheme: {text: [n, D]}}.

    Memory is tight on this machine, so weights are read from the memory-mapped
    file only when a stage needs them and freed right after: the attention
    projections (small) together, then gate+up, then down.
    """
    p = f"model.layers.{i}."
    g1, g2 = W.get(p + "input_layernorm.weight"), W.get(p + "post_attention_layernorm.weight")
    full = {short: (name, hb) for short, name, hb in PROJS}

    def load(sc, key):
        name, hb = full[key]
        m = W.get(p + name + ".weight")
        if sc in WQ:
            m = WQ[sc](m)
        return m, (W.get(p + name + ".bias") if hb else None)

    def P(t, key, sc, wb):
        full_key = f"{i}.{key}"
        if record is not None:
            record(full_key + ".in", t)
        y = proj(t, wb[0], wb[1], sc, full_key, calib)
        if record is not None:
            record(full_key + ".out", y)
        return y

    for sc in schemes:
        # attention block (q, k, v, o: ~10M weights)
        wa = {k: load(sc, k) for k in ("q", "k", "v", "o")}
        mid = {}
        for name, x in hs[sc].items():
            n = x.shape[0]
            cos, sin = rope_tables(n)
            if sc in F16:
                RESID_MAX[sc] = max(RESID_MAX.get(sc, 0.0), float(np.abs(x[np.isfinite(x)]).max(initial=0)))
            xn = norm_for(sc, x, g1)
            if sc in F16:
                xn = to16(xn)
            q = P(xn, "q", sc, wa["q"]).reshape(n, NH, HD)
            k = P(xn, "k", sc, wa["k"]).reshape(n, NKV, HD)
            v = P(xn, "v", sc, wa["v"]).reshape(n, NKV, HD)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            a = attention(q, k, v).reshape(n, D)
            mid[name] = x + P(to16(a) if sc in F16 else a, "o", sc, wa["o"])
            if sc in F16:
                mid[name] = to16(mid[name])
        del wa
        # MLP: gate and up, then down, one stage at a time
        wg, wu = load(sc, "gate"), load(sc, "up")
        act = {}
        for name, h in mid.items():
            hn = norm_for(sc, h, g2)
            if sc in F16:
                hn = to16(hn)
            gt, up = P(hn, "gate", sc, wg), P(hn, "up", sc, wu)
            act[name] = gt / (1.0 + np.exp(-gt)) * up
            if sc in F16:
                act[name] = to16(act[name])
        del wg, wu
        wd = load(sc, "down")
        for name, h in mid.items():
            hs[sc][name] = h + P(act[name], "down", sc, wd)
            if sc in F16:
                hs[sc][name] = to16(hs[sc][name])
        del wd, act, mid


def lm_head_stats(W, E_stats):
    """Global min/max of the tied embedding (for per-matrix int8) in one streaming pass."""
    E = W.raw("model.embed_tokens.weight")
    mn, mx = np.inf, -np.inf
    for a in range(0, V, 16384):
        blk = bf16_to_f32(E[a:a + 16384])
        mn, mx = min(mn, float(blk.min())), max(mx, float(blk.max()))
    E_stats["min"], E_stats["max"] = mn, mx


def logits(W, h, scheme, calib, E_stats):
    """h [n, D] already final-normed -> logits [n, V] with the scheme's lm_head."""
    E = W.raw("model.embed_tokens.weight")
    x = h
    if scheme in ("S3", "S4"):
        x = aq_static(x, calib["lm_head.in"])
    elif scheme == "S5":
        x = aq_block(x)
    out = np.empty((h.shape[0], V), dtype=np.float32)
    for a in range(0, V, 16384):
        blk = bf16_to_f32(E[a:a + 16384])
        if scheme in ("S1", "S3"):  # per-matrix: the global range, not the block's
            s = (max(E_stats["max"], 0) - min(E_stats["min"], 0)) / 255.0
            zp = np.round(-min(E_stats["min"], 0) / s)
            blk = (np.clip(np.round(blk / s) + zp, 0, 255) - zp) * s
        elif scheme in ("S2", "S4"):
            blk = wq_channel(blk)
        elif scheme == "S5":
            blk = wq_q4(blk)
        elif scheme == "S8":
            blk = wq_q8_32(blk)
        elif scheme in F16:
            blk = to16(blk)
        out[:, a:a + blk.shape[0]] = x @ blk.T.astype(np.float32)
    if scheme in ("S3", "S4"):
        out = aq_static(out, calib["lm_head.out"])
    return out


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def main():
    wdir, tok_path, calib_path, *eval_paths = sys.argv[1:]
    # ENGINE_LOGITS=eval_name=path[,...]: also compare logits the tablet engine computed for that text
    engine = dict(kv.split("=", 1) for kv in os.environ.get("ENGINE_LOGITS", "").split(",") if kv)
    t0 = time.time()
    W = Weights(wdir)
    tok = Tokenizer.from_file(tok_path)
    E = W.raw("model.embed_tokens.weight")

    def ids_of(path, n, tail):
        ids = tok.encode(open(path, encoding="utf-8", errors="replace").read()).ids
        return ids[-n:] if tail else ids[:n]

    calib_ids = ids_of(calib_path, MAX_TOK["calib"], tail=False)
    # evaluate on the END of each text: for an agent step that is the screen's
    # element list and the action result, not only the system prompt
    evals = {os.path.basename(p): ids_of(p, MAX_TOK["eval"], tail=True) for p in eval_paths}
    print(f"calibration: {len(calib_ids)} tokens; eval: " + ", ".join(f"{k} {len(v)} tokens" for k, v in evals.items()))

    # ---- calibration pass (float model): record ranges of every projection's input/output
    calib = {}

    def record(key, t):
        mn, mx = float(t.min()), float(t.max())
        old = calib.get(key)
        calib[key] = (mn, mx) if old is None else (min(old[0], mn), max(old[1], mx))

    hs = {"S0": {"calib": bf16_to_f32(E[np.array(calib_ids)])}}
    for i in range(L):
        layer_forward(i, W, hs, ["S0"], calib, record)
    final = rmsnorm(hs["S0"]["calib"], W.get("model.norm.weight"))
    record("lm_head.in", final)
    E_stats = {}
    lm_head_stats(W, E_stats)
    for a in range(0, final.shape[0], CHUNK):  # logits in chunks: [n, 151936] is large
        record("lm_head.out", logits(W, final[a:a + CHUNK], "S0", calib, E_stats))
    del hs
    print(f"calibrated in {time.time() - t0:.0f} s")
    # the widest ranges, to see the outliers the static int8 scale must cover
    widest = sorted(((max(abs(a), abs(b)), k) for k, (a, b) in calib.items() if k.endswith(".in")), reverse=True)[:5]
    print("widest projection inputs (max |value|): " + ", ".join(f"{k} {v:.1f}" for v, k in widest))

    # ---- evaluation: every scheme through the layers together
    hs = {sc: {name: bf16_to_f32(E[np.array(ids)]) for name, ids in evals.items()} for sc in SCHEMES}
    for i in range(L):
        layer_forward(i, W, hs, SCHEMES, calib)
        if i % 6 == 5:
            print(f"  layer {i + 1}/{L} ({time.time() - t0:.0f} s)", flush=True)
    gn = W.get("model.norm.weight")
    print()
    for name, ids in evals.items():
        ids = np.array(ids)
        n = len(ids)
        normed = {sc: (to16(norm_for(sc, hs[sc][name], gn)) if sc in F16 else rmsnorm(hs[sc][name], gn))
                  for sc in SCHEMES}
        eng = engine.get(name)  # logits computed on the tablet (layer_vk real), fp16 [n][V]
        if eng is not None:
            eng = np.memmap(eng, dtype=np.float16, mode="r").reshape(-1, V)
            assert eng.shape[0] == n, (eng.shape, n)
        cmp = SCHEMES[1:] + (["ENGINE"] if eng is not None else [])
        kl_sum = {sc: 0.0 for sc in cmp}
        agree = {sc: 0 for sc in cmp}
        nll = {sc: 0.0 for sc in SCHEMES + cmp}
        for a in range(0, n, CHUNK):  # token chunks keep the [rows, 151936] arrays small
            rows = np.arange(a, min(a + CHUNK, n))
            nxt = rows[rows < n - 1]  # positions that have a next token
            ref = log_softmax(logits(W, normed["S0"][rows], "S0", calib, E_stats))
            ref_p, ref_top = np.exp(ref), ref.argmax(axis=1)
            nll["S0"] -= float(ref[nxt - a, ids[nxt + 1]].sum())
            for sc in cmp:
                if sc == "ENGINE":
                    lp = log_softmax(np.asarray(eng[rows], dtype=np.float32))
                else:
                    lp = log_softmax(logits(W, normed[sc][rows], sc, calib, E_stats))
                kl_sum[sc] += float(np.nan_to_num((ref_p * (ref - lp)).sum(), nan=np.inf))
                agree[sc] += int((lp.argmax(axis=1) == ref_top).sum())
                nll[sc] -= float(lp[nxt - a, ids[nxt + 1]].sum())
                del lp
            del ref, ref_p
        print(f"{name}: {n} tokens, reference perplexity {np.exp(nll['S0'] / (n - 1)):.2f}")
        print(f"  {'scheme':<46} {'mean KL':>9} {'top-1 agree':>12} {'perplexity':>11}")
        for sc in cmp:
            print(f"  {DESC[sc]:<46} {kl_sum[sc] / n:9.4f} {agree[sc] / n:12.1%} {np.exp(nll[sc] / (n - 1)):11.2f}")
        print()
    for sc, m in RESID_MAX.items():
        print(f"{sc}: largest |residual| entering a layer: {m:.1f}")
    print(f"total {time.time() - t0:.0f} s")


DESC = {
    "S1": "S1 int8 W per-matrix, float act",
    "S2": "S2 int8 W per-channel, float act",
    "S3": "S3 int8 W per-matrix + int8 static act (NNAPI FC)",
    "S4": "S4 int8 W per-channel + int8 static act (conv)",
    "S5": "S5 4-bit W/32 + int8 act/32 (CPU kernel)",
    "S6": "S6 fp16 everywhere, naive RMSNorm (x*x)",
    "S7": "S7 fp16 everywhere, RMSNorm on x/64",
    "S8": "S8 GPU engine: int8 W/32 fp16 scale, fp16 act",
    "ENGINE": "tablet GPU engine, real run (layer_vk real)",
}

if __name__ == "__main__":
    main()
