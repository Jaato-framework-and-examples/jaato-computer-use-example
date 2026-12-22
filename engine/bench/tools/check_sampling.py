"""Compare the engine's token choice (sampling.h) with a numpy implementation of
Hugging Face's RepetitionPenalty, Temperature, TopK and TopP logits processors:
on random logits and repeated-token sets, the same candidate tokens with the
same probabilities. Compiles sampling.h on the host with cc.

Usage: python -I tools/check_sampling.py
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V = 151936


def build():
    src = r'''
#include <stdint.h>
#define VOCAB 151936
#define SAMPLING_LOGIT_T float
#include "sampling.h"
int candidates(const float *logits, const uint8_t *seen, float t, int k, float p, float rp, int *ci, double *pr) {
  engine_sampling sp = {t, k, p, rp, 0};
  return sampling_candidates(logits, seen, &sp, ci, pr);
}'''
    d = tempfile.mkdtemp()
    c, so = os.path.join(d, "t.c"), os.path.join(d, "t.so")
    open(c, "w").write(src)
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-I", os.path.join(HERE, ".."), c, "-o", so, "-lm"], check=True)
    lib = ctypes.CDLL(so)
    lib.candidates.restype = ctypes.c_int
    return lib


def hf(logits, seen_ids, t, k, p, rp):
    """Hugging Face's processors in generate()'s order; returns {id: probability} of the nonzero ones."""
    x = logits.astype(np.float64).copy()
    s = x[seen_ids]
    x[seen_ids] = np.where(s < 0, s * rp, s / rp)                        # RepetitionPenaltyLogitsProcessor
    x = x / t                                                             # TemperatureLogitsWarper
    kth = np.sort(x)[-k]
    x = np.where(x < kth, -np.inf, x)                                     # TopKLogitsWarper
    order = np.argsort(x)                                                 # TopPLogitsWarper (ascending)
    probs = np.exp(x[order] - x[order][-1])
    probs /= probs.sum()
    remove = np.cumsum(probs) <= (1 - p)
    remove[-1] = False                                                    # min_tokens_to_keep = 1
    x[order[remove]] = -np.inf
    e = np.exp(x - x.max())
    e /= e.sum()
    return {int(i): float(e[i]) for i in np.nonzero(e)[0]}


def main():
    lib = build()
    rng = np.random.default_rng(0)
    worst, bad = 0.0, 0
    cases = [(0.7, 20, 0.8, 1.05), (0.7, 20, 1.0, 1.0), (1.0, 50, 0.9, 1.3), (0.3, 5, 0.5, 1.05), (0.7, 256, 0.95, 1.05)]
    for case in cases:
        for trial in range(20):
            logits = (rng.standard_normal(V) * 3).astype(np.float32)
            logits[rng.integers(0, V, 30)] += rng.uniform(5, 12, 30).astype(np.float32)  # a peaked head, as a model's
            seen_ids = np.unique(np.concatenate([rng.integers(0, V, 200), np.argsort(logits)[-10:][::2]]))
            seen = np.zeros((V + 7) // 8, np.uint8)
            np.bitwise_or.at(seen, seen_ids >> 3, (1 << (seen_ids & 7)).astype(np.uint8))
            ci = (ctypes.c_int * 256)()
            pr = (ctypes.c_double * 256)()
            n = lib.candidates(logits.ctypes.data_as(ctypes.c_void_p), seen.ctypes.data_as(ctypes.c_void_p),
                               ctypes.c_float(case[0]), case[1], ctypes.c_float(case[2]), ctypes.c_float(case[3]), ci, pr)
            tot = sum(pr[j] for j in range(n))
            ours = {ci[j]: pr[j] / tot for j in range(n)}
            ref = hf(logits, seen_ids, *case)
            if set(ours) != set(ref):
                bad += 1
                print(f"{case} trial {trial}: DIFFERENT sets, ours {len(ours)} ref {len(ref)}")
                continue
            worst = max(worst, max(abs(ours[i] - ref[i]) for i in ref))
        print(f"settings {case}: 20 trials checked")
    print(f"candidate sets {'identical' if not bad else f'DIFFER in {bad} trials'}; largest probability difference {worst:.2e}")
    sys.exit(1 if bad or worst > 1e-5 else 0)


if __name__ == "__main__":
    main()
