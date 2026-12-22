// Token choice for the engine (engine.h engine_sampling), as Hugging Face's
// generate() does with these settings: RepetitionPenalty, Temperature, TopK,
// TopP, then a draw. Plain C (no Vulkan), so tools/check_sampling.py can compile
// it on the host and compare with a numpy implementation of those processors.
#ifndef SAMPLING_H
#define SAMPLING_H
#include <math.h>
#include <stdint.h>

#include "engine.h"

#ifndef VOCAB
#error "define VOCAB (the vocabulary size) before including sampling.h"
#endif
#ifndef SAMPLING_LOGIT_T
#define SAMPLING_LOGIT_T h16  // the engine's fp16 logits
#endif
#define TOPK_MAX 256

static uint64_t splitmix64(uint64_t *s) {
  uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static int sampling_ok(const engine_sampling *sp) {
  return sp->temperature >= 0 && sp->top_k >= 1 && sp->top_k <= TOPK_MAX && sp->top_p > 0 && sp->top_p <= 1 &&
         sp->repetition_penalty >= 1;
}

// The tokens a draw chooses from, most likely first: ids in ci, unnormalised
// probabilities in p; returns how many. seen: one bit per vocabulary id already
// in the prompt or the reply. Greedy (temperature 0): the one highest penalized logit.
static int sampling_candidates(const SAMPLING_LOGIT_T *logits, const uint8_t *seen, const engine_sampling *sp,
                               int *ci, double *p) {
  const float rp = sp->repetition_penalty;
  const int k = sp->temperature > 0 ? sp->top_k : 1;
  float cv[TOPK_MAX];  // the k highest penalized logits, descending
  int m = 0;
  for (int i = 0; i < VOCAB; i++) {
    float v = (float)logits[i];
    if (seen[i >> 3] >> (i & 7) & 1) v = v > 0 ? v / rp : v * rp;
    if (m == k && v <= cv[k - 1]) continue;
    int j = m < k ? m++ : k - 1;
    while (j > 0 && cv[j - 1] < v) { cv[j] = cv[j - 1]; ci[j] = ci[j - 1]; j--; }
    cv[j] = v;
    ci[j] = i;
  }
  if (sp->temperature <= 0) { p[0] = 1; return 1; }
  double sum = 0;
  for (int j = 0; j < m; j++) sum += p[j] = exp((cv[j] - cv[0]) / sp->temperature);
  int keep = 0;  // top-p: the fewest top tokens whose probability reaches top_p (at least one)
  for (double cum = 0; keep < m && (keep == 0 || cum < sp->top_p * sum); keep++) cum += p[keep];
  return keep;
}

static int pick_token(const SAMPLING_LOGIT_T *logits, const uint8_t *seen, const engine_sampling *sp, uint64_t *rng) {
  int ci[TOPK_MAX];
  double p[TOPK_MAX], total = 0;
  int keep = sampling_candidates(logits, seen, sp, ci, p);
  if (sp->temperature <= 0) return ci[0];
  for (int j = 0; j < keep; j++) total += p[j];
  double u = (splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0) * total;
  for (int j = 0; j < keep; j++)
    if ((u -= p[j]) < 0) return ci[j];
  return ci[keep - 1];
}
// The token at a position a speculative check pass proposed `draft` for: distributed exactly as
// pick_token's. draft is kept with probability p(draft); otherwise the token is drawn from p with
// draft removed (speculative sampling with a one-token deterministic proposal: P(draft) =
// p(draft), P(y) = (1 - p(draft)) * p(y) / (1 - p(draft)) = p(y)). Greedy: the highest penalized
// logit, as pick_token (draft is kept if and only if it is that token).
static int pick_token_spec(const SAMPLING_LOGIT_T *logits, const uint8_t *seen, const engine_sampling *sp,
                           uint64_t *rng, int draft) {
  int ci[TOPK_MAX];
  double p[TOPK_MAX], total = 0, pd = 0;
  int keep = sampling_candidates(logits, seen, sp, ci, p);
  if (sp->temperature <= 0) return ci[0];
  for (int j = 0; j < keep; j++) {
    total += p[j];
    if (ci[j] == draft) pd = p[j];
  }
  if ((splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0) * total < pd) return draft;
  double v = (splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0) * (total - pd);
  int last = -1;
  for (int j = 0; j < keep; j++) {
    if (ci[j] == draft) continue;
    last = ci[j];
    if ((v -= p[j]) < 0) return ci[j];
  }
  return last;  // rounding left v >= 0 after the last candidate
}
#endif
