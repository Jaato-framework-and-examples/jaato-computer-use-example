// The GPU engine as a library (libmaliengine.so, built from layer_vk.c with
// -DENGINE_LIB): load the real Qwen2.5-3B 8-bit weights once (export_q8.py's
// files), then generate from token ids as often as needed. Not thread-safe: one
// call at a time.
#ifndef MALI_ENGINE_H
#define MALI_ENGINE_H
#include <stdint.h>

// How the next token is chosen, as in Hugging Face's generate() with these
// settings (Qwen2.5's generation_config.json: 0.7, 20, 0.8, 1.05): the repetition
// penalty on every token already in the prompt or the reply (a positive logit
// divided by it, a negative one multiplied), then temperature, top-k, top-p,
// and a draw from a generator seeded with `seed`. temperature 0 = greedy (the
// highest penalized logit; set repetition_penalty 1 for plain greedy).
typedef struct {
  float temperature;         // 0 = greedy
  int top_k;                 // 1..256
  float top_p;               // (0, 1]
  float repetition_penalty;  // >= 1
  uint64_t seed;
} engine_sampling;

typedef void (*engine_token_fn)(void *user, int32_t token);  // called for every new token, in order
typedef struct {
  int prompt_tokens, new_tokens;
  double prompt_ms;         // reading the prompt, wall
  double gen_ms;            // the generation passes, wall
  double step_gpu_ms_med;   // GPU time of one generation pass, median
  int prompt_reused;        // prompt tokens whose cache was reused from the last call (not read again)
  int gen_passes;           // generation passes: new_tokens - 1 without speculation, fewer with it
} engine_stats;

// Loads the weights from dir and sizes the KV cache for ctx_tokens positions
// (prompt + new tokens; at most 7168). Returns 0.
int engine_open(const char *dir, int ctx_tokens);
// The KV cache is kept between calls: a prompt that starts with the previous call's prompt and
// generated tokens reads only from the last 128-token boundary of that common prefix.
// Generates up to max_new tokens after ids[0..n-1], stopping after any token in
// stop[0..nstop-1] (which is reported too). Returns the number of new tokens,
// -1 if n + max_new exceeds ctx_tokens, -2 if the sampling settings are out of range.
int engine_generate(const int32_t *ids, int n, int max_new, const int32_t *stop, int nstop,
                    const engine_sampling *sampling, engine_token_fn fn, void *user, engine_stats *st);
#endif
