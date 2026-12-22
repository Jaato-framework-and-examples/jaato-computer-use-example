// The GPU engine as a library (libtabletengine.so, built from layer_vk.c with
// -DENGINE_LIB): load the real Qwen2.5-3B 8-bit weights once (export_q8.py's
// files), then generate greedily from token ids as often as needed. Each call
// reads its whole prompt again (no prefix reuse yet). Not thread-safe: one
// call at a time.
#ifndef TABLET_ENGINE_H
#define TABLET_ENGINE_H
#include <stdint.h>

typedef void (*engine_token_fn)(void *user, int32_t token);  // called for every new token, in order
typedef struct {
  int prompt_tokens, new_tokens;
  double prompt_ms;         // reading the prompt, wall
  double gen_ms;            // the one-token steps, wall
  double step_gpu_ms_med;   // GPU time of one step, median
} engine_stats;

// Loads the weights from dir and sizes the KV cache for ctx_tokens positions
// (prompt + new tokens; at most 7168). Returns 0.
int engine_open(const char *dir, int ctx_tokens);
// Generates up to max_new tokens after ids[0..n-1], stopping after any token in
// stop[0..nstop-1] (which is reported too). Returns the number of new tokens,
// or -1 if n + max_new exceeds ctx_tokens.
int engine_generate(const int32_t *ids, int n, int max_new, const int32_t *stop, int nstop, engine_token_fn fn,
                    void *user, engine_stats *st);
#endif
