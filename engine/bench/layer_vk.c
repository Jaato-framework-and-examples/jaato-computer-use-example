// Qwen2.5-3B decoder layers on the GPU (Vulkan compute, fp16).
//
// Single-layer mode: one layer, timed per pass and checked against the same
// float reference as layer_nnapi.c (qwen_ref.h).
// Model mode: all 36 layers back to back over a prompt read in 128-token
// chunks, each layer with its own weights and KV cache, timed per chunk, to see
// the prompt-reading time and whether the GPU slows down under sustained load.
//
// 128 tokens per step, C tokens already in the KV cache. Passes per layer:
//   RMSNorm (fp32 sums) -> fused q/k/v projection (split-K) -> bias + rotary,
//   new K/V appended to the cache -> attention as matrix multiplies (scores
//   Q.K^T in fp32, causal softmax, scores.V by split-K, batched over the two KV
//   heads with their 8 query heads each; softmax in two passes, row statistics
//   then a tiled normalise-and-transpose) -> o projection (split-K)
//   -> residual + RMSNorm -> gate and up projections -> SwiGLU -> down
//   projection (split-K) -> residual.
// Activations feeding a projection are written transposed (Xt[K][M]) and
// weights are stored Wkn[K][N], the layouts the projection kernels need. The KV
// cache has a fixed capacity TC (its stride), so earlier positions keep their
// addresses as it fills.
//
// Weights are the random test layer of qwen_ref.h (same as layer_nnapi.c), in
// fp16; in model mode every layer holds its own copy of them. Cached keys in
// single-layer mode use KMAG so attention is peaked and a wrong scale shows.
// With q8 the projections read 8-bit weights quantised from those (one fp16
// scale per 32 inputs and output), converted to fp16 as the kernels load them.
//
// Run: adb shell /data/local/tmp/layer_vk [runs] [cache lengths ...] [softmax-diag] [q8]   (e.g. 10 0 3072)
//      adb shell /data/local/tmp/layer_vk model <chunks> <repeats> [q8]                (e.g. model 25 3)
//      adb shell /data/local/tmp/layer_vk real <dir> <logits out>   (real weights from export_q8.py)
//      adb shell /data/local/tmp/layer_vk gen <dir> <prompt ids> <max new> <ids out> greedy | sample T K P RP SEED
//      adb shell /data/local/tmp/layer_vk decode fp16|q8|q4 [runs]   (one token's weight reads, M = 1)
// softmax-diag also times the softmax pass alone and diagnostic builds of it
// (reads only; transposed output, and its writes alone) on each configuration's scores.
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine.h"    // the library interface, at the end of this file
#include "qwen_ref.h"  // shapes, test weights, float reference layer
#include "vk_spv.h"    // embedded SPIR-V (build.sh)
#include "vk_util.h"   // device setup, buffers, pipelines

#define MT 128      // tokens per step
#define NB 7        // descriptor bindings used by the layer passes
#define NPASS 18    // passes per layer
#define NQKV ((NH + 2 * NKV) * HD)
#define RQ ((NH / NKV) * MT)  // query rows per KV head: its 8 query heads x MT tokens

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static long mem_available_mb(void) {
  FILE *f = fopen("/proc/meminfo", "r");
  char line[256];
  long kb = -1;
  while (f && fgets(line, sizeof line, f))
    if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
  if (f) fclose(f);
  return kb / 1024;
}

static VkDescriptorSetLayout dsl;
static VkPipelineLayout playout;
static VkDescriptorPool dpool;
static Buf dummy;  // bound to the bindings a pass does not use

// A descriptor set with the given buffers at bindings 0..n-1 (the rest bound to `dummy`).
static VkDescriptorSet set_of(int n, ...) {
  VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dpool, 1, &dsl};
  VkDescriptorSet ds;
  CHECK(vkAllocateDescriptorSets(dev, &ai, &ds));
  VkDescriptorBufferInfo dbi[NB];
  VkWriteDescriptorSet wr[NB];
  va_list ap;
  va_start(ap, n);
  for (int i = 0; i < NB; i++) {
    dbi[i] = (VkDescriptorBufferInfo){i < n ? va_arg(ap, Buf *)->buf : dummy.buf, 0, VK_WHOLE_SIZE};
    wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL};
  }
  va_end(ap);
  vkUpdateDescriptorSets(dev, NB, wr, 0, NULL);
  return ds;
}

typedef struct { const char *name; VkPipeline pl; VkDescriptorSet ds; uint32_t gx, gy, gz; int pc[6]; } Pass;

// Weight matrix w (rows = outputs, cols = inputs) into Wkn layout [cols][ntot] at output offset n_off.
static void to_kn(h16 *dst, int ntot, int n_off, const QW *w) {
  for (int r = 0; r < w->rows; r++)
    for (int c = 0; c < w->cols; c++)
      dst[(size_t)c * ntot + n_off + r] = (h16)((((int)w->q[(size_t)r * w->cols + c]) - Z) * w->ws);
}
static void bias_to(h16 *dst, int off, const QW *w) {
  for (int r = 0; r < w->rows; r++) dst[off + r] = (h16)(w->bias[r] * S_ACT * w->ws);
}

// A projection's weights in the form a kernel reads: fp16 Wkn, or 8/4-bit with scales.
typedef struct { int K, N; Buf w, sc; } DW;  // sc only for q8 / q4
typedef struct { const h16 *w; int N; } F16At;
static double f16_at(const void *c, int k, int n) { const F16At *f = c; return (double)f->w[(size_t)k * f->N + n]; }
typedef struct { const uint32_t *q; const h16 *sc; int N, bits; } QAt;
static double q_at(const void *c, int k, int n) {
  const QAt *f = c;
  int per = 32 / f->bits;  // outputs per uint
  uint32_t u = f->q[(size_t)k * (f->N / per) + n / per];
  int sh = (n % per) * f->bits, v;
  if (f->bits == 8) v = (int8_t)(u >> sh);
  else v = (int)((u >> sh) & 15u) - 8;
  return v * (double)f->sc[(size_t)(k / 32) * f->N + n];
}
// Quantise Wkn[K][N] fp16 to `bits` (8 or 4) per 32-input group, symmetric.
static DW quantise(const h16 *w, int K, int N, int bits) {
  DW d = {K, N, make_buf((size_t)K * N * bits / 8), make_buf(sizeof(h16) * (size_t)(K / 32) * N)};
  const int per = 32 / bits, qmax = bits == 8 ? 127 : 7;
  uint32_t *q = d.w.map;
  h16 *sc = d.sc.map;
  memset(q, 0, d.w.size);
  for (int g = 0; g < K / 32; g++)
    for (int n = 0; n < N; n++) {
      float m = 0;
      for (int k = g * 32; k < g * 32 + 32; k++) m = fmaxf(m, fabsf((float)w[(size_t)k * N + n]));
      h16 s = (h16)(m / qmax);
      sc[(size_t)g * N + n] = s;
      float inv = (float)s ? 1.0f / (float)s : 0.0f;
      for (int k = g * 32; k < g * 32 + 32; k++) {
        int v = (int)lrintf((float)w[(size_t)k * N + n] * inv);
        v = v > qmax ? qmax : v < -qmax ? -qmax : v;
        uint32_t bitsv = bits == 8 ? (uint32_t)(v & 255) : (uint32_t)(v + 8);
        q[(size_t)k * (N / per) + n / per] |= bitsv << ((n % per) * bits);
      }
    }
  return d;
}
static DW dw_clone(const DW *s) {
  DW d = {s->K, s->N, make_buf(s->w.size), s->sc.size ? make_buf(s->sc.size) : (Buf){0}};
  memcpy(d.w.map, s->w.map, s->w.size);
  if (s->sc.size) memcpy(d.sc.map, s->sc.map, s->sc.size);
  return d;
}

// One layer's weights: q|k|v fused (2048 -> 2560); gate and up separate (fused
// 2048 -> 22016 measured 14.3-14.7 ms, against 11.6-13.0 ms as two). In 8-bit
// mode (Q8) the five matrices hold quantised weights (quantise()) and s* their
// scales; in fp16 the s* buffers are empty.
static int Q8;
typedef struct { Buf wqkv, bqkv, wo, wg, wu, wd, g1, g2, sqkv, so, sg, su, sd; } LayerW;
#define NLW 13
static LayerW make_weights(void) {
  LayerW w = {make_buf(sizeof(h16) * (size_t)D * NQKV), make_buf(sizeof(h16) * NQKV),
              make_buf(sizeof(h16) * (size_t)D * D),    make_buf(sizeof(h16) * (size_t)D * FF),
              make_buf(sizeof(h16) * (size_t)D * FF),   make_buf(sizeof(h16) * (size_t)FF * D),
              make_buf(sizeof(h16) * D),                make_buf(sizeof(h16) * D)};
  return w;
}
static void fill_weights(LayerW *w, const Layer *L) {
  to_kn(w->wqkv.map, NQKV, 0, &L->wq);
  to_kn(w->wqkv.map, NQKV, NH * HD, &L->wk);
  to_kn(w->wqkv.map, NQKV, NH * HD + NKV * HD, &L->wv);
  bias_to(w->bqkv.map, 0, &L->wq);
  bias_to(w->bqkv.map, NH * HD, &L->wk);
  bias_to(w->bqkv.map, NH * HD + NKV * HD, &L->wv);
  to_kn(w->wo.map, D, 0, &L->wo);
  to_kn(w->wg.map, FF, 0, &L->wg);
  to_kn(w->wu.map, FF, 0, &L->wu);
  to_kn(w->wd.map, D, 0, &L->wd);
  memcpy(w->g1.map, L->g1, sizeof(h16) * D);
  memcpy(w->g2.map, L->g2, sizeof(h16) * D);
}
// The 8-bit form of an fp16 layer (bias and gains stay fp16); f's matrices are freed.
static LayerW to_q8(LayerW *f) {
  DW qkv = quantise(f->wqkv.map, D, NQKV, 8), o = quantise(f->wo.map, D, D, 8), g = quantise(f->wg.map, D, FF, 8),
     u = quantise(f->wu.map, D, FF, 8), d = quantise(f->wd.map, FF, D, 8);
  Buf *m[5] = {&f->wqkv, &f->wo, &f->wg, &f->wu, &f->wd};
  for (int i = 0; i < 5; i++) { vkDestroyBuffer(dev, m[i]->buf, NULL); vkFreeMemory(dev, m[i]->mem, NULL); }
  return (LayerW){qkv.w, f->bqkv, o.w, g.w, u.w, d.w, f->g1, f->g2, qkv.sc, o.sc, g.sc, u.sc, d.sc};
}
static LayerW clone_weights(const LayerW *src) {
  LayerW dst;
  const Buf *s = &src->wqkv;
  Buf *d = &dst.wqkv;
  for (int i = 0; i < NLW; i++) {
    d[i] = s[i].size ? make_buf(s[i].size) : (Buf){0};
    if (s[i].size) memcpy(d[i].map, s[i].map, s[i].size);
  }
  return dst;
}
static double matrix_bytes(const LayerW *w) {
  return (double)w->wqkv.size + w->wo.size + w->wg.size + w->wu.size + w->wd.size + w->sqkv.size + w->so.size +
         w->sg.size + w->su.size + w->sd.size;
}

// Activations of one step, shared by all layers; sized for a cache of capacity TC.
typedef struct { Buf cs, sn, xnT, P, qkv, qt, sc, pt, st, attT, o, h, hnT, gt, up, mmT, dn; } Scratch;
static Scratch make_scratch(int TC) {
  const int M = MT;
  Scratch s = {make_buf(sizeof(h16) * M * HD),        make_buf(sizeof(h16) * M * HD),
               make_buf(sizeof(h16) * D * M),         make_buf(sizeof(float) * 8 * M * D),
               make_buf(sizeof(h16) * M * NQKV),      make_buf(sizeof(h16) * NKV * HD * RQ),
               make_buf(sizeof(float) * NKV * RQ * TC), make_buf(sizeof(h16) * NKV * TC * RQ),
               make_buf(sizeof(float) * NKV * RQ * 2), make_buf(sizeof(h16) * NH * HD * M),
               make_buf(sizeof(h16) * M * D),         make_buf(sizeof(h16) * M * D),
               make_buf(sizeof(h16) * D * M),         make_buf(sizeof(h16) * M * FF),
               make_buf(sizeof(h16) * M * FF),        make_buf(sizeof(h16) * FF * M),
               make_buf(sizeof(h16) * M * D)};
  return s;
}

typedef struct {
  VkPipeline rms, rms_add, split, reduce, gemm, qkv, scores, sm_stats, sm_tp, reduce_t, swiglu, add, split_q8, gemm_q8, gemv_q8, attn1, gemv_q8_wide;
  VkPipeline gemv_qm[9], gemv_qm_wide[9];  // [M]: one build per row count, 2 .. MMAX
} Pipes;
static Pipes P_;

// The 18 passes of one layer: x -> y, with KV cache kc (Kt[kv][dim][TC]) and vc (V[kv][TC][dim]).
// Descriptor sets are made here once; pass_sizes() sets what changes with the cache length.
static void layer_passes(Pass *pass, LayerW *w, Scratch *s, Buf *x, Buf *y, Buf *kc, Buf *vc) {
  // projections read 8-bit weights in Q8 mode (binding 3: their scales); attention's matrix passes stay fp16
  const VkPipeline SPLIT = Q8 ? P_.split_q8 : P_.split, GEMM = Q8 ? P_.gemm_q8 : P_.gemm;
#define SC(b) ((b).size ? &(b) : &dummy)
  Pass p[NPASS] = {
      {"rmsnorm", P_.rms, set_of(3, x, &w->g1, &s->xnT)},
      {"qkv proj (split-K 4)", SPLIT, set_of(4, &s->xnT, &w->wqkv, &s->P, SC(w->sqkv))},
      {"qkv reduce", P_.reduce, set_of(3, &dummy, &s->P, &s->qkv)},
      {"bias + rotary + cache", P_.qkv, set_of(7, &s->qkv, &w->bqkv, &s->cs, &s->sn, &s->qt, kc, vc)},
      {"attn scores Q.K^T", P_.scores, set_of(3, &s->qt, kc, &s->sc)},
      {"attn softmax row stats", P_.sm_stats, set_of(2, &s->sc, &s->st)},
      {"attn softmax transpose", P_.sm_tp, set_of(3, &s->sc, &s->st, &s->pt)},
      {"attn scores.V (split-K 4)", P_.split, set_of(3, &s->pt, vc, &s->P)},
      {"attn reduce", P_.reduce_t, set_of(3, &dummy, &s->P, &s->attT)},
      {"o proj (split-K 4)", SPLIT, set_of(4, &s->attT, &w->wo, &s->P, SC(w->so))},
      {"o reduce", P_.reduce, set_of(3, &dummy, &s->P, &s->o)},
      {"residual + rmsnorm", P_.rms_add, set_of(5, x, &w->g2, &s->hnT, &s->o, &s->h)},
      {"gate proj", GEMM, set_of(4, &s->hnT, &w->wg, &s->gt, SC(w->sg))},
      {"up proj", GEMM, set_of(4, &s->hnT, &w->wu, &s->up, SC(w->su))},
      {"swiglu", P_.swiglu, set_of(3, &s->gt, &s->mmT, &s->up)},
      {"down proj (split-K 8)", SPLIT, set_of(4, &s->mmT, &w->wd, &s->P, SC(w->sd))},
      {"down reduce", P_.reduce, set_of(3, &dummy, &s->P, &s->dn)},
      {"residual", P_.add, set_of(3, &s->h, &s->dn, y)},
  };
  memcpy(pass, p, sizeof p);
}

// Dispatch sizes and push constants for C cached tokens (T = C + MT valid positions, capacity TC).
// Matrix passes: {M, N, K, S, LDW, BSW}; the other passes: {M, C, T, 0, TC}.
#define G(n) (uint32_t)(((n) + 63) / 64)
static void pass_sizes(Pass *p, int C, int TC) {
  const int M = MT, T = C + M;
  struct { uint32_t gx, gy, gz; int pc[6]; } z[NPASS] = {
      {M, 1, 1, {M}},
      {G((M / 8) * (NQKV / 4)), 4, 1, {M, NQKV, D, 4, NQKV, D * NQKV}},
      {G(M * NQKV / 4), 1, 1, {M, NQKV, D, 4}},
      {M * 20, 1, 1, {M, C, T, 0, TC}},
      // attention, batched over the KV heads (z): scores [RQ][T] = Qt^T Kt (Kt rows TC apart), fp32
      {G((RQ / 8) * (T / 4)), 1, NKV, {RQ, T, HD, 1, TC, HD * TC}},
      {RQ, 1, NKV, {M, C, T, 0, TC}},
      {T / 64, RQ / 64, NKV, {M, C, T, 0, TC}},
      {G((RQ / 8) * (HD / 4)), 4, NKV, {RQ, HD, T, 4, HD, TC * HD}},
      // rows of P are (kv, head in group, token) = (query head, token): written transposed per head
      {G(NKV * RQ * HD / 4), 1, 1, {NKV * RQ, HD, M, 4}},
      {G((M / 8) * (D / 4)), 4, 1, {M, D, D, 4, D, D * D}},
      {G(M * D / 4), 1, 1, {M, D, D, 4}},
      {M, 1, 1, {M}},
      {G((M / 8) * (FF / 4)), 1, 1, {M, FF, D, 1, FF, D * FF}},
      {G((M / 8) * (FF / 4)), 1, 1, {M, FF, D, 1, FF, D * FF}},
      {G(M * FF), 1, 1, {M}},
      {G((M / 8) * (D / 4)), 8, 1, {M, D, FF, 8, D, FF * D}},
      {G(M * D / 4), 1, 1, {M, D, FF, 8}},
      {G(M * D / 4), 1, 1, {M}},
  };
  for (int i = 0; i < NPASS; i++) {
    p[i].gx = z[i].gx; p[i].gy = z[i].gy; p[i].gz = z[i].gz;
    memcpy(p[i].pc, z[i].pc, sizeof p[i].pc);
  }
}

// Records passes with a compute barrier before each; a timestamp after each pass
// (per_pass) or after every `every` passes, into qp from index q0 + 1.
static void record(VkCommandBuffer cb, const Pass *p, int np, VkQueryPool qp, int every) {
  for (int i = 0; i < np; i++) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         NULL, 0, NULL);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p[i].pl);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &p[i].ds, 0, NULL);
    vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p[i].pc, p[i].pc);
    vkCmdDispatch(cb, p[i].gx, p[i].gy, p[i].gz);
    if ((i + 1) % every == 0) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, (i + 1) / every);
  }
}

// Rotary tables for `rows` positions from C.
static void rotary_rows(Buf *cbuf, Buf *sbuf, int C, int rows) {
  h16 *cs = cbuf->map, *sn = sbuf->map;
  for (int m = 0; m < rows; m++)
    for (int i = 0; i < HD; i++) {
      double a = (C + m) * pow(THETA, -(double)(2 * (i % (HD / 2))) / HD);
      cs[m * HD + i] = (h16)cos(a);
      sn[m * HD + i] = (h16)sin(a);
    }
}
static void rotary(Scratch *s, int C) { rotary_rows(&s->cs, &s->sn, C, MT); }  // positions C .. C+MT-1

typedef struct {
  VkPhysicalDeviceProperties props;
  VkQueue queue;
  VkCommandBuffer cb;
  VkQueryPool qp;
  VkFence fence;
} Ctx;

static void submit_wait(Ctx *c) {
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &c->cb, 0, NULL};
  CHECK(vkQueueSubmit(c->queue, 1, &si, c->fence));
  CHECK(vkWaitForFences(dev, 1, &c->fence, VK_TRUE, UINT64_MAX));
  CHECK(vkResetFences(dev, 1, &c->fence));
}

// ---- model mode: 36 layers over `chunks` x 128 tokens, `repeats` times ----
static int run_model(Ctx *c, int chunks, int repeats) {
  const int M = MT, TC = chunks * M;
  printf("model: %d layers, prompt of %d chunks x %d tokens = %d, read %d times\n", LAYERS, chunks, M, TC, repeats);
  long mem0 = mem_available_mb();
  Layer *L = make_layer();
  LayerW w[LAYERS];
  Buf kc[LAYERS], vc[LAYERS];
  double t0 = now_ms();
  for (int l = 0; l < LAYERS; l++) {
    if (l == 0) {
      w[0] = make_weights();
      fill_weights(&w[0], L);
      if (Q8) w[0] = to_q8(&w[0]);
    } else w[l] = clone_weights(&w[0]);
    kc[l] = make_buf(sizeof(h16) * NKV * HD * TC);
    vc[l] = make_buf(sizeof(h16) * NKV * TC * HD);
  }
  printf("%s weights for %d layers (%.2f GB) and KV caches loaded in %.1f s; MemAvailable %ld -> %ld MB\n",
         Q8 ? "8-bit" : "fp16", LAYERS, LAYERS * matrix_bytes(&w[0]) / 1e9,
         (now_ms() - t0) / 1e3, mem0, mem_available_mb());
  Scratch s = make_scratch(TC);
  Buf xa = make_buf(sizeof(h16) * M * D), xb = make_buf(sizeof(h16) * M * D);
  h16 *x0 = malloc(sizeof(h16) * M * D);
  rng = 99;
  for (int i = 0; i < M * D; i++) x0[i] = (h16)frand();
  // layer l reads xa and writes xb when l is even, the reverse when odd; 36 layers end in xa
  Pass *pass = malloc(sizeof(Pass) * NPASS * LAYERS);
  for (int l = 0; l < LAYERS; l++)
    layer_passes(pass + l * NPASS, &w[l], &s, l % 2 ? &xb : &xa, l % 2 ? &xa : &xb, &kc[l], &vc[l]);

  double tsp = c->props.limits.timestampPeriod;
  for (int rep = 0; rep < repeats; rep++) {
    double total = 0, wall0 = now_ms();
    printf("read %d:\n", rep + 1);
    for (int ch = 0; ch < chunks; ch++) {
      int C = ch * M;
      for (int l = 0; l < LAYERS; l++) pass_sizes(pass + l * NPASS, C, TC);
      rotary(&s, C);
      memcpy(xa.map, x0, sizeof(h16) * M * D);  // this chunk's token embeddings
      VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
      CHECK(vkBeginCommandBuffer(c->cb, &bi));
      vkCmdResetQueryPool(c->cb, c->qp, 0, LAYERS + 1);
      vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qp, 0);
      record(c->cb, pass, NPASS * LAYERS, c->qp, NPASS);
      CHECK(vkEndCommandBuffer(c->cb));
      double w0 = now_ms();
      submit_wait(c);
      double wall = now_ms() - w0;
      uint64_t ts[LAYERS + 1];
      CHECK(vkGetQueryPoolResults(dev, c->qp, 0, LAYERS + 1, sizeof ts, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      double lt[LAYERS];
      for (int l = 0; l < LAYERS; l++) lt[l] = (ts[l + 1] - ts[l]) * tsp / 1e6;
      double gpu = (ts[LAYERS] - ts[0]) * tsp / 1e6;
      total += gpu;
      qsort(lt, LAYERS, sizeof(double), cmp_d);
      printf("  chunk %2d (cache %4d): %7.1f ms GPU, %7.1f ms wall | per layer %5.1f / %5.1f / %5.1f ms (min/median/max)\n",
             ch, C, gpu, wall, lt[0], lt[LAYERS / 2], lt[LAYERS - 1]);
    }
    double wall_all = now_ms() - wall0;
    printf("  read %d: %d tokens in %.2f s GPU (%.2f s wall incl. recording), %.0f tokens/s\n", rep + 1, TC,
           total / 1e3, wall_all / 1e3, TC / (total / 1e3));
  }
  int bad = 0;
  for (int i = 0; i < M * D; i++) bad += !isfinite((float)((h16 *)xa.map)[i]);
  printf("final hidden state: %d of %d values not finite (random weights repeated 36 times)\n", bad, M * D);
  printf("MemAvailable at end %ld MB\n", mem_available_mb());
  return 0;
}

// ---- real weights (export_q8.py), 8-bit ----
// real: reads a text's token embeddings (emb.bin) in 128-token chunks through
// the 36 layers, then the final RMSNorm and the lm_head for every token, and
// writes the logits (fp16 [n][VOCAB]) for q_eval.py to compare with the float
// model.
// gen: generates greedily from a prompt of token ids. Embeddings come from the
// 8-bit lm_head (the tied embedding table, already on the device). The prompt
// is read in 128-token chunks; then each new token takes one submission: per
// layer RMSNorm, q/k/v (8-bit matrix-vector), bias + rotary + cache append,
// attention over the cache (attn_decode.comp), o, residual + RMSNorm, gate, up,
// SwiGLU, down, residual; then the final RMSNorm and the lm_head; the argmax is
// taken on the CPU.
// A last partial prompt chunk is padded with zero rows after the text: causal
// attention keeps them out of the text's positions, and generation overwrites
// their cache entries before reading them.
static void read_into(FILE *f, Buf *b, size_t size, const char *what) {
  *b = make_buf(size);
  if (fread(b->map, 1, size, f) != size) { printf("short read: %s\n", what); exit(1); }
}
typedef struct { LayerW w[LAYERS]; Buf kc[LAYERS], vc[LAYERS], gn, lmq, lms; } Model;
static void load_real(Model *md, const char *dir, int TC) {
  char path[512];
  FILE *f;
  Q8 = 1;
  for (int l = 0; l < LAYERS; l++) {
    snprintf(path, sizeof path, "%s/L%d.bin", dir, l);
    if (!(f = fopen(path, "rb"))) { printf("cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    LayerW *x = &md->w[l];
    memset(x, 0, sizeof *x);
    read_into(f, &x->wqkv, (size_t)D * NQKV, "qkv");
    read_into(f, &x->sqkv, sizeof(h16) * (D / 32) * NQKV, "qkv scales");
    read_into(f, &x->bqkv, sizeof(h16) * NQKV, "qkv bias");
    read_into(f, &x->wo, (size_t)D * D, "o");
    read_into(f, &x->so, sizeof(h16) * (D / 32) * D, "o scales");
    read_into(f, &x->wg, (size_t)D * FF, "gate");
    read_into(f, &x->sg, sizeof(h16) * (D / 32) * FF, "gate scales");
    read_into(f, &x->wu, (size_t)D * FF, "up");
    read_into(f, &x->su, sizeof(h16) * (D / 32) * FF, "up scales");
    read_into(f, &x->wd, (size_t)FF * D, "down");
    read_into(f, &x->sd, sizeof(h16) * (FF / 32) * D, "down scales");
    read_into(f, &x->g1, sizeof(h16) * D, "input norm");
    read_into(f, &x->g2, sizeof(h16) * D, "post-attention norm");
    fclose(f);
    md->kc[l] = make_buf(sizeof(h16) * NKV * HD * TC);
    md->vc[l] = make_buf(sizeof(h16) * NKV * TC * HD);
  }
  snprintf(path, sizeof path, "%s/head.bin", dir);
  if (!(f = fopen(path, "rb"))) { printf("cannot open %s\n", path); exit(1); }
  read_into(f, &md->gn, sizeof(h16) * D, "final norm");
  read_into(f, &md->lmq, (size_t)D * VOCAB, "lm_head");
  read_into(f, &md->lms, sizeof(h16) * (D / 32) * VOCAB, "lm_head scales");
  fclose(f);
}

// Prompt passes: 36 layers xa -> ... -> xa, then final norm and lm_head for 128 rows into lg.
#define NPT (NPASS * LAYERS + 2)
static void prompt_passes(Pass *pass, Model *md, Scratch *s, Buf *xa, Buf *xb, Buf *lg) {
  for (int l = 0; l < LAYERS; l++)
    layer_passes(pass + l * NPASS, &md->w[l], s, l % 2 ? xb : xa, l % 2 ? xa : xb, &md->kc[l], &md->vc[l]);
  pass[NPT - 2] = (Pass){"final rmsnorm", P_.rms, set_of(3, xa, &md->gn, &s->xnT), MT, 1, 1, {MT}};
  pass[NPT - 1] = (Pass){"lm_head", P_.gemm_q8, set_of(4, &s->xnT, &md->lmq, lg, &md->lms), G((MT / 8) * (VOCAB / 4)), 1, 1,
                         {MT, VOCAB, D, 1, VOCAB, D * VOCAB}};
}
// One prompt chunk at cache position C (rows valid rows already in xa); returns GPU ms (layers in *tl).
static double prompt_chunk(Ctx *c, Pass *pass, Scratch *s, int C, int TC, double *tl) {
  for (int l = 0; l < LAYERS; l++) pass_sizes(pass + l * NPASS, C, TC);
  rotary(s, C);
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
  CHECK(vkBeginCommandBuffer(c->cb, &bi));
  vkCmdResetQueryPool(c->cb, c->qp, 0, 3);
  vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qp, 0);
  record(c->cb, pass, NPT - 2, c->qp, NPT - 2);  // timestamp 1: after the 36 layers
  record(c->cb, pass + NPT - 2, 2, c->qp, 3);    // no timestamps of their own
  vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qp, 2);
  CHECK(vkEndCommandBuffer(c->cb));
  submit_wait(c);
  uint64_t ts[3];
  CHECK(vkGetQueryPoolResults(dev, c->qp, 0, 3, sizeof ts, ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  double tsp = c->props.limits.timestampPeriod;
  *tl = (ts[1] - ts[0]) * tsp / 1e6;
  return (ts[2] - ts[0]) * tsp / 1e6;
}

static int run_real(Ctx *c, const char *dir, const char *out_path) {
  const int M = MT;
  char path[512];
  snprintf(path, sizeof path, "%s/emb.bin", dir);
  FILE *f = fopen(path, "rb");
  if (!f) { printf("cannot open %s\n", path); return 1; }
  int32_t n;
  if (fread(&n, 4, 1, f) != 1) { printf("short read: token count\n"); return 1; }
  h16 *emb = malloc(sizeof(h16) * (size_t)n * D);
  if (fread(emb, sizeof(h16) * D, n, f) != (size_t)n) { printf("short read: embeddings\n"); return 1; }
  fclose(f);
  const int chunks = (n + M - 1) / M, TC = chunks * M;
  long mem0 = mem_available_mb();
  double t0 = now_ms();
  static Model md;
  load_real(&md, dir, TC);
  printf("real weights (8-bit) loaded in %.1f s; MemAvailable %ld -> %ld MB; %d tokens = %d chunks\n",
         (now_ms() - t0) / 1e3, mem0, mem_available_mb(), n, chunks);
  Scratch s = make_scratch(TC);
  Buf xa = make_buf(sizeof(h16) * M * D), xb = make_buf(sizeof(h16) * M * D), lg = make_buf(sizeof(h16) * M * VOCAB);
  Pass *pass = malloc(sizeof(Pass) * NPT);
  prompt_passes(pass, &md, &s, &xa, &xb, &lg);
  FILE *out = fopen(out_path, "wb");
  if (!out) { printf("cannot write %s\n", out_path); return 1; }
  double total = 0;
  int bad = 0;
  for (int ch = 0; ch < chunks; ch++) {
    int C = ch * M, rows = n - C < M ? n - C : M;
    memset(xa.map, 0, xa.size);
    memcpy(xa.map, emb + (size_t)C * D, sizeof(h16) * rows * D);
    double tl, tt = prompt_chunk(c, pass, &s, C, TC, &tl);
    total += tt;
    for (size_t i = 0; i < (size_t)rows * VOCAB; i++) bad += !isfinite((float)((h16 *)lg.map)[i]);
    fwrite(lg.map, sizeof(h16) * VOCAB, rows, out);
    printf("  chunk %d (cache %4d, %3d tokens): 36 layers %6.1f ms, with lm_head %6.1f ms\n", ch, C, rows, tl, tt);
  }
  fclose(out);
  printf("%d tokens in %.2f s GPU; logits written to %s; %d non-finite logits\n", n, total / 1e3, out_path, bad);
  return 0;
}

// Embedding of token id from the 8-bit lm_head (Wq[D][VOCAB], Sc[D/32][VOCAB]).
static void embed(const Model *md, int id, h16 *dst) {
  const int8_t *q = md->lmq.map;
  const h16 *sc = md->lms.map;
  for (int d = 0; d < D; d++) dst[d] = (h16)((float)q[(size_t)d * VOCAB + id] * (float)sc[(size_t)(d / 32) * VOCAB + id]);
}
#include "sampling.h"  // token choice

#define NGP 11  // generation passes per layer
#define GV(n) (uint32_t)(((n) / 4 + 63) / 64)  // gemv_q8 64x4, unrolled: 4 outputs per invocation, 64 per workgroup (results/run_decode_q8_unroll.txt)
#define NG (NGP * LAYERS + 2)
#define MMAX 8  // tokens in one speculative check pass at most (gemv_qm.comp's MMAX)
// Everything generation keeps between calls: weights, KV caches, both pass lists.
typedef struct {
  Ctx *c;
  int TC;
  // What the KV cache holds: the tokens at positions 0..ncached-1 (the last call's prompt and the
  // generated tokens it fed back). A call whose prompt starts with the same tokens reuses them.
  int32_t *cached;
  int ncached;
  int reuse_on;  // 0: read every prompt whole (the reuse check compares the two)
  int spec_on;   // 0: one token per pass, no proposals (the speculation check compares the two)
  int spec_k;    // proposals per pass at most (1 .. MMAX - 1)
  Model md;
  Scratch s;
  Buf xa, xb, lg, gx, gy, xn, qkv, qt, att, o, hn, h, gt, up, mm, dn, logits, cs, sn;
  Pass pass[NPT], gp[NG], gpm[NG];  // gp: one token; gpm: 2..MMAX tokens (a speculative check pass)
  h16 lcopy[VOCAB];
} Gen;

// One generation pass list over the 36 layers, with gemv / gemv_wide as the matrix-vector kernels
// of the layers / the lm_head. gen_rows() sets the token count and cache position of a call.
static void gen_passes(Gen *e, Pass *list, VkPipeline gemv, VkPipeline gemv_wide) {
  Model *md = &e->md;
  for (int l = 0; l < LAYERS; l++) {
    LayerW *w = &md->w[l];
    Buf *x = l % 2 ? &e->gy : &e->gx, *y = l % 2 ? &e->gx : &e->gy;
    Pass q[NGP] = {
        {"rmsnorm", P_.rms, set_of(3, x, &w->g1, &e->xn), 1, 1, 1, {1}},
        {"qkv", gemv, set_of(4, &e->xn, &w->wqkv, &e->qkv, &w->sqkv), GV(NQKV), 1, 1, {1, NQKV, D, 1, NQKV, 0}},
        {"bias + rotary + cache", P_.qkv, set_of(7, &e->qkv, &w->bqkv, &e->cs, &e->sn, &e->qt, &md->kc[l], &md->vc[l]),
         20, 1, 1, {1}},
        {"attention", P_.attn1, set_of(4, &e->qt, &md->kc[l], &md->vc[l], &e->att), NH, 1, 1, {1}},
        {"o", gemv, set_of(4, &e->att, &w->wo, &e->o, &w->so), GV(D), 1, 1, {1, D, D, 1, D, 0}},
        {"residual + rmsnorm", P_.rms_add, set_of(5, x, &w->g2, &e->hn, &e->o, &e->h), 1, 1, 1, {1}},
        {"gate", gemv, set_of(4, &e->hn, &w->wg, &e->gt, &w->sg), GV(FF), 1, 1, {1, FF, D, 1, FF, 0}},
        {"up", gemv, set_of(4, &e->hn, &w->wu, &e->up, &w->su), GV(FF), 1, 1, {1, FF, D, 1, FF, 0}},
        {"swiglu", P_.swiglu, set_of(3, &e->gt, &e->mm, &e->up), G(FF), 1, 1, {1}},
        {"down", gemv, set_of(4, &e->mm, &w->wd, &e->dn, &w->sd), GV(D), 1, 1, {1, D, FF, 1, D, 0}},
        {"residual", P_.add, set_of(3, &e->h, &e->dn, y), G(D / 4), 1, 1, {1}},
    };
    memcpy(list + l * NGP, q, sizeof q);
  }
  list[NG - 2] = (Pass){"final rmsnorm", P_.rms, set_of(3, &e->gx, &md->gn, &e->xn), 1, 1, 1, {1}};
  // lm_head: rows 148 KB wide; the 256x1 build reads them at the memory limit, 64x4 at about half
  // (results/run_decode_lmhead.txt)
  list[NG - 1] = (Pass){"lm_head", gemv_wide, set_of(4, &e->xn, &md->lmq, &e->logits, &md->lms),
                        (uint32_t)((VOCAB / 4 + 255) / 256), 1, 1, {1, VOCAB, D, 1, VOCAB, 0}};
}
// M tokens at cache positions C .. C+M-1: every pass's token count (push constant 0) and the
// workgroup counts that grow with it; qkv_post and attention also get the cache position. In the
// M-token list (M >= 2) the matrix-vector passes take the build for M.
static void gen_rows(Pass *list, int M, int C, int TC) {
  for (int i = 0; i < NG; i++) list[i].pc[0] = M;
  if (M > 1) {
    for (int l = 0; l < LAYERS; l++) {
      Pass *q = list + l * NGP;
      q[1].pl = q[4].pl = q[6].pl = q[7].pl = q[9].pl = P_.gemv_qm[M];
    }
    list[NG - 1].pl = P_.gemv_qm_wide[M];
  }
  for (int l = 0; l < LAYERS; l++) {
    Pass *q = list + l * NGP;
    int pc[6] = {M, C, C + M, 0, TC, 0};
    memcpy(q[2].pc, pc, sizeof pc);
    memcpy(q[3].pc, pc, sizeof pc);
    q[0].gx = q[5].gx = M;      // RMSNorm: one workgroup per row
    q[2].gx = 20 * M;           // qkv_post: 20 heads' worth of 64 invocations per row
    q[3].gy = M;                // attention: one workgroup per (head, row)
    q[8].gx = G(M * FF);        // swiglu
    q[10].gx = G(M * D / 4);    // residual
  }
  list[NG - 2].gx = M;
}

// Prompt lookup: the up to k tokens that followed the latest earlier occurrence of the last n
// tokens of h[0..len-1] (n = 3, 2, 1: the longest match first). Returns how many (0: none).
static int propose(const int32_t *h, int len, int k, int32_t *out) {
  for (int n = 3; n >= 1; n--)
    for (int j = len - n - 1; j >= 0; j--) {
      if (memcmp(h + j, h + len - n, sizeof(int32_t) * n)) continue;
      int c = 0;
      while (c < k && j + n + c < len) { out[c] = h[j + n + c]; c++; }
      return c;
    }
  return 0;
}

static Gen *gen_open(Ctx *c, const char *dir, int TC) {
  if (TC > 7168) { printf("cache capacity %d over attn_decode.comp's TMAX 7168\n", TC); exit(1); }
  Gen *e = calloc(1, sizeof(Gen));
  e->c = c;
  e->TC = TC;
  e->cached = calloc(TC, sizeof(int32_t));
  e->reuse_on = 1;
  e->spec_on = 1;
  e->spec_k = 3;  // more proposals check fewer than they cost: attention re-reads the cache per row (results/run_spec_vk.txt)
  load_real(&e->md, dir, TC);
  Model *md = &e->md;
  const int M = MT;
  // prompt passes (128-token chunks)
  e->s = make_scratch(TC);
  e->xa = make_buf(sizeof(h16) * M * D); e->xb = make_buf(sizeof(h16) * M * D);
  e->lg = make_buf(sizeof(h16) * M * VOCAB);
  prompt_passes(e->pass, md, &e->s, &e->xa, &e->xb, &e->lg);
  // generation passes: gx -> 36 layers -> gx -> final norm -> lm_head -> logits, for one token (gp)
  // or for up to MMAX tokens at once (gpm, a speculative check pass); both use the same buffers, MMAX
  // rows each (one token uses the first)
  Buf *bs[] = {&e->gx, &e->gy, &e->xn, &e->o, &e->hn, &e->h, &e->dn, &e->att};
  for (size_t i = 0; i < sizeof bs / sizeof bs[0]; i++) *bs[i] = make_buf(sizeof(h16) * MMAX * D);
  e->qkv = make_buf(sizeof(h16) * MMAX * NQKV); e->qt = make_buf(sizeof(h16) * MMAX * NH * HD);
  e->gt = make_buf(sizeof(h16) * MMAX * FF); e->up = make_buf(sizeof(h16) * MMAX * FF);
  e->mm = make_buf(sizeof(h16) * MMAX * FF);
  e->logits = make_buf(sizeof(h16) * MMAX * VOCAB);
  e->cs = make_buf(sizeof(h16) * MMAX * HD); e->sn = make_buf(sizeof(h16) * MMAX * HD);
  gen_passes(e, e->gp, P_.gemv_q8, P_.gemv_q8_wide);
  gen_passes(e, e->gpm, P_.gemv_qm[2], P_.gemv_qm_wide[2]);  // gen_rows() picks the build for M
  return e;
}

// Greedy generation after ids[0..n-1]: the prompt in 128-token chunks, then one
// submission per token. Returns the number of new tokens, -1 if over capacity.
static int gen_run(Gen *e, const int32_t *ids, int n, int max_new, const int32_t *stop, int nstop,
                   const engine_sampling *sp, engine_token_fn fn, void *user, engine_stats *st) {
  if (n < 1 || n + max_new > e->TC) return -1;
  if (!sampling_ok(sp)) return -2;
  uint8_t *seen = calloc((VOCAB + 7) / 8, 1);
  for (int i = 0; i < n; i++) seen[ids[i] >> 3] |= 1 << (ids[i] & 7);
  uint64_t rng = sp->seed;
  Ctx *c = e->c;
  Model *md = &e->md;
  const int M = MT, chunks = (n + M - 1) / M, TC = e->TC;
  // Prefix reuse: keep the cache for the longest common prefix with what it holds, rounded down
  // to a 128-token chunk (the prompt passes need the cache length to be a multiple of 128), and
  // at least the last prompt chunk is read (its last token's logits give the first new token).
  int lcp = 0;
  while (e->reuse_on && lcp < n && lcp < e->ncached && e->cached[lcp] == ids[lcp]) lcp++;
  int first = lcp / M;
  if (first > chunks - 1) first = chunks - 1;
  double t0 = now_ms(), tl;
  int next = 0;
  for (int ch = first; ch < chunks; ch++) {
    int C = ch * M, rows = n - C < M ? n - C : M;
    memset(e->xa.map, 0, e->xa.size);
    for (int r = 0; r < rows; r++) embed(md, ids[C + r], (h16 *)e->xa.map + (size_t)r * D);
    prompt_chunk(c, e->pass, &e->s, C, TC, &tl);
    if (ch == chunks - 1) {  // the last prompt token's logits give the first new token
      memcpy(e->lcopy, (h16 *)e->lg.map + (size_t)(rows - 1) * VOCAB, sizeof(h16) * VOCAB);
      next = pick_token(e->lcopy, seen, sp, &rng);
    }
  }
  memcpy(e->cached, ids, sizeof(int32_t) * n);
  e->ncached = n;
  const double t1 = now_ms(), tsp = c->props.limits.timestampPeriod;
  double *gpu = malloc(sizeof(double) * (max_new + 1));
  int g = 0, passes = 0;
  int32_t draft[MMAX];
  // Each pass feeds `next` (chosen, emitted, not yet in the cache) and up to MMAX-1 tokens proposed
  // by prompt lookup after it; row j's logits choose the token after row j's input. A proposal is
  // kept while it is the token the model chooses there (pick_token_spec: identical to one token per
  // pass when greedy, the same distribution when sampling); the first refused one is replaced by
  // the model's choice, which becomes `next`. Cache entries written for refused proposals lie past
  // the cache length and are overwritten by the next pass before anything reads them.
  for (;;) {
    g++;
    seen[next >> 3] |= 1 << (next & 7);
    fn(user, next);
    int stopped = 0;
    for (int i = 0; i < nstop; i++) stopped |= next == stop[i];
    if (stopped || g == max_new) break;
    const int C = n + g - 1;  // position of the token being fed
    e->cached[C] = next;      // its K/V lands in the cache at C
    e->ncached = C + 1;
    int k = e->spec_on ? propose(e->cached, C + 1, e->spec_k, draft) : 0;
    if (k > max_new - g) k = max_new - g;  // proposals past max_new could never be emitted
    const int M = k + 1;
    embed(md, next, e->gx.map);
    for (int j = 0; j < k; j++) embed(md, draft[j], (h16 *)e->gx.map + (size_t)(j + 1) * D);
    rotary_rows(&e->cs, &e->sn, C, M);
    Pass *list = M == 1 ? e->gp : e->gpm;
    gen_rows(list, M, C, TC);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
    CHECK(vkBeginCommandBuffer(c->cb, &bi));
    vkCmdResetQueryPool(c->cb, c->qp, 0, 2);
    vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qp, 0);
    record(c->cb, list, NG, c->qp, NG);
    CHECK(vkEndCommandBuffer(c->cb));
    submit_wait(c);
    uint64_t ts[2];
    CHECK(vkGetQueryPoolResults(dev, c->qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    gpu[passes++] = (ts[1] - ts[0]) * tsp / 1e6;
    int done = 0;
    for (int j = 0;; j++) {
      // copy out first: the buffer is not host-cached, element-wise reads cost 26 ms (results/run_gen_vk.txt)
      memcpy(e->lcopy, (h16 *)e->logits.map + (size_t)j * VOCAB, sizeof(h16) * VOCAB);
      if (j == k) { next = pick_token(e->lcopy, seen, sp, &rng); break; }
      int t = pick_token_spec(e->lcopy, seen, sp, &rng, draft[j]);
      if (t != draft[j]) { next = t; break; }
      g++;  // the proposal is kept: emitted, and already in the cache at C + 1 + j
      seen[t >> 3] |= 1 << (t & 7);
      fn(user, t);
      e->cached[C + 1 + j] = t;
      e->ncached = C + 2 + j;
      for (int i = 0; i < nstop; i++) done |= t == stop[i];
      if (done || g == max_new) { done = 1; break; }
    }
    if (done) break;
  }
  qsort(gpu, passes, sizeof(double), cmp_d);
  *st = (engine_stats){n, g, t1 - t0, now_ms() - t1, passes ? gpu[passes / 2] : 0, first * M, passes};
  free(gpu);
  free(seen);
  return g;
}

static int32_t *read_ids(const char *path, int32_t *n) {
  FILE *f = fopen(path, "rb");
  if (!f) { printf("cannot open %s\n", path); exit(1); }
  if (fread(n, 4, 1, f) != 1) { printf("short read: %s\n", path); exit(1); }
  int32_t *ids = malloc(sizeof(int32_t) * *n);
  if (fread(ids, 4, *n, f) != (size_t)*n) { printf("short read: %s\n", path); exit(1); }
  fclose(f);
  return ids;
}

static void collect(void *user, int32_t token) {
  int32_t *out = user;
  out[++out[0]] = token;  // out[0] counts
}
static int run_gen(Ctx *c, const char *dir, const char *ids_path, int max_new, const char *out_path,
                   const engine_sampling *sp) {
  FILE *f = fopen(ids_path, "rb");
  if (!f) { printf("cannot open %s\n", ids_path); return 1; }
  int32_t n;
  if (fread(&n, 4, 1, f) != 1) { printf("short read: token count\n"); return 1; }
  int32_t *ids = malloc(sizeof(int32_t) * n), *out = calloc(max_new + 1, sizeof(int32_t));
  if (fread(ids, 4, n, f) != (size_t)n) { printf("short read: ids\n"); return 1; }
  fclose(f);
  long mem0 = mem_available_mb();
  double t0 = now_ms();
  Gen *e = gen_open(c, dir, ((n + max_new + MT - 1) / MT) * MT);
  printf("real weights (8-bit) loaded in %.1f s; MemAvailable %ld -> %ld MB; prompt %d tokens, up to %d new\n",
         (now_ms() - t0) / 1e3, mem0, mem_available_mb(), n, max_new);
  const int32_t stop[] = {151643, 151645};  // <|endoftext|>, <|im_end|>
  engine_stats st;
  int g = gen_run(e, ids, n, max_new, stop, 2, sp, collect, out, &st);
  if (g < 0) { printf("generation refused: %d (-1 over capacity, -2 sampling settings out of range)\n", g); return 1; }
  printf("prompt: %d tokens in %.2f s wall (embeddings included)\n", n, st.prompt_ms / 1e3);
  printf("generated %d tokens:", g);
  for (int i = 1; i <= g; i++) printf(" %d", out[i]);
  printf("\n");
  if (g > 1)
    printf("%d tokens in %d passes; GPU per pass median %.1f ms; %.2f s wall -> %.1f tokens/s\n", g - 1,
           st.gen_passes, st.step_gpu_ms_med, st.gen_ms / 1e3, (g - 1) / (st.gen_ms / 1e3));
  if (!(f = fopen(out_path, "wb"))) { printf("cannot write %s\n", out_path); return 1; }
  fwrite(out, 4, g + 1, f);  // count, then the tokens
  fclose(f);
  return 0;
}

// ---- reuse check: prompt B after prompt A in one engine, with and without prefix reuse ----
// B is meant to extend A (A, its reply, a follow-up). Greedy, so B's tokens must be identical
// with reuse and with every prompt read whole.
static int run_reuse(Ctx *c, const char *dir, const char *a_path, const char *b_path, int max_new) {
  int32_t na, nb;
  int32_t *a = read_ids(a_path, &na), *b = read_ids(b_path, &nb);
  Gen *e = gen_open(c, dir, 4096);
  const int32_t stop[] = {151643, 151645};
  const engine_sampling greedy = {0, 1, 1, 1, 0};
  int32_t *outs[3];
  int gs[3];
  const char *label[3] = {"A", "B, prefix reused", "B, read whole"};
  for (int run = 0; run < 3; run++) {
    if (run == 2) e->reuse_on = 0;
    outs[run] = calloc(max_new + 1, sizeof(int32_t));
    engine_stats st;
    gs[run] = gen_run(e, run ? b : a, run ? nb : na, max_new, stop, 2, &greedy, collect, outs[run], &st);
    printf("%-17s: prompt %4d tokens, %4d reused, read in %6.0f ms; %3d new in %5.0f ms:", label[run],
           st.prompt_tokens, st.prompt_reused, st.prompt_ms, gs[run], st.gen_ms);
    for (int i = 1; i <= gs[run] && i <= 24; i++) printf(" %d", outs[run][i]);
    printf("\n");
  }
  int same = gs[1] == gs[2] && !memcmp(outs[1], outs[2], sizeof(int32_t) * (gs[1] + 1));
  printf("B with reuse vs B read whole: %s\n", same ? "IDENTICAL tokens" : "DIFFERENT tokens");
  return same ? 0 : 1;
}

// ---- speculation check: one prompt greedy, one token per pass vs speculative passes ----
// Greedy, so the tokens must be identical; then the GPU time of one generation pass for M = 1..MMAX
// tokens at the cache position where the reply ended (the cost of checking M - 1 proposals).
static double median_ms(Ctx *c, const Pass *p, int np, int runs, double *lo, double *hi, double *wall_med);
static int run_spec(Ctx *c, const char *dir, const char *ids_path, int max_new) {
  int32_t n;
  int32_t *ids = read_ids(ids_path, &n);
  Gen *e = gen_open(c, dir, 4096);
  e->reuse_on = 0;  // every run reads the prompt whole: only generation differs
  const int32_t stop[] = {151643, 151645};
  const engine_sampling greedy = {0, 1, 1, 1, 0};
  int32_t *outs[MMAX];
  int gs[MMAX], same = 1;
  for (int run = 0; run < MMAX; run++) {  // run 0: one token per pass; run k: up to k proposals
    e->spec_on = run > 0;
    e->spec_k = run ? run : 1;
    outs[run] = calloc(max_new + 1, sizeof(int32_t));
    engine_stats st;
    gs[run] = gen_run(e, ids, n, max_new, stop, 2, &greedy, collect, outs[run], &st);
    printf("%s%d: %3d new tokens in %3d passes (%.2f per pass), GPU per pass median %5.1f ms, %6.0f ms wall\n",
           run ? "up to proposals " : "one token per pass ", run, gs[run], st.gen_passes,
           st.gen_passes ? (gs[run] - 1.0) / st.gen_passes : 0, st.step_gpu_ms_med, st.gen_ms);
    same &= gs[run] == gs[0] && !memcmp(outs[run], outs[0], sizeof(int32_t) * (gs[0] + 1));
  }
  printf("tokens: %s\n", same ? "IDENTICAL in every run" : "DIFFERENT");
  const int C = e->ncached;
  for (int M = 1; M <= MMAX; M++) {
    Pass *list = M == 1 ? e->gp : e->gpm;
    gen_rows(list, M, C, e->TC);
    double lo, hi, t = median_ms(c, list, NG, 7, &lo, &hi, NULL);
    printf("  pass of %d token(s) at cache %d: GPU median %5.1f ms (%5.1f .. %5.1f)\n", M, C, t, lo, hi);
  }
  // where a pass's time goes: each layer pass over the 36 layers, and the final norm + lm_head
  printf("  per kernel (36 layers), 1 token vs 2 tokens, GPU median ms:\n");
  Pass sub[LAYERS];
  for (int i = 0; i <= NGP; i++) {
    double tm[2];
    for (int M = 1; M <= 2; M++) {
      Pass *list = M == 1 ? e->gp : e->gpm;
      gen_rows(list, M, C, e->TC);
      int np = i < NGP ? LAYERS : 2;
      for (int l = 0; l < np; l++) sub[l] = i < NGP ? list[l * NGP + i] : list[NG - 2 + l];
      tm[M - 1] = median_ms(c, sub, np, 7, NULL, NULL, NULL);
    }
    printf("    %-22s %6.1f %6.1f\n", i < NGP ? e->gp[i].name : "final rmsnorm + lm_head", tm[0], tm[1]);
  }
  return same ? 0 : 1;
}

// ---- decode mode: one token's weight reads (M = 1) ----
// Times the matrix-vector kernel variants on each projection shape (checked
// against a CPU dot product), then one token's projections through all 36 layers
// plus the lm_head in one submission, barriers between, as generation would run.
// fp16: on the prompt path's weights (Wkn). q8 / q4: weights quantised from
// them, one fp16 scale per 32 inputs and output (gemv_q.comp); timing and
// kernel correctness only, the quantisation error is not measured here.

static double median_ms(Ctx *c, const Pass *p, int np, int runs, double *lo, double *hi, double *wall_med) {
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
  CHECK(vkBeginCommandBuffer(c->cb, &bi));
  vkCmdResetQueryPool(c->cb, c->qp, 0, 2);
  vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qp, 0);
  record(c->cb, p, np, c->qp, np);
  CHECK(vkEndCommandBuffer(c->cb));
  double t[64], w[64];
  for (int r = 0; r < runs + 1; r++) {
    double w0 = now_ms();
    submit_wait(c);
    double wall = now_ms() - w0;
    uint64_t ts[2];
    CHECK(vkGetQueryPoolResults(dev, c->qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    if (r) { t[r - 1] = (ts[1] - ts[0]) * c->props.limits.timestampPeriod / 1e6; w[r - 1] = wall; }
  }
  qsort(t, runs, sizeof(double), cmp_d);
  qsort(w, runs, sizeof(double), cmp_d);
  if (lo) *lo = t[0];
  if (hi) *hi = t[runs - 1];
  if (wall_med) *wall_med = w[runs / 2];
  return t[runs / 2];
}

// Largest error over 64 sampled outputs of y = x . W, W given as a function of (k, n),
// relative to the sum of |products| / sqrt(K).
typedef double (*WeightAt)(const void *ctx, int k, int n);
static double check_gemv(const h16 *x, const h16 *y, int K, int N, WeightAt wat, const void *ctx) {
  double worst = 0;
  for (int s = 0; s < 64; s++) {
    int n = (int)(((long)s * 7919) % N);
    double ref = 0, sc = 0;
    for (int k = 0; k < K; k++) {
      double pr = (double)x[k] * wat(ctx, k, n);
      ref += pr;
      sc += fabs(pr);
    }
    double e = fabs((double)y[n] - ref) / (sc / sqrt((double)K) + 1e-9);
    if (e > worst) worst = e;
  }
  return worst;
}

static int run_decode(Ctx *c, int bits, int runs) {
  long mem0 = mem_available_mb();
  double t0 = now_ms();
  Layer *L = make_layer();
  LayerW w0 = make_weights();  // layer 0 in fp16 Wkn, the source of every format
  fill_weights(&w0, L);
  Buf lm16 = make_buf(sizeof(h16) * (size_t)D * VOCAB);  // lm_head, Wkn[D][VOCAB]
  rng = 7;
  for (size_t i = 0; i < (size_t)D * VOCAB; i++) ((h16 *)lm16.map)[i] = (h16)(frand() * 0.05);
  const char *names[6] = {"qkv  2048 -> 2560", "o    2048 -> 2048", "gate 2048 -> 11008",
                          "up   2048 -> 11008", "down 11008 -> 2048", "lm_head 2048 -> 151936"};
  Buf *src[6] = {&w0.wqkv, &w0.wo, &w0.wg, &w0.wu, &w0.wd, &lm16};
  int KN[6][2] = {{D, NQKV}, {D, D}, {D, FF}, {D, FF}, {FF, D}, {D, VOCAB}};
  DW m[LAYERS][5], head;
  for (int j = 0; j < 6; j++) {
    DW d = bits == 16 ? (DW){KN[j][0], KN[j][1], *src[j], {0}} : quantise(src[j]->map, KN[j][0], KN[j][1], bits);
    if (j < 5) m[0][j] = d;
    else head = d;
  }
  for (int l = 1; l < LAYERS; l++)
    for (int j = 0; j < 5; j++) m[l][j] = dw_clone(&m[0][j]);
  double bytes = 0;
  for (int l = 0; l < LAYERS; l++)
    for (int j = 0; j < 5; j++) bytes += m[l][j].w.size + m[l][j].sc.size;
  bytes += head.w.size + head.sc.size;
  printf("fp%s weights: 36 layers + lm_head, %.2f GB, ready in %.1f s; MemAvailable %ld -> %ld MB\n",
         bits == 16 ? "16" : bits == 8 ? "->q8" : "->q4", bytes / 1e9, (now_ms() - t0) / 1e3, mem0, mem_available_mb());
  Buf x = make_buf(sizeof(h16) * FF), y = make_buf(sizeof(h16) * VOCAB);
  rng = 99;
  for (int i = 0; i < FF; i++) ((h16 *)x.map)[i] = (h16)frand();

  struct { const char *name; const unsigned char *spv; unsigned len; int NT, out; } v16[] = {
      {"16x16", gemv_kn_16x16_spv, gemv_kn_16x16_spv_len, 16, 4},
      {"32x8", gemv_kn_32x8_spv, gemv_kn_32x8_spv_len, 32, 4},
      {"64x4", gemv_kn_64x4_spv, gemv_kn_64x4_spv_len, 64, 4},
      {"8x32", gemv_kn_8x32_spv, gemv_kn_8x32_spv_len, 8, 4},
  }, v8[] = {
      {"32x8", gemv_q8_32x8_spv, gemv_q8_32x8_spv_len, 32, 4},
      {"64x4", gemv_q8_64x4_spv, gemv_q8_64x4_spv_len, 64, 4},
      {"32x8u4", gemv_q8_32x8_u4_spv, gemv_q8_32x8_u4_spv_len, 32, 4},
      {"32x8u32", gemv_q8_32x8_u32_spv, gemv_q8_32x8_u32_spv_len, 32, 4},
      {"64x4u4", gemv_q8_64x4_u4_spv, gemv_q8_64x4_u4_spv_len, 64, 4},
      {"64x4u32", gemv_q8_64x4_u32_spv, gemv_q8_64x4_u32_spv_len, 64, 4},
      {"128x2u32", gemv_q8_128x2_u32_spv, gemv_q8_128x2_u32_spv_len, 128, 4},
      {"256x1u32", gemv_q8_256x1_u32_spv, gemv_q8_256x1_u32_spv_len, 256, 4},
  }, v4[] = {
      {"32x8", gemv_q4_32x8_spv, gemv_q4_32x8_spv_len, 32, 8},
      {"64x4", gemv_q4_64x4_spv, gemv_q4_64x4_spv_len, 64, 8},
  }, *v = bits == 16 ? v16 : bits == 8 ? v8 : v4;
  const int NV = bits == 16 ? 4 : bits == 8 ? 8 : 2;
  #define DSET(d) (d.sc.size ? set_of(4, &x, &d.w, &y, &d.sc) : set_of(3, &x, &d.w, &y))
  #define PASS(nm, d, vi, ds_) (Pass){nm, pl[vi], ds_, (uint32_t)((d.N / v[vi].out + v[vi].NT - 1) / v[vi].NT), 1, 1, \
                                      {1, d.N, d.K, 1, d.N, 0}}
  VkPipeline pl[8];
  for (int vi = 0; vi < NV; vi++) pl[vi] = make_pipeline(playout, v[vi].spv, v[vi].len);
  printf("one shape at a time (layer 0), median of %d runs:\n", runs);
  for (int j = 0; j < 6; j++) {
    DW d = j < 5 ? m[0][j] : head;
    VkDescriptorSet ds = DSET(d);
    for (int vi = 0; vi < NV; vi++) {
      Pass ps = PASS(names[j], d, vi, ds);
      memset(y.map, 0, y.size);
      double t = median_ms(c, &ps, 1, runs, NULL, NULL, NULL);
      F16At fa = {d.w.map, d.N};
      QAt qa = {d.w.map, d.sc.map, d.N, bits};
      double e = check_gemv(x.map, y.map, d.K, d.N, bits == 16 ? f16_at : q_at, bits == 16 ? (void *)&fa : (void *)&qa);
      double mb = (d.w.size + d.sc.size) / 1e6;
      printf("  %-24s %-6s %7.3f ms | %6.1f MB at %5.1f GB/s | error %.3f %s\n", names[j], v[vi].name, t, mb, mb / t, e,
             e < 0.05 ? "(OK)" : "(CHECK)");
    }
  }
  if (bits == 8) {  // lm_head (2048 -> 151936): workgroup shapes
    struct { const char *name; const unsigned char *spv; unsigned len; int NT; } lv[] = {
        {"64x4u32", gemv_q8_64x4_u32_spv, gemv_q8_64x4_u32_spv_len, 64},
        {"64x8u32", gemv_q8_64x8_u32_spv, gemv_q8_64x8_u32_spv_len, 64},
        {"64x16u32", gemv_q8_64x16_u32_spv, gemv_q8_64x16_u32_spv_len, 64},
        {"128x2u32", gemv_q8_128x2_u32_spv, gemv_q8_128x2_u32_spv_len, 128},
        {"256x1u32", gemv_q8_256x1_u32_spv, gemv_q8_256x1_u32_spv_len, 256},
    };
    VkDescriptorSet ds_head = DSET(head);
    printf("lm_head 2048 -> 151936 (330.6 MB), median of %d runs, warm (each run 8 times back to back):\n", runs);
    for (size_t vi = 0; vi < sizeof lv / sizeof lv[0]; vi++) {
      VkPipeline lp = make_pipeline(playout, lv[vi].spv, lv[vi].len);
      Pass one = {"lm_head", lp, ds_head, (uint32_t)((VOCAB / 4 + lv[vi].NT - 1) / lv[vi].NT), 1, 1,
                  {1, VOCAB, D, 1, VOCAB, 0}};
      Pass rep[8];
      for (int r = 0; r < 8; r++) rep[r] = one;  // back to back: the GPU stays clocked up
      memset(y.map, 0, y.size);
      double t = median_ms(c, rep, 8, runs, NULL, NULL, NULL) / 8;
      QAt qa = {head.w.map, head.sc.map, head.N, 8};
      double e = check_gemv(x.map, y.map, head.K, head.N, q_at, &qa);
      double mb = (head.w.size + head.sc.size) / 1e6;
      printf("  %-16s %7.3f ms | %5.1f GB/s | error %.3f %s\n", lv[vi].name, t, mb / t, e, e < 0.05 ? "(OK)" : "(CHECK)");
      vkDestroyPipeline(dev, lp, NULL);
    }
  }
  // one token: 36 layers x 5 projections + lm_head, one submission
  const int NP = LAYERS * 5 + 1;
  Pass *tok = malloc(sizeof(Pass) * NP);
  VkDescriptorSet *tds = malloc(sizeof(VkDescriptorSet) * NP);
  for (int l = 0; l < LAYERS; l++)
    for (int j = 0; j < 5; j++) tds[l * 5 + j] = DSET(m[l][j]);
  tds[NP - 1] = DSET(head);
  VkPipeline pl_head = bits == 8 ? make_pipeline(playout, gemv_q8_256x1_u32_spv, gemv_q8_256x1_u32_spv_len) : NULL;
  for (int pass2 = 0; pass2 < (bits == 8 ? 2 : 1); pass2++)
  for (int vi = 0; vi < NV; vi++) {
    const int headwide = pass2 == 1;
    if (headwide) printf("(lm_head on 256x1u32) ");
    for (int l = 0; l < LAYERS; l++)
      for (int j = 0; j < 5; j++) tok[l * 5 + j] = PASS(names[j], m[l][j], vi, tds[l * 5 + j]);
    tok[NP - 1] = PASS(names[5], head, vi, tds[NP - 1]);
    if (bits == 8 && headwide) {  // lm_head on the 256x1 unrolled build, whatever the layers use
      tok[NP - 1].pl = pl_head;
      tok[NP - 1].gx = (uint32_t)((VOCAB / 4 + 255) / 256);
    }
    double lo, hi, wall, tl = median_ms(c, tok, NP - 1, runs, NULL, NULL, NULL);
    double tt = median_ms(c, tok, NP, runs, &lo, &hi, &wall);
    printf("one token, %-6s: 36 layers %6.1f ms; with lm_head %6.1f ms GPU (%.1f-%.1f), wall %6.1f ms | %.2f GB at %4.1f GB/s"
           " -> %.1f tokens/s (attention not included)\n",
           v[vi].name, tl, tt, lo, hi, wall, bytes / 1e9, bytes / 1e6 / tt, 1e3 / tt);
  }
  printf("MemAvailable at end %ld MB\n", mem_available_mb());
  return 0;
}

// Device, layouts, descriptor pool, pipelines, command buffer, timestamps, fence.
static void setup(Ctx *c) {
  uint32_t qfam;
  vk_init(&c->props, &c->queue, &qfam);
  printf("GPU: %s | Qwen2.5-3B, %d tokens per step, fp16\n", c->props.deviceName, MT);

  VkDescriptorSetLayoutBinding b[NB];
  for (int i = 0; i < NB; i++)
    b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, NB, b};
  CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 6 * sizeof(int)};
  VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr};
  CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &playout));
  const uint32_t MAXSETS = 3 * NPASS * LAYERS + 64;  // prompt passes and both generation pass lists
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAXSETS * NB};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, MAXSETS, 1, &ps};
  CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &dpool));
  dummy = make_buf(256);
  P_ = (Pipes){make_pipeline(playout, rmsnorm_t_spv, rmsnorm_t_spv_len),
               make_pipeline(playout, rmsnorm_t_add_spv, rmsnorm_t_add_spv_len),
               make_pipeline(playout, gemm_splitk_8x4_spv, gemm_splitk_8x4_spv_len),
               make_pipeline(playout, reduce_splitk_spv, reduce_splitk_spv_len),
               make_pipeline(playout, gemm_reg_8x4_mf_spv, gemm_reg_8x4_mf_spv_len),
               make_pipeline(playout, qkv_post_spv, qkv_post_spv_len),
               make_pipeline(playout, gemm_reg_8x4_mf_f32_spv, gemm_reg_8x4_mf_f32_spv_len),
               make_pipeline(playout, softmax_stats_spv, softmax_stats_spv_len),
               make_pipeline(playout, softmax_tp_spv, softmax_tp_spv_len),
               make_pipeline(playout, reduce_splitk_t_spv, reduce_splitk_t_spv_len),
               make_pipeline(playout, swiglu_t_spv, swiglu_t_spv_len),
               make_pipeline(playout, add_spv, add_spv_len),
               make_pipeline(playout, gemm_splitk_8x4_q8_spv, gemm_splitk_8x4_q8_spv_len),
               make_pipeline(playout, gemm_reg_8x4_mf_q8_spv, gemm_reg_8x4_mf_q8_spv_len),
               make_pipeline(playout, gemv_q8_64x4_u32_spv, gemv_q8_64x4_u32_spv_len),
               make_pipeline(playout, attn_decode_spv, attn_decode_spv_len),
               make_pipeline(playout, gemv_q8_256x1_u32_spv, gemv_q8_256x1_u32_spv_len)};
#define QM(m) P_.gemv_qm[m] = make_pipeline(playout, gemv_qm8_64x4_m##m##_spv, gemv_qm8_64x4_m##m##_spv_len); \
              P_.gemv_qm_wide[m] = make_pipeline(playout, gemv_qm8_256x1_m##m##_spv, gemv_qm8_256x1_m##m##_spv_len);
  QM(2) QM(3) QM(4) QM(5) QM(6) QM(7) QM(8)
#undef QM

  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
  VkCommandPool cpool;
  CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cpool));
  VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  CHECK(vkAllocateCommandBuffers(dev, &cai, &c->cb));
  VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 64, 0};
  CHECK(vkCreateQueryPool(dev, &qpi, NULL, &c->qp));
  VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
  CHECK(vkCreateFence(dev, &fci, NULL, &c->fence));
}

#ifndef ENGINE_LIB
int main(int argc, char **argv) {
  Ctx c;
  setup(&c);

  if (argc > 1 && !strcmp(argv[1], "model")) {
    if (argc < 4) { printf("usage: layer_vk model <chunks> <repeats> [q8]\n"); return 1; }
    Q8 = argc > 4 && !strcmp(argv[4], "q8");
    return run_model(&c, atoi(argv[2]), atoi(argv[3]));
  }
  if (argc > 1 && !strcmp(argv[1], "real")) {
    if (argc < 4) { printf("usage: layer_vk real <weights dir> <logits out>\n"); return 1; }
    return run_real(&c, argv[2], argv[3]);
  }
  if (argc > 1 && !strcmp(argv[1], "gen")) {
    engine_sampling sp = {0, 1, 1, 1, 0};  // greedy
    int ok = argc == 7 && !strcmp(argv[6], "greedy");
    if (argc == 12 && !strcmp(argv[6], "sample")) {
      sp = (engine_sampling){strtof(argv[7], NULL), atoi(argv[8]), strtof(argv[9], NULL), strtof(argv[10], NULL),
                             strtoull(argv[11], NULL, 10)};
      ok = 1;
    }
    if (!ok) {
      printf("usage: layer_vk gen <weights dir> <prompt ids> <max new tokens> <ids out> greedy\n"
             "       layer_vk gen ... sample <temperature> <top_k> <top_p> <repetition_penalty> <seed>\n");
      return 1;
    }
    return run_gen(&c, argv[2], argv[3], atoi(argv[4]), argv[5], &sp);
  }
  if (argc > 1 && !strcmp(argv[1], "reuse")) {
    if (argc < 6) { printf("usage: layer_vk reuse <weights dir> <prompt A ids> <prompt B ids> <max new>\n"); return 1; }
    return run_reuse(&c, argv[2], argv[3], argv[4], atoi(argv[5]));
  }
  if (argc > 1 && !strcmp(argv[1], "spec")) {
    if (argc < 5) { printf("usage: layer_vk spec <weights dir> <prompt ids> <max new>\n"); return 1; }
    return run_spec(&c, argv[2], argv[3], atoi(argv[4]));
  }
  if (argc > 2 && !strcmp(argv[1], "decode")) {
    int bits = !strcmp(argv[2], "fp16") ? 16 : !strcmp(argv[2], "q8") ? 8 : !strcmp(argv[2], "q4") ? 4 : 0;
    if (!bits) { printf("usage: layer_vk decode fp16|q8|q4 [runs]\n"); return 1; }
    return run_decode(&c, bits, argc > 3 ? atoi(argv[3]) : 10);
  }

  // ---- single-layer mode ----
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  int diag = 0, ncache = 0, caches[16];
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "softmax-diag")) diag = 1;
    else if (!strcmp(argv[i], "q8")) Q8 = 1;
    else if (ncache < 16) caches[ncache++] = atoi(argv[i]);
  }
  if (!ncache) caches[ncache++] = 0;
  if (runs > 64) runs = 64;
  Layer *L = make_layer();  // same random layer as layer_nnapi.c
  FP16W = 1;                // reference: exact float layer with these weights
  LayerW w = make_weights();
  fill_weights(&w, L);
  if (Q8) w = to_q8(&w);
  printf("projection weights: %s\n", Q8 ? "8-bit, one fp16 scale per 32 inputs and output" : "fp16");
  double tsp = c.props.limits.timestampPeriod;

  for (int ci = 0; ci < ncache; ci++) {
    const int M = MT, C = caches[ci], T = C + M;
    // capacity one chunk beyond what this step uses, so the check covers a stride != length
    const int TC = T + M;
    if (C % 128) { printf("cache length must be a multiple of 128 (split-K over positions)\n"); return 1; }
    Scratch s = make_scratch(TC);
    Buf x = make_buf(sizeof(h16) * M * D), y = make_buf(sizeof(h16) * M * D),
        kc = make_buf(sizeof(h16) * NKV * HD * TC), vc = make_buf(sizeof(h16) * NKV * TC * HD);
    // inputs, generated as in layer_nnapi.c (same seed): x, rotary tables for positions C.., past K/V
    IO io = {0};
    io.x = x.map; io.cs = s.cs.map; io.sn = s.sn.map;
    io.pk = C ? malloc(sizeof(h16) * NKV * C * HD) : NULL;
    io.pv = C ? malloc(sizeof(h16) * NKV * C * HD) : NULL;
    rng = 99;
    for (int i = 0; i < M * D; i++) io.x[i] = (h16)frand();
    rotary(&s, C);
    for (size_t i = 0; C && i < (size_t)NKV * C * HD; i++) { io.pk[i] = (h16)(frand() * KMAG); io.pv[i] = (h16)frand(); }
    for (int kv = 0; kv < NKV; kv++)  // cache positions 0..C-1: K as Kt[kv][dim][TC], V as V[kv][TC][dim]
      for (int t = 0; t < C; t++)
        for (int d = 0; d < HD; d++) {
          ((h16 *)kc.map)[((size_t)kv * HD + d) * TC + t] = io.pk[((size_t)kv * C + t) * HD + d];
          ((h16 *)vc.map)[((size_t)kv * TC + t) * HD + d] = io.pv[((size_t)kv * C + t) * HD + d];
        }

    Pass pass[NPASS];
    layer_passes(pass, &w, &s, &x, &y, &kc, &vc);
    pass_sizes(pass, C, TC);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
    CHECK(vkBeginCommandBuffer(c.cb, &bi));
    vkCmdResetQueryPool(c.cb, c.qp, 0, NPASS + 1);
    vkCmdWriteTimestamp(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qp, 0);
    record(c.cb, pass, NPASS, c.qp, 1);
    CHECK(vkEndCommandBuffer(c.cb));

    double t[NPASS + 1][64];
    for (int r = 0; r < runs + 1; r++) {
      submit_wait(&c);
      uint64_t ts[NPASS + 1];
      CHECK(vkGetQueryPoolResults(dev, c.qp, 0, NPASS + 1, sizeof ts, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (r == 0) continue;  // warm-up
      for (int i = 0; i < NPASS; i++) t[i][r - 1] = (ts[i + 1] - ts[i]) * tsp / 1e6;
      t[NPASS][r - 1] = (ts[NPASS] - ts[0]) * tsp / 1e6;
    }
    printf("cache %d, %d tokens: median of %d runs\n", C, M, runs);
    for (int i = 0; i <= NPASS; i++) qsort(t[i], runs, sizeof(double), cmp_d);
    for (int i = 0; i < NPASS; i++) printf("  %-26s %7.2f ms\n", pass[i].name, t[i][runs / 2]);
    printf("  %-26s %7.2f ms (%.1f-%.1f over the runs)\n", "LAYER", t[NPASS][runs / 2], t[NPASS][0], t[NPASS][runs - 1]);

    // check: the reference needs the new K/V rows as [NKV][M][HD]; take them from the cache
    io.k = malloc(sizeof(h16) * NKV * M * HD);
    io.v = malloc(sizeof(h16) * NKV * M * HD);
    for (int kv = 0; kv < NKV; kv++)
      for (int m = 0; m < M; m++)
        for (int d = 0; d < HD; d++) {
          io.k[((size_t)kv * M + m) * HD + d] = ((h16 *)kc.map)[((size_t)kv * HD + d) * TC + C + m];
          io.v[((size_t)kv * M + m) * HD + d] = ((h16 *)vc.map)[((size_t)kv * TC + C + m) * HD + d];
        }
    io.y = y.map;
    Shape sh = {.M = M, .C = C};
    const int rows[] = {0, 1, 37, 64, 99, 127};
    double worst_cos = 1, worst_rel = 0, worst_kv = 1;
    for (size_t ri = 0; ri < sizeof rows / sizeof rows[0]; ri++) {
      int m = rows[ri];
      float yref[D], kref[NKV * HD], vref[NKV * HD];
      ref_row(L, &sh, &io, m, yref, kref, vref);
      double cs, rel;
      compare("y", yref, io.y + (size_t)m * D, D, &cs, &rel);
      if (cs < worst_cos) worst_cos = cs;
      if (rel > worst_rel) worst_rel = rel;
      for (int kv = 0; kv < NKV; kv++) {
        double ck, cv, dummy_rel;
        compare("k", kref + kv * HD, io.k + ((size_t)kv * M + m) * HD, HD, &ck, &dummy_rel);
        compare("v", vref + kv * HD, io.v + ((size_t)kv * M + m) * HD, HD, &cv, &dummy_rel);
        if (ck < worst_kv) worst_kv = ck;
        if (cv < worst_kv) worst_kv = cv;
      }
      printf("  check row %3d: cosine %.5f, relative error %.4f\n", m, cs, rel);
    }
    printf("  worst of %zu rows: cosine %.5f, relative error %.4f; new K/V rows cosine >= %.5f %s\n",
           sizeof rows / sizeof rows[0], worst_cos, worst_rel, worst_kv,
           worst_cos > 0.999 && worst_kv > 0.999 ? "(OK)" : "(CHECK)");

    if (diag) {  // one-pass softmax builds, alone, on this configuration's scores
      VkDescriptorSet diag_ds = set_of(2, &s.sc, &s.pt);
      struct { const char *name; const unsigned char *spv; unsigned len; } v[] = {
          {"one pass, row-major output", softmax_spv, softmax_spv_len},
          {"one pass, transposed output", softmax_t_spv, softmax_t_spv_len},
          {"  its reads only", softmax_reads_spv, softmax_reads_spv_len},
          {"  its transposed writes only", softmax_t_writes_spv, softmax_t_writes_spv_len},
      };
      for (size_t k = 0; k < sizeof v / sizeof v[0]; k++) {
        Pass dp = {v[k].name, make_pipeline(playout, v[k].spv, v[k].len), diag_ds, RQ, 1, NKV, {M, C, T, 0, TC}};
        CHECK(vkBeginCommandBuffer(c.cb, &bi));
        vkCmdResetQueryPool(c.cb, c.qp, 0, 2);
        vkCmdWriteTimestamp(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qp, 0);
        record(c.cb, &dp, 1, c.qp, 1);
        CHECK(vkEndCommandBuffer(c.cb));
        double td[64];
        for (int r = 0; r < runs + 1; r++) {
          submit_wait(&c);
          uint64_t ts[2];
          CHECK(vkGetQueryPoolResults(dev, c.qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
          if (r) td[r - 1] = (ts[1] - ts[0]) * tsp / 1e6;
        }
        qsort(td, runs, sizeof(double), cmp_d);
        printf("  diag: %-28s %7.2f ms\n", v[k].name, td[runs / 2]);
        vkDestroyPipeline(dev, dp.pl, NULL);
      }
    }
  }
  return 0;
}
#endif

// ---- library interface (engine.h) ----
static Ctx lib_ctx;
static Gen *lib_gen;
int engine_open(const char *dir, int ctx_tokens) {
  setup(&lib_ctx);
  lib_gen = gen_open(&lib_ctx, dir, ((ctx_tokens + MT - 1) / MT) * MT);
  return 0;
}
int engine_generate(const int32_t *ids, int n, int max_new, const int32_t *stop, int nstop,
                    const engine_sampling *sampling, engine_token_fn fn, void *user, engine_stats *st) {
  return gen_run(lib_gen, ids, n, max_new, stop, nstop, sampling, fn, user, st);
}
