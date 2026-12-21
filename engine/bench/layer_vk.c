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
//
// Run: adb shell /data/local/tmp/layer_vk [runs] [cache lengths ...] [softmax-diag]   (e.g. 10 0 3072)
//      adb shell /data/local/tmp/layer_vk model <chunks> <repeats>                     (e.g. model 25 3)
// softmax-diag also times the softmax pass alone and diagnostic builds of it
// (reads only; transposed output, and its writes alone) on each configuration's scores.
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

// One layer's weights: q|k|v fused (2048 -> 2560); gate and up separate (fused
// 2048 -> 22016 measured 14.3-14.7 ms, against 11.6-13.0 ms as two).
typedef struct { Buf wqkv, bqkv, wo, wg, wu, wd, g1, g2; } LayerW;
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
static void copy_weights(LayerW *dst, const LayerW *src) {
  const Buf *s = &src->wqkv;
  Buf *d = &dst->wqkv;
  for (int i = 0; i < 8; i++) memcpy(d[i].map, s[i].map, s[i].size);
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
  VkPipeline rms, rms_add, split, reduce, gemm, qkv, scores, sm_stats, sm_tp, reduce_t, swiglu, add;
} Pipes;
static Pipes P_;

// The 18 passes of one layer: x -> y, with KV cache kc (Kt[kv][dim][TC]) and vc (V[kv][TC][dim]).
// Descriptor sets are made here once; pass_sizes() sets what changes with the cache length.
static void layer_passes(Pass *pass, LayerW *w, Scratch *s, Buf *x, Buf *y, Buf *kc, Buf *vc) {
  Pass p[NPASS] = {
      {"rmsnorm", P_.rms, set_of(3, x, &w->g1, &s->xnT)},
      {"qkv proj (split-K 4)", P_.split, set_of(3, &s->xnT, &w->wqkv, &s->P)},
      {"qkv reduce", P_.reduce, set_of(3, &dummy, &s->P, &s->qkv)},
      {"bias + rotary + cache", P_.qkv, set_of(7, &s->qkv, &w->bqkv, &s->cs, &s->sn, &s->qt, kc, vc)},
      {"attn scores Q.K^T", P_.scores, set_of(3, &s->qt, kc, &s->sc)},
      {"attn softmax row stats", P_.sm_stats, set_of(2, &s->sc, &s->st)},
      {"attn softmax transpose", P_.sm_tp, set_of(3, &s->sc, &s->st, &s->pt)},
      {"attn scores.V (split-K 4)", P_.split, set_of(3, &s->pt, vc, &s->P)},
      {"attn reduce", P_.reduce_t, set_of(3, &dummy, &s->P, &s->attT)},
      {"o proj (split-K 4)", P_.split, set_of(3, &s->attT, &w->wo, &s->P)},
      {"o reduce", P_.reduce, set_of(3, &dummy, &s->P, &s->o)},
      {"residual + rmsnorm", P_.rms_add, set_of(5, x, &w->g2, &s->hnT, &s->o, &s->h)},
      {"gate proj", P_.gemm, set_of(3, &s->hnT, &w->wg, &s->gt)},
      {"up proj", P_.gemm, set_of(3, &s->hnT, &w->wu, &s->up)},
      {"swiglu", P_.swiglu, set_of(3, &s->gt, &s->mmT, &s->up)},
      {"down proj (split-K 8)", P_.split, set_of(3, &s->mmT, &w->wd, &s->P)},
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

static void rotary(Scratch *s, int C) {  // tables for positions C .. C+MT-1
  h16 *cs = s->cs.map, *sn = s->sn.map;
  for (int m = 0; m < MT; m++)
    for (int i = 0; i < HD; i++) {
      double a = (C + m) * pow(THETA, -(double)(2 * (i % (HD / 2))) / HD);
      cs[m * HD + i] = (h16)cos(a);
      sn[m * HD + i] = (h16)sin(a);
    }
}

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
    w[l] = make_weights();
    if (l == 0) fill_weights(&w[0], L);
    else copy_weights(&w[l], &w[0]);
    kc[l] = make_buf(sizeof(h16) * NKV * HD * TC);
    vc[l] = make_buf(sizeof(h16) * NKV * TC * HD);
  }
  printf("weights for %d layers (%.2f GB) and KV caches loaded in %.1f s; MemAvailable %ld -> %ld MB\n", LAYERS,
         LAYERS * (double)(w[0].wqkv.size + w[0].wo.size + w[0].wg.size + w[0].wu.size + w[0].wd.size) / 1e9,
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

int main(int argc, char **argv) {
  Ctx c;
  uint32_t qfam;
  vk_init(&c.props, &c.queue, &qfam);
  printf("GPU: %s | Qwen2.5-3B, %d tokens per step, fp16\n", c.props.deviceName, MT);

  VkDescriptorSetLayoutBinding b[NB];
  for (int i = 0; i < NB; i++)
    b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, NB, b};
  CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 6 * sizeof(int)};
  VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr};
  CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &playout));
  const uint32_t MAXSETS = NPASS * LAYERS + 64;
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
               make_pipeline(playout, add_spv, add_spv_len)};

  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
  VkCommandPool cpool;
  CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cpool));
  VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  CHECK(vkAllocateCommandBuffers(dev, &cai, &c.cb));
  VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 64, 0};
  CHECK(vkCreateQueryPool(dev, &qpi, NULL, &c.qp));
  VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
  CHECK(vkCreateFence(dev, &fci, NULL, &c.fence));

  if (argc > 1 && !strcmp(argv[1], "model")) {
    if (argc < 4) { printf("usage: layer_vk model <chunks> <repeats>\n"); return 1; }
    return run_model(&c, atoi(argv[2]), atoi(argv[3]));
  }

  // ---- single-layer mode ----
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  int diag = 0, ncache = 0, caches[16];
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "softmax-diag")) diag = 1;
    else if (ncache < 16) caches[ncache++] = atoi(argv[i]);
  }
  if (!ncache) caches[ncache++] = 0;
  if (runs > 64) runs = 64;
  Layer *L = make_layer();  // same random layer as layer_nnapi.c
  FP16W = 1;                // reference: exact float layer with these weights
  LayerW w = make_weights();
  fill_weights(&w, L);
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
