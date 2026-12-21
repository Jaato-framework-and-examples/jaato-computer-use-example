// One Qwen2.5-3B decoder layer on the GPU (Vulkan compute, fp16), timed per pass
// and checked against the same float reference as layer_nnapi.c (qwen_ref.h).
//
// 128 tokens per step, C tokens already in the KV cache. Passes:
//   RMSNorm (fp32 sums) -> fused q/k/v projection (split-K) -> bias + rotary,
//   new K/V appended to the cache -> attention as matrix multiplies (scores
//   Q.K^T in fp32, causal softmax, scores.V by split-K, batched over the two KV
//   heads with their 8 query heads each; softmax in two passes, row statistics
//   then a tiled normalise-and-transpose) -> o projection (split-K)
//   -> residual + RMSNorm -> gate and up projections -> SwiGLU -> down
//   projection (split-K) -> residual.
// Activations feeding a projection are written transposed (Xt[K][M]) and
// weights are stored Wkn[K][N], the layouts the projection kernels need.
//
// Weights are the random test layer of qwen_ref.h (same as layer_nnapi.c), in
// fp16. Cached keys use KMAG so attention is peaked and a wrong scale shows.
//
// Run: adb shell /data/local/tmp/layer_vk [runs] [cache lengths ...] [softmax-diag]   (e.g. 10 0 3072)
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
#define MAXPASS 20

static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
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

typedef struct { const char *name; VkPipeline pl; VkDescriptorSet ds; uint32_t gx, gy, gz; int pc[4]; } Pass;

// Weight matrix w (rows = outputs, cols = inputs) into Wkn layout [cols][ntot] at output offset n_off.
static void to_kn(h16 *dst, int ntot, int n_off, const QW *w) {
  for (int r = 0; r < w->rows; r++)
    for (int c = 0; c < w->cols; c++)
      dst[(size_t)c * ntot + n_off + r] = (h16)((((int)w->q[(size_t)r * w->cols + c]) - Z) * w->ws);
}
static void bias_to(h16 *dst, int off, const QW *w) {
  for (int r = 0; r < w->rows; r++) dst[off + r] = (h16)(w->bias[r] * S_ACT * w->ws);
}

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  int diag = 0, ncache = 0, caches[16];
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "softmax-diag")) diag = 1;
    else if (ncache < 16) caches[ncache++] = atoi(argv[i]);
  }
  if (!ncache) caches[ncache++] = 0;
  if (runs > 64) runs = 64;
  VkPhysicalDeviceProperties props;
  VkQueue queue;
  uint32_t qfam;
  vk_init(&props, &queue, &qfam);
  printf("GPU: %s | Qwen2.5-3B layer, %d tokens per step, fp16\n", props.deviceName, MT);

  Layer *L = make_layer();  // same random layer as layer_nnapi.c
  FP16W = 1;                // reference: exact float layer with these weights

  VkDescriptorSetLayoutBinding b[NB];
  for (int i = 0; i < NB; i++)
    b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, NB, b};
  CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(int)};
  VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr};
  CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &playout));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64 * NB};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 64, 1, &ps};
  CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &dpool));
  dummy = make_buf(256);

  VkPipeline p_rms = make_pipeline(playout, rmsnorm_t_spv, rmsnorm_t_spv_len),
             p_rms_add = make_pipeline(playout, rmsnorm_t_add_spv, rmsnorm_t_add_spv_len),
             p_split = make_pipeline(playout, gemm_splitk_8x4_spv, gemm_splitk_8x4_spv_len),
             p_reduce = make_pipeline(playout, reduce_splitk_spv, reduce_splitk_spv_len),
             p_gemm = make_pipeline(playout, gemm_reg_8x4_mf_spv, gemm_reg_8x4_mf_spv_len),
             p_qkv = make_pipeline(playout, qkv_post_spv, qkv_post_spv_len),
             p_scores = make_pipeline(playout, gemm_reg_8x4_mf_f32_spv, gemm_reg_8x4_mf_f32_spv_len),
             p_sm_stats = make_pipeline(playout, softmax_stats_spv, softmax_stats_spv_len),
             p_sm_tp = make_pipeline(playout, softmax_tp_spv, softmax_tp_spv_len),
             p_reduce_t = make_pipeline(playout, reduce_splitk_t_spv, reduce_splitk_t_spv_len),
             p_swiglu = make_pipeline(playout, swiglu_t_spv, swiglu_t_spv_len),
             p_add = make_pipeline(playout, add_spv, add_spv_len);

    // weights: q|k|v fused (2048 -> 2560); gate and up separate (fused 2048 -> 22016
  // measured 14.3-15.7 ms, against 5-6 ms for each alone)
  const int NQKV = (NH + 2 * NKV) * HD;
  Buf wqkv = make_buf(sizeof(h16) * (size_t)D * NQKV), bqkv = make_buf(sizeof(h16) * NQKV),
      wo = make_buf(sizeof(h16) * (size_t)D * D), wg = make_buf(sizeof(h16) * (size_t)D * FF),
      wu = make_buf(sizeof(h16) * (size_t)D * FF),
      wd = make_buf(sizeof(h16) * (size_t)FF * D), g1 = make_buf(sizeof(h16) * D), g2 = make_buf(sizeof(h16) * D);
  to_kn(wqkv.map, NQKV, 0, &L->wq);
  to_kn(wqkv.map, NQKV, NH * HD, &L->wk);
  to_kn(wqkv.map, NQKV, NH * HD + NKV * HD, &L->wv);
  bias_to(bqkv.map, 0, &L->wq);
  bias_to(bqkv.map, NH * HD, &L->wk);
  bias_to(bqkv.map, NH * HD + NKV * HD, &L->wv);
  to_kn(wo.map, D, 0, &L->wo);
  to_kn(wg.map, FF, 0, &L->wg);
  to_kn(wu.map, FF, 0, &L->wu);
  to_kn(wd.map, D, 0, &L->wd);
  memcpy(g1.map, L->g1, sizeof(h16) * D);
  memcpy(g2.map, L->g2, sizeof(h16) * D);

  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
  VkCommandPool cpool;
  CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cpool));
  VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(dev, &cai, &cb));
  VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, MAXPASS + 1, 0};
  VkQueryPool qp;
  CHECK(vkCreateQueryPool(dev, &qpi, NULL, &qp));
  VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
  VkFence fence;
  CHECK(vkCreateFence(dev, &fci, NULL, &fence));

  for (int ci = 0; ci < ncache; ci++) {
    const int M = MT, C = caches[ci], T = C + M;
    const int G = NH / NKV, RQ = G * M;  // query rows per KV head: its 8 query heads x M tokens
    if (C % 128) { printf("cache length must be a multiple of 128 (split-K over positions)\n"); return 1; }
    // activations
    Buf x = make_buf(sizeof(h16) * M * D), cs = make_buf(sizeof(h16) * M * HD), sn = make_buf(sizeof(h16) * M * HD),
        xnT = make_buf(sizeof(h16) * D * M), P = make_buf(sizeof(float) * 8 * M * D),
        qkv = make_buf(sizeof(h16) * M * NQKV), qt = make_buf(sizeof(h16) * NKV * HD * RQ),
        sc = make_buf(sizeof(float) * NKV * RQ * T), pt = make_buf(sizeof(h16) * NKV * T * RQ),
        st = make_buf(sizeof(float) * NKV * RQ * 2),
        kc = make_buf(sizeof(h16) * NKV * T * HD), vc = make_buf(sizeof(h16) * NKV * T * HD),
        attT = make_buf(sizeof(h16) * NH * HD * M), o = make_buf(sizeof(h16) * M * D), h = make_buf(sizeof(h16) * M * D),
        hnT = make_buf(sizeof(h16) * D * M), gt = make_buf(sizeof(h16) * M * FF), up = make_buf(sizeof(h16) * M * FF), mmT = make_buf(sizeof(h16) * FF * M),
        dn = make_buf(sizeof(h16) * M * D), y = make_buf(sizeof(h16) * M * D);
    // inputs, generated as in layer_nnapi.c (same seed): x, rotary tables for positions C.., past K/V
    IO io = {0};
    io.x = x.map; io.cs = cs.map; io.sn = sn.map;
    io.pk = C ? malloc(sizeof(h16) * NKV * C * HD) : NULL;
    io.pv = C ? malloc(sizeof(h16) * NKV * C * HD) : NULL;
    rng = 99;
    for (int i = 0; i < M * D; i++) io.x[i] = (h16)frand();
    for (int m = 0; m < M; m++)
      for (int i = 0; i < HD; i++) {
        double a = (C + m) * pow(THETA, -(double)(2 * (i % (HD / 2))) / HD);
        io.cs[m * HD + i] = (h16)cos(a);
        io.sn[m * HD + i] = (h16)sin(a);
      }
    for (size_t i = 0; C && i < (size_t)NKV * C * HD; i++) { io.pk[i] = (h16)(frand() * KMAG); io.pv[i] = (h16)frand(); }
    for (int kv = 0; kv < NKV; kv++) {  // cache positions 0..C-1: K as Kt[kv][dim][pos], V as V[kv][pos][dim]
      for (int t = 0; t < C; t++)
        for (int d = 0; d < HD; d++)
          ((h16 *)kc.map)[((size_t)kv * HD + d) * T + t] = io.pk[((size_t)kv * C + t) * HD + d];
      memcpy((h16 *)vc.map + (size_t)kv * T * HD, io.pv + (size_t)kv * C * HD, sizeof(h16) * C * HD);
    }

#define G(n) (uint32_t)(((n) + 63) / 64)
    Pass pass[MAXPASS] = {
        {"rmsnorm", p_rms, set_of(3, &x, &g1, &xnT), M, 1, 1, {M}},
        {"qkv proj (split-K 4)", p_split, set_of(3, &xnT, &wqkv, &P), G((M / 8) * (NQKV / 4)), 4, 1, {M, NQKV, D, 4}},
        {"qkv reduce", p_reduce, set_of(3, &dummy, &P, &qkv), G(M * NQKV / 4), 1, 1, {M, NQKV, D, 4}},
        {"bias + rotary + cache", p_qkv, set_of(7, &qkv, &bqkv, &cs, &sn, &qt, &kc, &vc), M * 20, 1, 1, {M, C, T}},
        // attention, batched over the KV heads (z): scores [RQ][T] = Qt^T Kt, fp32
        {"attn scores Q.K^T", p_scores, set_of(3, &qt, &kc, &sc), G((RQ / 8) * (T / 4)), 1, NKV, {RQ, T, HD}},
        {"attn softmax row stats", p_sm_stats, set_of(2, &sc, &st), RQ, 1, NKV, {M, C, T}},
        {"attn softmax transpose", p_sm_tp, set_of(3, &sc, &st, &pt), T / 64, RQ / 64, NKV, {M, C, T}},
        {"attn scores.V (split-K 4)", p_split, set_of(3, &pt, &vc, &P), G((RQ / 8) * (HD / 4)), 4, NKV, {RQ, HD, T, 4}},
        // rows of P are (kv, head in group, token) = (query head, token): written transposed per head
        {"attn reduce", p_reduce_t, set_of(3, &dummy, &P, &attT), G(NKV * RQ * HD / 4), 1, 1, {NKV * RQ, HD, M, 4}},
        {"o proj (split-K 4)", p_split, set_of(3, &attT, &wo, &P), G((M / 8) * (D / 4)), 4, 1, {M, D, D, 4}},
        {"o reduce", p_reduce, set_of(3, &dummy, &P, &o), G(M * D / 4), 1, 1, {M, D, D, 4}},
        {"residual + rmsnorm", p_rms_add, set_of(5, &x, &g2, &hnT, &o, &h), M, 1, 1, {M}},
        {"gate proj", p_gemm, set_of(3, &hnT, &wg, &gt), G((M / 8) * (FF / 4)), 1, 1, {M, FF, D}},
        {"up proj", p_gemm, set_of(3, &hnT, &wu, &up), G((M / 8) * (FF / 4)), 1, 1, {M, FF, D}},
        {"swiglu", p_swiglu, set_of(3, &gt, &mmT, &up), G(M * FF), 1, 1, {M}},
        {"down proj (split-K 8)", p_split, set_of(3, &mmT, &wd, &P), G((M / 8) * (D / 4)), 8, 1, {M, D, FF, 8}},
        {"down reduce", p_reduce, set_of(3, &dummy, &P, &dn), G(M * D / 4), 1, 1, {M, D, FF, 8}},
        {"residual", p_add, set_of(3, &h, &dn, &y), G(M * D / 4), 1, 1, {M}},
    };
    int np = 18;

    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
    CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qp, 0, np + 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    for (int i = 0; i < np; i++) {
      if (i) {
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                             0, NULL, 0, NULL);
      }
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass[i].pl);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &pass[i].ds, 0, NULL);
      vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pass[i].pc, pass[i].pc);
      vkCmdDispatch(cb, pass[i].gx, pass[i].gy, pass[i].gz);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, i + 1);
    }
    CHECK(vkEndCommandBuffer(cb));

    double t[MAXPASS + 1][64];
    for (int r = 0; r < runs + 1; r++) {
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
      CHECK(vkQueueSubmit(queue, 1, &si, fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
      CHECK(vkResetFences(dev, 1, &fence));
      uint64_t ts[MAXPASS + 1];
      CHECK(vkGetQueryPoolResults(dev, qp, 0, np + 1, sizeof ts, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (r == 0) continue;  // warm-up
      for (int i = 0; i < np; i++) t[i][r - 1] = (ts[i + 1] - ts[i]) * props.limits.timestampPeriod / 1e6;
      t[np][r - 1] = (ts[np] - ts[0]) * props.limits.timestampPeriod / 1e6;
    }
    printf("cache %d, %d tokens: median of %d runs\n", C, M, runs);
    for (int i = 0; i <= np; i++) qsort(t[i], runs, sizeof(double), cmp_d);
    for (int i = 0; i < np; i++) printf("  %-24s %7.2f ms\n", pass[i].name, t[i][runs / 2]);
    printf("  %-24s %7.2f ms (%.1f-%.1f over the runs)\n", "LAYER", t[np][runs / 2], t[np][0], t[np][runs - 1]);

    // check: the reference needs the new K/V rows as [NKV][M][HD]; take them from the cache
    io.k = malloc(sizeof(h16) * NKV * M * HD);
    io.v = malloc(sizeof(h16) * NKV * M * HD);
    for (int kv = 0; kv < NKV; kv++) {
      for (int m = 0; m < M; m++)
        for (int d = 0; d < HD; d++)
          io.k[((size_t)kv * M + m) * HD + d] = ((h16 *)kc.map)[((size_t)kv * HD + d) * T + C + m];
      memcpy(io.v + (size_t)kv * M * HD, (h16 *)vc.map + ((size_t)kv * T + C) * HD, sizeof(h16) * M * HD);
    }
    io.y = y.map;
    Shape s = {.M = M, .C = C};
    const int rows[] = {0, 1, 37, 64, 99, 127};
    double worst_cos = 1, worst_rel = 0, worst_kv = 1;
    for (size_t ri = 0; ri < sizeof rows / sizeof rows[0]; ri++) {
      int m = rows[ri];
      float yref[D], kref[NKV * HD], vref[NKV * HD];
      ref_row(L, &s, &io, m, yref, kref, vref);
      double c, rel;
      compare("y", yref, io.y + (size_t)m * D, D, &c, &rel);
      if (c < worst_cos) worst_cos = c;
      if (rel > worst_rel) worst_rel = rel;
      for (int kv = 0; kv < NKV; kv++) {
        double ck, cv, dummy_rel;
        compare("k", kref + kv * HD, io.k + ((size_t)kv * M + m) * HD, HD, &ck, &dummy_rel);
        compare("v", vref + kv * HD, io.v + ((size_t)kv * M + m) * HD, HD, &cv, &dummy_rel);
        if (ck < worst_kv) worst_kv = ck;
        if (cv < worst_kv) worst_kv = cv;
      }
      printf("  check row %3d: cosine %.5f, relative error %.4f\n", m, c, rel);
    }
    printf("  worst of %zu rows: cosine %.5f, relative error %.4f; new K/V rows cosine >= %.5f %s\n",
           sizeof rows / sizeof rows[0], worst_cos, worst_rel, worst_kv,
           worst_cos > 0.999 && worst_kv > 0.999 ? "(OK)" : "(CHECK)");

    if (diag) {  // one-pass softmax builds, alone, on this configuration's scores
      VkDescriptorSet diag_ds = set_of(2, &sc, &pt);
      struct { const char *name; const unsigned char *spv; unsigned len; } v[] = {
          {"one pass, row-major output", softmax_spv, softmax_spv_len},
          {"one pass, transposed output", softmax_t_spv, softmax_t_spv_len},
          {"  its reads only", softmax_reads_spv, softmax_reads_spv_len},
          {"  its transposed writes only", softmax_t_writes_spv, softmax_t_writes_spv_len},
      };
      for (size_t k = 0; k < sizeof v / sizeof v[0]; k++) {
        VkPipeline pl = make_pipeline(playout, v[k].spv, v[k].len);
        int pc[4] = {M, C, T, 0};
        CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &diag_ds, 0, NULL);
        vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatch(cb, RQ, 1, NKV);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK(vkEndCommandBuffer(cb));
        double td[64];
        for (int r = 0; r < runs + 1; r++) {
          VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
          CHECK(vkQueueSubmit(queue, 1, &si, fence));
          CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
          CHECK(vkResetFences(dev, 1, &fence));
          uint64_t ts[2];
          CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
          if (r) td[r - 1] = (ts[1] - ts[0]) * props.limits.timestampPeriod / 1e6;
        }
        qsort(td, runs, sizeof(double), cmp_d);
        printf("  diag: %-28s %7.2f ms\n", v[k].name, td[runs / 2]);
        vkDestroyPipeline(dev, pl, NULL);
      }
    }
  }
  return 0;
}
