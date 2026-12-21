// GPU probe through Vulkan compute (Android's official GPU API): how fast is one
// fp16 matrix multiply on the tablet's Mali-G720?
//
// Same shape as nnapi_probe.c / cl_probe.c: Y[M,N] = X[M,K] * W[N,K]^T with
// K = 2048, N = 11008 (a Qwen2.5-3B MLP projection), for a prompt chunk (M = 128)
// and one token (M = 1). Shaders (shaders/*.comp) are compiled to SPIR-V by
// build.sh and embedded via vk_spv.h. Device time from GPU timestamps; every
// result checked against a double-precision reference on sampled outputs.
//
// OpenCL cannot be used from an adb binary on this tablet (the Mali driver's
// dependencies are outside the default linker namespace); Vulkan's loader is
// part of Android and works.
//
// Run: adb shell /data/local/tmp/vk_probe [runs] [label filter]
//      adb shell /data/local/tmp/vk_probe [runs] capacity <floor MB>
//      adb shell /data/local/tmp/vk_probe [runs] shapes
// The capacity mode loads Qwen2.5-3B's weight shapes (36 layers x 7 projections,
// then the tied embedding / lm_head in 8 parts) into GPU buffers until all are
// held, allocation fails, or MemAvailable would drop below <floor MB>; then
// multiplies 128 tokens by every matrix held, checking the results.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "vk_spv.h"  // one <shader>_spv array (+ _len) per shaders/*.comp build

#define CHECK(x)                                                         \
  do {                                                                   \
    VkResult _r = (x);                                                   \
    if (_r != VK_SUCCESS) { printf("%s failed: %d\n", #x, _r); exit(1); } \
  } while (0)

typedef _Float16 h16;

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static uint32_t rng = 11;
static float frand(void) {
  rng = rng * 1664525u + 1013904223u;
  return (float)((rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

static VkDevice dev;
static VkPhysicalDevice phys;

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; size_t size; } Buf;

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags need) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(phys, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & need) == need) return i;
  printf("no memory type with flags 0x%x (unified device-local + host-visible memory is required)\n", need);
  exit(1);
}

// Allocation that reports failure instead of exiting (the capacity mode runs until it fails).
static VkResult try_make_buf(size_t size, Buf *out) {
  Buf b = {.size = size};
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
  VkResult r = vkCreateBuffer(dev, &bi, NULL, &b.buf);
  if (r) return r;
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b.buf, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size,
                             mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
  if ((r = vkAllocateMemory(dev, &ai, NULL, &b.mem))) { vkDestroyBuffer(dev, b.buf, NULL); return r; }
  if ((r = vkBindBufferMemory(dev, b.buf, b.mem, 0)) || (r = vkMapMemory(dev, b.mem, 0, size, 0, &b.map))) {
    vkFreeMemory(dev, b.mem, NULL);
    vkDestroyBuffer(dev, b.buf, NULL);
    return r;
  }
  *out = b;
  return VK_SUCCESS;
}

static Buf make_buf(size_t size) {
  Buf b;
  CHECK(try_make_buf(size, &b));
  return b;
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

static VkPipeline make_pipeline(VkPipelineLayout layout, const unsigned char *spv, unsigned int len) {
  uint32_t *code = malloc(len);  // SPIR-V must be 4-byte aligned
  memcpy(code, spv, len);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, len, code};
  VkShaderModule sm;
  CHECK(vkCreateShaderModule(dev, &si, NULL, &sm));
  free(code);
  VkComputePipelineCreateInfo pi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
                                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                                     VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL},
                                    layout, VK_NULL_HANDLE, 0};
  VkPipeline pl;
  CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, NULL, &pl));
  vkDestroyShaderModule(dev, sm, NULL);
  return pl;
}

typedef struct { const char *name; int K, N; } Mat;

// What a timed run needs; filled in by main.
typedef struct {
  VkQueue queue;
  VkCommandBuffer cb;
  VkFence fence;
  VkQueryPool qp;
  float ts_period;
  VkDescriptorSetLayout dsl;
  VkPipelineLayout layout;
} Gpu;
typedef struct { VkPipeline pl; VkDescriptorSet ds; uint32_t gx, gy; } Pass;

// Records the passes (with a compute barrier between them) and returns the median device time of `runs`.
static double time_passes(const Gpu *g, const Pass *ps, int np, const int pc[4], int runs) {
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
  CHECK(vkBeginCommandBuffer(g->cb, &bi));
  vkCmdResetQueryPool(g->cb, g->qp, 0, 2);
  vkCmdPushConstants(g->cb, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(int), pc);
  vkCmdWriteTimestamp(g->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g->qp, 0);
  for (int i = 0; i < np; i++) {
    if (i) {
      VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                           0, NULL, 0, NULL);
    }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ps[i].pl);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g->layout, 0, 1, &ps[i].ds, 0, NULL);
    vkCmdDispatch(g->cb, ps[i].gx, ps[i].gy, 1);
  }
  vkCmdWriteTimestamp(g->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->qp, 1);
  CHECK(vkEndCommandBuffer(g->cb));
  double t[64];
  for (int r = 0; r < runs + 1; r++) {
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &g->cb, 0, NULL};
    CHECK(vkQueueSubmit(g->queue, 1, &si, g->fence));
    CHECK(vkWaitForFences(dev, 1, &g->fence, VK_TRUE, UINT64_MAX));
    CHECK(vkResetFences(dev, 1, &g->fence));
    uint64_t ts[2];
    CHECK(vkGetQueryPoolResults(dev, g->qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    if (r >= 1) t[r - 1] = (ts[1] - ts[0]) * g->ts_period / 1e6;
  }
  qsort(t, runs, sizeof(double), cmp_d);
  return t[runs / 2];
}

static VkDescriptorSet make_set(const Gpu *g, VkDescriptorPool pool, VkBuffer b0, VkBuffer b1, VkBuffer b2) {
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &g->dsl};
  VkDescriptorSet ds;
  CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
  VkDescriptorBufferInfo dbi[3] = {{b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE}, {b2, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet wr[3];
  for (int j = 0; j < 3; j++)
    wr[j] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, j, 0, 1,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[j], NULL};
  vkUpdateDescriptorSets(dev, 3, wr, 0, NULL);
  return ds;
}

// Worst relative error of Y[M][N] against a double-precision X*W on 32 sampled outputs (Xt[K][M], Wkn[K][N]).
static double check_outer(const h16 *Xt, const h16 *W, const h16 *Y, int M, int N, int K) {
  double worst = 0;
  for (int s = 0; s < 32; s++) {
    int m = (s * 37) % M, n = (s * 7919) % N;
    double ref = 0, scale = 0;
    for (int k = 0; k < K; k++) {
      double pr = (double)Xt[(size_t)k * M + m] * (double)W[(size_t)k * N + n];
      ref += pr;
      scale += fabs(pr);
    }
    double e = fabs((double)Y[(size_t)m * N + n] - ref) / (scale / sqrt((double)K) + 1e-9);
    if (e > worst) worst = e;
  }
  return worst;
}

// Each Qwen2.5-3B projection shape, 128 tokens, through the m-fastest kernel at several tile sizes and
// through split-K (S partial sums over K/S each, then a reduction pass), with the invocation count of each.
static int shapes(const Gpu *g, int runs) {
  const Mat shp[4] = {{"q/o", 2048, 2048}, {"k/v", 2048, 256}, {"gate/up", 2048, 11008}, {"down", 11008, 2048}};
  const int M = 128, KMAX = 11008, NMAX = 11008, SMAX = 8;
  Buf bxt = make_buf(sizeof(h16) * (size_t)M * KMAX), bw = make_buf(sizeof(h16) * (size_t)KMAX * 2048),
      by = make_buf(sizeof(h16) * (size_t)M * NMAX), bp = make_buf(sizeof(float) * (size_t)SMAX * M * NMAX);
  h16 *Xt = bxt.map, *W = bw.map, *Y = by.map;
  for (size_t i = 0; i < (size_t)M * KMAX; i++) Xt[i] = (h16)frand();
  for (size_t i = 0; i < (size_t)KMAX * 2048; i++) W[i] = (h16)(frand() / 45.0f);  // first K*N used as Wkn[K][N]
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 3, 1, &ps};
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSet direct = make_set(g, pool, bxt.buf, bw.buf, by.buf), split = make_set(g, pool, bxt.buf, bw.buf, bp.buf),
                  reduce = make_set(g, pool, bxt.buf, bp.buf, by.buf);
  struct { const unsigned char *spv; unsigned int len; int TM, TN; const char *label; } direct_k[] = {
      {gemm_reg_8x4_mf_spv, gemm_reg_8x4_mf_spv_len, 8, 4, "8x4 tile"},
      {gemm_reg_4x8_mf_spv, gemm_reg_4x8_mf_spv_len, 4, 8, "4x8 tile"},
      {gemm_reg_4x4_mf_spv, gemm_reg_4x4_mf_spv_len, 4, 4, "4x4 tile"},
  };
  VkPipeline dpl[3];
  for (int v = 0; v < 3; v++) dpl[v] = make_pipeline(g->layout, direct_k[v].spv, direct_k[v].len);
  VkPipeline spl = make_pipeline(g->layout, gemm_splitk_8x4_spv, gemm_splitk_8x4_spv_len);
  VkPipeline rpl = make_pipeline(g->layout, reduce_splitk_spv, reduce_splitk_spv_len);
  printf("128 tokens per projection shape (median of %d runs); every result checked\n", runs);
  for (int c = 0; c < 4; c++) {
    int K = shp[c].K, N = shp[c].N;
    double gflop = 2.0 * M * (double)N * K / 1e9;
    printf("%s (%d -> %d), %.2f GFLOP:\n", shp[c].name, K, N, gflop);
    for (int v = 0; v < 3; v++) {
      int threads = (M / direct_k[v].TM) * (N / direct_k[v].TN), pc[4] = {M, N, K, 1};
      Pass pa = {dpl[v], direct, (uint32_t)((threads + 63) / 64), 1};
      memset(Y, 0, sizeof(h16) * M * N);
      double t = time_passes(g, &pa, 1, pc, runs);
      double e = check_outer(Xt, W, Y, M, N, K);
      printf("  %-22s %7d threads | %6.2f ms | %5.0f GFLOPS | error %.3f %s\n", direct_k[v].label, threads, t,
             gflop / t * 1e3, e, e < 0.05 ? "(OK)" : "(CHECK)");
    }
    for (int S = 2; S <= SMAX; S *= 2) {
      if ((K / S) % 32) continue;
      int threads = (M / 8) * (N / 4), pc[4] = {M, N, K, S};
      Pass pa[2] = {{spl, split, (uint32_t)((threads + 63) / 64), (uint32_t)S},
                    {rpl, reduce, (uint32_t)((M * N / 4 + 63) / 64), 1}};
      memset(Y, 0, sizeof(h16) * M * N);
      double t = time_passes(g, pa, 2, pc, runs);
      double e = check_outer(Xt, W, Y, M, N, K);
      printf("  8x4 tile, split-K S=%d %7d threads | %6.2f ms | %5.0f GFLOPS | error %.3f %s\n", S, threads * S, t,
             gflop / t * 1e3, e, e < 0.05 ? "(OK)" : "(CHECK)");
    }
  }
  return 0;
}

static int capacity(int runs, long floor_mb, VkQueue queue, VkCommandBuffer cb, VkFence fence, VkQueryPool qp,
                    float ts_period, VkDescriptorSetLayout dsl, VkPipelineLayout layout) {
  // Qwen2.5-3B: per layer q, k, v, o, gate, up, down (K inputs -> N outputs); tied embedding / lm_head
  const Mat proj[7] = {{"q", 2048, 2048},     {"k", 2048, 256},     {"v", 2048, 256},    {"o", 2048, 2048},
                       {"gate", 2048, 11008}, {"up", 2048, 11008}, {"down", 11008, 2048}};
  const int LAYERS = 36, HEAD_PARTS = 8, VOCAB = 151936, M = 128, TM = 8, TN = 4, KMAX = 11008;
  const int NHEAD = VOCAB / HEAD_PARTS, total = LAYERS * 7 + HEAD_PARTS;

  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(phys, &mp);
  for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
    printf("Vulkan heap %u: %.2f GB%s\n", h, mp.memoryHeaps[h].size / 1e9,
           (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " (device-local)" : "");

  // random fp16 values copied into every matrix: every byte is written, so the memory is committed
  const size_t pool_n = (size_t)KMAX * 2048;
  h16 *src = malloc(sizeof(h16) * pool_n);
  for (size_t i = 0; i < pool_n; i++) src[i] = (h16)(frand() / 45.0f);
  Buf bxt = make_buf(sizeof(h16) * (size_t)M * KMAX), by = make_buf(sizeof(h16) * (size_t)M * NHEAD);
  h16 *Xt = bxt.map, *Y = by.map;  // Xt[K][M]
  for (size_t i = 0; i < (size_t)M * KMAX; i++) Xt[i] = (h16)frand();

  Buf *bufs = calloc(total, sizeof(Buf));
  Mat *mats = calloc(total, sizeof(Mat));
  long start_mb = mem_available_mb();
  printf("MemAvailable %ld MB at start; stopping before it would fall below %ld MB\n", start_mb, floor_mb);
  int held = 0;
  double held_bytes = 0, t_start = now_ms();
  for (int i = 0; i < total; i++) {
    mats[i] = i < LAYERS * 7 ? proj[i % 7] : (Mat){"lm_head part", 2048, NHEAD};
    size_t elems = (size_t)mats[i].K * mats[i].N, bytes = sizeof(h16) * elems;
    long avail = mem_available_mb();
    if (avail - (long)(bytes >> 20) < floor_mb) {
      printf("STOP before matrix %d (%s): MemAvailable %ld MB, it needs %zu MB\n", i, mats[i].name, avail, bytes >> 20);
      break;
    }
    VkResult r = try_make_buf(bytes, &bufs[i]);
    if (r) {
      printf("STOP: allocating matrix %d (%s, %zu MB) failed with VkResult %d; MemAvailable %ld MB\n", i, mats[i].name,
             bytes >> 20, r, avail);
      break;
    }
    h16 *dst = bufs[i].map;
    for (size_t done = 0; done < elems;) {
      size_t from = ((size_t)i * 4099 + done) % pool_n, len = pool_n - from < elems - done ? pool_n - from : elems - done;
      memcpy(dst + done, src + from, sizeof(h16) * len);
      done += len;
    }
    held = i + 1;
    held_bytes += bytes;
    if (i % 7 == 6 && i < LAYERS * 7)
      printf("  layer %2d held | %5.2f GB of weights | MemAvailable %5ld MB | %5.0f ms so far\n", i / 7 + 1,
             held_bytes / 1e9, mem_available_mb(), now_ms() - t_start);
  }
  if (held > LAYERS * 7)
    printf("  lm_head: %d of %d parts held | %5.2f GB of weights | MemAvailable %5ld MB\n", held - LAYERS * 7, HEAD_PARTS,
           held_bytes / 1e9, mem_available_mb());

  // 128 tokens through every matrix held (the m-fastest 8x4 kernel), checked on sampled outputs
  VkPipeline pl = make_pipeline(layout, gemm_reg_8x4_mf_spv, gemm_reg_8x4_mf_spv_len);
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &ps};
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &dsl};
  VkDescriptorSet ds;
  CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
  double layer_ms[64] = {0}, head_ms = 0, worst = 0, first_layer[7] = {0};
  for (int i = 0; i < held; i++) {
    int K = mats[i].K, N = mats[i].N;
    VkDescriptorBufferInfo dbi[3] = {{bxt.buf, 0, VK_WHOLE_SIZE}, {bufs[i].buf, 0, VK_WHOLE_SIZE}, {by.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[3];
    for (int j = 0; j < 3; j++)
      wr[j] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, j, 0, 1,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[j], NULL};
    vkUpdateDescriptorSets(dev, 3, wr, 0, NULL);
    // Xt is laid out for KMAX inputs: the kernel reads X[k * M/4 + m/4], the first K rows of it
    int pc[3] = {M, N, K};
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
    CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vkCmdDispatch(cb, (uint32_t)(((M / TM) * (N / TN) + 63) / 64), 1, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    CHECK(vkEndCommandBuffer(cb));
    double t[64];
    for (int r = 0; r < runs + 1; r++) {
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
      CHECK(vkQueueSubmit(queue, 1, &si, fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
      CHECK(vkResetFences(dev, 1, &fence));
      uint64_t ts[2];
      CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (r >= 1) t[r - 1] = (ts[1] - ts[0]) * ts_period / 1e6;
    }
    qsort(t, runs, sizeof(double), cmp_d);
    double med = t[runs / 2];
    const h16 *W = bufs[i].map;  // Wkn[K][N]
    for (int s = 0; s < 8; s++) {
      int m = (s * 37 + i) % M, n = (s * 7919 + i * 31) % N;
      double ref = 0, scale = 0;
      for (int k = 0; k < K; k++) {
        double p = (double)Xt[(size_t)k * M + m] * (double)W[(size_t)k * N + n];
        ref += p;
        scale += fabs(p);
      }
      double e = fabs((double)Y[(size_t)m * N + n] - ref) / (scale / sqrt((double)K) + 1e-9);
      if (e > worst) worst = e;
    }
    if (i < LAYERS * 7) layer_ms[i / 7] += med; else head_ms += med;
    if (i < 7) first_layer[i] = med;
  }
  printf("128 tokens, every held matrix (median of %d runs each):\n  layer 1:", runs);
  for (int j = 0; j < 7 && j < held; j++) printf(" %s %.2f ms", proj[j].name, first_layer[j]);
  printf("\n");
  int full_layers = held / 7 < LAYERS ? held / 7 : LAYERS;
  double sum = 0, lo = 1e9, hi = 0;
  for (int l = 0; l < full_layers; l++) {
    sum += layer_ms[l];
    if (layer_ms[l] < lo) lo = layer_ms[l];
    if (layer_ms[l] > hi) hi = layer_ms[l];
  }
  if (full_layers)
    printf("  per layer (7 projections): mean %.2f ms, range %.2f-%.2f ms over %d layers; all layers %.1f ms\n",
           sum / full_layers, lo, hi, full_layers, sum);
  if (held > LAYERS * 7) printf("  lm_head (%d parts): %.2f ms\n", held - LAYERS * 7, head_ms);
  printf("  worst sampled error %.3f %s | MemAvailable at end %ld MB\n", worst, worst < 0.05 ? "(OK)" : "(CHECK)",
         mem_available_mb());
  return 0;
}

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  if (runs > 64) runs = 64;
  const char *only = argc > 2 ? argv[2] : NULL;  // run only cases whose label contains this
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vk_probe", 1, NULL, 0, VK_API_VERSION_1_1};
  VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL};
  VkInstance inst;
  CHECK(vkCreateInstance(&ici, NULL, &inst));
  uint32_t n = 1;
  CHECK(vkEnumeratePhysicalDevices(inst, &n, &phys));
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(phys, &props);
  // required features: fp16 arithmetic and 16-bit storage buffers
  VkPhysicalDevice16BitStorageFeatures s16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features f16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &s16};
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f16};
  vkGetPhysicalDeviceFeatures2(phys, &f2);
  if (!f16.shaderFloat16 || !s16.storageBuffer16BitAccess) { printf("fp16 shader features missing\n"); return 1; }
  VkPhysicalDevice16BitStorageFeatures s16on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, NULL, VK_TRUE};
  VkPhysicalDeviceShaderFloat16Int8Features f16on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                                                     &s16on, VK_TRUE, VK_FALSE};
  uint32_t nq = 8, qfam = UINT32_MAX;
  VkQueueFamilyProperties qf[8];
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf);
  for (uint32_t i = 0; i < nq; i++)
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits) { qfam = i; break; }
  if (qfam == UINT32_MAX) { printf("no compute queue with timestamps\n"); return 1; }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfam, 1, &prio};
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f16on, 0, 1, &qci, 0, NULL, 0, NULL, NULL};
  CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, qfam, 0, &queue);
  printf("GPU: %s | Vulkan %u.%u.%u | timestamp period %.2f ns | max workgroup %u invocations, %u B shared\n",
         props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
         VK_VERSION_PATCH(props.apiVersion), props.limits.timestampPeriod, props.limits.maxComputeWorkGroupInvocations,
         props.limits.maxComputeSharedMemorySize);

  VkDescriptorSetLayoutBinding b[3];
  for (int i = 0; i < 3; i++)
    b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, b};
  VkDescriptorSetLayout dsl;
  CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * sizeof(int)};  // M, N, K, S (split-K only)
  VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr};
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &layout));
  VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
  VkCommandPool cpool;
  CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cpool));
  VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(dev, &cai, &cb));
  VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
  VkQueryPool qp;
  CHECK(vkCreateQueryPool(dev, &qpi, NULL, &qp));
  VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
  VkFence fence;
  CHECK(vkCreateFence(dev, &fci, NULL, &fence));

  if (only && !strcmp(only, "capacity")) {
    if (argc < 4) { printf("usage: vk_probe runs capacity <stop when MemAvailable would fall below this many MB>\n"); return 1; }
    return capacity(runs, atol(argv[3]), queue, cb, fence, qp, props.limits.timestampPeriod, dsl, layout);
  }
  if (only && !strcmp(only, "shapes")) {
    Gpu g = {queue, cb, fence, qp, props.limits.timestampPeriod, dsl, layout};
    return shapes(&g, runs);
  }

  const int K = 2048, N = 11008, MMAX = 128;
  Buf bx = make_buf(sizeof(h16) * MMAX * K), bw = make_buf(sizeof(h16) * (size_t)N * K),
      bwt = make_buf(sizeof(h16) * (size_t)N * K), by = make_buf(sizeof(h16) * MMAX * N),
      bxt = make_buf(sizeof(h16) * MMAX * K), bwkn = make_buf(sizeof(h16) * (size_t)N * K);
  h16 *X = bx.map, *W = bw.map, *Wt = bwt.map, *Y = by.map, *Xt = bxt.map, *Wkn = bwkn.map;
  for (int i = 0; i < MMAX * K; i++) X[i] = (h16)frand();
  for (size_t i = 0; i < (size_t)N * K; i++) W[i] = (h16)(frand() / 45.0f);
  // transposed layout Wt[K/4][N][4]: the 4 consecutive k of row n sit together
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) Wt[((size_t)(k / 4) * N + n) * 4 + k % 4] = W[(size_t)n * K + k];
  // outer-product layouts for gemm_sh / gemm_reg: Xt[K][M], Wkn[K][N]
  for (int m = 0; m < MMAX; m++)
    for (int k = 0; k < K; k++) Xt[(size_t)k * MMAX + m] = X[(size_t)m * K + k];
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) Wkn[(size_t)k * N + n] = W[(size_t)n * K + k];

  // one descriptor set per layout: [0] X, W row-major; [1] X, Wt; [2] Xt, Wkn (outer-product kernels)
  enum { ROWMAJOR, TRANSPOSED, OUTER };
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 3, 1, &ps};
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSetLayout dsls[3] = {dsl, dsl, dsl};
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 3, dsls};
  VkDescriptorSet dss[3];
  CHECK(vkAllocateDescriptorSets(dev, &dsai, dss));
  Buf *xs[3] = {&bx, &bx, &bxt}, *ws[3] = {&bw, &bwt, &bwkn};
  for (int t = 0; t < 3; t++) {
    VkDescriptorBufferInfo dbi[3] = {{xs[t]->buf, 0, VK_WHOLE_SIZE}, {ws[t]->buf, 0, VK_WHOLE_SIZE}, {by.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[3];
    for (int i = 0; i < 3; i++)
      wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dss[t], i, 0, 1,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL};
    vkUpdateDescriptorSets(dev, 3, wr, 0, NULL);
  }


  // MATMUL: 64-wide workgroups, one TM x TN block per invocation; SHARED: one BM x BN block per workgroup
  // M_FAST: 1-D dispatch, one TM x TN block per invocation, m blocks fastest
  enum { MATMUL, SHARED, M_FAST, PEAK, STREAM };
  struct { const unsigned char *spv; unsigned int len; int kind, layout, M, TM, TN, BM, BN; const char *label; } cases[] = {
      {peak_spv, peak_spv_len, PEAK, ROWMAJOR, 0, 0, 0, 0, 0, "peak fp16 arithmetic"},
      {stream_spv, stream_spv_len, STREAM, ROWMAJOR, 0, 0, 0, 0, 0, "peak read bandwidth"},
      {gemm_naive_spv, gemm_naive_spv_len, MATMUL, ROWMAJOR, 128, 1, 1, 0, 0, "naive, fp32 accumulation"},
      {gemm_t4x4_spv, gemm_t4x4_spv_len, MATMUL, ROWMAJOR, 128, 4, 4, 0, 0, "4x4 tiles, fp16 products"},
      {gemm_t8x4_spv, gemm_t8x4_spv_len, MATMUL, ROWMAJOR, 128, 8, 4, 0, 0, "8x4 tiles, fp16 products"},
      {gemm_t4x4_t_spv, gemm_t4x4_t_spv_len, MATMUL, TRANSPOSED, 128, 4, 4, 0, 0, "4x4 tiles, transposed W"},
      {gemm_t4x8_t_spv, gemm_t4x8_t_spv_len, MATMUL, TRANSPOSED, 128, 4, 8, 0, 0, "4x8 tiles, transposed W"},
      {gemm_t8x4_t_spv, gemm_t8x4_t_spv_len, MATMUL, TRANSPOSED, 128, 8, 4, 0, 0, "8x4 tiles, transposed W"},
      {gemm_reg_4x4_spv, gemm_reg_4x4_spv_len, MATMUL, OUTER, 128, 4, 4, 0, 0, "outer 4x4, unrolled"},
      {gemm_reg_4x8_spv, gemm_reg_4x8_spv_len, MATMUL, OUTER, 128, 4, 8, 0, 0, "outer 4x8, unrolled"},
      {gemm_reg_8x4_spv, gemm_reg_8x4_spv_len, MATMUL, OUTER, 128, 8, 4, 0, 0, "outer 8x4, unrolled"},
      {gemm_reg_4x4_mf_spv, gemm_reg_4x4_mf_spv_len, M_FAST, OUTER, 128, 4, 4, 0, 0, "outer 4x4, unrolled, m fastest"},
      {gemm_reg_4x8_mf_spv, gemm_reg_4x8_mf_spv_len, M_FAST, OUTER, 128, 4, 8, 0, 0, "outer 4x8, unrolled, m fastest"},
      {gemm_reg_8x4_mf_spv, gemm_reg_8x4_mf_spv_len, M_FAST, OUTER, 128, 8, 4, 0, 0, "outer 8x4, unrolled, m fastest"},
      {gemm_reg_8x8_mf_spv, gemm_reg_8x8_mf_spv_len, M_FAST, OUTER, 128, 8, 8, 0, 0, "outer 8x8, unrolled, m fastest"},
      {gemm_reg_flat_spv, gemm_reg_flat_spv_len, MATMUL, OUTER, 128, 4, 4, 0, 0, "outer product 4x4, no arrays"},
      {gemm_reg_flat_once_spv, gemm_reg_flat_once_spv_len, MATMUL, OUTER, 128, 4, 4, 0, 0, "no arrays, loads once (timing only)"},
      {gemm_reg_8x8_spv, gemm_reg_8x8_spv_len, MATMUL, OUTER, 128, 8, 8, 0, 0, "outer 8x8, unrolled"},
      {gemm_sh_32x64_4x4_spv, gemm_sh_32x64_4x4_spv_len, SHARED, OUTER, 128, 4, 4, 32, 64, "shared 32x64, 4x4 each"},
      {gemm_sh_64x64_4x4_spv, gemm_sh_64x64_4x4_spv_len, SHARED, OUTER, 128, 4, 4, 64, 64, "shared 64x64, 4x4 each"},
      {gemm_sh_64x64_8x4_spv, gemm_sh_64x64_8x4_spv_len, SHARED, OUTER, 128, 8, 4, 64, 64, "shared 64x64, 8x4 each"},
      {gemm_sh_64x64_4x8_spv, gemm_sh_64x64_4x8_spv_len, SHARED, OUTER, 128, 4, 8, 64, 64, "shared 64x64, 4x8 each"},
      {gemm_sh_64x128_4x8_spv, gemm_sh_64x128_4x8_spv_len, SHARED, OUTER, 128, 4, 8, 64, 128, "shared 64x128, 4x8 each"},
      {gemm_sh_128x64_8x4_spv, gemm_sh_128x64_8x4_spv_len, SHARED, OUTER, 128, 8, 4, 128, 64, "shared 128x64, 8x4 each"},
      {gemv_spv, gemv_spv_len, MATMUL, ROWMAJOR, 1, 1, 1, 0, 0, "matrix-vector (1 token)"},
      {gemv_t_spv, gemv_t_spv_len, MATMUL, TRANSPOSED, 1, 1, 1, 0, 0, "matrix-vector, transposed W"},
  };
  const uint32_t PEAK_GROUPS = 1024, STREAM_GROUPS = 1024;  // 65536 invocations each
  printf("fp16 matmul %d -> %d (weights %.1f MB)\n", K, N, sizeof(h16) * (double)N * K / 1e6);
  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
    if (only && !strstr(cases[c].label, only)) continue;
    int M = cases[c].M;
    VkPipeline pl = make_pipeline(layout, cases[c].spv, cases[c].len);
    int pc[3] = {M, N, K};
    uint32_t gx = 1, gy = 1;
    switch (cases[c].kind) {
      case PEAK: gx = PEAK_GROUPS; break;
      case STREAM: gx = STREAM_GROUPS; break;
      case MATMUL: gx = (uint32_t)((N / cases[c].TN + 63) / 64); gy = (uint32_t)((M + cases[c].TM - 1) / cases[c].TM); break;
      case M_FAST: gx = (uint32_t)(((M / cases[c].TM) * (N / cases[c].TN) + 63) / 64); break;
      case SHARED:
        if (N % cases[c].BN || M % cases[c].BM) { printf("  %s: tile does not divide %dx%d\n", cases[c].label, M, N); return 1; }
        gx = (uint32_t)(N / cases[c].BN); gy = (uint32_t)(M / cases[c].BM); break;
    }
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
    CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dss[cases[c].layout], 0, NULL);
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vkCmdDispatch(cb, gx, gy, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    CHECK(vkEndCommandBuffer(cb));
    double dev_t[64], wall_t[64];
    for (int r = 0; r < runs + 2; r++) {
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
      double t0 = now_ms();
      CHECK(vkQueueSubmit(queue, 1, &si, fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
      double wall = now_ms() - t0;
      CHECK(vkResetFences(dev, 1, &fence));
      uint64_t ts[2];
      CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (r >= 2) { dev_t[r - 2] = (ts[1] - ts[0]) * props.limits.timestampPeriod / 1e6; wall_t[r - 2] = wall; }
    }
    qsort(dev_t, runs, sizeof(double), cmp_d);
    qsort(wall_t, runs, sizeof(double), cmp_d);
    double med = dev_t[runs / 2];
    if (cases[c].kind == PEAK) {
      printf("  %-34s device %7.3f ms | %6.0f GFLOPS (fp16 fma)\n", cases[c].label, med,
             gx * 64.0 * 1024 * 8 * 4 * 2 / (med * 1e6));
      vkDestroyPipeline(dev, pl, NULL);
      continue;
    }
    if (cases[c].kind == STREAM) {
      printf("  %-34s device %7.3f ms | %5.1f GB/s\n", cases[c].label, med, sizeof(h16) * (double)N * K / (med * 1e6));
      vkDestroyPipeline(dev, pl, NULL);
      continue;
    }
    memset(Y, 0, sizeof(h16) * M * N);  // a kernel that skips outputs must not pass on the previous case's results
    for (int r = 0; r < 1; r++) {
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
      CHECK(vkQueueSubmit(queue, 1, &si, fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
      CHECK(vkResetFences(dev, 1, &fence));
    }
    double worst = 0;
    for (int s = 0; s < 64; s++) {
      int m = (s * 37) % M, nn = (s * 7919) % N;
      double ref = 0, scale = 0;
      for (int k = 0; k < K; k++) {
        double p = (double)X[(size_t)m * K + k] * (double)W[(size_t)nn * K + k];
        ref += p;
        scale += fabs(p);
      }
      double e = fabs((double)Y[(size_t)m * N + nn] - ref) / (scale / sqrt((double)K) + 1e-9);
      if (e > worst) worst = e;
    }
    printf("  M=%-3d %-28s device %7.3f ms (wall %7.3f) | %6.0f GFLOPS | weights read at %5.1f GB/s | error %.3f %s\n", M,
           cases[c].label, med, wall_t[runs / 2], 2.0 * M * (double)N * K / (med * 1e6),
           sizeof(h16) * (double)N * K / (med * 1e6), worst, worst < 0.05 ? "(OK)" : "(CHECK)");
    vkDestroyPipeline(dev, pl, NULL);
  }
  return 0;
}
