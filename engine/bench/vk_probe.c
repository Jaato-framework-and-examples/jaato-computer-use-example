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
// Run: adb shell /data/local/tmp/vk_probe [runs]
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

static Buf make_buf(size_t size) {
  Buf b = {.size = size};
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
  CHECK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b.buf, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size,
                             mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
  CHECK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
  CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
  CHECK(vkMapMemory(dev, b.mem, 0, size, 0, &b.map));
  return b;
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

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  if (runs > 64) runs = 64;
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
  printf("GPU: %s | Vulkan %u.%u.%u | timestamp period %.2f ns\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
         VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), props.limits.timestampPeriod);

  const int K = 2048, N = 11008, MMAX = 128;
  Buf bx = make_buf(sizeof(h16) * MMAX * K), bw = make_buf(sizeof(h16) * (size_t)N * K),
      bwt = make_buf(sizeof(h16) * (size_t)N * K), by = make_buf(sizeof(h16) * MMAX * N);
  h16 *X = bx.map, *W = bw.map, *Wt = bwt.map, *Y = by.map;
  for (int i = 0; i < MMAX * K; i++) X[i] = (h16)frand();
  for (size_t i = 0; i < (size_t)N * K; i++) W[i] = (h16)(frand() / 45.0f);
  // transposed layout Wt[K/4][N][4]: the 4 consecutive k of row n sit together
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) Wt[((size_t)(k / 4) * N + n) * 4 + k % 4] = W[(size_t)n * K + k];

  VkDescriptorSetLayoutBinding b[3];
  for (int i = 0; i < 3; i++)
    b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, b};
  VkDescriptorSetLayout dsl;
  CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 3 * sizeof(int)};
  VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr};
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &layout));
  // two descriptor sets: [0] binds the row-major weights, [1] the transposed copy
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 2, 1, &ps};
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
  VkDescriptorSetLayout dsls[2] = {dsl, dsl};
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 2, dsls};
  VkDescriptorSet dss[2];
  CHECK(vkAllocateDescriptorSets(dev, &dsai, dss));
  for (int t = 0; t < 2; t++) {
    VkDescriptorBufferInfo dbi[3] = {{bx.buf, 0, VK_WHOLE_SIZE}, {t ? bwt.buf : bw.buf, 0, VK_WHOLE_SIZE}, {by.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[3];
    for (int i = 0; i < 3; i++)
      wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, dss[t], i, 0, 1,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL};
    vkUpdateDescriptorSets(dev, 3, wr, 0, NULL);
  }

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

  enum { MATMUL, PEAK, STREAM };
  struct { const unsigned char *spv; unsigned int len; int kind, transposed, M, TM, TN; const char *label; } cases[] = {
      {peak_spv, peak_spv_len, PEAK, 0, 0, 0, 0, "peak fp16 arithmetic"},
      {stream_spv, stream_spv_len, STREAM, 0, 0, 0, 0, "peak read bandwidth"},
      {gemm_naive_spv, gemm_naive_spv_len, MATMUL, 0, 128, 1, 1, "naive, fp32 accumulation"},
      {gemm_t4x4_spv, gemm_t4x4_spv_len, MATMUL, 0, 128, 4, 4, "4x4 tiles, fp16 products"},
      {gemm_t8x4_spv, gemm_t8x4_spv_len, MATMUL, 0, 128, 8, 4, "8x4 tiles, fp16 products"},
      {gemm_t4x4_t_spv, gemm_t4x4_t_spv_len, MATMUL, 1, 128, 4, 4, "4x4 tiles, transposed W"},
      {gemm_t4x8_t_spv, gemm_t4x8_t_spv_len, MATMUL, 1, 128, 4, 8, "4x8 tiles, transposed W"},
      {gemm_t8x4_t_spv, gemm_t8x4_t_spv_len, MATMUL, 1, 128, 8, 4, "8x4 tiles, transposed W"},
      {gemv_spv, gemv_spv_len, MATMUL, 0, 1, 1, 1, "matrix-vector (1 token)"},
      {gemv_t_spv, gemv_t_spv_len, MATMUL, 1, 1, 1, 1, "matrix-vector, transposed W"},
  };
  const uint32_t PEAK_GROUPS = 1024, STREAM_GROUPS = 1024;  // 65536 invocations each
  printf("fp16 matmul %d -> %d (weights %.1f MB)\n", K, N, sizeof(h16) * (double)N * K / 1e6);
  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
    int M = cases[c].M;
    VkPipeline pl = make_pipeline(layout, cases[c].spv, cases[c].len);
    int pc[3] = {M, N, K};
    uint32_t gx = cases[c].kind == PEAK ? PEAK_GROUPS : cases[c].kind == STREAM ? STREAM_GROUPS
                                                     : (uint32_t)((N / cases[c].TN + 63) / 64);
    uint32_t gy = cases[c].kind == MATMUL ? (uint32_t)((M + cases[c].TM - 1) / cases[c].TM) : 1;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL};
    CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dss[cases[c].transposed], 0, NULL);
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
             PEAK_GROUPS * 64.0 * 1024 * 8 * 4 * 2 / (med * 1e6));
      vkDestroyPipeline(dev, pl, NULL);
      continue;
    }
    if (cases[c].kind == STREAM) {
      printf("  %-34s device %7.3f ms | %5.1f GB/s\n", cases[c].label, med, sizeof(h16) * (double)N * K / (med * 1e6));
      vkDestroyPipeline(dev, pl, NULL);
      continue;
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
