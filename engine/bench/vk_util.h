// Vulkan compute helpers shared by vk_probe.c and layer_vk.c: device setup
// (fp16 arithmetic and 16-bit storage required), host-visible device buffers,
// compute pipelines from embedded SPIR-V.
#ifndef VK_UTIL_H
#define VK_UTIL_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(x)                                                         \
  do {                                                                   \
    VkResult _r = (x);                                                   \
    if (_r != VK_SUCCESS) { printf("%s failed: %d\n", #x, _r); exit(1); } \
  } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;

// First GPU, a compute queue family with timestamps, fp16 features enabled.
static void vk_init(VkPhysicalDeviceProperties *props, VkQueue *queue, uint32_t *qfam) {
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "jaato-engine-bench", 1, NULL, 0, VK_API_VERSION_1_1};
  VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL};
  VkInstance inst;
  CHECK(vkCreateInstance(&ici, NULL, &inst));
  uint32_t n = 1;
  CHECK(vkEnumeratePhysicalDevices(inst, &n, &phys));
  vkGetPhysicalDeviceProperties(phys, props);
  // required features: fp16 arithmetic and 16-bit storage buffers
  VkPhysicalDevice16BitStorageFeatures s16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features f16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &s16};
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f16};
  vkGetPhysicalDeviceFeatures2(phys, &f2);
  if (!f16.shaderFloat16 || !s16.storageBuffer16BitAccess) { printf("fp16 shader features missing\n"); exit(1); }
  VkPhysicalDevice16BitStorageFeatures s16on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, NULL, VK_TRUE};
  VkPhysicalDeviceShaderFloat16Int8Features f16on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                                                     &s16on, VK_TRUE, VK_FALSE};
  uint32_t nq = 8;
  *qfam = UINT32_MAX;
  VkQueueFamilyProperties qf[8];
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf);
  for (uint32_t i = 0; i < nq; i++)
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits) { *qfam = i; break; }
  if (*qfam == UINT32_MAX) { printf("no compute queue with timestamps\n"); exit(1); }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, *qfam, 1, &prio};
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f16on, 0, 1, &qci, 0, NULL, 0, NULL, NULL};
  CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
  vkGetDeviceQueue(dev, *qfam, 0, queue);
}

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

#endif
