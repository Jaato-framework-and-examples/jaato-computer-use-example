// NNAPI probe: which accelerators can third-party native code reach on this
// device, and how fast does one transformer-sized matrix multiply run on each?
//
// For every NNAPI device: compile and run FULLY_CONNECTED with the shape of a
// Qwen2.5-3B MLP projection (in 2048 -> out 11008), for a prompt chunk of
// M=128 tokens and for M=1 (one generated token), as int8 (QUANT8_ASYMM) and
// as fp16. Each result is checked against a reference computed here on the CPU.
//
// Build (NDK):  see build.sh.   Run:  adb shell /data/local/tmp/nnapi_probe
#define _GNU_SOURCE
#include <android/NeuralNetworks.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static const char *type_name(int32_t t) {
  switch (t) {
    case ANEURALNETWORKS_DEVICE_CPU: return "cpu";
    case ANEURALNETWORKS_DEVICE_GPU: return "gpu";
    case ANEURALNETWORKS_DEVICE_ACCELERATOR: return "accelerator";
    case ANEURALNETWORKS_DEVICE_OTHER: return "other";
    default: return "unknown";
  }
}

static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

enum kind { K_QUANT8, K_FP16 };

// Fill deterministic pseudo-random bytes.
static uint32_t rng = 12345;
static uint32_t next_rand(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

typedef struct {
  int M, K, N;
  enum kind kind;
  // quant8
  uint8_t *x8, *w8, *y8;
  int32_t *b32;
  // fp16
  _Float16 *x16, *w16, *b16, *y16;
} Problem;

static const float XS = 0.05f, WS = 0.01f, YS = 0.5f;
static const int XZ = 128, WZ = 128, YZ = 128;

static void make_problem(Problem *p, int M, int K, int N, enum kind kind) {
  memset(p, 0, sizeof *p);
  p->M = M; p->K = K; p->N = N; p->kind = kind;
  if (kind == K_QUANT8) {
    p->x8 = malloc((size_t)M * K); p->w8 = malloc((size_t)N * K);
    p->y8 = malloc((size_t)M * N); p->b32 = malloc(sizeof(int32_t) * N);
    for (size_t i = 0; i < (size_t)M * K; i++) p->x8[i] = next_rand() & 0xff;
    for (size_t i = 0; i < (size_t)N * K; i++) p->w8[i] = next_rand() & 0xff;
    for (int i = 0; i < N; i++) p->b32[i] = (int32_t)(next_rand() % 2001) - 1000;
  } else {
    p->x16 = malloc(sizeof(_Float16) * M * K); p->w16 = malloc(sizeof(_Float16) * (size_t)N * K);
    p->y16 = malloc(sizeof(_Float16) * M * N); p->b16 = malloc(sizeof(_Float16) * N);
    for (size_t i = 0; i < (size_t)M * K; i++) p->x16[i] = (_Float16)(((int)(next_rand() % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < (size_t)N * K; i++) p->w16[i] = (_Float16)(((int)(next_rand() % 2001) - 1000) / 40000.0f);
    for (int i = 0; i < N; i++) p->b16[i] = (_Float16)(((int)(next_rand() % 2001) - 1000) / 10000.0f);
  }
}

static void free_problem(Problem *p) {
  free(p->x8); free(p->w8); free(p->y8); free(p->b32);
  free(p->x16); free(p->w16); free(p->y16); free(p->b16);
}

// Reference for a sample of outputs; returns the largest error (in output
// quantization steps for int8, absolute for fp16) over the sampled outputs.
static double check(const Problem *p) {
  double worst = 0;
  for (int s = 0; s < 64; s++) {
    int m = (s * 7919) % p->M, n = (s * 104729) % p->N;
    double acc = 0;
    if (p->kind == K_QUANT8) {
      for (int k = 0; k < p->K; k++)
        acc += (double)(p->x8[(size_t)m * p->K + k] - XZ) * (p->w8[(size_t)n * p->K + k] - WZ);
      acc += p->b32[n];
      double real = acc * XS * WS;
      double q = round(real / YS) + YZ;
      if (q < 0) q = 0; if (q > 255) q = 255;
      double err = fabs(q - p->y8[(size_t)m * p->N + n]);
      if (err > worst) worst = err;
    } else {
      for (int k = 0; k < p->K; k++)
        acc += (double)p->x16[(size_t)m * p->K + k] * (double)p->w16[(size_t)n * p->K + k];
      acc += (double)p->b16[n];
      double err = fabs(acc - (double)p->y16[(size_t)m * p->N + n]);
      if (err > worst) worst = err;
    }
  }
  return worst;
}

#define CHECK_NN(call, what)                                              \
  do {                                                                    \
    int _r = (call);                                                      \
    if (_r != ANEURALNETWORKS_NO_ERROR) {                                 \
      printf("    %s failed: NNAPI error %d\n", what, _r);                \
      goto out;                                                           \
    }                                                                     \
  } while (0)

// Build, compile for one device, run, time, check. Returns 0 on success.
static int run_one(const ANeuralNetworksDevice *dev, Problem *p, int runs) {
  ANeuralNetworksModel *model = NULL;
  ANeuralNetworksCompilation *comp = NULL;
  int rc = -1;
  uint32_t xdims[2] = {(uint32_t)p->M, (uint32_t)p->K};
  uint32_t wdims[2] = {(uint32_t)p->N, (uint32_t)p->K};
  uint32_t bdims[1] = {(uint32_t)p->N};
  uint32_t ydims[2] = {(uint32_t)p->M, (uint32_t)p->N};
  ANeuralNetworksOperandType tx, tw, tb, ty, tact = {ANEURALNETWORKS_INT32, 0, NULL, 0, 0};
  if (p->kind == K_QUANT8) {
    tx = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 2, xdims, XS, XZ};
    tw = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 2, wdims, WS, WZ};
    tb = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_INT32, 1, bdims, XS * WS, 0};
    ty = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 2, ydims, YS, YZ};
  } else {
    tx = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_FLOAT16, 2, xdims, 0, 0};
    tw = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_FLOAT16, 2, wdims, 0, 0};
    tb = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_FLOAT16, 1, bdims, 0, 0};
    ty = (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_FLOAT16, 2, ydims, 0, 0};
  }
  CHECK_NN(ANeuralNetworksModel_create(&model), "model create");
  CHECK_NN(ANeuralNetworksModel_addOperand(model, &tx), "add x");
  CHECK_NN(ANeuralNetworksModel_addOperand(model, &tw), "add w");
  CHECK_NN(ANeuralNetworksModel_addOperand(model, &tb), "add b");
  CHECK_NN(ANeuralNetworksModel_addOperand(model, &tact), "add act");
  CHECK_NN(ANeuralNetworksModel_addOperand(model, &ty), "add y");
  if (p->kind == K_QUANT8) {
    CHECK_NN(ANeuralNetworksModel_setOperandValue(model, 1, p->w8, (size_t)p->N * p->K), "set w");
    CHECK_NN(ANeuralNetworksModel_setOperandValue(model, 2, p->b32, sizeof(int32_t) * p->N), "set b");
  } else {
    CHECK_NN(ANeuralNetworksModel_setOperandValue(model, 1, p->w16, sizeof(_Float16) * (size_t)p->N * p->K), "set w");
    CHECK_NN(ANeuralNetworksModel_setOperandValue(model, 2, p->b16, sizeof(_Float16) * p->N), "set b");
  }
  int32_t none = ANEURALNETWORKS_FUSED_NONE;
  CHECK_NN(ANeuralNetworksModel_setOperandValue(model, 3, &none, sizeof none), "set act");
  uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4}, min[1] = {0};
  CHECK_NN(ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_FULLY_CONNECTED, 4, ins, 1, outs), "add FC");
  CHECK_NN(ANeuralNetworksModel_identifyInputsAndOutputs(model, 1, min, 1, outs), "identify io");
  CHECK_NN(ANeuralNetworksModel_finish(model), "model finish");

  bool supported[1] = {false};
  CHECK_NN(ANeuralNetworksModel_getSupportedOperationsForDevices(model, &dev, 1, supported), "query support");
  if (!supported[0]) { printf("    not supported by this device\n"); rc = 1; goto out; }

  double t0 = now_ms();
  CHECK_NN(ANeuralNetworksCompilation_createForDevices(model, &dev, 1, &comp), "compilation create");
  CHECK_NN(ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED), "set preference");
  CHECK_NN(ANeuralNetworksCompilation_finish(comp), "compile");
  double compile_ms = now_ms() - t0;

  double times[64];
  if (runs > 64) runs = 64;
  for (int r = 0; r < runs + 1; r++) {  // first run is warm-up, not counted
    ANeuralNetworksExecution *ex = NULL;
    CHECK_NN(ANeuralNetworksExecution_create(comp, &ex), "execution create");
    int rr;
    if (p->kind == K_QUANT8) {
      rr = ANeuralNetworksExecution_setInput(ex, 0, NULL, p->x8, (size_t)p->M * p->K);
      if (!rr) rr = ANeuralNetworksExecution_setOutput(ex, 0, NULL, p->y8, (size_t)p->M * p->N);
    } else {
      rr = ANeuralNetworksExecution_setInput(ex, 0, NULL, p->x16, sizeof(_Float16) * p->M * p->K);
      if (!rr) rr = ANeuralNetworksExecution_setOutput(ex, 0, NULL, p->y16, sizeof(_Float16) * p->M * p->N);
    }
    double s = now_ms();
    if (!rr) rr = ANeuralNetworksExecution_compute(ex);
    double e = now_ms() - s;
    ANeuralNetworksExecution_free(ex);
    if (rr) { printf("    execution failed: NNAPI error %d\n", rr); goto out; }
    if (r > 0) times[r - 1] = e;
  }
  qsort(times, runs, sizeof(double), cmp_d);
  double med = times[runs / 2];
  double gops = 2.0 * p->M * p->K * p->N / (med * 1e6);
  double err = check(p);
  printf("    compile %.0f ms | run median %.2f ms (min %.2f, max %.2f) | %.0f GOPS | max error %.3g %s\n",
         compile_ms, med, times[0], times[runs - 1], gops, err,
         p->kind == K_QUANT8 ? (err <= 1 ? "steps (OK)" : "steps (WRONG)")
                             : (err <= 0.05 ? "(OK)" : "(WRONG)"));
  rc = 0;
out:
  if (comp) ANeuralNetworksCompilation_free(comp);
  if (model) ANeuralNetworksModel_free(model);
  return rc;
}

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  uint32_t n = 0;
  if (ANeuralNetworks_getDeviceCount(&n) != ANEURALNETWORKS_NO_ERROR) {
    printf("ANeuralNetworks_getDeviceCount failed\n");
    return 1;
  }
  printf("NNAPI runtime feature level: %lld\n", (long long)ANeuralNetworks_getRuntimeFeatureLevel());
  printf("%u NNAPI device(s) visible to this process:\n", n);
  for (uint32_t i = 0; i < n; i++) {
    ANeuralNetworksDevice *d;
    const char *name = "?", *ver = "?";
    int32_t type = 0;
    int64_t fl = 0;
    ANeuralNetworks_getDevice(i, &d);
    ANeuralNetworksDevice_getName(d, &name);
    ANeuralNetworksDevice_getVersion(d, &ver);
    ANeuralNetworksDevice_getType(d, &type);
    ANeuralNetworksDevice_getFeatureLevel(d, &fl);
    printf("  [%u] %-28s type=%-11s feature-level=%lld version=%s\n", i, name, type_name(type), (long long)fl, ver);
  }

  struct { int M; enum kind k; const char *label; } cases[] = {
      {128, K_QUANT8, "int8, 128-token prompt chunk"},
      {1, K_QUANT8, "int8, 1 token (generation)"},
      {128, K_FP16, "fp16, 128-token prompt chunk"},
      {1, K_FP16, "fp16, 1 token (generation)"},
  }, scaling[] = {
      {256, K_QUANT8, "int8, 256-token chunk"},
      {512, K_QUANT8, "int8, 512-token chunk"},
      {1024, K_QUANT8, "int8, 1024-token chunk"},
  };
  if (argc > 2 && strcmp(argv[2], "scaling") == 0) {
    const int K = 2048, N = 11008;
    for (uint32_t i = 0; i < n; i++) {
      ANeuralNetworksDevice *d;
      const char *name = "?";
      ANeuralNetworks_getDevice(i, &d);
      ANeuralNetworksDevice_getName(d, &name);
      if (!strstr(name, "mdla") && !strstr(name, "neuron")) continue;
      printf("\n== %s: FULLY_CONNECTED %d -> %d, longer chunks\n", name, K, N);
      for (size_t c = 0; c < sizeof scaling / sizeof scaling[0]; c++) {
        Problem p;
        make_problem(&p, scaling[c].M, K, N, scaling[c].k);
        printf("  %s\n", scaling[c].label);
        run_one(d, &p, runs);
        free_problem(&p);
      }
    }
    return 0;
  }
  const int K = 2048, N = 11008;  // Qwen2.5-3B: hidden 2048 -> MLP 11008
  for (uint32_t i = 0; i < n; i++) {
    ANeuralNetworksDevice *d;
    const char *name = "?";
    ANeuralNetworks_getDevice(i, &d);
    ANeuralNetworksDevice_getName(d, &name);
    printf("\n== %s: FULLY_CONNECTED %d -> %d\n", name, K, N);
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
      Problem p;
      make_problem(&p, cases[c].M, K, N, cases[c].k);
      printf("  %s\n", cases[c].label);
      run_one(d, &p, runs);
      free_problem(&p);
    }
  }
  return 0;
}
