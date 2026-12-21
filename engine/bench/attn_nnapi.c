// Where does attention time go on the NPU? Attention of one 128-token chunk
// over a 3072-token cache (Qwen2.5-3B: 2 KV heads, 8 query heads per KV head,
// head dim 128), timed in variants that each remove or change one step.
// Every full variant is checked against a double-precision reference.
//
// Usage: attn_nnapi [runs]
#include <android/NeuralNetworks.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NKV 2
#define G8 8
#define HD 128
#define M 128
#define C 3072
#define T (C + M)
#define R (G8 * M)  // query rows per KV head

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
static uint32_t rng = 3;
static float frand(void) {
  rng = rng * 1664525u + 1013904223u;
  return (float)((rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

typedef struct { ANeuralNetworksModel *m; uint32_t n; int err; } G;
static uint32_t opnd(G *g, int32_t type, uint32_t rank, const uint32_t *dims, float scale, int32_t zp) {
  ANeuralNetworksOperandType t = {type, rank, dims, scale, zp};
  if (ANeuralNetworksModel_addOperand(g->m, &t)) g->err = 1;
  return g->n++;
}
static uint32_t t3(G *g, int32_t type, uint32_t a, uint32_t b, uint32_t c, float s, int32_t z) {
  uint32_t d[3] = {a, b, c};
  return opnd(g, type, 3, d, s, z);
}
static void setv(G *g, uint32_t i, const void *p, size_t n) {
  if (ANeuralNetworksModel_setOperandValue(g->m, i, p, n)) g->err = 1;
}
static uint32_t ci32(G *g, int32_t v) {
  uint32_t i = opnd(g, ANEURALNETWORKS_INT32, 0, NULL, 0, 0);
  setv(g, i, &v, sizeof v);
  return i;
}
static uint32_t cbool(G *g, int v) {
  uint32_t i = opnd(g, ANEURALNETWORKS_BOOL, 0, NULL, 0, 0);
  uint8_t b = (uint8_t)v;
  setv(g, i, &b, 1);
  return i;
}
static uint32_t cf16s(G *g, float v) {
  uint32_t i = opnd(g, ANEURALNETWORKS_FLOAT16, 0, NULL, 0, 0);
  h16 h = (h16)v;
  setv(g, i, &h, sizeof h);
  return i;
}
static void op(G *g, int32_t code, int nin, const uint32_t *in, uint32_t out) {
  if (ANeuralNetworksModel_addOperation(g->m, code, nin, in, 1, &out)) {
    printf("addOperation(%d) failed\n", code);
    g->err = 1;
  }
}
#define OP(code, out, ...)                    \
  do {                                        \
    uint32_t _in[] = {__VA_ARGS__};           \
    op(g, code, sizeof _in / sizeof _in[0], _in, out); \
  } while (0)

static const int32_t F16 = ANEURALNETWORKS_TENSOR_FLOAT16, S8 = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;

enum { V_BASE, V_FOLD, V_NOMASK, V_NOSOFTMAX, V_INT8QK, V_CONCAT, V_KT, V_FC, NV };
static const char *vname[NV] = {
    "baseline: QK^T, x scale, + mask, softmax, x V",
    "scale folded into Q (no x scale pass)",
    "  ... and no mask",
    "  ... and no softmax (just the two matmuls)",
    "int8 QK^T, fp16 softmax and x V (scale folded)",
    "scale folded + concat of new K/V inside the graph",
    "scale folded, K cache pre-transposed (no adj_y)",
    "scale folded, per-head FULLY_CONNECTED (K, V^T as weights)",
};

static h16 mask[R * T];
static h16 Qs[NKV * R * HD], Qu[NKV * R * HD], K[NKV * T * HD], V[NKV * T * HD];
static h16 Kp[NKV * C * HD], Vp[NKV * C * HD], Kn[NKV * M * HD], Vn[NKV * M * HD];
static h16 out[NKV * R * HD];
static h16 Kt[NKV * HD * T], Vt[NKV * HD * T];
static h16 zbias[T];
static const float SQ = 0.5f / 127, SK = 2.0f / 127, SS = 10.0f / 127;  // int8 variant scales

static int build(G *g, int v, uint32_t *nin) {
  uint32_t act = ci32(g, ANEURALNETWORKS_FUSED_NONE);
  uint32_t q = t3(g, F16, NKV, R, HD, 0, 0), k, vv, ins[4];
  int ni = 0;
  if (v == V_KT) {
    uint32_t kt = t3(g, F16, NKV, HD, T, 0, 0), vx = t3(g, F16, NKV, T, HD, 0, 0);
    uint32_t sc = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_BATCH_MATMUL, sc, q, kt, cbool(g, 0), cbool(g, 0));
    uint32_t mk = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
    setv(g, mk, mask, sizeof mask);
    uint32_t scm = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_ADD, scm, sc, mk, act);
    uint32_t pr = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_SOFTMAX, pr, scm, cf16s(g, 1.0f), ci32(g, -1));
    uint32_t o = t3(g, F16, NKV, R, HD, 0, 0);
    OP(ANEURALNETWORKS_BATCH_MATMUL, o, pr, vx, cbool(g, 0), cbool(g, 0));
    uint32_t all[3] = {q, kt, vx};
    *nin = 3;
    return ANeuralNetworksModel_identifyInputsAndOutputs(g->m, 3, all, 1, &o) || ANeuralNetworksModel_finish(g->m) || g->err;
  }
  if (v == V_FC) {
    // inputs: Q [NKV,R,HD], K [NKV,T,HD], V^T [NKV,HD,T]; per head: FC(Q_h, K_h) -> scores
    // [R,T]; mask; softmax; FC(P_h, V^T_h) -> [R,HD]; concat heads.
    uint32_t kk = t3(g, F16, NKV, T, HD, 0, 0), vt = t3(g, F16, NKV, HD, T, 0, 0);
    uint32_t qh[NKV], kh[NKV], vh[NKV];
    for (int h = 0; h < NKV; h++) { qh[h] = t3(g, F16, 1, R, HD, 0, 0); kh[h] = t3(g, F16, 1, T, HD, 0, 0); vh[h] = t3(g, F16, 1, HD, T, 0, 0); }
    { uint32_t in[3] = {q, ci32(g, 0), ci32(g, NKV)}; ANeuralNetworksModel_addOperation(g->m, ANEURALNETWORKS_SPLIT, 3, in, NKV, qh); }
    { uint32_t in[3] = {kk, ci32(g, 0), ci32(g, NKV)}; ANeuralNetworksModel_addOperation(g->m, ANEURALNETWORKS_SPLIT, 3, in, NKV, kh); }
    { uint32_t in[3] = {vt, ci32(g, 0), ci32(g, NKV)}; ANeuralNetworksModel_addOperation(g->m, ANEURALNETWORKS_SPLIT, 3, in, NKV, vh); }
    uint32_t zb = opnd(g, F16, 1, (uint32_t[]){T}, 0, 0);
    setv(g, zb, zbias, sizeof zbias);
    uint32_t zb2 = opnd(g, F16, 1, (uint32_t[]){HD}, 0, 0);
    setv(g, zb2, zbias, sizeof(h16) * HD);
    uint32_t mk = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
    setv(g, mk, mask, sizeof mask);
    int32_t s2a[2] = {R, HD}, s2b[2] = {T, HD}, s2c[2] = {HD, T}, s3[3] = {1, R, HD};
    uint32_t heads[NKV];
    for (int h = 0; h < NKV; h++) {
      uint32_t q2 = opnd(g, F16, 2, (uint32_t[]){R, HD}, 0, 0), k2 = opnd(g, F16, 2, (uint32_t[]){T, HD}, 0, 0),
               v2 = opnd(g, F16, 2, (uint32_t[]){HD, T}, 0, 0);
      uint32_t sh;
      sh = opnd(g, ANEURALNETWORKS_TENSOR_INT32, 1, (uint32_t[]){2}, 0, 0); setv(g, sh, s2a, sizeof s2a);
      OP(ANEURALNETWORKS_RESHAPE, q2, qh[h], sh);
      sh = opnd(g, ANEURALNETWORKS_TENSOR_INT32, 1, (uint32_t[]){2}, 0, 0); setv(g, sh, s2b, sizeof s2b);
      OP(ANEURALNETWORKS_RESHAPE, k2, kh[h], sh);
      sh = opnd(g, ANEURALNETWORKS_TENSOR_INT32, 1, (uint32_t[]){2}, 0, 0); setv(g, sh, s2c, sizeof s2c);
      OP(ANEURALNETWORKS_RESHAPE, v2, vh[h], sh);
      uint32_t sc = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
      OP(ANEURALNETWORKS_FULLY_CONNECTED, sc, q2, k2, zb, act);
      uint32_t scm = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
      OP(ANEURALNETWORKS_ADD, scm, sc, mk, act);
      uint32_t pr = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
      OP(ANEURALNETWORKS_SOFTMAX, pr, scm, cf16s(g, 1.0f), ci32(g, -1));
      uint32_t oh = opnd(g, F16, 2, (uint32_t[]){R, HD}, 0, 0);
      OP(ANEURALNETWORKS_FULLY_CONNECTED, oh, pr, v2, zb2, act);
      heads[h] = t3(g, F16, 1, R, HD, 0, 0);
      sh = opnd(g, ANEURALNETWORKS_TENSOR_INT32, 1, (uint32_t[]){3}, 0, 0); setv(g, sh, s3, sizeof s3);
      OP(ANEURALNETWORKS_RESHAPE, heads[h], oh, sh);
    }
    uint32_t o = t3(g, F16, NKV, R, HD, 0, 0);
    OP(ANEURALNETWORKS_CONCATENATION, o, heads[0], heads[1], ci32(g, 0));
    uint32_t all[3] = {q, kk, vt};
    *nin = 3;
    return ANeuralNetworksModel_identifyInputsAndOutputs(g->m, 3, all, 1, &o) || ANeuralNetworksModel_finish(g->m) || g->err;
  }
  ins[ni++] = q;
  if (v == V_CONCAT) {
    uint32_t kp = t3(g, F16, NKV, C, HD, 0, 0), kn = t3(g, F16, NKV, M, HD, 0, 0);
    uint32_t vp = t3(g, F16, NKV, C, HD, 0, 0), vn = t3(g, F16, NKV, M, HD, 0, 0);
    ins[0] = q;
    k = t3(g, F16, NKV, T, HD, 0, 0);
    OP(ANEURALNETWORKS_CONCATENATION, k, kp, kn, ci32(g, 1));
    vv = t3(g, F16, NKV, T, HD, 0, 0);
    OP(ANEURALNETWORKS_CONCATENATION, vv, vp, vn, ci32(g, 1));
    uint32_t all[5] = {q, kp, kn, vp, vn};
    uint32_t o = t3(g, F16, NKV, R, HD, 0, 0);
    // same as V_FOLD from here
    uint32_t sc = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_BATCH_MATMUL, sc, q, k, cbool(g, 0), cbool(g, 1));
    uint32_t mk = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
    setv(g, mk, mask, sizeof mask);
    uint32_t scm = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_ADD, scm, sc, mk, act);
    uint32_t pr = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_SOFTMAX, pr, scm, cf16s(g, 1.0f), ci32(g, -1));
    OP(ANEURALNETWORKS_BATCH_MATMUL, o, pr, vv, cbool(g, 0), cbool(g, 0));
    *nin = 5;
    return ANeuralNetworksModel_identifyInputsAndOutputs(g->m, 5, all, 1, &o) || ANeuralNetworksModel_finish(g->m) || g->err;
  }
  k = t3(g, F16, NKV, T, HD, 0, 0);
  vv = t3(g, F16, NKV, T, HD, 0, 0);
  ins[ni++] = k;
  ins[ni++] = vv;
  uint32_t sc;
  if (v == V_INT8QK) {
    uint32_t qq = t3(g, S8, NKV, R, HD, SQ, 0), kq = t3(g, S8, NKV, T, HD, SK, 0);
    OP(ANEURALNETWORKS_QUANTIZE, qq, q);
    OP(ANEURALNETWORKS_QUANTIZE, kq, k);
    uint32_t sq = t3(g, S8, NKV, R, T, SS, 0);
    OP(ANEURALNETWORKS_BATCH_MATMUL, sq, qq, kq, cbool(g, 0), cbool(g, 1));
    sc = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_DEQUANTIZE, sc, sq);
  } else {
    sc = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_BATCH_MATMUL, sc, q, k, cbool(g, 0), cbool(g, 1));
  }
  if (v == V_BASE) {
    uint32_t s = opnd(g, F16, 1, (uint32_t[]){1}, 0, 0);
    static const h16 inv = (h16)0.08838834764831845f;
    setv(g, s, &inv, sizeof inv);
    uint32_t ss = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_MUL, ss, sc, s, act);
    sc = ss;
  }
  if (v != V_NOMASK && v != V_NOSOFTMAX) {
    uint32_t mk = opnd(g, F16, 2, (uint32_t[]){R, T}, 0, 0);
    setv(g, mk, mask, sizeof mask);
    uint32_t scm = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_ADD, scm, sc, mk, act);
    sc = scm;
  }
  if (v != V_NOSOFTMAX) {
    uint32_t pr = t3(g, F16, NKV, R, T, 0, 0);
    OP(ANEURALNETWORKS_SOFTMAX, pr, sc, cf16s(g, 1.0f), ci32(g, -1));
    sc = pr;
  }
  uint32_t o = t3(g, F16, NKV, R, HD, 0, 0);
  OP(ANEURALNETWORKS_BATCH_MATMUL, o, sc, vv, cbool(g, 0), cbool(g, 0));
  *nin = 3;
  return ANeuralNetworksModel_identifyInputsAndOutputs(g->m, 3, ins, 1, &o) || ANeuralNetworksModel_finish(g->m) || g->err;
}

// reference for row r of KV head kv (scaled queries Qs, causal mask)
static void ref(int kv, int r, double *o) {
  int m = r % M;
  double sc[T], mx = -1e300, sum = 0;
  for (int t = 0; t < T; t++) {
    double d = 0;
    for (int i = 0; i < HD; i++) d += (double)Qs[((size_t)kv * R + r) * HD + i] * (double)K[((size_t)kv * T + t) * HD + i];
    if (t > C + m) d = -1e300;
    sc[t] = d;
    if (d > mx) mx = d;
  }
  for (int t = 0; t < T; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
  for (int i = 0; i < HD; i++) {
    double a = 0;
    for (int t = 0; t < T; t++) a += sc[t] / sum * (double)V[((size_t)kv * T + t) * HD + i];
    o[i] = a;
  }
}

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 10;
  // data: queries ~ unit scale before 1/sqrt(d); peaked enough attention to be meaningful
  for (size_t i = 0; i < sizeof Qu / sizeof Qu[0]; i++) { Qu[i] = (h16)(frand() * 3.0f); Qs[i] = (h16)((float)Qu[i] * 0.08838834764831845f); }
  for (size_t i = 0; i < sizeof K / sizeof K[0]; i++) { K[i] = (h16)(frand() * 2.0f); V[i] = (h16)frand(); }
  for (int kv = 0; kv < NKV; kv++) {
    memcpy(Kp + (size_t)kv * C * HD, K + (size_t)kv * T * HD, sizeof(h16) * C * HD);
    memcpy(Vp + (size_t)kv * C * HD, V + (size_t)kv * T * HD, sizeof(h16) * C * HD);
    memcpy(Kn + (size_t)kv * M * HD, K + ((size_t)kv * T + C) * HD, sizeof(h16) * M * HD);
    memcpy(Vn + (size_t)kv * M * HD, V + ((size_t)kv * T + C) * HD, sizeof(h16) * M * HD);
  }
  for (int r = 0; r < R; r++)
    for (int t = 0; t < T; t++) mask[(size_t)r * T + t] = (h16)(t <= C + r % M ? 0.0f : -30000.0f);

  for (int kv = 0; kv < NKV; kv++)
    for (int t = 0; t < T; t++)
      for (int i = 0; i < HD; i++) {
        Kt[((size_t)kv * HD + i) * T + t] = K[((size_t)kv * T + t) * HD + i];
        Vt[((size_t)kv * HD + i) * T + t] = V[((size_t)kv * T + t) * HD + i];
      }
  const ANeuralNetworksDevice *npu = NULL;
  uint32_t n;
  ANeuralNetworks_getDeviceCount(&n);
  for (uint32_t i = 0; i < n; i++) {
    ANeuralNetworksDevice *d;
    const char *name;
    ANeuralNetworks_getDevice(i, &d);
    ANeuralNetworksDevice_getName(d, &name);
    if (!strcmp(name, "mtk-neuron_shim")) npu = d;
  }
  if (!npu) { printf("mtk-neuron_shim not found\n"); return 1; }
  double gflop = 2.0 * 2 * NKV * R * (double)T * HD / 1e9;  // QK^T + PV
  printf("attention: %d KV heads x %d query rows over %d keys (head dim %d), %.2f GFLOP in the two matmuls\n\n",
         NKV, R, T, HD, gflop);
  for (int v = 0; v < NV; v++) {
    G g = {0};
    ANeuralNetworksModel_create(&g.m);
    uint32_t nin = 0;
    printf("%-52s ", vname[v]);
    fflush(stdout);
    if (build(&g, v, &nin)) { printf("graph build failed\n"); ANeuralNetworksModel_free(g.m); continue; }
    bool sup[64] = {0};
    ANeuralNetworksModel_getSupportedOperationsForDevices(g.m, &npu, 1, sup);
    int nsup = 0, nops = 0;
    for (int i = 0; i < 64; i++) nsup += sup[i];
    (void)nops;
    if (v == V_FC || v == V_KT) printf("[%d ops supported on NPU] ", nsup);
    int all_ok = 1;
    for (int i = 0; i < 8; i++) (void)i;
    ANeuralNetworksCompilation *comp = NULL;
    int r = ANeuralNetworksCompilation_createForDevices(g.m, &npu, 1, &comp);
    if (!r) r = ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    if (!r) r = ANeuralNetworksCompilation_finish(comp);
    if (r) { printf("compile failed (NNAPI error %d)\n", r); ANeuralNetworksModel_free(g.m); continue; }
    double t[64], hw[64], drv[64];
    for (int it = 0; it < runs + 1; it++) {
      ANeuralNetworksExecution *ex;
      ANeuralNetworksExecution_create(comp, &ex);
      ANeuralNetworksExecution_setMeasureTiming(ex, true);
      const h16 *q = (v == V_BASE) ? Qu : Qs;
      int e = ANeuralNetworksExecution_setInput(ex, 0, NULL, q, sizeof Qs);
      if (v == V_KT) {
        e |= ANeuralNetworksExecution_setInput(ex, 1, NULL, Kt, sizeof Kt);
        e |= ANeuralNetworksExecution_setInput(ex, 2, NULL, V, sizeof V);
      } else if (v == V_FC) {
        e |= ANeuralNetworksExecution_setInput(ex, 1, NULL, K, sizeof K);
        e |= ANeuralNetworksExecution_setInput(ex, 2, NULL, Vt, sizeof Vt);
      } else if (v == V_CONCAT) {
        e |= ANeuralNetworksExecution_setInput(ex, 1, NULL, Kp, sizeof Kp);
        e |= ANeuralNetworksExecution_setInput(ex, 2, NULL, Kn, sizeof Kn);
        e |= ANeuralNetworksExecution_setInput(ex, 3, NULL, Vp, sizeof Vp);
        e |= ANeuralNetworksExecution_setInput(ex, 4, NULL, Vn, sizeof Vn);
      } else {
        e |= ANeuralNetworksExecution_setInput(ex, 1, NULL, K, sizeof K);
        e |= ANeuralNetworksExecution_setInput(ex, 2, NULL, V, sizeof V);
      }
      e |= ANeuralNetworksExecution_setOutput(ex, 0, NULL, out, sizeof out);
      double s = now_ms();
      if (!e) e = ANeuralNetworksExecution_compute(ex);
      double el = now_ms() - s;
      uint64_t d_hw = UINT64_MAX, d_drv = UINT64_MAX;
      if (!e) {
        ANeuralNetworksExecution_getDuration(ex, ANEURALNETWORKS_DURATION_ON_HARDWARE, &d_hw);
        ANeuralNetworksExecution_getDuration(ex, ANEURALNETWORKS_DURATION_IN_DRIVER, &d_drv);
      }
      ANeuralNetworksExecution_free(ex);
      if (e) { printf("execution failed (%d)\n", e); break; }
      if (it) { t[it - 1] = el; hw[it - 1] = d_hw == UINT64_MAX ? -1 : d_hw / 1e6; drv[it - 1] = d_drv == UINT64_MAX ? -1 : d_drv / 1e6; }
    }
    qsort(t, runs, sizeof(double), cmp_d);
    qsort(hw, runs, sizeof(double), cmp_d);
    qsort(drv, runs, sizeof(double), cmp_d);
    double med = t[runs / 2];
    printf("%7.2f ms wall | driver %.2f | hardware %.2f", med, drv[runs / 2], hw[runs / 2]);
    if (v != V_NOMASK && v != V_NOSOFTMAX) {
      double worst = 1;
      int rows[4] = {0, 300, 700, R - 1};
      for (int kv = 0; kv < NKV; kv++)
        for (int i = 0; i < 4; i++) {
          double o[HD], dot = 0, nr = 0, ng = 0;
          ref(kv, rows[i], o);
          for (int j = 0; j < HD; j++) {
            double gv = (double)out[((size_t)kv * R + rows[i]) * HD + j];
            dot += o[j] * gv; nr += o[j] * o[j]; ng += gv * gv;
          }
          double c = dot / (sqrt(nr * ng) + 1e-30);
          if (c < worst) worst = c;
        }
      printf("  | check: worst cosine %.4f %s", worst, worst > 0.99 ? "(OK)" : "(MISMATCH)");
    }
    printf("\n");
    (void)all_ok; (void)sup;
    ANeuralNetworksCompilation_free(comp);
    ANeuralNetworksModel_free(g.m);
  }
  return 0;
}
