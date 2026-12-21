// One Qwen2.5-3B decoder layer as a single NNAPI graph, timed on the NPU.
//
// Shapes (Qwen2.5-3B): hidden 2048, 16 query heads, 2 KV heads, head dim 128,
// MLP 11008, rope theta 1e6, RMSNorm eps 1e-6. Projections are int8
// (QUANT8_ASYMM FULLY_CONNECTED with static scales); norms, rotary, attention
// and the MLP's elementwise ops run in fp16. The KV cache is a fixed-size graph
// input (static shapes), masked as needed, so one compiled graph per shape
// serves every position.
//
// Weights are random (timing does not depend on values). A float32 reference
// of the same layer, simulating the same int8 quantization points, checks a
// few output rows; agreement is reported as cosine similarity and relative RMS
// error.
//
// Usage: layer_nnapi [runs]
#include <android/NeuralNetworks.h>
#include <android/sharedmem.h>
#include <sys/mman.h>
#include <unistd.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 2048
#define NH 16
#define NKV 2
#define HD 128
#define FF 11008
#define LAYERS 36
#define VOCAB 151936
#define EPS 1e-6f
#define THETA 1e6

typedef _Float16 h16;
static int FOLD = 0, NOMASK = 0, NOSOFTMAX = 0;  // ablation switches
static int FP16W = 0, PRESCALE = 0;  // fp16 projections; RMSNorm on x/64 (no fp16 overflow)
// Cached-key magnitude. Large enough that attention is peaked (not near-uniform),
// so a wrong 1/sqrt(d) scale changes the output and the check catches it.
static float KMAG = 8.0f;
// Pipeline mode: the mask is a graph input (it changes as the cache fills) and
// projection weights live in shared memory (setOperandValueFromMemory), scaled
// per layer so no two layers' weights are identical.
static int MASK_INPUT = 0;
typedef struct { ANeuralNetworksMemory *mem; uint8_t *p; size_t off, size; } Arena;
static Arena *ARENA = NULL;
static float WSCALE = 1.0f;

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static uint32_t rng = 1;
static float frand(void) {  // uniform [-1, 1)
  rng = rng * 1664525u + 1013904223u;
  return (float)((rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

// ---- static quantization parameters ---------------------------------------
// Activations entering a projection: ~N(0,1) after RMSNorm (gamma ~1), or the
// attention / MLP products; outputs of projections: ~unit scale.
static const float S_ACT = 8.0f / 255, S_OUT = 8.0f / 255;
static const int Z = 128;

typedef struct {
  int rows, cols;  // rows = out features, cols = in features
  uint8_t *q;      // [rows][cols]
  int32_t *bias;   // [rows], scale S_ACT*ws
  float ws;        // weight scale (zp = 128)
} QW;

static void make_qw(QW *w, int rows, int cols, int with_bias) {
  w->rows = rows; w->cols = cols;
  float std = 1.0f / sqrtf((float)cols);
  float a = std * sqrtf(3.0f);  // uniform(-a, a) has std `std`
  w->ws = a / 127.0f;
  w->q = malloc((size_t)rows * cols);
  for (size_t i = 0; i < (size_t)rows * cols; i++) {
    int v = (int)lroundf(frand() * 127.0f);
    w->q[i] = (uint8_t)(v + Z);
  }
  w->bias = calloc(rows, sizeof(int32_t));
  if (with_bias)
    for (int i = 0; i < rows; i++) w->bias[i] = (int32_t)lroundf(frand() * 0.1f / (S_ACT * w->ws));
}

typedef struct {
  QW wq, wk, wv, wo, wg, wu, wd;
  h16 g1[D], g2[D];  // RMSNorm weights
} Layer;

// ---- graph builder -----------------------------------------------------------
typedef struct {
  ANeuralNetworksModel *m;
  uint32_t n;
  int err;
} G;

static uint32_t opnd(G *g, int32_t type, uint32_t rank, const uint32_t *dims, float scale, int32_t zp) {
  ANeuralNetworksOperandType t = {type, rank, dims, scale, zp};
  int r = ANeuralNetworksModel_addOperand(g->m, &t);
  if (r) { printf("addOperand error %d\n", r); g->err = 1; }
  return g->n++;
}
static uint32_t tens(G *g, int32_t type, float scale, int32_t zp, int rank, ...) {
  uint32_t dims[6];
  va_list ap;
  va_start(ap, rank);
  for (int i = 0; i < rank; i++) dims[i] = va_arg(ap, uint32_t);
  va_end(ap);
  return opnd(g, type, rank, dims, scale, zp);
}
static void setv(G *g, uint32_t i, const void *p, size_t n) {
  int r = ANeuralNetworksModel_setOperandValue(g->m, i, p, n);
  if (r) { printf("setOperandValue(%u) error %d\n", i, r); g->err = 1; }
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
// int32 1-D constant tensor (shapes, perms, axes); data must outlive the model
// only when > 128 bytes, which these never are.
static uint32_t cvec(G *g, int n, const int32_t *v) {
  uint32_t d = (uint32_t)n;
  uint32_t i = opnd(g, ANEURALNETWORKS_TENSOR_INT32, 1, &d, 0, 0);
  setv(g, i, v, sizeof(int32_t) * n);
  return i;
}
static void op(G *g, int32_t code, int nin, const uint32_t *in, int nout, const uint32_t *out) {
  int r = ANeuralNetworksModel_addOperation(g->m, code, nin, in, nout, out);
  if (r) { printf("addOperation(code %d) error %d\n", code, r); g->err = 1; }
}
#define OP(code, outs, ...)                                                       \
  do {                                                                            \
    uint32_t _in[] = {__VA_ARGS__};                                               \
    uint32_t _out[] = outs;                                                       \
    op(g, code, sizeof _in / sizeof _in[0], _in, sizeof _out / sizeof _out[0], _out); \
  } while (0)
#define O(...) {__VA_ARGS__}

static const int32_t F16 = ANEURALNETWORKS_TENSOR_FLOAT16, Q8 = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;

// x [M, D] fp16 -> RMSNorm with gamma -> [M, D] fp16
static uint32_t rmsnorm(G *g, uint32_t x, int M, const h16 *gamma) {
  uint32_t act = ci32(g, ANEURALNETWORKS_FUSED_NONE);
  if (PRESCALE) {  // norm x/64: same result, squares stay below fp16's 65504 up to |x| ~ 16000
    uint32_t k = tens(g, F16, 0, 0, 1, 1);
    static const h16 inv64 = (h16)(1.0f / 64);
    setv(g, k, &inv64, sizeof inv64);
    uint32_t xs = tens(g, F16, 0, 0, 2, M, D);
    OP(ANEURALNETWORKS_MUL, O(xs), x, k, act);
    x = xs;
  }
  uint32_t x2 = tens(g, F16, 0, 0, 2, M, D);
  OP(ANEURALNETWORKS_MUL, O(x2), x, x, act);
  int32_t ax[1] = {1};
  uint32_t ms = tens(g, F16, 0, 0, 2, M, 1);
  OP(ANEURALNETWORKS_MEAN, O(ms), x2, cvec(g, 1, ax), ci32(g, 1));
  uint32_t eps = tens(g, F16, 0, 0, 1, 1);
  const h16 epsv = PRESCALE ? (h16)(EPS / 4096.0f) : (h16)EPS;
  setv(g, eps, &epsv, sizeof epsv);
  uint32_t mse = tens(g, F16, 0, 0, 2, M, 1);
  OP(ANEURALNETWORKS_ADD, O(mse), ms, eps, act);
  uint32_t r = tens(g, F16, 0, 0, 2, M, 1);
  OP(ANEURALNETWORKS_RSQRT, O(r), mse);
  uint32_t xn = tens(g, F16, 0, 0, 2, M, D);
  OP(ANEURALNETWORKS_MUL, O(xn), x, r, act);
  uint32_t gm = tens(g, F16, 0, 0, 1, D);
  setv(g, gm, gamma, sizeof(h16) * D);  // > 128 bytes: referenced, gamma lives in Layer
  uint32_t y = tens(g, F16, 0, 0, 2, M, D);
  OP(ANEURALNETWORKS_MUL, O(y), xn, gm, act);
  return y;
}

// x [M, in] fp16 -> int8 FC with w -> [M, out] fp16
static uint32_t qfc_s(G *g, uint32_t xq, int M, const QW *w, float s_out);
static uint32_t qfc(G *g, uint32_t xq, int M, const QW *w) { return qfc_s(g, xq, M, w, S_OUT); }
// fp16 projection. The weight values come from w->q and w->ws alone: a folded
// scale is already in w->ws (FOLD multiplies ws by 1/sqrt(d)), so it must not be
// applied again here. Each graph gets its own buffers: NNAPI keeps a pointer to
// large constants, so graphs must not share a buffer that another build rewrites.
static void *arena_take(size_t n, size_t *off) {
  size_t o = (ARENA->off + 63) & ~(size_t)63;
  if (o + n > ARENA->size) { printf("arena too small\n"); exit(1); }
  *off = o;
  ARENA->off = o + n;
  return ARENA->p + o;
}
static uint32_t fc16(G *g, uint32_t x, int M, const QW *w) {
  size_t nw = sizeof(h16) * (size_t)w->rows * w->cols, nb = sizeof(h16) * w->rows, ow = 0, ob = 0;
  h16 *w16 = ARENA ? arena_take(nw, &ow) : malloc(nw), *b16 = ARENA ? arena_take(nb, &ob) : malloc(nb);
  for (size_t i = 0; i < (size_t)w->rows * w->cols; i++) w16[i] = (h16)((((int)w->q[i]) - Z) * w->ws * WSCALE);
  for (int i = 0; i < w->rows; i++) b16[i] = (h16)(w->bias[i] * S_ACT * w->ws * WSCALE);
  uint32_t wt = tens(g, F16, 0, 0, 2, w->rows, w->cols);
  uint32_t b = tens(g, F16, 0, 0, 1, w->rows);
  if (ARENA && ARENA->mem) {
    if (ANeuralNetworksModel_setOperandValueFromMemory(g->m, wt, ARENA->mem, ow, nw) ||
        ANeuralNetworksModel_setOperandValueFromMemory(g->m, b, ARENA->mem, ob, nb))
      g->err = 1;
  } else {
    setv(g, wt, w16, nw);
    setv(g, b, b16, nb);
  }
  uint32_t y = tens(g, F16, 0, 0, 2, M, w->rows);
  OP(ANEURALNETWORKS_FULLY_CONNECTED, O(y), x, wt, b, ci32(g, ANEURALNETWORKS_FUSED_NONE));
  return y;
}
static uint32_t qfc_s(G *g, uint32_t xq, int M, const QW *w, float s_out) {
  if (FP16W) return fc16(g, xq, M, w);
  uint32_t wt = tens(g, Q8, w->ws, Z, 2, w->rows, w->cols);
  setv(g, wt, w->q, (size_t)w->rows * w->cols);
  uint32_t b = tens(g, ANEURALNETWORKS_TENSOR_INT32, S_ACT * w->ws, 0, 1, w->rows);
  setv(g, b, w->bias, sizeof(int32_t) * w->rows);
  uint32_t yq = tens(g, Q8, s_out, Z, 2, M, w->rows);
  OP(ANEURALNETWORKS_FULLY_CONNECTED, O(yq), xq, wt, b, ci32(g, ANEURALNETWORKS_FUSED_NONE));
  uint32_t y = tens(g, F16, 0, 0, 2, M, w->rows);
  OP(ANEURALNETWORKS_DEQUANTIZE, O(y), yq);
  return y;
}
static uint32_t quant(G *g, uint32_t x, int M, int cols) {
  if (FP16W) return x;  // fp16 projections take fp16 input directly
  uint32_t q = tens(g, Q8, S_ACT, Z, 2, M, cols);
  OP(ANEURALNETWORKS_QUANTIZE, O(q), x);
  return q;
}

// t [M, H, HD] fp16 -> rotary with cos/sin [M, 1, HD]
static uint32_t rope(G *g, uint32_t t, int M, int H, uint32_t cosv, uint32_t sinv) {
  uint32_t act = ci32(g, ANEURALNETWORKS_FUSED_NONE);
  uint32_t a = tens(g, F16, 0, 0, 3, M, H, HD / 2), b = tens(g, F16, 0, 0, 3, M, H, HD / 2);
  OP(ANEURALNETWORKS_SPLIT, O(a, b), t, ci32(g, 2), ci32(g, 2));
  uint32_t nb = tens(g, F16, 0, 0, 3, M, H, HD / 2);
  OP(ANEURALNETWORKS_NEG, O(nb), b);
  uint32_t rot = tens(g, F16, 0, 0, 3, M, H, HD);
  OP(ANEURALNETWORKS_CONCATENATION, O(rot), nb, a, ci32(g, 2));
  uint32_t tc = tens(g, F16, 0, 0, 3, M, H, HD), rs = tens(g, F16, 0, 0, 3, M, H, HD);
  OP(ANEURALNETWORKS_MUL, O(tc), t, cosv, act);
  OP(ANEURALNETWORKS_MUL, O(rs), rot, sinv, act);
  uint32_t y = tens(g, F16, 0, 0, 3, M, H, HD);
  OP(ANEURALNETWORKS_ADD, O(y), tc, rs, act);
  return y;
}
static uint32_t reshape(G *g, uint32_t t, int rank, const int32_t *shape) {
  uint32_t dims[6];
  for (int i = 0; i < rank; i++) dims[i] = (uint32_t)shape[i];
  uint32_t y = opnd(g, F16, rank, dims, 0, 0);
  OP(ANEURALNETWORKS_RESHAPE, O(y), t, cvec(g, rank, shape));
  return y;
}
static uint32_t transpose(G *g, uint32_t t, int rank, const int32_t *perm, const int32_t *outshape) {
  uint32_t dims[6];
  for (int i = 0; i < rank; i++) dims[i] = (uint32_t)outshape[i];
  uint32_t y = opnd(g, F16, rank, dims, 0, 0);
  OP(ANEURALNETWORKS_TRANSPOSE, O(y), t, cvec(g, rank, perm));
  return y;
}

typedef struct {
  int M, C;           // tokens in this step, cache length (graph input)
  h16 *mask;          // [8M, C+M]
  // graph io indices
  uint32_t in_x, in_cos, in_sin, in_pk, in_pv, in_mask, out_y, out_k, out_v;
} Shape;

// Build the layer graph. Inputs: x [M,D], cos/sin [M,1,HD], past K/V [NKV,C,HD]
// (when C>0). Outputs: y [M,D], new K/V [NKV,M,HD].
static int build(G *g, Layer *L, Shape *s) {
  int M = s->M, C = s->C;
  uint32_t act = ci32(g, ANEURALNETWORKS_FUSED_NONE);
  s->in_x = tens(g, F16, 0, 0, 2, M, D);
  s->in_cos = tens(g, F16, 0, 0, 3, M, 1, HD);
  s->in_sin = tens(g, F16, 0, 0, 3, M, 1, HD);
  if (C > 0) {
    s->in_pk = tens(g, F16, 0, 0, 3, NKV, C, HD);
    s->in_pv = tens(g, F16, 0, 0, 3, NKV, C, HD);
  }
  // attention block
  uint32_t xn = rmsnorm(g, s->in_x, M, L->g1);
  uint32_t xq = quant(g, xn, M, D);
  const float isq = 0.08838834764831845f;
  QW wqf = L->wq;
  if (FOLD) wqf.ws *= isq;  // same int8 weights, scale x 1/sqrt(hd): q comes out pre-scaled
  uint32_t q = qfc_s(g, xq, M, &wqf, FOLD ? S_OUT * isq : S_OUT), k = qfc(g, xq, M, &L->wk), v = qfc(g, xq, M, &L->wv);
  int32_t s_q[3] = {M, NH, HD}, s_k[3] = {M, NKV, HD};
  uint32_t q3 = rope(g, reshape(g, q, 3, s_q), M, NH, s->in_cos, s->in_sin);
  uint32_t k3 = rope(g, reshape(g, k, 3, s_k), M, NKV, s->in_cos, s->in_sin);
  uint32_t v3 = reshape(g, v, 3, s_k);
  // new K/V in cache layout [NKV, M, HD] (graph outputs)
  int32_t p102[3] = {1, 0, 2}, kvshape[3] = {NKV, M, HD};
  s->out_k = transpose(g, k3, 3, p102, kvshape);
  s->out_v = transpose(g, v3, 3, p102, kvshape);
  uint32_t K = s->out_k, V = s->out_v;
  if (C > 0) {
    K = tens(g, F16, 0, 0, 3, NKV, C + M, HD);
    OP(ANEURALNETWORKS_CONCATENATION, O(K), s->in_pk, s->out_k, ci32(g, 1));
    V = tens(g, F16, 0, 0, 3, NKV, C + M, HD);
    OP(ANEURALNETWORKS_CONCATENATION, O(V), s->in_pv, s->out_v, ci32(g, 1));
  }
  // grouped-query attention: Q [M,NH,HD] -> [NKV, 8M, HD]
  int G8 = NH / NKV;
  int32_t s_q4[4] = {M, NKV, G8, HD}, p1203[4] = {1, 2, 0, 3}, s_qt[4] = {NKV, G8, M, HD},
          s_qg[3] = {NKV, G8 * M, HD};
  uint32_t Q = reshape(g, transpose(g, reshape(g, q3, 4, s_q4), 4, p1203, s_qt), 3, s_qg);
  uint32_t sc = tens(g, F16, 0, 0, 3, NKV, G8 * M, C + M);
  OP(ANEURALNETWORKS_BATCH_MATMUL, O(sc), Q, K, cbool(g, 0), cbool(g, 1));
  uint32_t scale = 0;
  if (!FOLD) {
    scale = tens(g, F16, 0, 0, 1, 1);
    static const h16 inv_sqrt_hd = (h16)0.08838834764831845f;  // 1/sqrt(128)
    setv(g, scale, &inv_sqrt_hd, sizeof inv_sqrt_hd);
  }
  uint32_t scs = sc;
  if (!FOLD) {
    scs = tens(g, F16, 0, 0, 3, NKV, G8 * M, C + M);
    OP(ANEURALNETWORKS_MUL, O(scs), sc, scale, act);
  }
  uint32_t mask = 0;
  if (!NOMASK) {
    mask = tens(g, F16, 0, 0, 2, G8 * M, C + M);
    if (MASK_INPUT) s->in_mask = mask;
    else setv(g, mask, s->mask, sizeof(h16) * (size_t)G8 * M * (C + M));
  }
  uint32_t scm = scs;
  if (!NOMASK) {
    scm = tens(g, F16, 0, 0, 3, NKV, G8 * M, C + M);
    OP(ANEURALNETWORKS_ADD, O(scm), scs, mask, act);
  }
  uint32_t pr = scm;
  if (!NOSOFTMAX) {
    pr = tens(g, F16, 0, 0, 3, NKV, G8 * M, C + M);
    OP(ANEURALNETWORKS_SOFTMAX, O(pr), scm, cf16s(g, 1.0f), ci32(g, -1));
  }
  uint32_t at = tens(g, F16, 0, 0, 3, NKV, G8 * M, HD);
  OP(ANEURALNETWORKS_BATCH_MATMUL, O(at), pr, V, cbool(g, 0), cbool(g, 0));
  int32_t s_at4[4] = {NKV, G8, M, HD}, p2013[4] = {2, 0, 1, 3}, s_att[4] = {M, NKV, G8, HD},
          s_flat[2] = {M, D};
  uint32_t att = reshape(g, transpose(g, reshape(g, at, 4, s_at4), 4, p2013, s_att), 2, s_flat);
  uint32_t o = qfc(g, quant(g, att, M, D), M, &L->wo);
  uint32_t h = tens(g, F16, 0, 0, 2, M, D);
  OP(ANEURALNETWORKS_ADD, O(h), s->in_x, o, act);
  // MLP block
  uint32_t hq = quant(g, rmsnorm(g, h, M, L->g2), M, D);
  uint32_t gt = qfc(g, hq, M, &L->wg), up = qfc(g, hq, M, &L->wu);
  uint32_t sg = tens(g, F16, 0, 0, 2, M, FF);
  OP(ANEURALNETWORKS_LOGISTIC, O(sg), gt);
  uint32_t si = tens(g, F16, 0, 0, 2, M, FF), mm = tens(g, F16, 0, 0, 2, M, FF);
  OP(ANEURALNETWORKS_MUL, O(si), gt, sg, act);
  OP(ANEURALNETWORKS_MUL, O(mm), si, up, act);
  uint32_t dn = qfc(g, quant(g, mm, M, FF), M, &L->wd);
  s->out_y = tens(g, F16, 0, 0, 2, M, D);
  OP(ANEURALNETWORKS_ADD, O(s->out_y), h, dn, act);
  // io
  uint32_t ins[6] = {s->in_x, s->in_cos, s->in_sin, s->in_pk, s->in_pv, s->in_mask};
  uint32_t outs[3] = {s->out_y, s->out_k, s->out_v};
  int nin = C > 0 ? 5 : 3;
  if (MASK_INPUT) ins[nin++] = s->in_mask;
  int r = ANeuralNetworksModel_identifyInputsAndOutputs(g->m, nin, ins, 3, outs);
  if (r) { printf("identifyInputsAndOutputs error %d\n", r); return 1; }
  r = ANeuralNetworksModel_finish(g->m);
  if (r) { printf("finish error %d\n", r); return 1; }
  return g->err;
}

// ---- float reference for one row ---------------------------------------------
static float qdq(float x, float s) {
  if (FP16W) return x;
  float q = roundf(x / s) + Z;
  if (q < 0) q = 0; if (q > 255) q = 255;
  return (q - Z) * s;
}
static void ref_fc(const QW *w, const float *xq_real, float *y) {  // x already q/dq'd
  for (int r = 0; r < w->rows; r++) {
    double acc = 0;
    const uint8_t *wr = w->q + (size_t)r * w->cols;
    for (int c = 0; c < w->cols; c++) acc += (double)xq_real[c] * ((int)wr[c] - Z);
    float y_real = (float)(acc * w->ws + (double)w->bias[r] * S_ACT * w->ws);
    y[r] = qdq(y_real, S_OUT);
  }
}
static void ref_rmsnorm(const float *x, const h16 *g, float *y, int n) {
  double ms = 0;
  for (int i = 0; i < n; i++) ms += (double)x[i] * x[i];
  float r = 1.0f / sqrtf((float)(ms / n) + EPS);
  for (int i = 0; i < n; i++) y[i] = x[i] * r * (float)g[i];
}
static void ref_rope(float *t, int H, const h16 *cs, const h16 *sn) {
  for (int h = 0; h < H; h++) {
    float *v = t + h * HD, tmp[HD];
    for (int i = 0; i < HD; i++) tmp[i] = v[i];
    for (int i = 0; i < HD; i++) {
      float rot = i < HD / 2 ? -tmp[i + HD / 2] : tmp[i - HD / 2];
      v[i] = tmp[i] * (float)cs[i] + rot * (float)sn[i];
    }
  }
}

typedef struct {
  h16 *x, *cs, *sn, *pk, *pv;  // inputs
  h16 *y, *k, *v;              // outputs
} IO;

// Reference output row m: needs the K/V of all rows <= m of this step, which
// we take from the device outputs (checked separately for the rows we test).
static void ref_row(Layer *L, Shape *s, IO *io, int m, float *yout, float *knew, float *vnew) {
  int C = s->C, M = s->M;
  float x[D], xn[D], xq[D], q[D], k[NKV * HD], v[NKV * HD], att[D], h[D], hn[D];
  static float g_[FF], u_[FF], mm[FF];
  for (int i = 0; i < D; i++) x[i] = (float)io->x[(size_t)m * D + i];
  ref_rmsnorm(x, L->g1, xn, D);
  for (int i = 0; i < D; i++) xq[i] = qdq(xn[i], S_ACT);
  ref_fc(&L->wq, xq, q); ref_fc(&L->wk, xq, k); ref_fc(&L->wv, xq, v);
  const h16 *cs = io->cs + (size_t)m * HD, *sn = io->sn + (size_t)m * HD;
  ref_rope(q, NH, cs, sn); ref_rope(k, NKV, cs, sn);
  for (int i = 0; i < NKV * HD; i++) { knew[i] = k[i]; vnew[i] = v[i]; }
  int T = C + M;
  for (int hq = 0; hq < NH; hq++) {
    int kv = hq / (NH / NKV);
    double sc[8192], mx = -1e30;
    for (int t = 0; t < T; t++) {
      const h16 *kr;
      if (t < C) kr = io->pk + ((size_t)kv * C + t) * HD;
      else kr = io->k + ((size_t)kv * M + (t - C)) * HD;
      double d = 0;
      for (int i = 0; i < HD; i++) d += (double)q[hq * HD + i] * (double)kr[i];
      d *= 0.08838834764831845;
      if (t > C + m) d = -1e30;  // causal
      sc[t] = d; if (d > mx) mx = d;
    }
    double sum = 0;
    for (int t = 0; t < T; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
    for (int i = 0; i < HD; i++) {
      double a = 0;
      for (int t = 0; t < T; t++) {
        const h16 *vr = t < C ? io->pv + ((size_t)kv * C + t) * HD : io->v + ((size_t)kv * M + (t - C)) * HD;
        a += sc[t] / sum * (double)vr[i];
      }
      att[hq * HD + i] = (float)a;
    }
  }
  float attq[D], o[D];
  for (int i = 0; i < D; i++) attq[i] = qdq(att[i], S_ACT);
  ref_fc(&L->wo, attq, o);
  for (int i = 0; i < D; i++) h[i] = x[i] + o[i];
  ref_rmsnorm(h, L->g2, hn, D);
  for (int i = 0; i < D; i++) hn[i] = qdq(hn[i], S_ACT);
  ref_fc(&L->wg, hn, g_); ref_fc(&L->wu, hn, u_);
  for (int i = 0; i < FF; i++) mm[i] = qdq(g_[i] / (1.0f + expf(-g_[i])) * u_[i], S_ACT);
  float dn[D];
  ref_fc(&L->wd, mm, dn);
  for (int i = 0; i < D; i++) yout[i] = h[i] + dn[i];
}

static void compare(const char *what, const float *ref, const h16 *got, int n, double *cos_out, double *rel_out) {
  double dot = 0, nr = 0, ng = 0, diff = 0;
  for (int i = 0; i < n; i++) {
    double r = ref[i], g = (double)got[i];
    dot += r * g; nr += r * r; ng += g * g; diff += (r - g) * (r - g);
  }
  *cos_out = dot / (sqrt(nr) * sqrt(ng) + 1e-30);
  *rel_out = sqrt(diff) / (sqrt(nr) + 1e-30);
  (void)what;
}

// ---- run one configuration on one device set ----------------------------------
static void run_cfg(Layer *L, int M, int C, const ANeuralNetworksDevice *const *devs, int ndev,
                    const char *devname, int runs, double *median_out) {
  Shape s = {.M = M, .C = C};
  int G8 = NH / NKV, T = C + M;
  // mask rows are (group head, m); all past cache visible, causal within step
  s.mask = malloc(sizeof(h16) * (size_t)G8 * M * T);
  for (int r = 0; r < G8 * M; r++) {
    int m = r % M;
    for (int t = 0; t < T; t++) s.mask[(size_t)r * T + t] = (h16)(t <= C + m ? 0.0f : -30000.0f);
  }
  G g = {0};
  ANeuralNetworksModel_create(&g.m);
  ANeuralNetworksCompilation *comp = NULL;
  printf("  M=%d tokens, cache=%d: ", M, C);
  fflush(stdout);
  if (build(&g, L, &s)) { printf("graph build failed\n"); goto done; }
  // operation support on the accelerator alone
  uint32_t nops = 0;
  {
    // count operations by trying supported-ops query sized generously
    static bool sup[512];
    memset(sup, 0, sizeof sup);
    int r = ANeuralNetworksModel_getSupportedOperationsForDevices(g.m, devs, 1, sup);
    if (r == 0) {
      for (int i = 0; i < 512; i++) if (sup[i]) nops++;
    }
  }
  double t0 = now_ms();
  int r = ANeuralNetworksCompilation_createForDevices(g.m, devs, ndev, &comp);
  if (!r) r = ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
  if (!r) r = ANeuralNetworksCompilation_finish(comp);
  double cms = now_ms() - t0;
  if (r) { printf("compile failed (NNAPI error %d)\n", r); goto done; }
  IO io = {0};
  io.x = malloc(sizeof(h16) * M * D); io.cs = malloc(sizeof(h16) * M * HD); io.sn = malloc(sizeof(h16) * M * HD);
  io.y = malloc(sizeof(h16) * M * D); io.k = malloc(sizeof(h16) * NKV * M * HD); io.v = malloc(sizeof(h16) * NKV * M * HD);
  if (C) { io.pk = malloc(sizeof(h16) * NKV * C * HD); io.pv = malloc(sizeof(h16) * NKV * C * HD); }
  for (int i = 0; i < M * D; i++) io.x[i] = (h16)frand();
  for (int m = 0; m < M; m++)
    for (int i = 0; i < HD; i++) {
      double inv = pow(THETA, -(double)(2 * (i % (HD / 2))) / HD);
      double a = (C + m) * inv;
      io.cs[m * HD + i] = (h16)cos(a); io.sn[m * HD + i] = (h16)sin(a);
    }
  for (size_t i = 0; C && i < (size_t)NKV * C * HD; i++) { io.pk[i] = (h16)(frand() * 2); io.pv[i] = (h16)frand(); }
  double times[64], hw[64], drv[64];
  if (runs > 64) runs = 64;
  for (int it = 0; it < runs + 1; it++) {
    ANeuralNetworksExecution *ex = NULL;
    int e = ANeuralNetworksExecution_create(comp, &ex);
    if (!e) e = ANeuralNetworksExecution_setMeasureTiming(ex, true);
    int k = 0;
    if (!e) e = ANeuralNetworksExecution_setInput(ex, k++, NULL, io.x, sizeof(h16) * M * D);
    if (!e) e = ANeuralNetworksExecution_setInput(ex, k++, NULL, io.cs, sizeof(h16) * M * HD);
    if (!e) e = ANeuralNetworksExecution_setInput(ex, k++, NULL, io.sn, sizeof(h16) * M * HD);
    if (!e && C) e = ANeuralNetworksExecution_setInput(ex, k++, NULL, io.pk, sizeof(h16) * NKV * C * HD);
    if (!e && C) e = ANeuralNetworksExecution_setInput(ex, k++, NULL, io.pv, sizeof(h16) * NKV * C * HD);
    if (!e) e = ANeuralNetworksExecution_setOutput(ex, 0, NULL, io.y, sizeof(h16) * M * D);
    if (!e) e = ANeuralNetworksExecution_setOutput(ex, 1, NULL, io.k, sizeof(h16) * NKV * M * HD);
    if (!e) e = ANeuralNetworksExecution_setOutput(ex, 2, NULL, io.v, sizeof(h16) * NKV * M * HD);
    double st = now_ms();
    if (!e) e = ANeuralNetworksExecution_compute(ex);
    double el = now_ms() - st;
    uint64_t d_hw = UINT64_MAX, d_drv = UINT64_MAX;
    if (!e) {
      ANeuralNetworksExecution_getDuration(ex, ANEURALNETWORKS_DURATION_ON_HARDWARE, &d_hw);
      ANeuralNetworksExecution_getDuration(ex, ANEURALNETWORKS_DURATION_IN_DRIVER, &d_drv);
    }
    ANeuralNetworksExecution_free(ex);
    if (e) { printf("execution failed (NNAPI error %d)\n", e); goto free_io; }
    if (it) {
      times[it - 1] = el;
      hw[it - 1] = d_hw == UINT64_MAX ? -1 : d_hw / 1e6;
      drv[it - 1] = d_drv == UINT64_MAX ? -1 : d_drv / 1e6;
    }
  }
  qsort(times, runs, sizeof(double), cmp_d);
  qsort(hw, runs, sizeof(double), cmp_d);
  qsort(drv, runs, sizeof(double), cmp_d);
  double med = times[runs / 2];
  printf("      timing medians: wall %.2f ms | in driver %.2f ms | on hardware %.2f ms%s\n", med, drv[runs / 2],
         hw[runs / 2], hw[runs / 2] < 0 ? " (driver reports no hardware timing)" : "");
  *median_out = med;
  printf("%u ops on %s | compile %.0f ms | layer median %.2f ms (min %.2f, max %.2f)\n",
         nops, devname, cms, med, times[0], times[runs - 1]);
  // correctness on a few rows
  if (NOMASK || NOSOFTMAX) { printf("      (timing only: graph deliberately incomplete)\n"); goto free_io; }
  int rows[4] = {0, M / 3, (2 * M) / 3, M - 1};
  double worst_cos = 1, worst_rel = 0;
  for (int i = 0; i < (M < 4 ? 1 : 4); i++) {
    int m = rows[i];
    float yr[D], kn[NKV * HD], vn[NKV * HD];
    ref_row(L, &s, &io, m, yr, kn, vn);
    double c, rl;
    compare("y", yr, io.y + (size_t)m * D, D, &c, &rl);
    if (c < worst_cos) worst_cos = c;
    if (rl > worst_rel) worst_rel = rl;
  }
  printf("      check vs float reference: worst cosine %.5f, worst relative RMS error %.4f %s\n",
         worst_cos, worst_rel, worst_cos > 0.995 ? "(OK)" : "(MISMATCH)");
free_io:
  free(io.x); free(io.cs); free(io.sn); free(io.y); free(io.k); free(io.v); free(io.pk); free(io.pv);
done:
  if (comp) ANeuralNetworksCompilation_free(comp);
  ANeuralNetworksModel_free(g.m);
  free(s.mask);
}

// ---- interleaved measurement -------------------------------------------------
// Each variant is built and compiled once; then rounds run every variant once,
// in turn, so drift (heat, frequency) affects all of them alike.
enum { MODE_COPY, MODE_REUSE_BURST, MODE_MEM, MODE_MEM_REUSE_BURST };
typedef struct { void *p; size_t n; ANeuralNetworksMemory *mem; int fd; int heap; } Shm;
static void shm_free(Shm *m) {
  if (m->heap) { free(m->p); m->p = NULL; m->heap = 0; return; }
  if (m->mem) ANeuralNetworksMemory_free(m->mem);
  if (m->p && m->p != MAP_FAILED) munmap(m->p, m->n);
  if (m->fd >= 0) close(m->fd);
  m->mem = NULL; m->p = NULL; m->fd = -1;
}
static int shm_make(Shm *m, size_t n) {
  int fd = ASharedMemory_create("nn", n);
  m->fd = fd;
  if (fd < 0) return 1;
  m->p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  m->n = n;
  if (m->p == MAP_FAILED) return 1;
  return ANeuralNetworksMemory_createFromFd(n, PROT_READ | PROT_WRITE, fd, 0, &m->mem);
}
typedef struct {
  const char *name;
  int fold, nomask, nosm, check, mode, fp16, prescale;
  Shm shm[8];
  int nshm;
  ANeuralNetworksExecution *ex;  // reusable execution (REUSE modes)
  ANeuralNetworksBurst *burst;
  Shape s;
  G g;
  ANeuralNetworksCompilation *comp;
  IO io;
  double *wall, *drv, *hw;
} Var;

static int var_bind(Var *v, ANeuralNetworksExecution *ex) {
  int M = v->s.M, C = v->s.C, k = 0, e = 0;
  IO *io = &v->io;
  int mem = v->mode == MODE_MEM || v->mode == MODE_MEM_REUSE_BURST;
  h16 *ins[5] = {io->x, io->cs, io->sn, io->pk, io->pv};
  int insi[5] = {0, 1, 2, 3, 4};
  size_t insz[5] = {sizeof(h16) * M * D, sizeof(h16) * M * HD, sizeof(h16) * M * HD,
                    sizeof(h16) * NKV * C * HD, sizeof(h16) * NKV * C * HD};
  for (int i = 0; i < (C ? 5 : 3) && !e; i++, k++)
    e = mem ? ANeuralNetworksExecution_setInputFromMemory(ex, k, NULL, v->shm[insi[i]].mem, 0, insz[i])
            : ANeuralNetworksExecution_setInput(ex, k, NULL, ins[i], insz[i]);
  h16 *outs[3] = {io->y, io->k, io->v};
  size_t osz[3] = {sizeof(h16) * M * D, sizeof(h16) * NKV * M * HD, sizeof(h16) * NKV * M * HD};
  for (int i = 0; i < 3 && !e; i++)
    e = mem ? ANeuralNetworksExecution_setOutputFromMemory(ex, i, NULL, v->shm[5 + i].mem, 0, osz[i])
            : ANeuralNetworksExecution_setOutput(ex, i, NULL, outs[i], osz[i]);
  return e;
}

static int var_prepare(Var *v, Layer *L, int M, int C, const ANeuralNetworksDevice *dev) {
  FOLD = v->fold; NOMASK = v->nomask; NOSOFTMAX = v->nosm; FP16W = v->fp16; PRESCALE = v->prescale;
  v->s = (Shape){.M = M, .C = C};
  int G8 = NH / NKV, T = C + M;
  v->s.mask = malloc(sizeof(h16) * (size_t)G8 * M * T);
  for (int r = 0; r < G8 * M; r++)
    for (int t = 0; t < T; t++) v->s.mask[(size_t)r * T + t] = (h16)(t <= C + r % M ? 0.0f : -30000.0f);
  memset(&v->g, 0, sizeof v->g);
  ANeuralNetworksModel_create(&v->g.m);
  if (build(&v->g, L, &v->s)) return 1;
  if (ANeuralNetworksCompilation_createForDevices(v->g.m, &dev, 1, &v->comp) ||
      ANeuralNetworksCompilation_setPreference(v->comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED) ||
      ANeuralNetworksCompilation_finish(v->comp))
    return 1;
  IO *io = &v->io;
  io->x = malloc(sizeof(h16) * M * D); io->cs = malloc(sizeof(h16) * M * HD); io->sn = malloc(sizeof(h16) * M * HD);
  io->y = malloc(sizeof(h16) * M * D); io->k = malloc(sizeof(h16) * NKV * M * HD); io->v = malloc(sizeof(h16) * NKV * M * HD);
  io->pk = C ? malloc(sizeof(h16) * NKV * C * HD) : NULL; io->pv = C ? malloc(sizeof(h16) * NKV * C * HD) : NULL;
  rng = 99;  // same inputs for every variant
  for (int i = 0; i < M * D; i++) io->x[i] = (h16)frand();
  for (int m = 0; m < M; m++)
    for (int i = 0; i < HD; i++) {
      double a = (C + m) * pow(THETA, -(double)(2 * (i % (HD / 2))) / HD);
      io->cs[m * HD + i] = (h16)cos(a); io->sn[m * HD + i] = (h16)sin(a);
    }
  for (size_t i = 0; C && i < (size_t)NKV * C * HD; i++) { io->pk[i] = (h16)(frand() * KMAG); io->pv[i] = (h16)frand(); }
  int mem = v->mode == MODE_MEM || v->mode == MODE_MEM_REUSE_BURST;
  if (mem) {  // move every io buffer into shared memory (the engine would keep them there)
    h16 **bufs[8] = {&io->x, &io->cs, &io->sn, &io->pk, &io->pv, &io->y, &io->k, &io->v};
    size_t sizes[8] = {sizeof(h16) * M * D, sizeof(h16) * M * HD, sizeof(h16) * M * HD,
                       sizeof(h16) * NKV * C * HD, sizeof(h16) * NKV * C * HD, sizeof(h16) * M * D,
                       sizeof(h16) * NKV * M * HD, sizeof(h16) * NKV * M * HD};
    v->nshm = 0;
    for (int i = 0; i < 8; i++) {
      if (!*bufs[i]) continue;
      Shm *m = &v->shm[i];
      if (shm_make(m, sizes[i])) { printf("shared memory failed\n"); return 1; }
      memcpy(m->p, *bufs[i], sizes[i]);
      free(*bufs[i]);
      *bufs[i] = m->p;
    }
  }
  if (v->mode == MODE_REUSE_BURST || v->mode == MODE_MEM_REUSE_BURST) {
    if (ANeuralNetworksExecution_create(v->comp, &v->ex) || ANeuralNetworksExecution_setReusable(v->ex, true) ||
        ANeuralNetworksExecution_setMeasureTiming(v->ex, true) || ANeuralNetworksBurst_create(v->comp, &v->burst)) {
      printf("reusable execution / burst setup failed\n");
      return 1;
    }
    if (var_bind(v, v->ex)) { printf("binding io failed\n"); return 1; }
  }
  return 0;
}

static int var_exec(Var *v, double *wall, double *drv, double *hw) {
  int reuse = v->mode == MODE_REUSE_BURST || v->mode == MODE_MEM_REUSE_BURST;
  ANeuralNetworksExecution *ex = NULL;
  int e = 0;
  double st = now_ms();  // per-call setup is part of what we measure
  if (reuse) {
    ex = v->ex;
    e = ANeuralNetworksExecution_burstCompute(ex, v->burst);
  } else {
    e = ANeuralNetworksExecution_create(v->comp, &ex);
    if (!e) e = ANeuralNetworksExecution_setMeasureTiming(ex, true);
    if (!e) e = var_bind(v, ex);
    if (!e) e = ANeuralNetworksExecution_compute(ex);
  }
  *wall = now_ms() - st;
  uint64_t a = UINT64_MAX, b = UINT64_MAX;
  if (!e) {
    ANeuralNetworksExecution_getDuration(ex, ANEURALNETWORKS_DURATION_IN_DRIVER, &a);
    ANeuralNetworksExecution_getDuration(ex, ANEURALNETWORKS_DURATION_ON_HARDWARE, &b);
  }
  *drv = a == UINT64_MAX ? -1 : a / 1e6;
  *hw = b == UINT64_MAX ? -1 : b / 1e6;
  if (!reuse) ANeuralNetworksExecution_free(ex);
  return e;
}

static void pct(double *x, int n, double *p10, double *p50, double *p90) {
  qsort(x, n, sizeof(double), cmp_d);
  *p10 = x[n / 10]; *p50 = x[n / 2]; *p90 = x[(9 * n) / 10];
}

static int run_interleaved(Layer *L, const ANeuralNetworksDevice *dev, int M, int C, Var *vs, int nv, int rounds) {
  printf("== interleaved: M=%d tokens, cache=%d, %d rounds x %d variants\n", M, C, rounds, nv);
  for (int i = 0; i < nv; i++) {
    if (var_prepare(&vs[i], L, M, C, dev)) { printf("  %s: build/compile failed\n", vs[i].name); return 1; }
    vs[i].wall = malloc(sizeof(double) * rounds); vs[i].drv = malloc(sizeof(double) * rounds); vs[i].hw = malloc(sizeof(double) * rounds);
    double w, d, h;
    if (var_exec(&vs[i], &w, &d, &h)) { printf("  %s: execution failed\n", vs[i].name); return 1; }  // warm-up
  }
  for (int r = 0; r < rounds; r++)
    for (int i = 0; i < nv; i++)
      if (var_exec(&vs[i], &vs[i].wall[r], &vs[i].drv[r], &vs[i].hw[r])) { printf("execution failed\n"); return 1; }
  printf("  %-44s %-22s %-22s %-22s\n", "variant", "wall p10/p50/p90", "driver p10/p50/p90", "hardware p10/p50/p90");
  for (int i = 0; i < nv; i++) {
    double a, b, c, d, e, f, g, h, k;
    pct(vs[i].wall, rounds, &a, &b, &c); pct(vs[i].drv, rounds, &d, &e, &f); pct(vs[i].hw, rounds, &g, &h, &k);
    printf("  %-44s %6.2f/%6.2f/%6.2f   %6.2f/%6.2f/%6.2f   %6.2f/%6.2f/%6.2f\n", vs[i].name, a, b, c, d, e, f, g, h, k);
  }
  for (int i = 0; i < nv; i++) {
    if (!vs[i].check) continue;
    double worst = 1;
    FP16W = vs[i].fp16; PRESCALE = vs[i].prescale;
    int rows[4] = {0, M / 3, (2 * M) / 3, M - 1};
    for (int j = 0; j < (M < 4 ? 1 : 4); j++) {
      float yr[D], kn[NKV * HD], vn[NKV * HD];
      ref_row(L, &vs[i].s, &vs[i].io, rows[j], yr, kn, vn);
      double cs, rl;
      compare("y", yr, vs[i].io.y + (size_t)rows[j] * D, D, &cs, &rl);
      if (cs < worst) worst = cs;
    }
    printf("  check %-38s worst cosine %.5f %s\n", vs[i].name, worst, worst > 0.995 ? "(OK)" : "(MISMATCH)");
  }
  return 0;
}

// lm_head alone (one token): int8 FC 2048 -> 151936 on the given devices.
static double run_lm_head(const ANeuralNetworksDevice *const *devs, int ndev, int runs) {
  QW w;
  make_qw(&w, VOCAB, D, 0);
  G gg = {0}, *g = &gg;
  ANeuralNetworksModel_create(&g->m);
  uint32_t x = tens(g, Q8, S_ACT, Z, 2, 1, D);
  uint32_t wt = tens(g, Q8, w.ws, Z, 2, VOCAB, D);
  setv(g, wt, w.q, (size_t)VOCAB * D);
  uint32_t b = tens(g, ANEURALNETWORKS_TENSOR_INT32, S_ACT * w.ws, 0, 1, VOCAB);
  setv(g, b, w.bias, sizeof(int32_t) * VOCAB);
  uint32_t y = tens(g, Q8, S_OUT, Z, 2, 1, VOCAB);
  OP(ANEURALNETWORKS_FULLY_CONNECTED, O(y), x, wt, b, ci32(g, ANEURALNETWORKS_FUSED_NONE));
  uint32_t ins[1] = {x}, outs[1] = {y};
  ANeuralNetworksModel_identifyInputsAndOutputs(g->m, 1, ins, 1, outs);
  double med = -1;
  ANeuralNetworksCompilation *comp = NULL;
  if (ANeuralNetworksModel_finish(g->m) || ANeuralNetworksCompilation_createForDevices(g->m, devs, ndev, &comp) ||
      ANeuralNetworksCompilation_finish(comp)) {
    printf("  lm_head: compile failed\n");
    goto out;
  }
  uint8_t xin[D], *yout = malloc(VOCAB);
  for (int i = 0; i < D; i++) xin[i] = (uint8_t)(128 + (int)(frand() * 100));
  double t[64];
  for (int it = 0; it < runs + 1; it++) {
    ANeuralNetworksExecution *ex;
    ANeuralNetworksExecution_create(comp, &ex);
    ANeuralNetworksExecution_setInput(ex, 0, NULL, xin, D);
    ANeuralNetworksExecution_setOutput(ex, 0, NULL, yout, VOCAB);
    double s = now_ms();
    ANeuralNetworksExecution_compute(ex);
    double e = now_ms() - s;
    ANeuralNetworksExecution_free(ex);
    if (it) t[it - 1] = e;
  }
  qsort(t, runs, sizeof(double), cmp_d);
  med = t[runs / 2];
  printf("  lm_head 2048 -> 151936 (1 token): median %.2f ms\n", med);
  free(yout);
out:
  if (comp) ANeuralNetworksCompilation_free(comp);
  ANeuralNetworksModel_free(g->m);
  free(w.q); free(w.bias);
  return med;
}

// ---- loading and freeing one layer graph (swap test) ----------------------------------
typedef struct {
  Shm arena;
  G g;
  ANeuralNetworksCompilation *comp;
  Shape s;
  double build_ms, compile_ms;
} LayerGraph;

static long mem_available_mb(void);

static int PTR_CONSTANTS = 0;  // weights attached by pointer (setOperandValue) instead of shared memory
static int layer_load(LayerGraph *lg, Layer *L, int i, const ANeuralNetworksDevice *npu, const char *cache_dir) {
  const int M = 128, C = 3072;
  FP16W = 1; PRESCALE = 1; FOLD = 1; MASK_INPUT = 1; NOMASK = 0; NOSOFTMAX = 0;
  memset(lg, 0, sizeof *lg);
  lg->arena.fd = -1;
  size_t need = 0;
  const QW *ws[7] = {&L->wq, &L->wk, &L->wv, &L->wo, &L->wg, &L->wu, &L->wd};
  for (int k = 0; k < 7; k++) need += sizeof(h16) * ((size_t)ws[k]->rows * ws[k]->cols + ws[k]->rows) + 128;
  if (PTR_CONSTANTS) {  // ordinary heap buffer, kept alive until layer_free
    lg->arena.p = malloc(need); lg->arena.n = need; lg->arena.heap = 1; lg->arena.mem = NULL;
    if (!lg->arena.p) return 1;
  } else if (shm_make(&lg->arena, need)) return 1;
  Arena ar = {lg->arena.mem, lg->arena.p, 0, need};
  ARENA = &ar;
  WSCALE = 1.0f + 0.001f * i;
  double t0 = now_ms();
  ANeuralNetworksModel_create(&lg->g.m);
  lg->s = (Shape){.M = M, .C = C};
  int r = build(&lg->g, L, &lg->s);
  ARENA = NULL;
  double t1 = now_ms();
  if (!r) r = ANeuralNetworksCompilation_createForDevices(lg->g.m, &npu, 1, &lg->comp);
  if (!r) r = ANeuralNetworksCompilation_setPreference(lg->comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
  if (!r && cache_dir) {
    uint8_t token[ANEURALNETWORKS_BYTE_SIZE_OF_CACHE_TOKEN] = {0};
    snprintf((char *)token, sizeof token, "qwen3b-L%02d-M%d-C%d-v1", i, M, C);
    r = ANeuralNetworksCompilation_setCaching(lg->comp, cache_dir, token);
  }
  if (!r) r = ANeuralNetworksCompilation_finish(lg->comp);
  double t2 = now_ms();
  lg->build_ms = t1 - t0; lg->compile_ms = t2 - t1;
  return r;
}

static void layer_free(LayerGraph *lg) {
  if (lg->comp) ANeuralNetworksCompilation_free(lg->comp);
  if (lg->g.m) ANeuralNetworksModel_free(lg->g.m);
  shm_free(&lg->arena);
  lg->comp = NULL; lg->g.m = NULL;
}

// Run one execution of a loaded layer (zero inputs) to confirm it works.
static int layer_run_once(LayerGraph *lg) {
  const int M = 128, C = 3072, G8 = NH / NKV, T = C + M;
  size_t sz[6] = {sizeof(h16) * M * D, sizeof(h16) * M * HD, sizeof(h16) * M * HD, sizeof(h16) * (size_t)NKV * C * HD,
                  sizeof(h16) * (size_t)NKV * C * HD, sizeof(h16) * (size_t)G8 * M * T};
  size_t osz[3] = {sizeof(h16) * M * D, sizeof(h16) * NKV * M * HD, sizeof(h16) * NKV * M * HD};
  void *in[6], *out[3];
  for (int k = 0; k < 6; k++) in[k] = calloc(1, sz[k]);
  for (int k = 0; k < 3; k++) out[k] = calloc(1, osz[k]);
  ANeuralNetworksExecution *ex;
  int e = ANeuralNetworksExecution_create(lg->comp, &ex);
  for (int k = 0; k < 6 && !e; k++) e = ANeuralNetworksExecution_setInput(ex, k, NULL, in[k], sz[k]);
  for (int k = 0; k < 3 && !e; k++) e = ANeuralNetworksExecution_setOutput(ex, k, NULL, out[k], osz[k]);
  if (!e) e = ANeuralNetworksExecution_compute(ex);
  ANeuralNetworksExecution_free(ex);
  for (int k = 0; k < 6; k++) free(in[k]);
  for (int k = 0; k < 3; k++) free(out[k]);
  return e;
}

static int swaptest(Layer *L, const ANeuralNetworksDevice *npu, const char *cache_dir, int groups, int per_group) {
  printf("swap test: %d groups of %d layers, each group freed before the next; cache %s; weights by %s\n", groups, per_group,
         cache_dir ? cache_dir : "(none)", PTR_CONSTANTS ? "pointer" : "shared memory");
  printf("  MemAvailable at start: %ld MB\n", mem_available_mb());
  LayerGraph *lg = calloc(per_group, sizeof(LayerGraph));
  for (int gidx = 0; gidx < groups; gidx++) {
    double sum_c = 0, mx = 0, mn = 1e30;
    for (int j = 0; j < per_group; j++) {
      int i = gidx * per_group + j;
      int r = layer_load(&lg[j], L, i, npu, cache_dir);
      if (r) {
        printf("  layer %d (group %d): load failed (NNAPI error %d) | MemAvailable %ld MB\n", i + 1, gidx + 1, r,
               mem_available_mb());
        return 1;
      }
      int e = layer_run_once(&lg[j]);
      if (e) { printf("  layer %d: execution failed (%d)\n", i + 1, e); return 1; }
      sum_c += lg[j].compile_ms;
      if (lg[j].compile_ms > mx) mx = lg[j].compile_ms;
      if (lg[j].compile_ms < mn) mn = lg[j].compile_ms;
    }
    printf("  group %d (layers %d-%d) loaded and ran: compile/load per layer min %.0f / mean %.0f / max %.0f ms | MemAvailable %ld MB\n",
           gidx + 1, gidx * per_group + 1, (gidx + 1) * per_group, mn, sum_c / per_group, mx, mem_available_mb());
    double t0 = now_ms();
    for (int j = 0; j < per_group; j++) layer_free(&lg[j]);
    printf("  group %d freed in %.0f ms | MemAvailable %ld MB\n", gidx + 1, now_ms() - t0, mem_available_mb());
  }
  return 0;
}

// ---- end-to-end pipeline -------------------------------------------------------
static long mem_available_mb(void) {
  FILE *f = fopen("/proc/meminfo", "r");
  char line[256];
  long kb = -1;
  while (f && fgets(line, sizeof line, f))
    if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
  if (f) fclose(f);
  return kb / 1024;
}
static int shm_mem(size_t n, Shm *m) { return shm_make(m, n); }

static int pipeline(Layer *L, const ANeuralNetworksDevice *npu, const char *cache_dir) {
  const int M = 128, C = 3072, CHUNKS = 24, G8 = NH / NKV, T = C + M;
  const long FLOOR_MB = 1024;
  FP16W = 1; PRESCALE = 1; FOLD = 1; MASK_INPUT = 1; NOMASK = 0; NOSOFTMAX = 0;
  printf("pipeline: %d fp16 layers, chunks of %d tokens, cache %d, %s compilation cache\n", LAYERS, M, C,
         cache_dir ? "with" : "without");
  printf("  MemAvailable at start: %ld MB\n", mem_available_mb());
  // shared io
  Shm X[2], COS, SIN, MASK, K[LAYERS], V[LAYERS], KN[LAYERS], VN[LAYERS];
  size_t nx = sizeof(h16) * M * D, nr = sizeof(h16) * M * HD, nm = sizeof(h16) * (size_t)G8 * M * T,
         nc = sizeof(h16) * (size_t)NKV * C * HD, nn = sizeof(h16) * NKV * M * HD;
  if (shm_mem(nx, &X[0]) || shm_mem(nx, &X[1]) || shm_mem(nr, &COS) || shm_mem(nr, &SIN) || shm_mem(nm, &MASK)) return 1;
  ANeuralNetworksCompilation *comp[LAYERS];
  ANeuralNetworksExecution *ex[LAYERS];
  Shape sh[LAYERS];
  double t_build = 0, t_compile = 0;
  for (int i = 0; i < LAYERS; i++) {
    // weights arena for this layer
    size_t need = 0;
    const QW *ws[7] = {&L->wq, &L->wk, &L->wv, &L->wo, &L->wg, &L->wu, &L->wd};
    for (int k = 0; k < 7; k++) need += sizeof(h16) * ((size_t)ws[k]->rows * ws[k]->cols + ws[k]->rows) + 128;
    Shm a;
    if (shm_mem(need, &a)) { printf("weights shared memory failed at layer %d\n", i); return 1; }
    Arena ar = {a.mem, a.p, 0, need};
    ARENA = &ar;
    WSCALE = 1.0f + 0.001f * i;
    if (shm_mem(nc, &K[i]) || shm_mem(nc, &V[i]) || shm_mem(nn, &KN[i]) || shm_mem(nn, &VN[i])) return 1;
    memset(K[i].p, 0, nc); memset(V[i].p, 0, nc);
    double t0 = now_ms();
    G g = {0};
    ANeuralNetworksModel_create(&g.m);
    sh[i] = (Shape){.M = M, .C = C};
    if (build(&g, L, &sh[i])) { printf("build failed at layer %d\n", i); return 1; }
    double t1 = now_ms();
    int r = ANeuralNetworksCompilation_createForDevices(g.m, &npu, 1, &comp[i]);
    if (!r) r = ANeuralNetworksCompilation_setPreference(comp[i], ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
    if (!r && cache_dir) {
      uint8_t token[ANEURALNETWORKS_BYTE_SIZE_OF_CACHE_TOKEN] = {0};
      snprintf((char *)token, sizeof token, "qwen3b-L%02d-M%d-C%d-v1", i, M, C);
      r = ANeuralNetworksCompilation_setCaching(comp[i], cache_dir, token);
    }
    if (!r) r = ANeuralNetworksCompilation_finish(comp[i]);
    double t2 = now_ms();
    if (r) { printf("compile failed at layer %d (NNAPI error %d)\n", i, r); return 1; }
    t_build += t1 - t0; t_compile += t2 - t1;
    // reusable execution bound to this layer's buffers (activations ping-pong)
    int e = ANeuralNetworksExecution_create(comp[i], &ex[i]);
    if (!e) e = ANeuralNetworksExecution_setReusable(ex[i], true);
    Shm *in = &X[i % 2], *out = &X[(i + 1) % 2];
    Shm *ins[6] = {in, &COS, &SIN, &K[i], &V[i], &MASK};
    size_t insz[6] = {nx, nr, nr, nc, nc, nm};
    for (int k = 0; k < 6 && !e; k++) e = ANeuralNetworksExecution_setInputFromMemory(ex[i], k, NULL, ins[k]->mem, 0, insz[k]);
    Shm *outs[3] = {out, &KN[i], &VN[i]};
    size_t osz[3] = {nx, nn, nn};
    for (int k = 0; k < 3 && !e; k++) e = ANeuralNetworksExecution_setOutputFromMemory(ex[i], k, NULL, outs[k]->mem, 0, osz[k]);
    if (e) { printf("execution setup failed at layer %d (%d)\n", i, e); return 1; }
    long avail = mem_available_mb();
    if (i % 6 == 5 || i == 0)
      printf("  layer %2d compiled (build %.0f ms, compile %.0f ms) | MemAvailable %ld MB\n", i + 1, t1 - t0, t2 - t1, avail);
    if (avail < FLOOR_MB) {
      printf("STOP: MemAvailable %ld MB < %ld MB after %d layers -- the full model does not fit this way\n", avail, FLOOR_MB, i + 1);
      return 2;
    }
  }
  printf("  all %d layers: build %.1f s, compile %.1f s | MemAvailable %ld MB\n", LAYERS, t_build / 1000, t_compile / 1000,
         mem_available_mb());
  // read a 3072-token prompt in chunks
  double chunk_ms[CHUNKS], total = 0;
  rng = 5;
  for (int c = 0; c < CHUNKS; c++) {
    int fill = c * M;
    h16 *x = (h16 *)X[0].p, *mk = (h16 *)MASK.p, *cs = (h16 *)COS.p, *sn = (h16 *)SIN.p;
    for (int i = 0; i < M * D; i++) x[i] = (h16)frand();
    for (int m = 0; m < M; m++)
      for (int i = 0; i < HD; i++) {
        double a = (fill + m) * pow(THETA, -(double)(2 * (i % (HD / 2))) / HD);
        cs[m * HD + i] = (h16)cos(a); sn[m * HD + i] = (h16)sin(a);
      }
    for (int r = 0; r < G8 * M; r++) {
      int m = r % M;
      for (int t = 0; t < T; t++) {
        int vis = t < C ? (t < fill) : (t - C <= m);
        mk[(size_t)r * T + t] = (h16)(vis ? 0.0f : -30000.0f);
      }
    }
    double t0 = now_ms();
    for (int i = 0; i < LAYERS; i++) {
      int e = ANeuralNetworksExecution_compute(ex[i]);
      if (e) { printf("chunk %d layer %d failed (%d)\n", c, i, e); return 1; }
    }
    chunk_ms[c] = now_ms() - t0;
    total += chunk_ms[c];
    // append this chunk's K/V to every layer's cache: [NKV, C, HD] <- [NKV, M, HD] at slot fill
    for (int i = 0; i < LAYERS; i++)
      for (int kv = 0; kv < NKV; kv++) {
        memcpy((h16 *)K[i].p + ((size_t)kv * C + fill) * HD, (h16 *)KN[i].p + (size_t)kv * M * HD, sizeof(h16) * M * HD);
        memcpy((h16 *)V[i].p + ((size_t)kv * C + fill) * HD, (h16 *)VN[i].p + (size_t)kv * M * HD, sizeof(h16) * M * HD);
      }
  }
  const h16 *y = (const h16 *)X[LAYERS % 2].p;
  int bad = 0;
  for (int i = 0; i < M * D; i++) if (!isfinite((float)y[i])) bad++;
  double sorted[CHUNKS];
  memcpy(sorted, chunk_ms, sizeof sorted);
  qsort(sorted, CHUNKS, sizeof(double), cmp_d);
  printf("  prompt of %d tokens: %.2f s -> %.0f tokens/s | per chunk: first %.0f ms, median %.0f ms, last %.0f ms | non-finite outputs: %d\n",
         CHUNKS * M, total / 1000, CHUNKS * M / (total / 1000), chunk_ms[0], sorted[CHUNKS / 2], chunk_ms[CHUNKS - 1], bad);
  printf("  MemAvailable after reading: %ld MB\n", mem_available_mb());
  // the CPU's 4-bit copy for generation, alongside
  size_t q4 = (size_t)3090000000ULL / 32 * 18;
  uint8_t *cpu = malloc(q4);
  if (!cpu) { printf("  4-bit CPU copy (%zu MB): malloc failed\n", q4 >> 20); return 0; }
  for (size_t i = 0; i < q4; i += 4096) cpu[i] = (uint8_t)i;  // touch every page
  printf("  + 4-bit CPU weight copy (%zu MB) resident: MemAvailable %ld MB\n", q4 >> 20, mem_available_mb());
  free(cpu);
  return 0;
}

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 8;
  Layer *L = calloc(1, sizeof(Layer));
  make_qw(&L->wq, NH * HD, D, 1); make_qw(&L->wk, NKV * HD, D, 1); make_qw(&L->wv, NKV * HD, D, 1);
  make_qw(&L->wo, D, NH * HD, 0);
  make_qw(&L->wg, FF, D, 0); make_qw(&L->wu, FF, D, 0); make_qw(&L->wd, D, FF, 0);
  for (int i = 0; i < D; i++) { L->g1[i] = (h16)(1.0f + 0.1f * frand()); L->g2[i] = (h16)(1.0f + 0.1f * frand()); }

  uint32_t n = 0;
  ANeuralNetworks_getDeviceCount(&n);
  const ANeuralNetworksDevice *npu = NULL, *cpu = NULL;
  for (uint32_t i = 0; i < n; i++) {
    ANeuralNetworksDevice *d;
    const char *name;
    ANeuralNetworks_getDevice(i, &d);
    ANeuralNetworksDevice_getName(d, &name);
    if (strcmp(name, "mtk-neuron_shim") == 0) npu = d;
    if (strcmp(name, "nnapi-reference") == 0) cpu = d;
  }
  if (!npu || !cpu) { printf("needed devices not found\n"); return 1; }

  if (argc > 2 && !strcmp(argv[2], "pipeline")) return pipeline(L, npu, argc > 3 ? argv[3] : NULL);
  if (argc > 2 && !strcmp(argv[2], "swaptest") && argc > 6 && !strcmp(argv[6], "ptr")) PTR_CONSTANTS = 1;
  if (argc > 2 && !strcmp(argv[2], "swaptest"))
    return swaptest(L, npu, argc > 3 ? argv[3] : NULL, argc > 4 ? atoi(argv[4]) : 2, argc > 5 ? atoi(argv[5]) : 12);
  if (argc > 2 && !strcmp(argv[2], "fp16check")) {
    // Same fp16 graph and inputs on the NPU and on the CPU reference device;
    // per-row agreement between all three (NPU, CPU device, my float reference).
    int C = argc > 3 ? atoi(argv[3]) : 0, M = 128;
    int f16 = !(argc > 4 && !strcmp(argv[4], "int8"));
    int fold = !(argc > 5 && !strcmp(argv[5], "nofold"));
    Var a = {.name = "on NPU", .fold = fold, .mode = MODE_COPY, .fp16 = f16};
    Var b = {.name = "on CPU reference device", .fold = fold, .mode = MODE_COPY, .fp16 = f16};
    if (var_prepare(&a, L, M, C, npu) || var_prepare(&b, L, M, C, cpu)) { printf("prepare failed\n"); return 1; }
    double w, d, h;
    if (var_exec(&a, &w, &d, &h) || var_exec(&b, &w, &d, &h)) { printf("exec failed\n"); return 1; }
    FP16W = f16; PRESCALE = 0; FOLD = fold;
    printf("%s graph%s, cache=%d, M=%d: per-row cosine (lowest 6 rows by NPU vs CPU device)\n", f16 ? "fp16" : "int8",
           fold ? "" : " (scale not folded)", C, M);
    double cs_np_cpu[128];
    for (int m = 0; m < M; m++) {
      float yn[D], yc[D];
      for (int i = 0; i < D; i++) { yn[i] = (float)a.io.y[(size_t)m * D + i]; yc[i] = (float)b.io.y[(size_t)m * D + i]; }
      double c, r;
      compare("", yn, b.io.y + (size_t)m * D, D, &c, &r);
      cs_np_cpu[m] = c;
    }
    int order[128];
    for (int m = 0; m < M; m++) order[m] = m;
    for (int i = 0; i < M; i++)
      for (int j = i + 1; j < M; j++)
        if (cs_np_cpu[order[j]] < cs_np_cpu[order[i]]) { int t = order[i]; order[i] = order[j]; order[j] = t; }
    for (int k = 0; k < 6; k++) {
      int m = order[k];
      float yr[D], kn[NKV * HD], vn[NKV * HD];
      ref_row(L, &a.s, &a.io, m, yr, kn, vn);
      double c1, c2, r;
      compare("", yr, a.io.y + (size_t)m * D, D, &c1, &r);
      ref_row(L, &b.s, &b.io, m, yr, kn, vn);
      compare("", yr, b.io.y + (size_t)m * D, D, &c2, &r);
      printf("  row %3d: NPU vs CPU-device %.5f | NPU vs my ref %.5f | CPU-device vs my ref %.5f\n", m,
             cs_np_cpu[m], c1, c2);
      // stage check: the row's own K and V (graph outputs) vs the reference's
      ref_row(L, &a.s, &a.io, m, yr, kn, vn);
      for (int kv = 0; kv < NKV; kv++) {
        double ck, cv, rr;
        compare("", kn + kv * HD, a.io.k + ((size_t)kv * M + m) * HD, HD, &ck, &rr);
        compare("", vn + kv * HD, a.io.v + ((size_t)kv * M + m) * HD, HD, &cv, &rr);
        printf("           kv head %d: K cosine %.5f, V cosine %.5f\n", kv, ck, cv);
      }
    }
    double mn = 1, sum = 0;
    for (int m = 0; m < M; m++) { if (cs_np_cpu[m] < mn) mn = cs_np_cpu[m]; sum += cs_np_cpu[m]; }
    printf("  all rows NPU vs CPU-device: min %.5f, mean %.5f\n", mn, sum / M);
    return 0;
  }
  if (argc > 2 && !strcmp(argv[2], "fp16")) {
    int rounds = runs;
    struct { int M, C; } sh[3] = {{128, 0}, {128, 3072}, {1, 3072}};
    for (int k = 0; k < 3; k++) {
      Var vs[] = {
          {.name = "int8 projections", .fold = 1, .check = 1, .mode = MODE_MEM},
          {.name = "fp16 projections", .fold = 1, .check = 1, .mode = MODE_MEM, .fp16 = 1},
          {.name = "fp16 projections, RMSNorm on x/64", .fold = 1, .check = 1, .mode = MODE_MEM, .fp16 = 1, .prescale = 1},
      };
      if (run_interleaved(L, npu, sh[k].M, sh[k].C, vs, 3, rounds)) return 1;
    }
    return 0;
  }
  if (argc > 2 && !strcmp(argv[2], "overhead")) {
    int rounds = runs;
    for (int pass = 0; pass < 2; pass++) {
      int M = pass == 0 ? 128 : 1;
      Var vs[] = {
          {.name = "copy (new execution per call)", .fold = 1, .check = 1, .mode = MODE_COPY},
          {.name = "reuse + burst", .fold = 1, .check = 1, .mode = MODE_REUSE_BURST},
          {.name = "shared memory", .fold = 1, .check = 1, .mode = MODE_MEM},
          {.name = "shared memory + reuse + burst", .fold = 1, .check = 1, .mode = MODE_MEM_REUSE_BURST},
      };
      if (run_interleaved(L, npu, M, 3072, vs, 4, rounds)) return 1;
    }
    return 0;
  }
  if (argc > 2 && !strcmp(argv[2], "interleave")) {
    int rounds = runs;
    Var vs[] = {
        {.name = "as before (scale pass)", .check = 1},
        {.name = "scale folded", .fold = 1, .check = 1},
        {.name = "folded, no mask (timing only)", .fold = 1, .nomask = 1},
        {.name = "folded, no softmax (timing only)", .fold = 1, .nosm = 1},
        {.name = "folded, no mask, no softmax (timing only)", .fold = 1, .nomask = 1, .nosm = 1},
    };
    if (run_interleaved(L, npu, 128, 3072, vs, 5, rounds)) return 1;
    Var v0[] = {{.name = "cache 0, scale folded", .fold = 1, .check = 1}};
    return run_interleaved(L, npu, 128, 0, v0, 1, rounds);
  }
  if (argc > 2 && !strcmp(argv[2], "ablation")) {
    const ANeuralNetworksDevice *only[1] = {npu};
    double t;
    if (argc > 3 && !strcmp(argv[3], "timing")) {
      struct { int fold, nosm; const char *what; } tb[] = {
          {1, 0, "cache 3072, folded (full attention)"},
          {1, 1, "cache 3072, folded, no softmax (timing only)"},
      };
      for (int i = 0; i < 2; i++) {
        FOLD = tb[i].fold; NOMASK = 0; NOSOFTMAX = tb[i].nosm;
        printf("-- %s\n", tb[i].what);
        run_cfg(L, 128, 3072, only, 1, "NPU", runs, &t);
      }
      return 0;
    }
    struct { int fold, nomask, nosm; int C; const char *what; } ab[] = {
        {0, 0, 0, 0, "cache 0, as before"},
        {0, 0, 0, 3072, "cache 3072, as before"},
        {1, 0, 0, 3072, "cache 3072, scale folded into q weights"},
        {1, 1, 0, 3072, "cache 3072, folded, no mask"},
        {1, 1, 1, 3072, "cache 3072, folded, no mask, no softmax"},
        {1, 0, 0, 0, "cache 0, scale folded into q weights"},
    };
    for (int i = 0; i < 6; i++) {
      FOLD = ab[i].fold; NOMASK = ab[i].nomask; NOSOFTMAX = ab[i].nosm;
      printf("-- %s\n", ab[i].what);
      run_cfg(L, 128, ab[i].C, only, 1, "NPU", runs, &t);
    }
    return 0;
  }
  struct { int M, C; } cfg[] = {{128, 0}, {128, 1024}, {128, 3072}, {1, 3072}};
  double med[4] = {0};
  printf("== Qwen2.5-3B layer, NPU only (mtk-neuron_shim)\n");
  const ANeuralNetworksDevice *only_npu[1] = {npu};
  for (int i = 0; i < 4; i++) run_cfg(L, cfg[i].M, cfg[i].C, only_npu, 1, "NPU", runs, &med[i]);
  printf("\n== lm_head\n");
  double lm = run_lm_head(only_npu, 1, runs);

  printf("\n== Extrapolated to %d layers (+ lm_head for generation)\n", LAYERS);
  for (int i = 0; i < 3; i++)
    if (med[i] > 0)
      printf("  reading, 128-token chunks with %4d cached: %.1f ms per chunk -> %.0f tokens/s\n",
             cfg[i].C, med[i] * LAYERS, 128.0 / (med[i] * LAYERS / 1000.0));
  if (med[3] > 0 && lm > 0)
    printf("  generating with 3072 cached: %.1f ms per token -> %.1f tokens/s\n",
           med[3] * LAYERS + lm, 1000.0 / (med[3] * LAYERS + lm));
  return 0;
}
