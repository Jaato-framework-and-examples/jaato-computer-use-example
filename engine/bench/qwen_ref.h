// Qwen2.5-3B layer: shapes, random test weights and a float reference, shared by
// layer_nnapi.c (NPU) and layer_vk.c (GPU) so both are checked the same way.
//
// Weights are random (timing does not depend on values), generated as int8 with
// one scale per matrix (QW). fp16 engines use the dequantized values, and the
// reference with FP16W = 1 then computes the exact float layer; with FP16W = 0 it
// simulates NNAPI's static int8 quantization points.
#ifndef QWEN_REF_H
#define QWEN_REF_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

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
static int FP16W = 0;  // 1: fp16 projections (the reference skips int8 quantize/dequantize)
// Cached-key magnitude. Large enough that attention is peaked (not near-uniform),
// so a wrong 1/sqrt(d) scale changes the output and the check catches it.
static float KMAG = 8.0f;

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

static Layer *make_layer(void) {
  Layer *L = calloc(1, sizeof(Layer));
  make_qw(&L->wq, NH * HD, D, 1); make_qw(&L->wk, NKV * HD, D, 1); make_qw(&L->wv, NKV * HD, D, 1);
  make_qw(&L->wo, D, NH * HD, 0);
  make_qw(&L->wg, FF, D, 0); make_qw(&L->wu, FF, D, 0); make_qw(&L->wd, D, FF, 0);
  for (int i = 0; i < D; i++) { L->g1[i] = (h16)(1.0f + 0.1f * frand()); L->g2[i] = (h16)(1.0f + 0.1f * frand()); }
  return L;
}

typedef struct {
  int M, C;           // tokens in this step, cache length (graph input)
  h16 *mask;          // [8M, C+M]
  // graph io indices
  uint32_t in_x, in_cos, in_sin, in_pk, in_pv, in_mask, out_y, out_k, out_v;
} Shape;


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

#endif
