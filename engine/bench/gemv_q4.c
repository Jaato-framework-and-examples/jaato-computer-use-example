// CPU generation kernel for one token: 4-bit weights x int8 activations.
//
// Weights: blocks of 32, one fp16 scale + 16 bytes of packed nibbles per block
// (byte i holds weight i in its low nibble and weight i+16 in its high nibble,
// offset by 8). Activations: blocks of 32, one float scale + 32 int8 values.
// The inner loop uses the ARMv8.2 SDOT instruction; rows are split across
// threads with OpenMP.
//
// Times every projection of one Qwen2.5-3B layer at one token (q, k, v, o,
// gate, up, down) and the lm_head, checks a sample of rows against a scalar
// reference, and measures plain memory read bandwidth as the ceiling.
//
// Usage: gemv_q4 [threads] [runs]
#include <arm_neon.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QK 32
typedef struct { _Float16 d; uint8_t qs[QK / 2]; } BlockQ4;  // 18 bytes / 32 weights
typedef struct { float d; int8_t qs[QK]; } BlockQ8;

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static uint32_t rng = 7;
static float frand(void) {
  rng = rng * 1664525u + 1013904223u;
  return (float)((rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

typedef struct { int rows, cols; BlockQ4 *b; } MatQ4;

static void make_mat(MatQ4 *m, int rows, int cols) {
  m->rows = rows; m->cols = cols;
  size_t nb = (size_t)rows * cols / QK;
  m->b = aligned_alloc(64, ((nb * sizeof(BlockQ4)) + 63) / 64 * 64);
  float std = 1.0f / sqrtf((float)cols);
  for (size_t i = 0; i < nb; i++) {
    m->b[i].d = (_Float16)(std * 1.7f / 7.0f);
    for (int j = 0; j < QK / 2; j++) {
      int lo = (int)lroundf(frand() * 7.0f) + 8, hi = (int)lroundf(frand() * 7.0f) + 8;
      m->b[i].qs[j] = (uint8_t)(lo | (hi << 4));
    }
  }
}

static void quantize_act(const float *x, BlockQ8 *y, int n) {
  for (int i = 0; i < n / QK; i++) {
    float amax = 0;
    for (int j = 0; j < QK; j++) amax = fmaxf(amax, fabsf(x[i * QK + j]));
    float d = amax / 127.0f, id = d ? 1.0f / d : 0;
    y[i].d = d;
    for (int j = 0; j < QK; j++) y[i].qs[j] = (int8_t)lroundf(x[i * QK + j] * id);
  }
}

static inline float dot_row(const BlockQ4 *w, const BlockQ8 *x, int nb) {
  const uint8x16_t m4 = vdupq_n_u8(0x0f);
  const int8x16_t s8 = vdupq_n_s8(8);
  float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
  int i = 0;
  for (; i + 1 < nb; i += 2) {
    const BlockQ4 *w0 = &w[i], *w1 = &w[i + 1];
    const BlockQ8 *x0 = &x[i], *x1 = &x[i + 1];
    uint8x16_t q0 = vld1q_u8(w0->qs), q1 = vld1q_u8(w1->qs);
    int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4)), s8);
    int8x16_t h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8);
    int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4)), s8);
    int8x16_t h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8);
    int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(x0->qs)), h0, vld1q_s8(x0->qs + 16));
    int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, vld1q_s8(x1->qs)), h1, vld1q_s8(x1->qs + 16));
    acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), (float)w0->d * x0->d);
    acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), (float)w1->d * x1->d);
  }
  float s = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < nb; i++) {
    int sum = 0;
    for (int j = 0; j < QK / 2; j++) {
      sum += ((w[i].qs[j] & 15) - 8) * x[i].qs[j];
      sum += ((w[i].qs[j] >> 4) - 8) * x[i].qs[j + 16];
    }
    s += sum * (float)w[i].d * x[i].d;
  }
  return s;
}

static void gemv(const MatQ4 *m, const BlockQ8 *x, float *y) {
  int nb = m->cols / QK;
#pragma omp parallel for schedule(static)
  for (int r = 0; r < m->rows; r++) y[r] = dot_row(m->b + (size_t)r * nb, x, nb);
}

static double ref_row(const MatQ4 *m, const BlockQ8 *x, int r) {
  int nb = m->cols / QK;
  double s = 0;
  for (int i = 0; i < nb; i++) {
    const BlockQ4 *w = &m->b[(size_t)r * nb + i];
    long sum = 0;
    for (int j = 0; j < QK / 2; j++) {
      sum += ((w->qs[j] & 15) - 8) * x[i].qs[j];
      sum += ((w->qs[j] >> 4) - 8) * x[i].qs[j + 16];
    }
    s += (double)sum * (double)(float)w->d * x[i].d;
  }
  return s;
}

static double bytes_of(const MatQ4 *m) { return (double)m->rows * m->cols / QK * sizeof(BlockQ4); }

// time gemv over a list of matrices (as one step), return median ms
static double time_set(MatQ4 *const *ms, int nm, const BlockQ8 *const *xs, float *y, int runs) {
  double t[256];
  if (runs > 256) runs = 256;
  for (int it = 0; it < runs + 3; it++) {
    double s = now_ms();
    for (int i = 0; i < nm; i++) gemv(ms[i], xs[i], y);
    double e = now_ms() - s;
    if (it >= 3) t[it - 3] = e;
  }
  qsort(t, runs, sizeof(double), cmp_d);
  return t[runs / 2];
}

static double read_bw(size_t bytes, int runs) {
  uint64_t *buf = aligned_alloc(64, bytes);
  memset(buf, 1, bytes);
  size_t n = bytes / sizeof(uint64_t);
  double best = 0;
  volatile uint64_t sink = 0;
  for (int it = 0; it < runs; it++) {
    double s = now_ms();
    uint64_t total = 0;
#pragma omp parallel for reduction(+ : total) schedule(static)
    for (size_t i = 0; i < n; i += 8) {
      uint64x2_t a = vld1q_u64(buf + i), b = vld1q_u64(buf + i + 2), c = vld1q_u64(buf + i + 4),
                 d = vld1q_u64(buf + i + 6);
      uint64x2_t sum = vaddq_u64(vaddq_u64(a, b), vaddq_u64(c, d));
      total += vgetq_lane_u64(sum, 0) + vgetq_lane_u64(sum, 1);
    }
    double e = now_ms() - s;
    sink += total;
    double gbs = bytes / (e * 1e6);
    if (gbs > best) best = gbs;
  }
  free(buf);
  return best;
}

int main(int argc, char **argv) {
  int threads = argc > 1 ? atoi(argv[1]) : 8, runs = argc > 2 ? atoi(argv[2]) : 30;
  omp_set_num_threads(threads);
  const int D = 2048, KV = 256, FF = 11008, VOCAB = 151936, LAYERS = 36;
  MatQ4 q, k, v, o, g, u, d, lm;
  make_mat(&q, D, D); make_mat(&k, KV, D); make_mat(&v, KV, D); make_mat(&o, D, D);
  make_mat(&g, FF, D); make_mat(&u, FF, D); make_mat(&d, D, FF); make_mat(&lm, VOCAB, D);
  float *xd = malloc(sizeof(float) * FF), *xf = malloc(sizeof(float) * FF);
  for (int i = 0; i < FF; i++) { xd[i] = frand(); xf[i] = frand(); }
  BlockQ8 *x2048 = malloc(sizeof(BlockQ8) * D / QK), *x11008 = malloc(sizeof(BlockQ8) * FF / QK);
  quantize_act(xd, x2048, D);
  quantize_act(xf, x11008, FF);
  float *y = malloc(sizeof(float) * VOCAB);

  // correctness: sample rows of each matrix vs scalar reference
  MatQ4 *all[8] = {&q, &k, &v, &o, &g, &u, &d, &lm};
  const BlockQ8 *xin[8] = {x2048, x2048, x2048, x2048, x2048, x2048, x11008, x2048};
  double worst = 0;
  for (int i = 0; i < 8; i++) {
    gemv(all[i], xin[i], y);
    for (int s = 0; s < 32; s++) {
      int r = (int)((s * 2654435761u) % (uint32_t)all[i]->rows);
      double ref = ref_row(all[i], xin[i], r), err = fabs(ref - y[r]) / (fabs(ref) + 1e-6);
      if (err > worst) worst = err;
    }
  }
  printf("threads=%d | check vs scalar reference: worst relative error %.2e %s\n", threads, worst,
         worst < 1e-4 ? "(OK)" : "(MISMATCH)");

  double bw = read_bw((size_t)1 << 30, 5);
  printf("memory read bandwidth (1 GiB, %d threads): %.1f GB/s\n", threads, bw);

  double layer_bytes = 0;
  for (int i = 0; i < 7; i++) layer_bytes += bytes_of(all[i]);
  double tl = time_set(all, 7, xin, y, runs);
  MatQ4 *lmset[1] = {&lm};
  const BlockQ8 *lmx[1] = {x2048};
  double tlm = time_set(lmset, 1, lmx, y, runs / 3 + 3);
  printf("one layer's projections (q,k,v,o,gate,up,down; %.1f MB of 4-bit weights): %.3f ms -> %.1f GB/s\n",
         layer_bytes / 1e6, tl, layer_bytes / (tl * 1e6));
  printf("lm_head (%.1f MB): %.3f ms -> %.1f GB/s\n", bytes_of(&lm) / 1e6, tlm, bytes_of(&lm) / (tlm * 1e6));
  double tok = tl * LAYERS + tlm;
  printf("projections for one token, %d layers + lm_head: %.1f ms -> %.1f tokens/s (attention not included)\n",
         LAYERS, tok, 1000.0 / tok);
  return 0;
}
