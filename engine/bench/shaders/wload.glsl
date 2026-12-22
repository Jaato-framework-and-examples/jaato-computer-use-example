// Weights of a matrix kernel, binding 1, read 4 neighbouring outputs (n) of one
// input (k) at a time. Default: fp16, Wkn[K][N] as f16vec4. With -DWQ8: 8-bit,
// one uint of 4 signed bytes per (k, 4 n), and one fp16 scale per 32 inputs and
// output at binding 3 (Sc[K/32][N/4], same row stride as Wq); a kernel loads
// the scales once per 32-input block (BK must be 32) and WLOAD converts to fp16.
// 8-bit weights are not batched (z = 0).
#ifdef WQ8
layout(std430, binding = 1) readonly buffer BW { uint Wq[]; };
layout(std430, binding = 3) readonly buffer BS { f16vec4 Sc[]; };
#define WSCALES(sc, kb, wrow) [[unroll]] for (int j = 0; j < TN / 4; j++) sc[j] = Sc[(kb) / 32 * LDW4 + (wrow) + j]
#define WLOAD(i, s) (f16vec4((ivec4(int(Wq[i])) << ivec4(24, 16, 8, 0)) >> 24) * (s))
#else
layout(std430, binding = 1) readonly buffer BW { f16vec4 W[]; };
#define WSCALES(sc, kb, wrow)
#define WLOAD(i, s) W[i]
#endif
