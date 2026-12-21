// Y[M,N] = X[M,K] * W[N,K]^T, fp16 storage; K is a multiple of 64.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(std430, binding = 0) readonly buffer BX { f16vec4 X[]; };
layout(std430, binding = 1) readonly buffer BW { f16vec4 W[]; };
#ifdef OUT_F32
layout(std430, binding = 2) writeonly buffer BY { float Y[]; };  // fp32 output (attention scores)
#define YOUT(v) (v)
#else
layout(std430, binding = 2) writeonly buffer BY { float16_t Y[]; };
#define YOUT(v) float16_t(v)
#endif
// LDW: elements between W rows (k); BSW: elements between W batches (z). Usually
// N and K*N; attention passes the KV cache's fixed capacity instead, so earlier
// positions keep their addresses as the cache grows. S is split-K's part count.
layout(push_constant) uniform P { int M; int N; int K; int S; int LDW; int BSW; } p;
