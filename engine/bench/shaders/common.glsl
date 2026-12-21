// Y[M,N] = X[M,K] * W[N,K]^T, fp16 storage; K is a multiple of 64.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer BX { f16vec4 X[]; };
layout(std430, binding = 1) readonly buffer BW { f16vec4 W[]; };
layout(std430, binding = 2) writeonly buffer BY { float16_t Y[]; };
layout(push_constant) uniform P { int M; int N; int K; } p;
