// Shared by the layer kernels (rmsnorm_t, qkv_post, attention, swiglu_t, add):
// Qwen2.5-3B shapes and the push constants every layer pass receives.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
const int D = 2048, NH = 16, NKV = 2, HD = 128, FF = 11008, QKV = (NH + 2 * NKV) * HD;
// M tokens in this step, C tokens already cached, T = C + M valid cache
// positions, TC the cache's fixed capacity (its stride), at offset 16 like LDW.
layout(push_constant) uniform Pc { int M; int C; int T; int S; int TC; } p;
