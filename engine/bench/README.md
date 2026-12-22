# On-device engine benchmarks (Galaxy Tab S10 Ultra, MediaTek Dimensity 9300+)

Evidence for running the computer-use agent's model **on the tablet itself**,
with a custom engine: what the NPU can be used for, how fast it is, whether its
number formats keep the model intact, and whether the whole model fits. Everything
here was measured on a Samsung Galaxy Tab S10 Ultra (SM-X926B, MT6989, Android 17,
16 GB RAM) over adb, or simulated on a Linux host with the real model weights.

Target model: **Qwen2.5-3B-Instruct** (36 layers, hidden 2048, 16 query / 2 KV
heads of 128, MLP 11008, vocabulary 151936).

## Status

**The NPU cannot hold the whole model**, and reloading layers costs too much to
work around that. **The GPU can** (sections 8-11): it reads a 3200-token prompt
through all 36 layers in about 20 s and generates 7.5-8 tokens/s from the same
fp16 weights (projections only). One 8-bit copy of the weights (3.28 GB)
serves both at the same prompt speed and 11.6 tokens/s (section 12), and
with the real weights it matches the float model: KL 0.0004, top-1 99.0%,
perplexity unchanged (section 13), and it generates text on the tablet at about
10 tokens/s with the same tokens as the float model (section 14).
See [Where this leaves the design](#where-this-leaves-the-design).

## Contents

| File | What it is |
|---|---|
| `nnapi_probe.c` | Lists the NNAPI devices a native binary can use; times one FULLY_CONNECTED (2048 -> 11008) on each, int8 and fp16, checked against a CPU reference |
| `layer_nnapi.c` | One whole Qwen2.5-3B layer as a single NNAPI graph, with modes for every experiment below (`ablation`, `interleave`, `overhead`, `fp16`, `fp16check`, `pipeline`, `swaptest`) |
| `attn_nnapi.c` | Attention alone (128 queries over 3200 keys), in variants that isolate each step |
| `layer_vk.c`, `shaders/` | Qwen2.5-3B on the GPU (Vulkan, fp16): one layer timed per pass and checked against the same reference as `layer_nnapi.c`; or all 36 layers over a whole prompt (`model` mode); or one generated token's weight reads in fp16, q8 or q4 (`decode` mode); `q8` makes the layer and model modes read 8-bit projection weights; `real` runs the real weights over a text and writes its logits; `gen` generates text greedily from a prompt |
| `engine.h` | The engine as a library (`-DENGINE_LIB`: load once, generate from token ids with a per-token callback), used by `layer_vk gen` and the app (`../app/`) |
| `qwen_ref.h`, `vk_util.h` | Shared by the above: test weights and float reference layer; Vulkan setup |
| `vk_probe.c`, `shaders/` | GPU (Mali-G720) through Vulkan compute: peak fp16 arithmetic, peak read bandwidth, and fp16 matrix-multiply kernels at the same shape as `nnapi_probe.c` |
| `gemv_q4.c` | CPU generation kernel: 4-bit weights x int8 activations with ARM `sdot`, OpenMP; plus a memory-bandwidth test |
| `q_eval.py` | Runs the **real** Qwen2.5-3B weights through a numpy model one layer at a time, simulating each quantization scheme where the engine would quantize, and compares predictions with the float model; also compares logits computed on the tablet (`ENGINE_LOGITS`) |
| `export_q8.py` | Writes the real weights in the GPU engine's 8-bit format, plus one text's token embeddings, for `layer_vk real` |
| `gen_check.py`, `prompts/` | Token ids of a prompt for `layer_vk gen`, and a check of the generated tokens against the float model; two test prompts (an agent step on a made-up Settings screen, and a chat question) |
| `build.sh` | Cross-compiles the benchmarks and the shaders (`ANDROID_NDK=... ./build.sh`; needs `xxd`) |
| `results/` | Raw output of every run quoted below |

The sources are the final versions; some early result files came from earlier
versions of the same programs (noted where it matters).

## Running

```bash
ANDROID_NDK=/path/to/ndk ./build.sh
adb push layer_nnapi /data/local/tmp/
adb shell /data/local/tmp/layer_nnapi 30 fp16        # e.g. int8 vs fp16, interleaved
```

`layer_nnapi [runs] [mode ...]`: no mode runs the basic layer timings; the
modes are listed in `main()`.

`q_eval.py` needs the model's safetensors files (about 6 GB) and a venv with
`numpy` and `tokenizers<1` (1.0.0 is a pre-release with a different API):

```bash
python3 -m venv qvenv && qvenv/bin/pip install numpy 'tokenizers<1'
SCHEMES=S0,S7 qvenv/bin/python -I q_eval.py WEIGHTS_DIR tokenizer.json calib.txt eval1.txt [eval2.txt]
```

It streams one layer at a time (about 400 MB resident), because the host it was
developed on had only about 2 GB free.

## Findings

### 1. The NPU is reachable only through NNAPI

- No direct access: `/dev/apusys`, `/dev/apuext`, `/dev/apusys_apummu` and
  `/dev/apusys_sapu` all refuse `open` from adb's `shell` context, even
  `/dev/apuext`, whose Unix permissions allow reading, so SELinux blocks it.
  Apps run in a stricter context. Bare-metal NPU code would need root.
- NNAPI exposes `mtk-mdla_shim`, `mtk-neuron_shim` and `mtk-dsp_shim`
  (feature level 8) to a plain native binary (`results/run1.txt`). MediaTek's
  Neuron Runtime API is reserved for vendor-partition software, by MediaTek's
  own documentation.

### 2. Single matrix multiply (`results/run1.txt`, `run2.txt`)

FULLY_CONNECTED 2048 -> 11008, results exact against a CPU reference:

| | NPU (`mtk-neuron_shim`) | CPU (`nnapi-reference`) |
|---|---|---|
| int8, 128 rows | 2.41 ms (2.4 TOPS) | 27.6 ms |
| int8, 1024 rows | 14.1 ms (3.3 TOPS) | - |
| int8, 1 row | 1.03 ms | 1.62 ms |
| fp16, 128 rows | 5.19 ms (1.1 TFLOPS) | 151 ms |

The DSP device does not accept the operation.

### 3. A whole layer on the NPU (`results/run_layer.txt`, `run_interleave.txt`)

All 63-65 operations run on the NPU and match a float reference. Reading
(128 tokens): about 12-13 ms per layer with nothing cached, 23-27 ms with
3072 cached. Attention over the cache accounts for the difference:

- attention alone (`results/run_attn2.txt`, `run_timing_attn.txt`): two
  matmuls about 4 ms (hardware time), softmax about 3, mask about 2.4, the
  1/sqrt(d) pass about 0.5 (removed by folding it into the q weights);
- 8-bit QK^T, pre-transposed K and per-head FULLY_CONNECTED forms gave no gain.

Run-to-run variation is several ms (about 10% even interleaved, with no
throttling), so only interleaved measurements (`interleave` mode: every
variant in turn, 30 rounds) are trusted. An earlier non-interleaved result
("softmax costs 7.3 ms inside the layer") did not reproduce and was withdrawn.

### 4. Per-call overhead (`results/run_overhead.txt`)

Creating an execution per call and passing ordinary memory costs 5.9 ms per
reading call and 1.7 ms per generation call outside the driver. Shared memory
(`ANeuralNetworksMemory`) or a reusable execution plus burst each cut it to
about 1.3-1.5 ms (0.4-0.5 ms for generation). Shared memory is the form the
engine needs anyway (the KV cache lives there; layers chain without copies).

### 5. Generation belongs on the CPU (`results/run_gemv.txt`)

The 4-bit CPU kernel (8 threads) reads weights at 38 GB/s, against 44.6 GB/s for
plain memory reads. One token's projections for all 36 layers plus lm_head take
45 ms, about **22 tokens/s** (attention excluded). The NPU managed about
6 tokens/s for generation (3.7 ms per layer plus lm_head).

### 6. NNAPI's int8 destroys the model; fp16 is lossless with one fix (`results/run_qeval.txt`, `run_qeval_fp16.txt`)

Real weights, 512-token texts, against the float model (KL divergence, top-1
agreement, perplexity; agent step = system prompt plus a screen's element list):

| Scheme | Agent step | README text |
|---|---|---|
| float reference | ppl 3.18 | ppl 34.88 |
| int8 weights per channel, float activations | KL 0.002, 97.5% | KL 0.003, 96.7% |
| **NNAPI int8** (static per-tensor activations) | **KL 0.65, 74.4%, ppl 5.42** | **KL 1.43, 46.1%, ppl 161.7** |
| int8 via 1x1 conv (per-channel weights) | KL 0.65, 75.2% | KL 1.27, 49.2% |
| CPU 4-bit/32 + int8/32 | KL 0.10, 90.2%, ppl 3.24 | KL 0.19, 72.3%, ppl 42.1 |
| fp16, RMSNorm as x*x | KL 10.0, 6.4%, ppl 60674 | KL 4.4, 23.0% |
| **fp16, RMSNorm on x/64** | **KL 0.001, 99.0%, ppl 3.19** | **KL 0.0013, 98.2%, ppl 34.88** |

- Activations, not weights, are the problem: projection inputs reach
  **+-5431** (layer 2's `down_proj`), which one static int8 scale per tensor
  cannot cover while resolving the +-1 values everything else is made of.
- The residual stream reaches **+-3144**, so `x*x` overflows fp16 (max 65504)
  in RMSNorm. Normalising `x/64` (mathematically identical) fixes it completely.

fp16 on the NPU is only 3-11% slower than int8 for reading a layer
(`results/run_fp16_speed.txt`): attention and the other fp16 steps already
dominate the layer.

A graph bug found on the way, now fixed: the fp16 path applied the folded
1/sqrt(d) scale twice. The NPU agreed exactly with Android's CPU reference
device throughout (`results/run_fp16check*.txt`), which isolated it to my graph.
The correctness check now uses peaked attention: with random keys over a long
cache, attention is near-uniform and a wrong scale went unnoticed.

### 7. The whole model does not fit on the NPU (`results/run_pipeline_cold.txt`, `run_swaptest.txt`, `run_cache_ptr.txt`)

- Each compiled fp16 layer gets its own NPU-side copy of its 154 MB of weights,
  mapped into the NPU's address space. Compiling **fails at layer 15**, with
  several GB of RAM still free:

  ```
  E apusys : memMapDeviceVa: map mem(196/0) fail(Out of memory)
  E apusys : memAlloc: map device va fail(154169344/4096/0/0x0)
  E neuron : ERROR: APUSys failed to allocate main static buffer!
  ```

  So about **14 fp16 layers (about 2.2 GB of weights) fit at once**. The limit
  is held by the shared NNAPI service process, so it is most likely
  device-wide (an inference, not measured). Each resident layer also costs
  about 400-500 MB of system RAM; Android's low-memory killer closed
  background apps during these runs.
- **Freeing compiled layers returns that space**: layers 13-24 loaded after
  layers 1-12 were freed, in the same process.
- **Loading a layer costs about 0.85 s at best**: 2.2-2.6 s cold, 0.83-0.88 s
  on later runs. NNAPI's compilation cache never loads: every attempt logs
  `prepareModelFromCache failed`, with weights attached by shared memory or by
  pointer alike. With shared memory, MediaTek's serializer also logs
  `ModelSerializer_FL8: invalid size: 0`; with pointers, the driver gives no
  reason at all.

Swapping at least 22 layers per agent step at about 0.85 s each is about 19 s
of loading per step, as much as reading the prompt itself.

### 8. The GPU matches the NPU's fp16 speed, through Vulkan compute (`results/run_vk_probe.txt`)

- **OpenCL cannot be used from adb.** `/vendor/lib64/libOpenCL.so` finds no
  platform (error -1001): its driver, the Mali library
  `/vendor/lib64/egl/mt6989/libGLES_mali.so`, fails to load in the default
  linker namespace (`library "android.hardware.graphics.common-V4-ndk.so" not
  found`; the system has only V7). Whether an app can use OpenCL is
  unmeasured. OpenCL is optional on Android anyway.
- **Vulkan compute works**, and it is Android's official GPU API: Mali-G720
  Immortalis MC12, Vulkan 1.3, fp16 arithmetic and storage, subgroups of 16,
  8-bit dot products (`VK_KHR_shader_integer_dot_product`), no matrix
  hardware exposed to shaders (no `VK_KHR_cooperative_matrix`).

FP16, 2048 -> 11008, every result checked against a double-precision reference:

| Kernel | 128 rows | Rate |
|---|---|---|
| peak fp16 arithmetic (no memory) | - | 1600-2450 GFLOPS (varies run to run) |
| peak read bandwidth (ideal access) | - | 30-55 GB/s (varies run to run) |
| first kernels (row-major or transposed weights) | 134-420 ms | 14-43 GFLOPS |
| outer product, tile arrays left to the compiler | 93 ms | 62 GFLOPS |
| same, loops `[[unroll]]`ed | 26 ms | 220 GFLOPS |
| **same, launch order m-fastest, 8x4 or 4x8 tile** | **4.3-4.7 ms** | **1240-1340 GFLOPS** |
| NPU (NNAPI), fp16, for comparison | 5.19 ms | 1090 GFLOPS |
| 1 row, transposed weights | 1.4-1.8 ms | reads at 25-32 GB/s |

Two causes found, each by measurement:

- **The shader compiler handles small tile arrays badly.** The same 4x4
  kernel written with named variables instead of arrays ran 3.4x faster
  (62 -> 210-220 GFLOPS); forcing the array loops to unroll (`[[unroll]]`,
  `GL_EXT_control_flow_attributes`) gives the same speed while keeping
  general tile sizes. With its inputs loaded once per 32 steps (timing only,
  wrong results) the loop runs at peak (2470-2690 GFLOPS), so what remained
  was memory.
- **Launch order decides whether weights stay in cache.** By default
  neighbouring threads take neighbouring outputs of one token block, so each
  of the 32 token blocks streams all 45 MB of weights again: 32 x 45 MB in
  27 ms is 53 GB/s, the peak read bandwidth. Making the token block the
  fastest-varying index (`-DM_FAST`) keeps each weight block in cache while
  all 128 tokens use it: 12.6-26 ms -> 4.3-4.7 ms.

The GPU clock was at its maximum (1.3 GHz, sampled from
`/sys/kernel/gpu/gpu_clock`) throughout the slow kernels, so the clock was
not the cause. The shared-memory kernels (`gemm_sh.comp`) were measured
before either fix (60-65 GFLOPS) and have not been retested with them.

**The whole model fits in GPU memory** (`results/run_vk_capacity.txt`,
`vk_probe 5 capacity 1500`): all 36 layers' projections plus the tied
embedding / lm_head, 6.17 GB of fp16 weights, allocated and written in 1.6 s;
MemAvailable fell from 8838 to 3241 MB, with no allocation failure. Vulkan
reports one 15.4 GB device-local heap (the system RAM). Android's low-memory
killer closed 39 cached background apps along the way (logged by lmkd as
`Reclaim`; two were checked and had ended), as it did during the NPU runs.

Through every one of those matrices, 128 tokens (all results correct):

| Projection (inputs -> outputs) | Time | Rate |
|---|---|---|
| q, o (2048 -> 2048) | 3.9-4.5 ms | 240-275 GFLOPS |
| k, v (2048 -> 256) | 1.1 ms | 120 GFLOPS |
| gate, up (2048 -> 11008) | 5.0-5.2 ms | 1110-1150 GFLOPS |
| down (11008 -> 2048) | 20 ms | 290 GFLOPS |
| one layer, all 7 | 49 ms mean (36-58 over the 36 layers) | |
| lm_head (2048 -> 151936, 8 parts) | 106 ms | |

The kernel tuned on the gate/up shape was slow on the others, whose output
count is small. **Split-K fixes them** (`results/run_vk_shapes.txt`,
`vk_probe 10 shapes`): S groups of threads each sum 1/S of the inputs into
fp32 partials (`gemm_splitk.comp`), and a second pass adds them
(`reduce_splitk.comp`):

| Projection | 8x4 tile | Best | Variant |
|---|---|---|---|
| q, o (2048 -> 2048) | 5.48 ms | **1.52 ms** | split-K, S=4 |
| k, v (2048 -> 256) | 1.57 ms | **0.55 ms** | split-K, S=8 |
| gate, up (2048 -> 11008) | 6.27 ms | 6.16 ms | split-K, S=4 (no real gain) |
| down (11008 -> 2048) | 25.9 ms | **5.90 ms** | split-K, S=8 |
| **one layer, all 7** | 49 ms (capacity run) | **about 22 ms** | |

The thread count explains part of it, not all: at the same 16,384 threads,
down took 29.5 ms with a smaller 4x4 tile but 17.5 ms with split-K S=2. More
threads help only when each keeps its larger tile; split-K adds threads
without shrinking the tile. Times vary between runs (gate/up: 4.3-5.2 ms in
the probe runs, 6.2-6.3 ms here).

For generation the GPU is no better than the CPU: fp16 weights at the
bandwidth limit take about 4.9 ms per layer, where the CPU's 4-bit kernel
reads four times fewer bytes.

### 9. A whole layer on the GPU: 21-25 ms empty, 29.5-30 ms with 3072 cached (`results/run_layer_vk*.txt`)

`layer_vk 10 0 3072` runs one layer as 18 passes and checks it against the
float reference shared with `layer_nnapi.c` (`qwen_ref.h`):

1. RMSNorm (sums in fp32, so the NPU's x/64 rescaling is not needed);
2. fused q/k/v projection (split-K) and its reduction;
3. bias + rotary, appending the new K/V to the cache;
4. attention as matrix multiplies, batched over the two KV heads (each with
   its 8 query heads, 1024 query rows): scores Q.K^T in fp32; causal softmax
   in two passes (row max and sum, then a tiled normalise-and-transpose);
   scores.V (split-K); reduction written in the o projection's layout;
5. o projection (split-K) and its reduction;
6. residual + RMSNorm;
7. gate and up projections, SwiGLU, down projection (split-K) and its
   reduction, residual.

| 128 tokens | GPU layer | attention | gate + up | down | NPU layer (fp16) |
|---|---|---|---|---|---|
| empty cache | **21.3-25.0 ms** | 0.6-0.8 ms | 11.6-13.0 ms | 5.0 ms | 16.9 ms |
| 3072 cached | **29.5-30.0 ms** | 8.9 ms | 12-13 ms | 5.0 ms | 25.7 ms |

Checks: cosine 1.00000 (empty cache) and >= 0.99999 (3072 cached) on every
checked row, relative error up to 0.15% and 0.35%; new K/V rows cosine
1.00000. Layer times vary by about 15% between runs of the same build.

How attention got there, at 3072 cached (each step measured):

| Version | Attention | Layer | Result file |
|---|---|---|---|
| one workgroup per token and query head, re-reading the cache | 87.5 ms | 115 ms | `run_layer_vk.txt` |
| matrix multiplies, one-pass softmax with transposed output | 17.6-18.0 ms (softmax 11.2-11.7) | 39.5-41.3 ms | `run_layer_vk_mm.txt` |
| one-pass softmax with row-major output | 62.4 ms (softmax 1.5, scores.V 57.5) | 84.9 ms | (not kept) |
| **two-pass softmax, tiled transpose** | **8.9 ms** (softmax 3.3) | **29.5-30.0 ms** | `run_layer_vk_softmax.txt` |

- The one-pass softmax's transposed writes cost 9.4-9.7 ms on their own; its
  reads 0.9-1.2 ms; the same softmax writing row-major 1.9-2.0 ms
  (`layer_vk ... softmax-diag`).
- Writing row-major moved the cost into the scores.V multiply reading it
  (57.5 ms, against 3.0 ms reading the transposed layout). Why is not
  measured. The two-pass version keeps the multiply's fast layout and does
  the transpose through shared memory, so reads and writes both touch
  neighbouring addresses.
- Relative error rose from 0.21% (first kernel) to 0.35% when attention became
  matrix multiplies, consistent with the probabilities being stored in fp16.

Gate/up: fused into one 2048 -> 22016 projection they took 14.3-14.7 ms,
separately 11.6-13.0 ms (5.6-6.8 ms each, at or above the 4.3-6.3 ms seen in
`vk_probe`). Fusing was not the main cost; they are kept separate.

Refactor: the reference moved from `layer_nnapi.c` to `qwen_ref.h`; the NPU
layer's fp16 check (`layer_nnapi 3 fp16check 3072`) printed identical results
before and after.

### 10. All 36 layers on the GPU: a 3200-token prompt in 20 s, no throttling (`results/run_model_vk.txt`)

`layer_vk model 25 3`: 36 layers, each with its own copy of the weights
(5.55 GB, loaded in 5.3 s) and its own KV cache, reading a 3200-token prompt
in 25 chunks of 128, three times back to back. The KV cache has a fixed
capacity (its stride), so earlier positions keep their addresses as it fills;
the single-layer check now runs with capacity > length and still passes
(cosine 1.00000 / 0.99999, relative error 0.15% / 0.35%).

| | read 1 | read 2 | read 3 |
|---|---|---|---|
| 3200 tokens, GPU time | 19.89 s | 19.57 s | 20.25 s |
| tokens/s | 161 | 164 | 158 |

- Per layer (median within a chunk): 19-21 ms with an empty cache, rising to
  25-27 ms at 3072 cached; a chunk takes 0.67-0.96 s.
- **No throttling in about 60 s of continuous load**: the GPU clock stayed at
  1.3 GHz (`/sys/kernel/gpu/gpu_clock`); the SoC ("AP", `dumpsys
  thermalservice`) went from 25.9 to 41.9 C, the skin from 26.1 to 32.0 C;
  thermal status 0 throughout; read 3 was as fast as read 1.
- MemAvailable 8957 -> 3457 MB after loading, 3228 MB at the end; lmkd logged
  no Reclaim or Kill this time (the cached apps were probably already closed
  by the earlier runs).
- The final hidden state had no non-finite values after 36 layers.
- Not included: the lm_head for the last token (one 2048 -> 151936 multiply
  for one row), and generation.

### 11. Generating on the GPU: 7.5-8 tokens/s in fp16, 11.6 in q8, 14.9 in q4 (`results/run_decode_vk.txt`)

`layer_vk decode fp16|q8|q4` times what a generated token must read: every
projection of the 36 layers plus the lm_head (2048 -> 151936), one token
(M = 1), all in one submission with barriers, as generation would run.
Attention over the cache, RMSNorm, rotary and SwiGLU are not included (about
110 MB of cache reads per token at 3072 cached, against gigabytes of weights).
The kernel (`gemv_kn.comp`) reads the prompt path's fp16 weights as they are
(Wkn[K][N]), so fp16 needs no second copy; `gemv_q.comp` reads weights
quantised from them, one fp16 scale per 32 inputs and output, symmetric.
Every shape matched a CPU dot product on the same weights (error <= 0.002).

| Weights | Read per token | One token (GPU, median) | Read at | Tokens/s | MemAvailable after loading |
|---|---|---|---|---|---|
| fp16 | 6.17 GB | 124-133 ms | 46-50 GB/s | **7.5-8.1** | 2.3-2.5 GB |
| q8 | 3.28 GB | 86 ms | 38 GB/s | **11.6** | 4.3-4.6 GB |
| q4 | 1.74 GB | 67 ms | 26 GB/s | **14.9** | 5.8-6.0 GB |
| CPU 4-bit, int8 activations (section 5) | 1.8 GB | 45 ms | 38 GB/s | 22 | (own copy) |

Best workgroup per format (threads along outputs x slices of the inputs):
64x4 for fp16, 32x8 for q8 and q4; the worst choice costs up to 1.8x.

- **fp16 is at the memory limit**: 46-50 GB/s against 52 GB/s peak read
  (section 8). Nothing but fewer bytes makes it faster.
- **q8 and q4 are not**: q4 reads at 26 GB/s, half the limit. I don't have
  evidence yet of why (unpacking cost, or too few loads in flight); the CPU's
  4-bit kernel reaches 38 GB/s on the same bytes.
- Shapes timed alone are slower than inside the token (e.g. fp16 up 1.5-2.1 ms
  alone): one dispatch per submission leaves the GPU idle between runs, and
  its clock was 260 MHz when read right after. The one-token figures are the
  ones that count.
- **Memory decides more than speed.** fp16 for the prompt plus a separate
  4-bit copy for the CPU needs about 8 GB and leaves about 0.5 GB, so one
  weight format must serve both. Real-weight accuracy (section 6): int8
  weights per channel with float activations, KL 0.002 (near-lossless);
  4-bit/32 with int8 activations, KL 0.10. The GPU's q4 keeps fp16
  activations; its own accuracy is not measured.
- Not measured: reading the prompt from q8 or q4 weights (the matrix multiply
  must unpack them), and a whole generation step with attention.

### 12. The prompt read from 8-bit weights: as fast as fp16, half the memory (`results/run_q8_prompt_vk.txt`)

`layer_vk ... q8` makes the five projections of every layer read 8-bit weights
(the same `quantise()` format as `decode q8`, one fp16 scale per 32 inputs and
output), converted to fp16 as the matrix kernels load them (`shaders/wload.glsl`,
`-DWQ8` builds of `gemm_reg.comp` and `gemm_splitk.comp`; scales loaded once
per 32-input block). Attention's matrix passes still read the fp16 KV cache.

| | fp16 weights | 8-bit weights |
|---|---|---|
| one layer, cache 3072 (median of 10) | 25.2 ms | 24.1 ms |
| one layer, empty cache | 18.0 ms (17.3-21.2) | 21.1 ms (17.2-24.2) |
| one layer vs float reference, worst of 6 rows at 3072 | cosine 0.99999 | cosine 0.99996, relative error 0.0087 |
| 36 layers, 3200-token prompt | 18.43 / 19.04 s (168-174 tok/s) | 18.56 / 18.92 / 19.10 s (168-172 tok/s) |
| projection weights for 36 layers | 5.55 GB | 2.95 GB |
| MemAvailable used by loading | 5.07 GB | 2.69 GB |

- The prompt matrix multiplies are limited by arithmetic, and converting the
  weights did not slow them down measurably: the differences are within the
  run-to-run spread.
- The 8-bit run went first (3 reads, then 2 fp16 reads); AP temperature
  29.4 -> 47.2 -> 48.9 C, thermal status 0 throughout.
- The test weights are int8 with one scale per matrix, so this check shows the
  kernels are right, not the quantisation error on the real model. On real
  weights, int8 per channel (coarser than per 32 inputs) measured KL 0.002,
  top-1 97.5% (section 6).

**So one 8-bit copy (3.28 GB with the lm_head) serves both paths**: about 170
tokens/s reading the prompt and 11.6 tokens/s generating (section 11, weight
reads only), leaving about 2 GB more memory than fp16.

### 13. The real model on the tablet matches the float model (`results/run_qeval_q8.txt`, `run_real_vk.txt`, `run_qeval_engine.txt`)

`export_q8.py` writes the real Qwen2.5-3B weights in the engine's 8-bit format
(3.28 GB, pushed over adb at 7.6 MB/s), plus the token embeddings of the agent
step text's last 512 tokens (the text `q_eval.py` evaluates). `layer_vk real`
reads them in 4 chunks of 128 through the 36 layers, then the final RMSNorm
and the 8-bit lm_head for every token, and writes the logits; `q_eval.py`
compares them with its float model on the PC.

| Agent step, 512 tokens, against the float model | Mean KL | Top-1 agreement | Perplexity |
|---|---|---|---|
| float reference | | | 3.18 |
| S8, the engine's format simulated in numpy | 0.0004 | 99.4% | 3.18 |
| **the tablet's GPU engine, real run** | **0.0004** | **99.0%** | **3.18** |
| (for comparison, section 6) fp16 on the NPU, RMSNorm on x/64 | 0.0010 | 99.0% | 3.19 |
| (for comparison, section 6) CPU 4-bit/32 + int8 activations | 0.10 | 90.2% | 3.24 |

On the README text, S8 measured KL 0.0006, 98.2%, perplexity 34.82 against
34.88.

- **The engine computes the real model correctly**: layout, biases, rotary,
  the KV cache across chunks, the large activations (the residual reaches
  3128) and the tied lm_head all hold. The engine's top-1 prediction equals
  the text's next token at 76.5% of positions.
- 512 tokens took 3.17 s of GPU time with the lm_head for every token
  (36 layers 668-798 ms per chunk, lm_head 83-94 ms); the weights loaded in
  1.5 s from the page cache (the files had just been pushed); MemAvailable
  8396 -> 5834 MB.
- No non-finite logit. Not tested: a tokenizer and embedding table on the
  tablet (the embeddings came from the PC), and generation with real weights.

### 14. Generating text on the tablet: about 10 tokens/s, same tokens as the float model (`results/run_gen_vk.txt`)

`layer_vk gen` takes a prompt as token ids (`gen_check.py encode`; the
prompt files carry Qwen's chat template), reads it in 128-token chunks, then
generates greedily, one submission per token: per layer RMSNorm, q/k/v,
bias + rotary + cache append, attention over the cache
(`shaders/attn_decode.comp`, one workgroup per query head), o, residual +
RMSNorm, gate, up, SwiGLU, down, residual; then the final RMSNorm and the
lm_head, all 8-bit matrix-vector (`gemv_q.comp`). Token embeddings are read
from the 8-bit lm_head (the tied table), so the tablet holds one 3.28 GB copy
of the weights. `gen_check.py check` runs the float model on the PC over
prompt + generated tokens and compares each generated token with its top-1.

| Prompt | Output on the tablet | Same top-1 as the float model |
|---|---|---|
| agent step: system prompt with tools, task "turn on Bluetooth", a made-up Settings screen (341 tokens) | `{"tool": "tap", "index": 4}<|im_end|>` (taps the Bluetooth row) | 12 of 13; the stop token was a near-tie (float logit gap 0.051) |
| chat: explain Bluetooth vs Wi-Fi in one paragraph (37 tokens) | 128 tokens of fluent text | 127 of 128; the one difference ("keyboard" vs "headset") is a tie (gap 0.000) |

| Per generated token (medians) | |
|---|---|
| GPU, 36 layers + lm_head + attention | 88-92 ms (projection reads alone: 86 ms, section 11) |
| wall, with embedding, recording and argmax | 98.5-101 ms -> **9.9-10.2 tokens/s** |
| prompt | 341 tokens in 2.13 s GPU; 37 tokens in 0.71 s |

- **The argmax first cost 26 ms per token**; wall time was 120-123 ms (8.1-8.3
  tokens/s). Cause, measured: the buffers are in memory type 0 (flags 0x7:
  device-local, host-visible, coherent, *not* host-cached; type 1, 0xb, is the
  cached one), and the argmax read the 152k logits from it one element at a
  time. Copying them out with `memcpy` takes 0.24-0.42 ms and the argmax on the
  copy 2-6 ms. The tokens are identical before and after.
- The CPU parts vary between runs (argmax 2.0-6.4 ms, recording 0.5-2.7 ms); I
  don't have evidence yet of why.
- Tokenization runs on the PC (ids in, ids out); a tokenizer on the tablet is
  not done.

### 15. The 8-bit generation kernel: unrolled, and a wide build for the lm_head (`results/run_decode_q8_unroll.txt`, `run_decode_lmhead.txt`)

The 8-bit matrix-vector kernel (`gemv_q.comp`) looped over each 32-input group one input at a
time. Unrolling that loop (`UNROLL` 4 or 32) lets the loads overlap: one token's 36 layers took
63.0-65.9 ms instead of 75.5 ms (weights read at 42 GB/s instead of 39), every shape matching a
CPU dot product. The engine now generates with the 64x4, unroll-32 build: 84.8-85.7 ms of GPU
per token instead of 88-92 (10.6-10.9 tokens/s), with identical tokens; the step's other
passes (attention, norms) take the rest.

The lm_head (2048 -> 151936) read at only 22 GB/s with that build (`results/run_decode_lmhead.txt`).
By workgroup shape: 64x4 22.8 GB/s, 64x16 26.5, 128x2 40.4, 256x1 47.4 (the memory limit). Its
rows are 148 KB wide, and a 256-wide workgroup reads 1 KB of a row per step where a 64-wide one
reads 256 bytes; the layers' narrow rows (2-11 KB) are best on 64x4 (on 256x1 they take 111 ms).
With the lm_head on 256x1, one token's weights take 70.2 ms instead of 80.1 (46.7 GB/s), and
generation runs at 75.4-77.6 ms of GPU per token, 11.7-12.6 tokens/s, identical tokens.

## Where this leaves the design

| Part | Measured choice |
|---|---|
| Reading the prompt | NPU via NNAPI: fp16, RMSNorm on x/64, folded 1/sqrt(d), shared memory. About 130-200 tok/s, near-lossless. **Only about 14 of 36 layers fit.** |
| Generating | CPU 4-bit kernel: about 22 tok/s (projections), moderate quality loss, but needs its own weight copy. GPU (section 11): fp16 7.5-8 tok/s on the prompt path's weights; q8 11.6; q4 14.9. **Real generation on the GPU, 8-bit, whole step: 9.9-10.2 tok/s (section 14)** |

Open options for the layers that do not fit:

- **Hybrid**: about 12-14 layers resident on the NPU, the rest on the GPU
  through Vulkan compute; no swapping. The GPU's fp16 matrix multiply now
  matches the NPU's (section 8). Unmeasured: the other projection shapes
  (2048 -> 2048, 2048 -> 256), attention, RMSNorm and RoPE on the GPU, and
  how much fp16 weight memory the GPU can hold.
- **GPU only**: the GPU holds the whole model (6.17 GB with the lm_head,
  section 8), runs a layer correctly (section 9), and reads a 3200-token
  prompt through all 36 layers in about 20 s (160 tokens/s) without
  throttling (section 10). The NPU, by comparison, fits 14 layers and would
  need about 19 s per step just to swap the rest. Gate + up (12-13 ms per
  layer) is the largest remaining cost. Generation (section 11): 7.5-8
  tokens/s on the same fp16 weights, at the memory limit; q8 weights would
  give 11.6 and leave 2 GB more memory; the prompt reads from them as fast
  as from fp16 (section 12). With the real weights the tablet's run matches
  the float model (section 13).
- **A smaller model entirely on the NPU**: Qwen2.5-1.5B needs about 2.6 GB
  fp16, over the limit; Qwen2.5-0.5B (about 1 GB) fits, but may be too weak to
  drive the agent (to be measured with `q_eval.py` plus agent tasks).
