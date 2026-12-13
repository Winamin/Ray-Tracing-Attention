# Ray Tracing Attention

[English](README.md) | [简体中文](README.zh-CN.md)|[BuildModel](COMPILER.md)
![rt_geometry inference workflow](docs/images/ray_tracing_attention_workflow.png)

*Panel b illustrates the original paired-plane arithmetic. The current projection uses the mantissa triangle described below.*

**Ray-intersection arithmetic for attention, SwiGLU, and vocabulary readout, connected to complete model states and native token output.**

Ray Tracing Attention (RTA) is a Vulkan inference stack for large language models. Its compiler reads GGUF and Hugging Face safetensors and supports Q4_K, Q6_K, NVFP4, BF16, FP16, and F32 coefficients. Packed NVFP4 projections retain their scale and value bits when tiled during export. Selected tensors can also be converted to FP16. Zero-training translation and native generation have been verified on QwenFlash 9B and Qwen3.5 2B using the default backends.

The `rt_geometry` backend uses a reusable arithmetic BVH. For tiled NVFP4 projections it builds one product table per input vector. Every output row reads the same table, and projections with the same input can share it. Install the compiler extra before compiling the model.

```powershell
rt-compile "path/to/QwenPaw-Flash-9B-NVFP4.gguf" --output .local/models/qwenpaw-nvfp4
rt-chat --asset .local/models/qwenpaw-nvfp4/optical_model.bin --attention-backend rt_geometry --mlp-backend rt_geometry
```

The default backend is `standard`. Attention and MLP can be selected independently; either geometric choice also enables the geometric LM Head.

## How the arithmetic moves into geometry

The ray origin, direction, and field identity encode operands. A committed triangle hit exposes the ray parameter $t$, two barycentric coordinates $u,v$, and its identity $\iota$.

$$
\mathcal Q_{\mathcal F}(\mathbf o,\mathbf d)=(t,u,v,\iota),\qquad
\mathbf r(t)=\mathbf o+t\mathbf d.
$$

One TLAS holds five arithmetic fields shared across layers, attention heads, and tokens. The scalar operators read $t$ or the hit identity. Matrix product tables use $t,u,v$ together.

| Field | Geometry | Hit use |
|---|---|---|
| Sum and quotient plane | $z=y$ | $t=a+b$, $t=a-b$, $t=a/b$ |
| Unit plane | $z=1$ | prepare reusable reciprocal $1/b$ |
| Exponential strips | piecewise triangles on $[-1,1]$ | interpolate $2^x$ |
| Comparison planes | $z=x$ and $z=y$ | select an operand by nearest-hit identity |
| Mantissa triangle | Right triangle in $z=0$, legs $L=32/3$ | $32(t,u,v)=3(m_0,m_1,m_2)$ in ideal arithmetic |

For example, $\mathbf o=(0,b,-a)$ and $\mathbf d=(0,0,1)$ return $t=a+b$ on $z=y$. Starting at $(0,a,0)$ with direction $(0,0,b)$ returns $t=a/b$. Multiplication prepares $1/b$ on the unit plane, then queries the slope plane for $a/(1/b)$. Comparison uses signs and ray direction to preserve the original operand selected by the hit identity.

### One triangle hit for three input coordinates

For three positive normalized input mantissas $m_0,m_1,m_2\in[1/2,1)$, the shader sends a perpendicular ray from $(m_1,m_2,-m_0)$ in direction $(0,0,L)$. At the hit, $-m_0+tL=0$. The triangle vertices are $(0,0,0)$, $(L,0,0)$, and $(0,L,0)$, so $u=m_1/L$ and $v=m_2/L$. Multiplying the three returned values by 32 recovers $3m_0,3m_1,3m_2$. The shader restores each input's sign and binary exponent.

### NVFP4 projection and row reuse

An E2M1 nibble selects a sign and one of eight magnitudes. For tiles in the ordinary activation range, the shader builds a table for each coordinate $x_j$.

$$
T_j=(0,\ x_j/2,\ x_j,\ 3x_j/2,\ 2x_j,\ 3x_j,\ 4x_j,\ 6x_j).
$$

Building it for a width-$K$ input takes $\lceil K/3\rceil$ arithmetic ray queries per token. For each group of 16 weights, a 32-lane subgroup loads the eight entries for four input coordinates at a time. Each output row selects entries with subgroup shuffles, applies the signs, and multiplies the group sum by the stored UE4M3 scale. The shader reduces 128-column partials in FP32. Gate and up share one table. The vocabulary head builds its table for the last token of each batch, including each decoding step.

### Other coefficient formats and history packets

The generic `rtDotPair` path serves dynamic coefficients and existing packages. It rounds the normalized weight significand to eight bits and evaluates its four base-four digits with the multiples $0,m,2m,3m$ from the same triangle. Q4_K and Q6_K are decoded using their original block scales. History packets retain their Q4_K key and Q6_K value layouts.

## One layer's path

![rt_geometry attention and MLP operators](docs/images/ray_tracing_attention_layer_detail.png)

For a full-attention layer with both geometry backends selected:

1. **Prepared input.** Embedding, RMSNorm, RoPE, Q/K normalization, and history quantization stay on the existing source path and hand over a prepared state and prepared history packets.
2. **QKV projection.** Tiled NVFP4 Q, K, V, and output-gate matrices share a table for the normalized input. Each projection writes to its existing output buffer.
3. **History update.** Prepared K/V are written into causal history packets. Cached packets already present at the same positions stay in place. All layers and time segments query one immutable 16-plane history BVH and use the hit offset to address the corresponding token.
4. **Causal QK.** On a K write, ray queries search a per-layer BVH for existing classes and a temporary BVH for earlier entries in the batch. Single-token writes check a small list of pending classes before ray traversal. The directory rebuilds after 16 single-token writes or a multi-token batch. The shader confirms candidates by comparing every quantized K word. Each history ray covers up to 16 positions and returns verified slots that all query heads share. Each head uses the stored class IDs to score one visible representative per class through the arithmetic BVH, then the shader copies that score to each original token before softmax.
5. **Softmax.** Maximum through comparison planes and the shared tree, shifted energy through the exponential strips, denominator through the FP32 tree, probabilities through `rtDivide()`. Future positions are written as zero weight.
6. **Value aggregation.** Every output coordinate keeps its own FP32 accumulator over geometric products; the probability is prepared once as a reciprocal and reused for both halves of the head width. An optional output gate applies `rtSigmoid()` before the result leaves the attention buffer.
7. **Output projection and residual.** The projection reads the attention output, then `rtAdd()` adds the residual.
8. **MLP.** The NVFP4 gate and up projections share an input table. The up pass applies `rtSwiGLU()` to the saved gate value. Down builds a table from the activation, and `rtAdd()` adds the residual.
9. **LM Head.** The worker verifies vocabulary coverage and scores output rows. The NVFP4 head uses tiled table lookups. A cross-workgroup comparison reduction selects the token, preserving token-ID order for equal logits and signed zeros. The native worker streams the result to the CLI.

### What still runs on the source path

Geometry covers projections, QK, softmax, full V aggregation, attention gating, MLP, residual adds, and vocabulary readout. Embeddings, RMSNorm, Q/K normalization, RoPE, history packing, tokenization, and the recurrent state update use the existing implementations. Recurrent layers can route tiled NVFP4 input and output projections through the same table lookup.

## Numerics

NVFP4 projections use the E2M1 codes and UE4M3 group scales in the model. Accuracy also depends on the FP32 triangle hit and the order of group and tile reductions. If any finite, nonzero input has magnitude below $2^{-125}$ or at least $2^{108}$, or if the FP32 reduction overflows, the reducer recomputes the entire row from the original FP32 activations and packed weights. A signed fixed-point integer accumulator preserves cancellation across the full exponent range and rounds the final sum once to FP32. The generic dot path rounds coefficient significands to eight bits. The softmax path interpolates exponential strips.

## Key capabilities

- **Unified model compilation.** GGUF files and Hugging Face safetensors directories share one entry point. The model spec describes the vocabulary, head dimensions, GQA, layer order, RoPE, and recurrent state, and the native pipeline is built from that spec.
- **Geometric attention and MLP.** Rays query causal history, the arithmetic fields, and vocabulary coverage. NVFP4 projections reuse the values from each arithmetic hit across output rows.
- **Validated reply cache.** Each verified reply and its successor address enter the causal answer tree. A full request hit replays the verified path and streams cached tokens without a forward pass; a new branch runs the forward pass.
- **GPU-resident execution.** Intermediate signals stay on the GPU, and the native worker generates continuously. Input embeddings and the LM Head keep a single copy of the original payload.
- **True per-token streaming.** The CLI receives and refreshes each token as the model emits it. The status line shows RT query timing, sensor readings, generation speed, and GPU memory; `/fx` expands the detailed report.

## Getting started

Install Python 3.10+, a GPU driver with Vulkan ray query support, the Vulkan SDK, and a C++17 compiler. Put `glslangValidator`, `spirv-val`, and `g++` on the PATH; on Windows use the MinGW toolchain with the Vulkan loader.

```powershell
python -m pip install ".[compiler]"

rt-compile "path/to/model.gguf" --output .local/models/chat --activate
rt-chat
```

A safetensors model directory can be compiled directly:

```powershell
rt-compile "path/to/hf-model" --output .local/models/chat-hf
rt-chat --asset .local/models/chat-hf/optical_model.bin
```

Source entry points are `rt_chat.cmd`, `rt_compile.cmd`, `python -m ray_tracing.runtime.cli`, and `python -m ray_tracing.compiler`.

```powershell
rt-compile "path/to/model.gguf" --inspect
rt-build .local/models/chat
rt-compile "path/to/model.gguf" --output .local/models/chat-f16 --fp16 --fp16-scope geometry
rt-chat --prompt "write a Python binary search function" --max-tokens 256
rt-chat --prompt-file task.txt --jsonl
rt-chat --capacity 1024 --profile --no-cache
rt-chat --attention-backend rt_geometry --mlp-backend rt_geometry
```

`--activate` sets the machine-default model; `RT_MODEL` points to a model directory and `RT_HOME` to the local asset and build-cache directory. Native builds are reused by model spec and source fingerprint. The default generation budget is **65536 tokens**.

## NVFP4 benchmark

Both backends used the same compiled QwenPaw-Flash-9B NVFP4 model and prompt on a GeForce RTX 5060 Ti with NVIDIA driver 621.47. Each request prefilled 24 tokens and generated 16 with caching disabled. The table reports the median of three warm replays after the initial request. Request throughput covers prefill and generation.

| Metric | `rt_geometry` attention and MLP | `standard` attention and MLP |
|---|---:|---:|
| GPU prefill (ms) | 232.99 | 115.51 |
| GPU decode (token/s) | 46.81 | 9.05 |
| Request throughput (token/s) | 26.71 | 8.45 |

Each backend returned the same sequence on all its runs. The two sequences matched for the first three generated tokens, then diverged at token four (`98435` for `rt_geometry`, `96050` for `standard`).

Point `--asset` to the compiled NVFP4 model. Repeat with `$backend` set to `standard` for the comparison.

```powershell
$backend = "rt_geometry"
rt-chat --asset "path/to/compiled-nvfp4/optical_model.bin" --attention-backend $backend --mlp-backend $backend `
    --capacity 512 --prefill-batch 512 --prefill-matrix-rows 8 --batch 16 --max-tokens 16 `
    --no-cache --no-stream --no-live --no-log --json --benchmark 3 --prompt "用三句话解释为什么三角形求交可以代替乘法。"
```

## Historical Q4_K / Q6_K measurements

The first table was published in `5af3e3f` for the 9B Q4_K / Q6_K model on an RTX 5060 Ti and carried forward in `d8e86c2`. These runs predate the NVFP4 `rt_geometry` implementation. Plain generation measures GPU decode. Tree replay streams an already verified reply from the cache.

| Workload | Measured result |
|---|---:|
| Binary-search task, 128 tokens, plain generation GPU | 38.48 token/s |
| 128-token causal Tree replay, CLI token stream | 11960 token/s |
| Same replay as a full request including prefix recovery | 10014 token/s |
| 128 Tree hits, generation GPU total | 1.473 ms |
| 25-token prefill, GPU | 70.53 ms |
| 256-token prefill, GPU | 91.18 ms · 2808 token/s |
| 1024-token prefill, GPU | 375.40 ms · 2728 token/s |

The four code-analysis rounds used QwenFlash 9B with `grouped_rt` attention and the `standard` MLP. They read this project's runtime, builder, attention intersection and exact duplicate classification, and causal cache sources, analyzing startup and build reuse, query granularity, full packets and column equivalence, and cache branches in turn, with a review at the end. Each round's verification receipts enter the next round's context, inputs come from the actual sources and prior replies, request time includes prefix processing and full generation, and tokenization finishes before the request.

| Round | Code analysis task | Input tokens | Output tokens | First branch request ms | Same-branch cache replay ms |
|---:|---|---:|---:|---:|---:|
| 1 | Startup and build reuse | 1058 | 115 | 5569.80 | 3.18 |
| 2 | Attention query granularity | 2558 | 120 | 7526.86 | 3.60 |
| 3 | Full packets and column equivalence | 4096 | 85 | 11424.91 | 3.41 |
| 4 | Causal cache branch review | 5792 | 121 | 20799.59 | 4.56 |

## Long context and memory

The capacity sweep used `standard` attention and MLP with the Q4_K / Q6_K model. The BF16 column gives the calculated KV payload.

| History slots | RTA history packet MiB | BF16 KV payload MiB (formula) | RTA device allocation MiB (cache on/off) | Driver peak increment MiB (cache on/off) | Same-source Vulkan peak increment MiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 5.53 | 16.00 | 5909.94 / 5909.94 | 6341 / 6387 | 5203 |
| 1024 | 11.06 | 32.00 | 5909.94 / 5909.94 | 6438 / 6367 | 5090 |
| 2048 | 22.12 | 64.00 | 5932.06 / 5932.06 | 6473 / 6452 | 5076 |
| 4096 | 44.25 | 128.00 | 5954.19 / 5954.19 | 6442 / 6388 | 5159 |
| 8192 | 88.50 | 256.00 | 6014.44 / 6014.44 | 6554 / 6260 | — |

| Input length (counted after each round's reply) | Boundary high-dimensional row payload | Shared history blocks and scene |
|---:|---:|---:|
| 203 tokens | 49,152 bytes · 3 boundaries | 3.88 MiB |
| 472 tokens | 131,072 bytes · 8 boundaries | 9.32 MiB |
| 959 tokens | 229,376 bytes · 14 boundaries | 19.00 MiB |
| 1228 tokens | 311,296 bytes · 19 boundaries | 24.26 MiB |

The resident arithmetic space itself is five BLAS and one TLAS built once per worker; its build scratch is released after construction and the vertices, instances, and backing storage stay resident.

## Models and operators

| Interface | Native configuration |
|---|---|
| Model adapters | Text models of Qwen3.5, Qwen3, and Llama |
| Coefficient formats | Q4_K, Q6_K, NVFP4 (E2M1 with UE4M3 group scales), BF16, FP16, F32 |
| Full attention | GQA, even head dimensions 2-256, partial or full standard RoPE dimensions, optional Q/K normalization and output gating |
| Recurrent layers | 128-dimensional state heads, four-tap convolution, configurable shared key and value heads, optional tiled NVFP4 projections |
| Hidden and matrix widths | 256-coefficient block alignment; independent hidden, attention, and recurrence widths |
| GGUF tokenization | Qwen2 / Qwen3.5 / Llama byte BPE; safetensors uses the source tokenizer and chat template |

New models plug in through source-weight adapters and the `ModelSpec` interface; the compiler validates projection shapes, coefficient formats, and operator specs before writing. The native shaders take dimensions, vocabulary size, layer indices, and the quantization pipeline from the model configuration.

## CLI

The CLI, Python, and the native worker enable cache by default. A full hit reuses the verified reply and state path and a new branch runs the forward pass; use `--no-cache` or `cache=False` to disable it explicitly.
The conversation stays compact by default. `/fx` shows per-round performance, `/rt` shows RT status, `/memory` shows GPU memory, and `/log` shows the log path. `/continue N` continues writing, `/retry` replays, `/tokens N` sets the budget, `/paste` and `/end` handle multi-line input, and `/save` and `/load` save and restore sessions.

## Repository layout

The project directory is `Ray Tracing Attention`, where `ray_tracing/` holds the shared model compiler and native runtime package. Install and run commands from the project root.

```text
Ray Tracing Attention/
  README.md                     Principles, usage, and measured results (English)
  README.zh-CN.md               Chinese README
  pyproject.toml                Install configuration and command entry points
  LICENSE / NOTICE              Apache-2.0 and copyright notices
  THIRD_PARTY.md                Third-party component declarations
  rt_chat.cmd / rt_compile.cmd  Windows entry points
  ray_tracing/
    compiler/                   Source-weight adapters, specs, translation, and builds
    runtime/                    CLI entry, chat session, console, runtime protocol and telemetry
    native/src/                 Vulkan engine, geometry scenes, shared causal cache
    native/shaders/             RT arithmetic fields and model shaders
    native/include/             Vulkan headers
  docs/images/                  Architecture figures as PNG
  docs/paper/images/            Paper figures as PDF
  docs/paper/                   Finished paper PDF
  .github/workflows/            Source syntax and packaging checks
  .local/                       Local models, tools, build caches, and sessions
```

License: [Apache-2.0](LICENSE). Original declarations of third-party components are kept in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE).
