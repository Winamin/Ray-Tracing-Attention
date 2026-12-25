# Ray Tracing Attention

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.0.1)-b31b1b.svg)](https://github.com/Winamin/Ray-Tracing-Attention/blob/master/docs/paper/Ray%20Tracing%20Attention.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[简体中文](README.zh-CN.md) · [Tests and results](TESTING.md) · [Model compiler](COMPILER.md)

**Vulkan ray-intersection arithmetic for LLM attention, SwiGLU, and LM Head readout, with GPU-resident execution and per-token streaming.** The `rt_function` backend reuses a fixed arithmetic BVH. NVFP4 builds one product table per input, shared across output rows and projections with the same input.

With QwenPaw-Flash-9B NVFP4 on an RTX 5060 Ti, `rt_function` measured **46.81 token/s** GPU decode and **232.99 ms** for a 24-token prefill (measured with `--mantissa rt`). See [test conditions and results](TESTING.md).

> [!WARNING]
> This project is currently in a state of rapid iteration. The code in the repository is subject to change at any time, and sometimes the code may fail to compile or encounter other unknown issues.

## Introduction

![rt_function inference workflow](docs/images/ray_tracing_attention_workflow.png)

*Panel b shows the earlier paired-plane design; current projections use the mantissa triangle and shared product tables.*

### Run rt_function

Run from this directory. Requires Python 3.10+, a GPU driver supporting Vulkan ray queries, the Vulkan SDK, and a C++17 compiler. Put `glslangValidator`, `spirv-val`, and `g++` on PATH; use MinGW and the Vulkan loader on Windows.

```powershell
python -m pip install ".[compiler]"
rt-compile "path/to/model.gguf" --output .local/models/chat --activate
rt-chat --backend rt_function
```

For an existing compiled model:

```powershell
rt-chat --asset "path/to/compiled-model/optical_model.bin" --backend rt_function
```

`--backend rt_function` selects the geometric path for attention and MLP; the LM Head follows when either side is enabled. Two optional arithmetic switches are available:

```powershell
rt-chat --backend rt_function --mantissa rt    # triangle ray query for mantissa triples
rt-chat --backend rt_function --shader-fp16    # FP16 ALU for NVFP4 group inner products
```

The default mantissa backend is `shader`; the headline measurements above use `--mantissa rt`. Per-side backends remain available through `--attention-backend` and `--mlp-backend`. Cache is enabled by default: full hits return verified tokens directly. `--no-cache` disables reply and state caching.

### Execution flow

![rt_function attention and MLP operators](docs/images/ray_tracing_attention_layer_detail.png)

```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart LR
    tok[Tokenize] --> prefill[Restore prefix / prefill]
    prefill --> layers[Attention + MLP layers]
    layers --> norm[Final norm]
    norm --> head[LM Head selects token]
    head --> stream[Stream output]
    head -->|forward selected token| layers
```

- **Startup:** Python builds or reuses the native worker for the model spec and loads the weights. Five arithmetic BLAS and one TLAS are built once per worker and reused across layers and tokens.
- **Attention:** norm → Q/K/V projections → Q/K norm and RoPE → K/V packing → QK → softmax → full V aggregation → output projection and residual. History is processed in 16-position segments; the default optimized path enumerates valid causal ring slots directly and verifies quantized K classes. Identical quantized K packets share scores, which are copied back to every token before softmax, preserving all causal contributions.
- **MLP:** gate/up share an NVFP4 input table; `rtSwiGLU()` produces the activation; down builds a new table, projects, and adds the residual.
- **Generation:** the LM Head scores vocabulary rows and selects the maximum, then the selected token is forwarded to prepare the next state. Reply cache hits advance the cached path directly.

Geometry reads hit distances, barycentric coordinates, and primitive identities. Shaders perform table lookup, operand encoding, and FP32 accumulation. Embeddings, RMSNorm, Q/K norm, RoPE, history packing, and recurrent state updates use the existing implementations. Generic dots round coefficient significands to eight bits; exponentials use 4096-segment interpolation.

### Support and entry points

- **Models and formats:** Qwen3.5, Qwen3, and Llama text models; GGUF / Hugging Face safetensors; Q4_K, Q6_K, NVFP4, BF16, FP16, and F32.
- **Model management:** `--activate` sets the default model, `RT_MODEL` selects a model directory, and `RT_HOME` selects asset and build-cache storage. See [COMPILER.md](COMPILER.md) for compilation, export, and build switches.
- **Commands:** `--prompt "question" --max-tokens 256` for one request; `--prompt-file task.txt --jsonl` for structured output; `/fx` for performance, `/rt` for RT status, `/memory` for GPU memory.
- **Sources:** [runtime](ray_tracing/runtime/) · [native worker](ray_tracing/native/src/optical_resident.cpp) · [geometry dispatch](ray_tracing/native/src/resident_rt_function_runtime.inl) · [shaders](ray_tracing/native/shaders/). Windows entry points: `rt_chat.cmd`, `rt_compile.cmd`.

## Tests

[Tests and results](TESTING.md) contains `rt_function` NVFP4 commands, performance measurements, and source checks.

License: [Apache-2.0](LICENSE) · [Third-party declarations](THIRD_PARTY.md) · [NOTICE](NOTICE).
