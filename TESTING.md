# Tests and results

[Introduction](README.md) · [简体中文](TESTING.zh-CN.md)

## rt_function NVFP4 results

QwenPaw-Flash-9B NVFP4 on an RTX 5060 Ti, driver 621.47. Attention and MLP both use `rt_function`: 24-token prefill, 16-token generation, cache disabled. Values are medians of three warm replays after the initial request. Request throughput includes prefill and generation.

| Metric | `rt_function` |
|---|---:|
| GPU prefill (ms) | 232.99 |
| GPU decode (token/s) | 46.81 |
| Request throughput (token/s) | 26.71 |

Repeated runs reproduced the same sequence. These measurements describe speed and generation behavior; no language-quality evaluation is provided.

Replace the asset path with your compiled NVFP4 model and run:

```powershell
rt-chat --asset "path/to/compiled-nvfp4/optical_model.bin" --backend rt_function --mantissa rt `
    --capacity 512 --prefill-batch 512 --prefill-matrix-rows 8 --batch 16 --max-tokens 16 `
    --no-cache --no-stream --no-live --no-log --json --benchmark 3 --prompt "用三句话解释为什么三角形求交可以代替乘法。"
```

`--no-cache` excludes reply replay; `--profile` exposes stage timings. `--mantissa` defaults to `shader`; the command above selects `rt`, the triangle mantissa path measured in the table. Both variants use `rt_function` for Attention, MLP, and the LM Head. The 2026-12-16 RT / Shader comparison and raw data are kept with the local benchmark records.

The standalone arithmetic interface is `ray_tracing.runtime.rt_function_runtime.RTFunctionRuntime`; its native entry point is `--rt-function-worker`. Use `--query-stats` (or `RT_QUERY_STATS=1`) to enable cumulative arithmetic and history query counters, and leave it off for performance measurements.

## Shader FP16 arithmetic

`--shader-fp16` (`RT_SHADER_FP16=1`, legacy `RT_FP16`) switches NVFP4 group inner products to shader FP16 arithmetic. Host validation on the RTX 5060 Ti with Qwen3.5-2B NVFP4 (`--mantissa rt`):

| Check | Result |
|---|---|
| Greedy output, 12 tokens | Identical to the FP32/SHADER baseline |
| MLP output difference | relative L2 ≈ 0.11%, max absolute ≈ 1.7e-5 |
| Per-layer prefill drift | relative L2 ≈ 0.8% |
| Attention diagnostic | No change |
| `--no-shader-fp16` build | Bit-exact with the previous baseline |

The FP16 path converts each 16-term group sum back to FP32 before applying the UE4M3 scale. Tiles with `|v| >= 8192` use the range-safe FP32 path. A device with shader FP16 enabled requires Vulkan `shaderFloat16`. Adreno 750 device timing for this option has not yet been measured.

## Android / Adreno 750

Qwen3.5-2B NVFP4 was verified on a Xiaomi 14 Ultra (Adreno 750, Android 17, Vulkan 1.3.128, driver `V@0762.49`) with both the `shader` and `rt` mantissa paths. Device details and driver workarounds are in [the Adreno 750 notes](docs/architecture/adreno750.md).

| Metric | Result |
|---|---|
| Worker initialization | ≈ 78 s |
| 5-token prefill, GPU | 175 ms |
| 12-token decode | 1799 ms (≈ 6.7 token/s) |
| Greedy tokens, 12 tokens | Identical to host RTX and llama.cpp reference |
| RT query count, RT mantissa | 7,476,014 after prefill; 28,424,027 after 12 tokens |

The legacy 32-lane-assuming grouped attention and transmission-MLP shaders are not part of the verified Adreno path.

## Source and packaging checks

These commands match the repository CI and check syntax, entry points, and packaging:

```powershell
python -m pip install ".[compiler,dev]"
python -m compileall -q ray_tracing
rt-compile --help
rt-build --help
rt-chat --help
python -m build
```

Use the command above to reproduce hardware inference. Source and packaging checks do not validate GPU numerics or generation quality.
