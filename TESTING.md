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
$backend = "rt_function"
$env:RT_MANTISSA_BACKEND = "rt"
rt-chat --asset "path/to/compiled-nvfp4/optical_model.bin" --attention-backend $backend --mlp-backend $backend `
    --capacity 512 --prefill-batch 512 --prefill-matrix-rows 8 --batch 16 --max-tokens 16 `
    --no-cache --no-stream --no-live --no-log --json --benchmark 3 --prompt "用三句话解释为什么三角形求交可以代替乘法。"
```

`--no-cache` excludes reply replay; `--profile` exposes stage timings. `RT_MANTISSA_BACKEND` currently defaults to `shader`; the command above explicitly selects `rt` to reproduce the triangle mantissa path measured in the table. Both mantissa variants use `rt_function` for Attention and MLP. See the [2026-12-16 report](benchmarks/rt_mantissa_shader_2026-12-16.md) (Chinese) and [raw data](benchmarks/rt_mantissa_shader_2026-12-16.json).

The standalone arithmetic interface is `ray_tracing.runtime.rt_function_runtime.RTFunctionRuntime`; its native entry point is `--rt-function-worker`. Set `RT_FUNCTION_QUERY_STATS=1` to enable resident arithmetic query counters, and leave it at `0` for performance measurements.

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
