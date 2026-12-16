# 测试与实测

[项目介绍](README.zh-CN.md) · [English](TESTING.md)

## rt_function NVFP4 实测

QwenPaw-Flash-9B NVFP4，RTX 5060 Ti，驱动 621.47；Attention 和 MLP 均为 `rt_function`，24-token prefill、16-token 生成，关闭缓存。取首轮之后三次重放的中位数；请求吞吐包含预填充与生成。

| 指标 | `rt_function` |
|---|---:|
| GPU 预填充（ms） | 232.99 |
| GPU 解码（token/s） | 46.81 |
| 请求吞吐（token/s） | 26.71 |

各次运行生成序列一致。此表记录速度与生成行为，未提供语言质量评测。

将资产路径替换为已编译 NVFP4 模型后运行：

```powershell
$backend = "rt_function"
$env:RT_MANTISSA_BACKEND = "rt"
rt-chat --asset "path/to/compiled-nvfp4/optical_model.bin" --attention-backend $backend --mlp-backend $backend `
    --capacity 512 --prefill-batch 512 --prefill-matrix-rows 8 --batch 16 --max-tokens 16 `
    --no-cache --no-stream --no-live --no-log --json --benchmark 3 --prompt "用三句话解释为什么三角形求交可以代替乘法。"
```

`--no-cache` 排除回复重放；`--profile` 可查看阶段耗时。当前 `RT_MANTISSA_BACKEND` 默认为 `shader`；上面的命令显式设为 `rt`，复现表中的尾数三角形路径。两种尾数后端的 Attention / MLP 均为 `rt_function`。详见 [2026-12-16 对照记录](benchmarks/rt_mantissa_shader_2026-12-16.md) 与[原始数据](benchmarks/rt_mantissa_shader_2026-12-16.json)。

独立算术调试入口为 `ray_tracing.runtime.rt_function_runtime.RTFunctionRuntime`，原生参数为 `--rt-function-worker`。设置 `RT_FUNCTION_QUERY_STATS=1` 可开启常驻模型的算术查询计数；性能测量保持为 `0`。

## 源码与打包检查

以下命令与仓库 CI 一致，用于检查语法、入口和打包：

```powershell
python -m pip install ".[compiler,dev]"
python -m compileall -q ray_tracing
rt-compile --help
rt-build --help
rt-chat --help
python -m build
```

硬件推理结果按上面的运行命令复现；语法与打包检查不验证 GPU 数值或生成质量。
