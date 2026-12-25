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
rt-chat --asset "path/to/compiled-nvfp4/optical_model.bin" --backend rt_function --mantissa rt `
    --capacity 512 --prefill-batch 512 --prefill-matrix-rows 8 --batch 16 --max-tokens 16 `
    --no-cache --no-stream --no-live --no-log --json --benchmark 3 --prompt "用三句话解释为什么三角形求交可以代替乘法。"
```

`--no-cache` 排除回复重放；`--profile` 可查看阶段耗时。`--mantissa` 默认为 `shader`；上面的命令显式设为 `rt`，复现表中的尾数三角形路径。两种尾数后端的 Attention、MLP 与 LM Head 均为 `rt_function`。2026-12-16 的 RT / Shader 对照记录与原始数据保留在本地基准资料中。

独立算术调试入口为 `ray_tracing.runtime.rt_function_runtime.RTFunctionRuntime`，原生参数为 `--rt-function-worker`。使用 `--query-stats`（或 `RT_QUERY_STATS=1`）可开启累计算术与历史查询计数；性能测量时保持关闭。

## Shader FP16 选项

`--shader-fp16`（`RT_SHADER_FP16=1`，旧名 `RT_FP16`）把 NVFP4 组内积切换到 shader FP16 算术。在 RTX 5060 Ti 上对 Qwen3.5-2B NVFP4（`--mantissa rt`）的主机验证结果：

| 检查项 | 结果 |
|---|---|
| 12 token 贪心输出 | 与 FP32/SHADER 基线完全一致 |
| MLP 输出差异 | relative L2 ≈ 0.11%，最大绝对误差 ≈ 1.7e-5 |
| 逐层 prefill 漂移 | relative L2 ≈ 0.8% |
| Attention 诊断 | 无变化 |
| 关闭 `--shader-fp16` 的构建 | 与修改前基线逐位一致 |

FP16 路径在每组 16 项内积结束后转回 FP32，再应用 UE4M3 尺度；`|v| >= 8192` 的 tile 走范围安全的 FP32 路径。设备需支持 Vulkan `shaderFloat16`。Adreno 750 上该选项的速度尚未测量。

## Android / Adreno 750

Qwen3.5-2B NVFP4 已在小米 14 Ultra（Adreno 750，Android 17，Vulkan 1.3.128，驱动 `V@0762.49`）上验证 `shader` 与 `rt` 两种尾数路径。设备能力与驱动适配细节见 [Adreno 750 记录](docs/architecture/adreno750.md)。

| 指标 | 结果 |
|---|---|
| Worker 初始化 | ≈ 78 s |
| 5-token prefill（GPU） | 175 ms |
| 12-token decode | 1799 ms（≈ 6.7 token/s） |
| 12 token 贪心输出 | 与主机 RTX、llama.cpp 参考一致 |
| RT 尾数查询计数 | prefill 后 7,476,014；12 token 后 28,424,027 |

依赖 32-lane 假设的旧版分组 Attention 与透射 MLP shader 不在 Adreno 已验证路径内。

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
