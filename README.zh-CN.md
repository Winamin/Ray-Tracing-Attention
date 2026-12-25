# Ray Tracing Attention

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.0.1)-b31b1b.svg)](https://github.com/Winamin/Ray-Tracing-Attention/blob/master/docs/paper/Ray%20Tracing%20Attention.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[English](README.md) · [测试与实测](TESTING.zh-CN.md) · [模型编译](COMPILER.md)

**用 Vulkan 射线求交参与大模型 Attention、SwiGLU 和 LM Head 计算，GPU 常驻执行并逐 token 输出。** `rt_function` 复用固定算术 BVH；NVFP4 为每个输入建一次乘积表，供多行权重及同输入投影共享。

`rt_function` 在 RTX 5060 Ti 上运行 QwenPaw-Flash-9B NVFP4，GPU 解码为 **46.81 token/s**，24-token 预填充为 **232.99 ms**（以 `--mantissa rt` 测得）。测试条件与数据见[测试文档](TESTING.zh-CN.md)。

> [!WARNING]
> 当前项目处于快速迭代状态，仓库里的代码随时在改，有的时候代码会编译错误或出现其它未知问题。

## 介绍

![rt_function 推理流程](docs/images/ray_tracing_attention_workflow.png)

*图中 b 为早期双系数平面示意；当前投影使用尾数三角形与共享乘积表。*

### 运行 rt_function

在本目录执行。需要 Python 3.10+、支持 Vulkan ray query 的显卡驱动、Vulkan SDK 和 C++17 编译器；将 `glslangValidator`、`spirv-val`、`g++` 放入 PATH，Windows 使用 MinGW 与 Vulkan loader。

```powershell
python -m pip install ".[compiler]"
rt-compile "path/to/model.gguf" --output .local/models/chat --activate
rt-chat --backend rt_function
```

已编译模型可直接运行：

```powershell
rt-chat --asset "path/to/compiled-model/optical_model.bin" --backend rt_function
```

`--backend rt_function` 同时为 Attention 与 MLP 选择几何后端；任一侧启用后，LM Head 也使用几何路径。另有两个可选的算术开关：

```powershell
rt-chat --backend rt_function --mantissa rt    # 尾数三输出使用三角形求交
rt-chat --backend rt_function --shader-fp16    # NVFP4 组内积使用 FP16 ALU
```

尾数后端默认为 `shader`；上面的成绩使用 `--mantissa rt`。分侧后端仍可用 `--attention-backend` / `--mlp-backend` 选择。缓存默认开启，完整命中直接返回已验证 token；`--no-cache` 关闭回复与状态缓存。

### 运行流程

![rt_function 的 Attention 与 MLP 算子](docs/images/ray_tracing_attention_layer_detail.png)

```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart LR
    tok[分词] --> prefill[恢复前缀 / prefill]
    prefill --> layers[各层 Attention + MLP]
    layers --> norm[最终归一化]
    norm --> head[LM Head 选 token]
    head --> stream[流式输出]
    head -->|输入选中 token| layers
```

- **启动：** Python 按模型规格构建或复用原生 worker，载入权重；五个算术 BLAS 与一个 TLAS 每个 worker 构建一次，跨层和 token 复用。
- **Attention：** 归一化 → Q/K/V 投影 → Q/K 归一化与 RoPE → K/V 历史打包 → QK → softmax → 完整 V 聚合 → 输出投影与残差。历史按 16 位置分段处理；默认优化路径直接枚举有效因果环槽位并核验量化 K 等价类，完全相同的 K 包共享打分并在 softmax 前回填各 token，保留全部因果贡献。
- **MLP：** gate/up 共用 NVFP4 输入乘积表，`rtSwiGLU()` 生成激活，down 重新建表后投影并加残差。
- **生成：** LM Head 计算词表得分并取最大值，再将选中 token 输入模型以准备下一步；回复缓存命中时直接推进缓存路径。

几何路径使用命中的距离、重心坐标和图元身份；查表、编码与 FP32 累加仍由 shader 执行。词嵌入、RMSNorm、Q/K 归一化、RoPE、历史打包及递推状态更新沿用原实现。通用点积将系数有效数舍入到 8 位，指数使用 4096 段插值。

### 支持与入口

- **模型与格式：** Qwen3.5、Qwen3、Llama 文本模型；GGUF / Hugging Face safetensors；Q4_K、Q6_K、NVFP4、BF16、FP16、F32。
- **模型管理：** `--activate` 设置默认模型，`RT_MODEL` 指定模型目录，`RT_HOME` 指定资产与构建缓存。编译、导出和构建开关见 [COMPILER.md](COMPILER.md)。
- **命令：** `--prompt "问题" --max-tokens 256` 单次生成；`--prompt-file task.txt --jsonl` 结构化输出；`/fx` 查看性能，`/rt` 查看 RT 状态，`/memory` 查看显存。
- **源码：** [运行时](ray_tracing/runtime/) · [原生调度](ray_tracing/native/src/optical_resident.cpp) · [几何调度](ray_tracing/native/src/resident_rt_function_runtime.inl) · [shader](ray_tracing/native/shaders/)。Windows 入口为 `rt_chat.cmd`、`rt_compile.cmd`。

## 测试

[测试与实测](TESTING.zh-CN.md) 收录 `rt_function` 的 NVFP4 运行命令、性能数据与源码检查。

许可证：[Apache-2.0](LICENSE) · [第三方声明](THIRD_PARTY.md) · [NOTICE](NOTICE)。
