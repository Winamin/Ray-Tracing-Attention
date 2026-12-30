# Ray Tracing Attention

[English](README.md) · [快速开始](#快速开始) · [注意力论文](docs/paper/Ray%20Tracing%20Attention.pdf) · [实验设计](TESTING.zh-CN.md) · [文档导航](docs/README.md)

**大模型推理中，哪些计算可以交给 RT Core？哪些求交结果可以复用？** Ray Tracing Attention 是一个基于 Vulkan 的 GPU 常驻推理原型，研究如何在注意力、投影和其他模型算子之间复用几何计算。注意力层让相同的量化键共享点积分数。分块 NVFP4 投影让多个输出通道共享一行输入的乘积，并尝试用射线在线读取和归约这些乘积。通过 [七个可选算子](#七个可选算子)，嵌入、归一化、旋转、注意力、递推与词表选择也能复用固定几何。

![六个位置共享三次评分，NVFP4 数字表、三角形叶值读取与双通道归约](docs/images/rt_attention_trees.png)

[矢量架构图](docs/images/rt_attention_trees.pdf) · [重绘脚本](docs/figures/research_figure_pipeline/generate_attention_trees.py) · [完整推理流程与共享乘积表](docs/images/ray_tracing_attention_workflow.png)

图 (a) 展示 `rt_function` 后端在 `ray` 融合模式下的注意力计算。在默认关闭算子扩展时，图 (b) 左侧的数字乘积供投影和 QK 共享，右侧的叶表只用于投影。图 (c) 和 (d) 中，橙色和青色分别追踪同一次命中返回的高、低两段。

## 相同的键如何共享分数

图 (a) 中，六个位置的量化键包依次为 $A,B,A,C,B,A$。假设三个代表分数为 $\ln 2,0,\ln 3$，把分数分发回六个位置再做 softmax，权重就是 $(2,1,2,3,1,2)/11$。同一查询头只做三次点积，三个 $A$ 对应的 $V_1,V_3,V_6$ 仍分别参与输出。

写入历史时，射线在包围体层次结构（BVH）中查找候选，着色器逐字核验完整键包。读取时，每类取最早可见的位置作为代表。若 $n$ 个可见位置有 $k$ 种键包，每个查询头需要 $k$ 次点积。所有键都不同时，仍要计算 $n$ 次。

在适用的数值区间内，一次三角形命中可以同时给出指数 $E_j$ 及其与值块尺度乘积 $E_j d_j$ 的近似值。默认由着色器累加分母和各通道的加权值。存在输出门时，归一化与门控可合并到一次求交中。

## Cached RT Tree 如何复用乘积

**启动时建数字表。** 16 次求交生成 64 项 $T[j]=12j$。将 24 位有效数拆成四个六位数字，着色器查表后移位相加，就能恢复有效数的 12 倍。投影和查询与键的点积（QK）都能复用这些数字乘积。

**逐行建叶表。** NVFP4 每 16 列为一组，第 $j$ 列与第 $j+8$ 列配对。每列有 8 种权重幅值，配上两种相对符号，每对输入只需 $8\times8\times2=128$ 个定点结果。每个结果称为一个叶值 $L$。不同输出通道用各自的权重码选择叶值。

## Geometric 如何在线取值和归约

`geometric` 沿用 `cached` 的定点公式、配对方式和槽号。两者的区别在于叶值存在哪里，以及如何把选中的叶值加起来。

| 阶段 | `cached` | `geometric` |
|---|---|---|
| 存储 | 每个叶值占一个 32 位整数 | 拆成 $L=8192h+\ell$，把两段编码到同一个三角形 |
| 在线读取 | 着色器按槽号读取整数 | 一次命中的距离 $t$ 和重心坐标 $u$ 给出高低两段，无需再查整数叶表 |
| 组内归约 | 着色器将 8 个带符号整数相加 | 8 次取值后，最多用 $4+2+1$ 次双通道求交分别累加高低段 |
| 跨组与跨块 | FP32 加法 | 着色器对齐有效数，求交相加，再由着色器舍入 |

**几何叶缓存只改变投影树。** 着色器仍负责建表、选码、核验命中、恢复尺度和舍入。在线 QK 和注意力值聚合（PV）由 `--rt-ops` 独立控制。

宽度为 2048 时，每行整数叶表占 512 KiB，几何顶点占 4.5 MiB，另需加速结构和构建工作区。几何路径逐行重建加速结构，同一行的多个投影可以共享。矩阵形状、数值范围或工作区不满足条件时，运行时会切换实现。

## 七个可选算子

`--rt-tree` 选择投影叶值的表示与归约方式。`--rt-ops` 选择哪些额外计算发射射线。默认 `none` 保持原有算术，也可指定 `all` 或逗号分隔的子集。以下算子共用常驻几何，无需为每个词元重建算子场景。

![固定码对、逆根插值、分数比较、成对缩放与双通道求和在七个算子中的复用](docs/images/rt_operators.png)

[矢量图](docs/images/rt_operators.pdf) · [重绘脚本](docs/figures/research_figure_pipeline/generate_rt_operators.py) · [论文第 6 节](docs/paper/Ray%20Tracing%20Attention.pdf#page=8)

| 开关 | RT Core 求交提供的结果 | 着色器保留的工作 |
|---|---|---|
| `embedding` | 从 64 个静态三角形中命中一个，读出两个 NVFP4 幅值 | 按词元取码，恢复符号和尺度。其他格式沿用原路径 |
| `norm` | 每次归一化由工作组发一条射线，取得逆平方根初值 | 平方和、一次牛顿修正、广播和通道缩放 |
| `rope` | 一次双通道加法同时合并两个旋转坐标 | 相位、正余弦及乘积 |
| `qk` | 在线取得三倍尾数，成对归约代表分数 | 查询舍入、数字选择、对齐与同类分数分发 |
| `pv` | 在双平面路径上对两个值做成对缩放与求和 | 解码、分母归约、调度和单平面回退 |
| `state` | 递推状态的衰减、增量与相加，部分控制投影乘法 | 卷积、点积归约、更新系数与状态读写 |
| `argmax` | 用三角形编号判定哪个词表分数更大 | 有序字编码，同分取较小词元编号 |

算子扩展要求 `--backend rt_function --rt-fusion ray --optimize`。`qk` 还要求 `--mantissa rt`。`state` 会绕过部分批量协作路径。启用更多算子可能增加耗时或改变浮点舍入，射线数也无法直接换算成 RT Core 耗时占比。

## 快速开始

在含 `pyproject.toml` 的仓库根目录执行。需要 Python 3.10+、支持 Vulkan Ray Query 的 GPU 和驱动、Vulkan SDK 及 C++17 编译器。将 `glslangValidator`、`spirv-val` 和 `g++` 加入 PATH。Windows 使用 MinGW 和 Vulkan loader。

将示例路径换成本地模型，选择新的导出目录。已有激活模型时可直接运行 `rt-chat`，默认后端为 `standard`。

```powershell
python -m pip install -e ".[compiler]"
rt-compile "path/to/Qwen3.5-2B-NVFP4.gguf" --output .local/models/chat --activate
rt-chat
```

第一条命令使用整数叶表，第二条打开几何叶读取与归约，第三条在整数叶表上启用七项扩展。将 `all` 换成 `embedding,norm,rope` 即可只开三项。首次运行可能需要编译。`--no-cache` 关闭回复和状态缓存，投影树仍使用自己的叶缓存。

```powershell
rt-chat --backend rt_function --mantissa rt --rt-fusion ray --rt-tree cached --no-shader-fp16 --optimize --no-cache
rt-chat --backend rt_function --mantissa rt --rt-fusion ray --rt-tree geometric --no-shader-fp16 --optimize --no-cache
rt-chat --backend rt_function --mantissa rt --rt-fusion ray --rt-tree cached --rt-ops all --no-shader-fp16 --optimize --no-cache
```

单独指定 `--backend rt_function` 默认使用 `--mantissa shader --rt-fusion off`。在上面的命令中将 `--rt-tree` 改为 `direct`，可用固定系数平面直接求交计算叶值。

| 其他对照 | 计算方式 |
|---|---|
| `--backend rt_function --mantissa rt --rt-fusion hybrid --no-shader-fp16` | RT Hybrid 把 24 位有效数拆成 18 位高部和 6 位低部。一次求交返回三个高部的三倍乘积，着色器补回低位、查表并归约。使用默认的 `direct` 设置。 |
| `--backend shader_tensor` | 支持的预填充投影使用 Vulkan 协作矩阵，可在支持的 NVIDIA GPU 上使用 Tensor Core。单词元解码使用着色器。 |

[模型与导出格式](COMPILER.md) · [运行配置](CONFIGURATION.md) · [正确性与实验设计](TESTING.zh-CN.md)

## 论文与实现

- [Ray Tracing Attention](docs/paper/Ray%20Tracing%20Attention.pdf) 以 RT Core 上完整神经网络前向计算所需的数学算子为主线：第 2 节定义接口与覆盖，第 3–6 节展开几何算术、投影和网络组合，第 7–9 节以因果注意力为算例，第 10–11 节讨论误差与执行开销。
- [Ray-Traced Product Tables for NVFP4 Projections](docs/paper/Ray-Traced%20Product%20Tables%20for%20NVFP4%20Projections.pdf) 比较五路原值恢复、静态网格与单三角形双路直读，也列出常驻推理已用求交执行的算术。论文中的研究建表方案尚未接入常驻推理。
- [键包索引](ray_tracing/native/shaders/resident_rt_function_key_index.comp) · [数字表](ray_tracing/native/shaders/rt_digit_tables.glsl) · [缓存树](ray_tracing/native/shaders/resident_rt_cached_tree.glsl) · [几何取值与归约](ray_tracing/native/shaders/rt_geometric_leaves.glsl) · [原生调度](ray_tracing/native/src/resident_rt_function_runtime.inl)
- [嵌入、归一化与旋转](ray_tracing/native/shaders/resident_rt_math.glsl) · [成对缩放与词表选择](ray_tracing/native/shaders/rt_extended_ops.glsl) · [双通道求和](ray_tracing/native/shaders/rt_two_sums.glsl)
- [论文源码与归档](docs/paper/README.md) · [几何算术](docs/architecture/rt_function.md) · [代码地图](docs/reference/file-map.md)

[Apache-2.0](LICENSE) · [第三方声明](THIRD_PARTY.md) · [NOTICE](NOTICE)
