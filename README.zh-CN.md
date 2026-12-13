# Ray Tracing Attention

[English](README.md) | [简体中文](README.zh-CN.md)

![rt_geometry 推理流程](docs/images/ray_tracing_attention_workflow.png)

*图中 b 展示早期的双系数平面实现。当前投影使用下文的尾数三角形。*

**用常驻几何场的射线求交计算注意力、SwiGLU 和词表读出，并连接完整模型状态与原生 token 输出。**

Ray Tracing Attention（RTA）是面向大语言模型的 Vulkan 推理栈。统一编译器读取 GGUF 和 Hugging Face safetensors，支持 Q4_K、Q6_K、NVFP4、BF16、FP16 和 F32 系数。NVFP4 投影在导出时按行分块，保留原始权重码和尺度。指定张量也可导出为 FP16。QwenFlash 9B 与 Qwen3.5 2B 的零训练转译和原生生成已在默认后端验证。

`rt_geometry` 后端复用一套算术 BVH。对于分块存储的 NVFP4 投影，每个输入向量建一次乘积表，所有输出行都可复用。输入相同的投影也可共用一张表。按下文安装编译依赖后，可用以下命令运行 NVFP4 模型。

```powershell
rt-compile "path/to/QwenPaw-Flash-9B-NVFP4.gguf" --output .local/models/qwenpaw-nvfp4
rt-chat --asset .local/models/qwenpaw-nvfp4/optical_model.bin --attention-backend rt_geometry --mlp-backend rt_geometry
```

默认后端为 `standard`。Attention 和 MLP 可分别选择，任一侧启用几何路径时也会启用几何 LM Head。

## 算术如何进入几何

射线原点、方向与场身份编码操作数。三角形命中给出射线参数 $t$、两个重心坐标 $u,v$ 和图元身份 $\iota$。

$$
\mathcal Q_{\mathcal F}(\mathbf o,\mathbf d)=(t,u,v,\iota),\qquad
\mathbf r(t)=\mathbf o+t\mathbf d.
$$

一个 TLAS 组织五类算术场，跨层、查询头和 token 复用。标量算子读取 $t$ 或命中身份，矩阵乘积表同时读取 $t,u,v$。

| 运算场 | 几何 | 命中用途 |
|---|---|---|
| 和与商平面 | $z=y$ | $t=a+b$、$t=a-b$、$t=a/b$ |
| 单位平面 | $z=1$ | 准备可复用倒数 $1/b$ |
| 指数条带 | $[-1,1]$ 上的分段三角形 | 插值近似 $2^x$ |
| 比较面 | $z=x$ 与 $z=y$ | 最近命中身份选择操作数 |
| 尾数三角形 | 位于 $z=0$ 的直角三角形，两直角边长 $L=32/3$ | 理想运算下 $32(t,u,v)=3(m_0,m_1,m_2)$ |

例如，$\mathbf o=(0,b,-a)$、$\mathbf d=(0,0,1)$ 在 $z=y$ 上返回 $t=a+b$。方向改为 $(0,0,b)$，从 $(0,a,0)$ 出发则返回 $t=a/b$。乘法先由单位面取得 $1/b$，再由斜面返回 $a/(1/b)$。比较根据符号与方向保留命中身份对应的原值。

### 一次三角形命中处理三个输入坐标

设三个输入的归一化正尾数为 $m_0,m_1,m_2\in[1/2,1)$。着色器从 $(m_1,m_2,-m_0)$ 沿 $(0,0,L)$ 发射垂直射线。命中时 $-m_0+tL=0$。三角形顶点为 $(0,0,0)$、$(L,0,0)$、$(0,L,0)$，所以 $u=m_1/L,\ v=m_2/L$。将三个返回量乘以 32 即得到 $3m_0,3m_1,3m_2$，随后分别恢复各输入的符号和二进制指数。

### NVFP4 投影如何跨行复用

每个 E2M1 权重由一个符号和八种幅值之一表示。对于激活值处在常规范围内的列块，着色器为每个坐标 $x_j$ 构造乘积表。

$$
T_j=(0,\ x_j/2,\ x_j,\ 3x_j/2,\ 2x_j,\ 3x_j,\ 4x_j,\ 6x_j).
$$

宽度为 $K$ 的输入向量，每个 token 的建表成本是 $\lceil K/3\rceil$ 次算术射线查询。处理一组 16 个权重时，32 个子组通道每次载入四个输入坐标的全部八项。各输出行按权重码从子组寄存器中选取乘积、恢复权重符号，再将组内和乘以该组的 UE4M3 尺度。每 128 列产生一个 FP32 部分和，最后按行归约。gate 和 up 共用一张输入表，词表输出头只为每批最后一个 token 建表，逐 token 生成时则每步建表一次。

### 其他系数格式与历史包

动态系数和既有模型包使用通用 `rtDotPair`。它将归一化权重有效数舍入到 8 位，把四个四进制数位分别展开为 $0,m,2m,3m$ 的组合，其中 $3m$ 来自同一尾数三角形。Q4_K 和 Q6_K 按原块尺度解码。历史包继续按 Q4_K 存储键，按 Q6_K 存储值。

## 单层的执行路径

![rt_geometry 的 Attention 与 MLP 算子](docs/images/ray_tracing_attention_layer_detail.png)

对同时选择两个几何后端的完整注意力层：

1. **准备输入。** 词嵌入、RMSNorm、RoPE、Q/K 归一化与历史量化仍走源路径，交给几何路径一份准备好的状态与历史包。
2. **QKV 投影。** 分块存储的 NVFP4 Q、K、V 和输出门控矩阵共用归一化输入的乘积表，各自写入对应缓冲。
3. **历史更新。** 准备好的 K/V 写入因果历史包，已经在同一位置的缓存包直接复用。所有层和时间段共用一个固定的 16 平面历史 BVH，按命中偏移定位对应的 token。
4. **因果 QK。** 写入 K 时，射线查询在各层自己的 BVH 中查找已有等价类，并在临时 BVH 中查找同批更早的条目。单 token 写入先检查待合并的小表，每累计 16 次单 token 写入或完成一个多 token 批次后重建常驻目录。着色器逐字核验量化 K，完全匹配后才确认命中。每条历史射线覆盖最多 16 个位置，返回所有查询头共用的已核验槽位。每个头按保存的类 ID 选取可见代表，通过算术 BVH 每类打分一次，再在 softmax 前把分数回填到原 token 位置。
5. **softmax。** 最大值通过比较面与共享树选出，平移后的指数通过指数条带求值，分母通过 FP32 树求和，概率通过 `rtDivide()` 归一化。未来位置写入零权重。
6. **值聚合。** 每个输出坐标保留独立的 FP32 累加器，累加几何乘积；概率准备一次倒数后供头宽的两半复用。可选输出门控在结果离开注意力缓冲前应用 `rtSigmoid()`。
7. **输出投影与残差。** 投影读取注意力输出，再由 `rtAdd()` 加上残差。
8. **MLP。** NVFP4 gate 和 up 投影共享输入表。up 这趟对已存的 gate 值应用 `rtSwiGLU()`，down 为激活值重新建表，再通过 `rtAdd()` 加上残差。
9. **LM Head。** 原生 worker 核验词表覆盖并为输出行打分。NVFP4 输出头按块查表。跨工作组的比较归约选出 token，logits 相等或正负零并列时按原 token ID 顺序处理，结果逐 token 输出到 CLI。

### 仍在源路径上的部分

几何路径覆盖投影、QK、softmax、完整 V 聚合、注意力门控、MLP、残差和词表读出。词嵌入、RMSNorm、Q/K 归一化、RoPE、历史打包、分词与递推状态更新沿用原实现。递推层的 NVFP4 输入和输出投影也可使用分块查表。

## 数值语义

NVFP4 投影直接使用模型中的 E2M1 权重码与 UE4M3 组尺度。结果还会受 FP32 求交精度、组内累加和分块归约顺序影响。若存在绝对值小于 $2^{-125}$ 或大于等于 $2^{108}$ 的非零有限输入，或 FP32 归约溢出，着色器会从原始 FP32 激活和打包权重重新计算整行。带符号的定点整数累加器保留不同数量级的乘积，抵消后只对最终和舍入一次。通用点积将权重有效数舍入到 8 位，softmax 通过指数条带插值。

## 核心能力

- **统一模型编译。** GGUF 文件与 Hugging Face safetensors 目录共用一个入口。模型规格描述词表、头维度、GQA、层顺序、RoPE 与递推状态，原生管线按该规格构建。
- **几何 Attention 与 MLP。** 射线查询因果历史、算术场和词表覆盖。NVFP4 投影将每次算术命中的结果复用于多行权重。
- **经过校验的回复缓存。** 已校验的回复与后继地址写入因果答案树。完整命中时复用已校验路径，直接输出缓存 token，不执行前向传播；新分支执行前向传播。
- **GPU 常驻执行。** 模型中间信号留在 GPU，原生 worker 连续生成。输入词嵌入与 LM Head 只保存一份原始载荷。
- **真正逐 token 流式。** 模型生成一个 token，CLI 立即接收并刷新。底部状态行展示 RT 查询计时、GPU 传感器、生成速度和显存；输入 `/fx` 展开详细报告。

## 开始使用

安装 Python 3.10+、支持 Vulkan ray query 的显卡驱动、Vulkan SDK 与 C++17 编译器。将 `glslangValidator`、`spirv-val` 和 `g++` 放入 PATH；Windows 使用 MinGW 工具链与 Vulkan loader。

```powershell
python -m pip install ".[compiler]"

rt-compile "path/to/model.gguf" --output .local/models/chat --activate
rt-chat
```

也可以直接编译 safetensors 模型目录：

```powershell
rt-compile "path/to/hf-model" --output .local/models/chat-hf
rt-chat --asset .local/models/chat-hf/optical_model.bin
```

源码入口为 `rt_chat.cmd`、`rt_compile.cmd`，以及 `python -m ray_tracing.runtime.cli`、`python -m ray_tracing.compiler`。

```powershell
rt-compile "path/to/model.gguf" --inspect
rt-build .local/models/chat
rt-compile "path/to/model.gguf" --output .local/models/chat-f16 --fp16 --fp16-scope geometry
rt-chat --prompt "请写一个 Python 二分查找函数" --max-tokens 256
rt-chat --prompt-file task.txt --jsonl
rt-chat --capacity 1024 --profile --no-cache
rt-chat --attention-backend rt_geometry --mlp-backend rt_geometry
```

`--activate` 设置本机默认模型；`RT_MODEL` 指定模型目录，`RT_HOME` 指定本地资产与编译缓存目录。原生构建按模型规格和源码指纹复用。默认生成预算为 **65536 token**。

## NVFP4 实测

两组使用同一份已编译的 QwenPaw-Flash-9B NVFP4 模型和同一条提示词，显卡为 GeForce RTX 5060 Ti，NVIDIA 驱动版本为 621.47。每轮预填充 24 个 token，生成 16 个 token，关闭缓存。表中取首轮之后三次重放的中位数。请求吞吐覆盖预填充和生成。

| 指标 | Attention 和 MLP 均为 `rt_geometry` | Attention 和 MLP 均为 `standard` |
|---|---:|---:|
| GPU 预填充（ms） | 232.99 | 115.51 |
| GPU 解码（token/s） | 46.81 | 9.05 |
| 请求吞吐（token/s） | 26.71 | 8.45 |

同一后端每次运行生成的序列一致。两组的前 3 个生成 token 相同，第 4 个开始不同（`rt_geometry` 为 `98435`，`standard` 为 `96050`）。

将 `--asset` 指向编译后的 NVFP4 模型。将 `$backend` 改为 `standard` 后重复运行，即可获得对照结果。

```powershell
$backend = "rt_geometry"
rt-chat --asset "path/to/compiled-nvfp4/optical_model.bin" --attention-backend $backend --mlp-backend $backend `
    --capacity 512 --prefill-batch 512 --prefill-matrix-rows 8 --batch 16 --max-tokens 16 `
    --no-cache --no-stream --no-live --no-log --json --benchmark 3 --prompt "用三句话解释为什么三角形求交可以代替乘法。"
```

## Q4_K / Q6_K 历史实测

第一张表最早发布于 `5af3e3f`，在 `d8e86c2` 沿用，使用 RTX 5060 Ti 和 9B Q4_K / Q6_K 模型。测量时间早于 NVFP4 `rt_geometry` 实现。普通生成统计 GPU 解码，Tree 重放统计从缓存逐 token 返回已验证回复的速度。

| 工作负载 | 实测结果 |
|---|---:|
| 二分查找任务，128 token，普通生成 GPU | 38.48 token/s |
| 128-token 因果 Tree 重放，CLI 逐 token 返回缓存 | 11960 token/s |
| 同一重放，包含前缀恢复的完整请求 | 10014 token/s |
| 128 次 Tree 命中，生成 GPU 合计 | 1.473 ms |
| 25-token prefill，GPU | 70.53 ms |
| 256-token prefill，GPU | 91.18 ms · 2808 token/s |
| 1024-token prefill，GPU | 375.40 ms · 2728 token/s |

四轮代码分析使用 QwenFlash 9B、`grouped_rt` Attention 和 `standard` MLP。任务读取当前项目的运行时、构建器、Attention 求交与等价判重、因果缓存源码，依次分析启动与构建复用、查询粒度、完整包与列等价、缓存分支并 review。每轮核验回执进入下一轮上下文，输入由实际源码与前轮回复组成。请求耗时包含前缀处理和完整生成，词元化在请求前完成。

| 轮次 | 实际代码分析任务 | 输入词元 | 输出词元 | 首次分支请求 ms | 同分支缓存重放 ms |
|---:|---|---:|---:|---:|---:|
| 1 | 启动与构建复用 | 1058 | 115 | 5569.80 | 3.18 |
| 2 | Attention 查询粒度 | 2558 | 120 | 7526.86 | 3.60 |
| 3 | 完整包与列等价 | 4096 | 85 | 11424.91 | 3.41 |
| 4 | 因果缓存分支 review | 5792 | 121 | 20799.59 | 4.56 |

## 长上下文与显存

容量扫描使用 Q4_K / Q6_K 模型，Attention 与 MLP 均选 `standard`。BF16 列为按形状计算的 KV 载荷。

| 历史槽位 | RTA 历史包 MiB | BF16 KV 载荷 MiB（公式） | RTA 设备分配 MiB（cache 开/关） | 驱动新增峰值 MiB（cache 开/关） | 同源 Vulkan 新增峰值 MiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 5.53 | 16.00 | 5909.94 / 5909.94 | 6341 / 6387 | 5203 |
| 1024 | 11.06 | 32.00 | 5909.94 / 5909.94 | 6438 / 6367 | 5090 |
| 2048 | 22.12 | 64.00 | 5932.06 / 5932.06 | 6473 / 6452 | 5076 |
| 4096 | 44.25 | 128.00 | 5954.19 / 5954.19 | 6442 / 6388 | 5159 |
| 8192 | 88.50 | 256.00 | 6014.44 / 6014.44 | 6554 / 6260 | — |

| 输入长度（各轮回复结束后统计） | 边界高维行总载荷 | 共享历史块与场景 |
|---:|---:|---:|
| 203 token | 49,152 bytes · 3 个边界 | 3.88 MiB |
| 472 token | 131,072 bytes · 8 个边界 | 9.32 MiB |
| 959 tokens | 229,376 bytes · 14 个边界 | 19.00 MiB |
| 1228 tokens | 311,296 bytes · 19 个边界 | 24.26 MiB |

常驻算术空间本身是五个 BLAS 与一个 TLAS，每个 worker 只构建一次；构建临时区在完成后释放，顶点、实例与加速结构保持常驻。

## 模型与算子

| 接口 | 原生配置 |
|---|---|
| 模型适配器 | Qwen3.5、Qwen3、Llama 的文本模型 |
| 系数格式 | Q4_K、Q6_K、NVFP4（E2M1 权重与 UE4M3 组尺度）、BF16、FP16、F32 |
| 完整注意力 | GQA、偶数头维度 2-256、标准 RoPE 的部分或完整维度、可选 Q/K 归一化与输出门控 |
| 递推层 | 128 维状态头、四阶卷积、可配置共享键头与值头，可选择 NVFP4 分块投影 |
| 隐藏与矩阵列宽 | 256 系数块对齐，独立隐藏、注意力与递推宽度 |
| GGUF 分词 | Qwen2 / Qwen3.5 / Llama 字节 BPE；safetensors 使用源 tokenizer 与 chat template |

新增模型通过源权重适配器与 `ModelSpec` 接入；编译器在写入前验证投影形状、系数格式和算子规格。原生 Shader 的维度、词表大小、层索引与量化管线均来自模型配置。

## CLI

CLI、Python 和原生 worker 默认开启 cache。完整命中复用已经验证的回复与状态路径，新分支执行前向传播；用 `--no-cache` 或 `cache=False` 可显式关闭。
对话默认保持简洁。`/fx` 展示本轮性能，`/rt` 展示 RT 状态，`/memory` 展示显存，`/log` 显示日志路径。`/continue N` 续写，`/retry` 重放，`/tokens N` 设置预算，`/paste` 与 `/end` 输入多行任务，`/save` 与 `/load` 保存、恢复会话。

## 源码布局

项目目录为 `Ray Tracing Attention`，其中 `ray_tracing/` 是共用模型编译器和原生运行包。安装和命令在项目根目录执行。

```text
Ray Tracing Attention/
  README.md                     英文首页：原理、使用方式与实测表现
  README.zh-CN.md               中文版 README
  pyproject.toml                安装配置与命令入口
  LICENSE / NOTICE              Apache-2.0 与版权声明
  THIRD_PARTY.md                第三方组件声明
  rt_chat.cmd / rt_compile.cmd  Windows 入口
  ray_tracing/
    compiler/                   源权重适配器、规格、转译与构建
    runtime/                    CLI 入口、对话会话、终端显示、原生协议与遥测
    native/src/                 Vulkan 引擎、几何场景、共享因果缓存
    native/shaders/             RT 算术场与模型 Shader
    native/include/             Vulkan 头文件
  docs/images/                  架构图 PNG
  docs/paper/images/            论文用图的 PDF
  docs/paper/                   成品论文 PDF
  .github/workflows/            源码语法与打包检查
  .local/                       本机模型、工具、构建缓存与会话
```

许可证：[Apache-2.0](LICENSE)。第三方组件的原始声明保存在 [THIRD_PARTY.md](THIRD_PARTY.md) 与 [NOTICE](NOTICE)。
