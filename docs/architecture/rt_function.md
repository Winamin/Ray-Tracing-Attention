# rt_function：几何运算与执行路径

[Adreno 750 适配](adreno750.md) · [测试与实测](../../TESTING.zh-CN.md) · [论文 PDF](../paper/Ray%20Tracing%20Attention.pdf)

`rt_function` 让 Vulkan 的射线求交直接参与大模型推理。RT Core 负责遍历 BVH，返回命中距离、重心坐标和图元身份；Shader 把 FP32 操作数编码成射线，维护乘积表与等价类，并在命中返回后完成查表、核验和 FP32 累加。它覆盖 Attention 的投影与 QK、softmax、完整 V 聚合，MLP 的 SwiGLU，以及 LM Head 的词表读出。运行时用 `rt-chat --backend rt_function` 选择这条路径。

## 架构总览

```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart LR
    state[状态与归一化] --> proj[NVFP4 投影]
    proj --> attn[Attention]
    attn --> out[输出投影与残差]
    out --> mlp[MLP]
    mlp --> next[下一层 / 最终归一化]
    next --> head[LM Head]
    head --> token[选中 token]
    token -->|输入选中 token| state
    rt[RT 算术空间] -.-> proj
    rt -.-> attn
    rt -.-> out
    rt -.-> mlp
    rt -.-> head
```

实线是模型状态与计算的主路径，虚线表示各阶段共享同一套常驻算术空间。Attention 与 MLP 的投影、QK/softmax/PV、SwiGLU 和词表读出都调用这套空间；词嵌入、RMSNorm、Q/K 归一化、RoPE、历史打包以及递推层状态更新仍沿用源路径。

## 常驻算术空间

常驻 worker 初始化时建立一个 TLAS，下面连接五个固定三角形 BLAS，所有层、注意力头和 token 共用同一份；构建期间的 scratch 在完成后释放。五个场各自承担一类运算：

- 斜率面 `z = y` 负责加减和除法：对齐尾数后，同号相加、异号相减都落在该平面上，除法直接在平面上求 `t = a / b`。
- 单位面 `z = 1` 用来求倒数 `1 / b`，和斜率面配合完成乘法 `a / (1 / b)`。
- 指数带由 4096 段 `z = 2^x, x ∈ [-1, 1]` 的三角带拼成，给出 `rtExp` 的线性插值。
- 比较面是 `z = x` 与 `z = y` 两个平面，利用最近命中返回最小或最大值，用于 softmax 参考值和规模选择。
- 尾数三角形是一个直角三角形，直角边 `L = 32 / 3`，一次命中返回三个尾数的 `3m` 倍数。

每个场对应一个 instance，shader 会核对 instanceCustomIndex 与 primitive index。没有命中或索引越界时，错误会写入状态缓冲区，而不是悄悄返回一个看似合理的结果。

## 数值原语

FP32 的符号、尾数和二进制指数由 shader 用整数位操作拆开，并归一化到局部有限区间。各原语把尾数送进几何场，取回 `t` 后再用整数指数缩放恢复 FP32；加减、乘除和指数插值不依赖 shader 浮点乘加作为数值后备。指数带和三角形求交本身带有 FP32 近似误差，因此结果不承诺与源模型或原生 `exp` 逐位一致。

乘法先生成可复用的倒数乘数，再用斜率面相乘；除法直接求尾数商。`rtSigmoid` 和 `rtSwiGLU` 用这些原语组合，没有把 shader 的 `exp`/`pow` 当作数值后备。

尾数三角形是 NVFP4 与通用点积的共同入口。对三个归一化尾数 `m0, m1, m2 ∈ [1/2, 1)`，射线从 `(m1, m2, -m0)` 沿 `(0, 0, L)` 发射，命中时：

```text
t = m0 / L,   u = m1 / L,   v = m2 / L
32 (t, u, v) = 3 (m0, m1, m2)       (L = 32 / 3)
```

`rtMantissaTriple()` 由编译期开关选择：`--mantissa shader`（默认）返回 `3.0 * vec3(m0, m1, m2)`，不发射射线；`--mantissa rt` 使用尾数三角形求交。

## NVFP4 投影

E2M1 权重有 8 个非负幅度，输入为 `x` 时乘积表为 `T(x) = (0, x/2, x, 3x/2, 2x, 3x, 4x, 6x)`，其中 `3x` 来自 `rtMantissaTriple`。`buildTable` 每次处理三个坐标：把输入归一化到尾数并记录指数，调用一次 `rtMantissaTriple`，然后恢复符号和指数写入表的八个位置。表按列块存放；同一输入的多行权重和同输入投影共享一张表：Q/K/V 与输出门共用归一化输入，MLP 的 gate/up 共用一张、down 为激活另建一张，LM Head 为最后一个 token 建词表投影表。

每个输出行以 128 列为单位保留 FP32 部分和，最后做行归约；每组 16 个权重的部分和再乘以 UE4M3 组尺度。默认路径用 FP32 做组内累加；`--shader-fp16` 改为用 `float16_t`/`f16vec` 累加，组结束时转回 FP32 再与尺度做 fma。因为 FP16 表项要容纳 `6|v|`，幅度达到 8192 的列块会回退到安全的 FP32 路径。不满足普通指数范围的列块（例如 `|x| < 2^-125` 或 `|x| >= 2^108`）也会标记为 wide tile 并改走定点重算。

多 token 投影有 batch 2、4、8 三个专用版本，让不同数量的 token 共享同一张表，由运行时的形状选择决定使用哪一个。通用系数则走 `rtDotPair`：它把权重的 24 位有效数字舍入到 8 位，拆成四位 base-4 数字，每个数字从 `{0, m, 2m, 3m}` 中选取，再由 `rtDigitProduct` 汇合。

## 一次前向里的路径

### Attention

源路径先完成 RMSNorm、Q/K 归一化、RoPE、历史打包和递推状态更新，再把准备好的状态交给几何后端。Q/K/V 与输出门投影共享同一张 NVFP4 输入表，结果写入各自的常驻缓冲区。

历史写入后，key-index shader 按量化 K 包的精确内容建立等价类：类别目录与批内临时目录分别放在两个 BVH 中，候选还要经过逐字核验。默认的 `--optimize` 路径直接从环槽位枚举有效因果位置，不再发射历史微射线；关闭优化时才改走不可变历史 BLAS 的 16 位置微射线。QK 只对每个等价类的代表计算一次，再把分数广播回全部因果位置，所以完全相同的 K 包共享分数时仍保留所有位置的贡献。

softmax 的参考值与最大值来自比较面，相减、指数和除法使用 RT 原语；分母的跨 lane 归约在 shader 中用共享内存 FP32 加法树完成，未来位置写零。V 聚合为每个输出坐标保留独立累加器，概率先准备成乘数再复用；可选的输出门用 `rtSigmoid`。输出投影和残差分别使用投影表和 `rtAdd`。

### MLP

gate 与 up 共享输入乘积表并写回同一组中间结果，`rtSwiGLU` 生成激活；down 为激活建立新表并加残差。NVFP4 权重直接查表；其他格式沿用通用系数解码与 `rtDotPair`。

### LM Head

LM Head 在最后一个 token 上为词表建立投影表，逐行打分后用比较面做最大值选择，并列时保留较小的 token ID。回复缓存命中时直接推进已验证的路径，不重新计算投影；未命中时，选中的 token 会被送回原生 worker 准备下一状态。

## 常驻优化与查询计数

默认的 `--optimize` 路径做三件事：历史直接枚举有效环槽位、词表场景延迟构建、省略逐查询计数。使用 `--no-optimize` 会恢复不可变历史 BLAS 与 16 位置微射线、立即构建词表场景，并始终记录查询计数。这个开关影响 shader 编译和构建缓存，因此切换后第一次启动会重新构建 worker。

需要统计射线数时用 `--query-stats`。shader 先在 invocation 内累计，再经工作组共享树汇合，最后才更新全局计数器，避免每条射线竞争同一个原子。性能测量时应保持关闭；关闭优化时计数会始终开启。

## 调试入口

`RTFunctionRuntime` 不加载语言模型资产，直接验证同一套算术空间：

```python
with RTFunctionRuntime() as runtime:
    sums = runtime.arithmetic('sum', inputs)
    probabilities = runtime.arithmetic('softmax', scores)
    linear = runtime.arithmetic('matmul', inputs, weights)
    mlp = runtime.mlp(inputs, gate_weights, up_weights, down_weights)
    attention = runtime.attention(queries, keys, values)
```

矩阵权重按 `[输出维度, 输入维度]` 提交；MLP 返回中间激活和输出，不加残差；Attention 接收单头 Q/K/V 并返回权重和输出，不自动添加因果 mask、RoPE、GQA 或输出 gate。返回值包含实际射线数、空间构建次数、常驻载荷、指数段数和 GPU 时间。原生入口为 `--rt-function-worker`。

## 边界与精度

RT 提供求交结果；建表、命中核验、查表、同步和 FP32 部分和累加仍在 shader 执行，不能把整个模型描述成“全部算术都在 RT 上完成”。词嵌入、RMSNorm、Q/K 归一化、RoPE、历史打包与递推层更新没有迁移到几何路径。

指数是 4096 段折线，通用点积把系数有效数舍入到 8 位，三角形求交本身也有 FP32 误差，因此不同后端、不同归约顺序不保证逐位一致。验证以固定输入对比和端到端 token 序列为准；NVIDIA 与 Adreno 750 的结果分别见[测试与实测](../../TESTING.zh-CN.md)和[Adreno 750 记录](adreno750.md)。
