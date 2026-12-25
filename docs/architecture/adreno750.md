# Adreno 750（Snapdragon 8 Gen 3）适配记录

[测试与实测](../../TESTING.zh-CN.md)

在小米 14 Ultra（`24031PN0DC`，Android 17 / SDK 37，Adreno 750，Vulkan 1.3.128，驱动 `V@0762.49`）上运行 `rt_function` Qwen3.5-2B NVFP4 时，设备能力和驱动行为与桌面 NVIDIA 差别很大。主线实现不包含 Android 专用代码，适配集中在对这些差异的规避上。

## 设备能力

Adreno 750 的 subgroup 固定为 64 lane。128 线程工作组实际包含两个 subgroup，但在缺少 `local_size_x_id` 特化时，`gl_NumSubgroups` 会报告 1，`gl_SubgroupID` 也只取 0 或 1；因此分组计数必须根据工作组大小和 subgroup 大小推导，不能直接相信 `gl_NumSubgroups`。时间戳的有效位为 48 位，求差值时要按 48 位掩码处理。

内存限制比桌面紧：单次分配上限 1 GiB，单个存储缓冲区范围 128 MiB，共享内存 32 KiB，单工作组最多 1024 个 invocation。实现中把词表基行按 64 MiB chunk 绑定，权重按层常驻；历史 key 区域在容量过大时提前报错，并提示降低 `--capacity`。update-after-bind descriptor indexing 可用，加速结构数组上限为 500000。

浮点方面，Adreno 750 支持 FP32 与 FP16（FTZ、RTE 舍入，保留有符号零、Inf 与 NaN），没有 `shaderFloat64`、BF16/FP8 扩展、FP4 ALU 或 cooperative matrix。因此 `rt_function` 的 NVFP4 路径只使用基础整数和 FP32 指令以及可选的 `shaderFloat16`；设备缺少 `shaderFloat16` 时，开启 FP16 选项会直接报错，不会静默降级。

## 驱动编译器规避

以下问题都能在 `vkCreateComputePipelines` 阶段以 `VK_ERROR_UNKNOWN` 或驱动编译器内部崩溃复现，已在主线实现中规避：

1. **动态 `subgroupShuffle`**：NVFP4 表读取改为共享内存表，`group32Sum` 改为共享内存归约树；NVIDIA 的 32-lane 分支保持原样。
2. **条件内的原子操作**：`if (subgroupElect() && count != 0 && atomicAdd(...) > limit) atomicAdd(...)` 会被驱动拒绝；把 `atomicAdd` 提到普通分支内的局部变量 `old` 再判断。
3. **动态选择加速结构数组元素**：`switch` 或 if-else 选择 `accelerationStructureEXT` 数组元素会失败；key-index shader 改用直接索引 `lensAS[bank / 8u]`。
4. **跨函数共享 `rayQueryEXT`**：把 ray query 保持在使用它的函数局部；历史查询、标量查询和主函数各自初始化并读取。
5. **单个循环内两次内联大型 `quantizedWeight`**：驱动会错误编译第二次累加；把 op18 拆成两个独立循环。
6. **大型 shader 中额外常数轴探针**：容易触发 `llvm.qgpu.dynamic.ssbo.index` 错误；保持大 shader 精简，临时探针只放在诊断副本中。

这些改动不改变 NVIDIA 路径的行为。设备上的 shader 输出与主机基线对比时，各层中间结果相对主机约有 0.1% 到 0.6% 的漂移，attention 诊断约 1.8%，但贪心 token 序列保持一致。

## 已验证结果

Qwen3.5-2B NVFP4 有 24 层（6 层全注意力加 18 层循环层），隐藏宽度 2048，FFN 宽度 6144，词表 248,320，权重采用 E2M1 与 UE4M3 组尺度。使用 `rt_function` 跑 Attention、MLP 与 LM Head 的结果如下：

| 项目 | 结果 |
|---|---|
| Worker 初始化（38 个 SPIR-V 模块） | 约 78 秒 |
| 5-token prefill | 175 ms（GPU） |
| 12-token decode | 1799 ms（约 6.7 token/s） |
| 12 个贪心 token | 与主机 RTX 及 llama.cpp 参考完全一致 |
| `rt` 尾数路径元数据 | `geometry_mantissa_backend=rt`、`geometry_dot_method=nvfp4_triangle_table`、`geometry_nvfp4_tables=true` |
| RT 查询计数（`--query-stats`） | prefill 后 7,476,014；12 token 后 28,424,027 |

主机上的 shader 输出与适配前基线逐位一致；设备端同时验证了 `shader` 与 `rt` 两种尾数路径，两者的 12 个贪心 token 都与主机一致。依赖 32-lane 假设的旧版分组 Attention 与透射 MLP shader 不在 Adreno 已验证路径内，仍保持原实现。`--shader-fp16` 已在主机 RTX 5060 Ti 上验证生成一致，但在 Adreno 750 上的速度尚未测量。

## 验证方式

Windows 主机与设备之间使用 `adb` 端口转发和 arm64 relay daemon 传输二进制协议，避开 `adb` 文本模式对换行字节的改写。最小探针用于先确认 subgroup 语义、描述符布局和 shader 阶段，再进行完整模型对照；相关脚本、设备端 worker、SPIR-V 目录和模型资产位置保留在本地工作区。
