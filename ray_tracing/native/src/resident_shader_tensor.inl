// Included by Resident after the NVFP4 matrix descriptors. Select one
// path for a group sharing an input. No probe dispatch or CPU readback
// occurs in the inference loop.
struct TensorTile
{
    uint32_t channels, tokens, columns, threads;
    VkPipeline single{}, paired{};
};
// Use full 32-channel panels. A 16-channel workgroup produced incorrect
// vector decode results on the tested Blackwell driver.
std::array<TensorTile, 3> tensorTiles{{{32u, 32u, 32u, 256u}, {32u, 64u, 32u, 256u}, {32u, 128u, 32u, 256u}}};
VkPipeline tensorPack{};
uint64_t tensorDispatches{}, tensorAttentionDispatches{};

VkPipeline residentArithmeticPipeline(const char *name, uint32_t stage, uint32_t tile)
{
    return e.pipeline(name, layout, stage, tile, 0xffffffffu, wordTile, 128u, featureTile, 1u, 4u);
}

void initializeTensor()
{
    if (!RT_SHADER_TENSOR || !nvfp4Table || !wideCooperative || !matrixPack) return;
    tensorPack = e.pipeline("resident_shader_tensor_pack", layout, 0u, 1u, 0xffffffffu, wordTile, 128u, featureTile);
    ownedCooperative.push_back(tensorPack);
    for (auto &tile : tensorTiles) {
        if (!e.supportsWorkgroup(tile.threads, 0u) || (tile.tokens > 32u && workRows <= tile.tokens / 2u)) continue;
        auto create = [&](uint32_t paired) {
            VkPipeline handle = e.pipeline("resident_nvfp4_cm2", layout, paired, tile.channels, tile.tokens,
                                           wordTile, tile.threads, featureTile, tile.columns, 4u);
            ownedCooperative.push_back(handle);
            return handle;
        };
        tile.single = create(0u);
        tile.paired = create(1u);
    }
}

bool projectTensor(VkCommandBuffer c, ResidentConfig cfg, std::initializer_list<uint32_t> matricesToProject,
                   uint32_t cols, VkDescriptorSet selected)
{
    const uint32_t first = *matricesToProject.begin();
    if (first == nvHead || cfg.rows < 12u) return false;
    const auto &tile = tensorTiles[cfg.rows <= 32u ? 0u : cfg.rows <= 128u ? 1u : 2u];
    const bool paired = first == nvGate && matricesToProject.size() == 2u;
    VkPipeline pipeline = paired ? tile.paired : tile.single;
    const uint32_t groups = nvfp4Tiles(cfg.rows, tile.tokens);
    const uint32_t padded = groups * tile.tokens;
    if (!pipeline || cols % (2u * tile.columns) || groups > deviceLimits.maxComputeWorkGroupCount[1] ||
        padded > deviceLimits.maxComputeWorkGroupCount[0] || uint64_t(padded) * cols * 2u > wordDecoded->size ||
        uint64_t(cfg.rows) * sizeof(float) > nvfp4Table->size)
        return false;
    for (uint32_t index : matricesToProject) {
        if (!hasNVFP4(cfg.layer, index)) continue;
        uint32_t rows = nvfp4Rows(cfg.layer, index);
        if (rows % tile.channels || rows / tile.channels > deviceLimits.maxComputeWorkGroupCount[0]) return false;
    }

    cfg.index = first == nvOutput ? 1u : first == nvDown ? 2u : 0u;
    cfg.checkpoint = cols;
    cfg.padding0 = 2u;
    bindCompute(c, tensorPack, selected);
    vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
    vkCmdDispatch(c, padded, 1u, 1u);
    syncCompute(c);
    bindCompute(c, pipeline, selected);
    for (uint32_t index : matricesToProject) {
        if (!hasNVFP4(cfg.layer, index) || (paired && index == nvUp)) continue;
        const uint32_t rows = nvfp4Rows(cfg.layer, index);
        if (!rows) continue;
        cfg.index = index;
        vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
        vkCmdDispatch(c, rows / tile.channels, groups, 1u);
        if (geometryQueryStatsEnabled) ++tensorDispatches;
    }
    syncCompute(c);
    return true;
}

bool tensorAttention(VkCommandBuffer c, ResidentConfig cfg)
{
    // Only a validated, nonrotating prefix can use the dense causal mask.
    // Keep the ring-indexed FP32 path for single rows, diagnostics and tails.
    if (!RT_SHADER_TENSOR || !prefillScratchAttention || cfg.rows < 96u || cfg.checkpoint != 0u) return false;
    auto selected = layerSets[cfg.layer];
    uint32_t epoch = recordPrefillDecodedHistory(c, cfg, selected);
    if (!epoch) return false;
    cfg.checkpoint = epoch;
    bindCompute(c, prefillScratchAttention, selected);
    vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
    vkCmdDispatch(c, RT_ATTENTION_HEADS, (cfg.rows + 63u) / 64u, 1u);
    syncCompute(c);
    if (geometryQueryStatsEnabled) ++tensorAttentionDispatches;
    return true;
}
