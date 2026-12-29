static constexpr uint32_t geometryKeyMergeInterval = 16u;

// These indices are shared with resident_rt_function_nvfp4.comp and the asset descriptors.
enum NVFP4Matrix : uint32_t { nvQuery, nvKey, nvOutput, nvGate, nvDown, nvUp, nvAttentionGate, nvHead, nvValue };
static constexpr uint64_t pairCodeBytes = RT_PAIR_CODE_WORDS * sizeof(uint32_t);
static constexpr uint64_t treeDigitBytes = RT_CACHED_TREE ? RT_TREE_TABLE_WORDS * sizeof(uint32_t) : 0u;
static constexpr uint64_t leafAddressBytes = RT_GEOMETRIC_TREE ? sizeof(VkDeviceAddress) : 0u;
static constexpr uint64_t pairPrefixBytes = pairCodeBytes + treeDigitBytes + leafAddressBytes;
static constexpr uint32_t nvfp4TableWords = 2u; // compact (v, 3v) table per coordinate
static constexpr uint64_t pairTableWords(uint32_t cols) { return uint64_t(cols / 2u) * RT_PAIR_CACHE_ROUTES; }
static constexpr uint32_t nvfp4AttentionInputMask = (1u << nvQuery) | (1u << nvKey) | (1u << nvAttentionGate) | (1u << nvValue);
static constexpr uint32_t nvfp4Tiles(uint32_t count, uint32_t width) { return count / width + uint32_t(count % width != 0u); }
static constexpr uint32_t nvfp4BuildGroups(uint32_t cols) { return nvfp4Tiles(cols, RT_NVFP4_COLUMN_TILE * RT_PRODUCT_COORDINATES); }

uint32_t nvfp4Columns(uint32_t layer, uint32_t matrix) const
{
    if (matrix == nvDown) return MODEL_FF;
    if (matrix == nvOutput) return fullLayer(layer) ? MODEL_Q : MODEL_S;
    return MODEL_D;
}

uint32_t nvfp4Rows(uint32_t layer, uint32_t matrix) const
{
    bool full = fullLayer(layer);
    switch (matrix)
    {
    case nvQuery: return full ? MODEL_Q : RT_STATE_KEY_WIDTH;
    case nvKey: return full ? MODEL_GQA : RT_STATE_KEY_WIDTH;
    case nvAttentionGate: return full ? RT_ATTENTION_GATE * MODEL_Q : MODEL_S;
    case nvValue: return full ? MODEL_GQA : MODEL_S;
    case nvGate:
    case nvUp: return MODEL_FF;
    case nvHead: return MODEL_V;
    default: return MODEL_D;
    }
}

bool supportsNVFP4Shape(uint32_t rows, uint32_t cols) const
{
    uint64_t maxWords = deviceLimits.maxStorageBufferRange / sizeof(float);
    uint32_t columnTiles = nvfp4Tiles(cols, RT_NVFP4_PLANES ? RT_PAIR_COLUMNS : RT_NVFP4_COLUMN_TILE);
    return rows && cols && cols % RT_NVFP4_BLOCK_COLUMNS == 0u
        && (RT_NVFP4_PLANES || (nvfp4Tiles(rows, RT_NVFP4_TILE_ROWS) <= deviceLimits.maxComputeWorkGroupCount[0]
                                && nvfp4BuildGroups(cols) <= deviceLimits.maxComputeWorkGroupCount[0]))
        && columnTiles <= deviceLimits.maxComputeWorkGroupCount[2]
        && uint64_t(cols) * nvfp4TableWords <= maxWords && uint64_t(rows) * columnTiles <= maxWords;
}

void allocateNVFP4(const std::vector<uint32_t> &p)
{
    if (!subgroupShuffle && !RT_NVFP4_PLANES) return;
    nvfp4BatchWidth = deviceLimits.maxComputeWorkGroupInvocations >= 256u && deviceLimits.maxComputeWorkGroupSize[0] >= 256u ? 256u : 128u;
    if (const char *value = std::getenv("RT_NVFP4_BATCH_WIDTH"))
    {
        const std::string requested(value);
        if (requested == "64") nvfp4BatchWidth = 64u;
        else if (requested == "128") nvfp4BatchWidth = 128u;
        else if (requested == "256") nvfp4BatchWidth = 256u;
        else throw std::runtime_error("RT_NVFP4_BATCH_WIDTH must be 64, 128 or 256");
        if (nvfp4BatchWidth > deviceLimits.maxComputeWorkGroupInvocations || nvfp4BatchWidth > deviceLimits.maxComputeWorkGroupSize[0])
            throw std::runtime_error("NVFP4 batch workgroup exceeds the device limit");
    }
    if (const char *value = std::getenv("RT_NVFP4_TOKEN_TILE"))
    {
        const std::string requested(value);
        if (requested == "auto") nvfp4TokenTile = 0u;
        else if (requested == "1") nvfp4TokenTile = 1u;
        else if (requested == "2") nvfp4TokenTile = 2u;
        else if (requested == "4") nvfp4TokenTile = 4u;
        else if (requested == "8") nvfp4TokenTile = 8u;
        else throw std::runtime_error("RT_NVFP4_TOKEN_TILE must be auto, 1, 2, 4 or 8");
    }
    uint64_t tablePerToken = 0u, partialsPerToken = 0u;
    for (uint32_t l = 0; l < depth; ++l)
    {
        uint32_t base = 32u + l * 64u;
        for (uint32_t matrix : {nvQuery, nvKey, nvOutput, nvGate, nvDown, nvUp, nvAttentionGate, nvValue})
        {
            bool mlp = matrix == nvGate || matrix == nvDown || matrix == nvUp;
            if (mlp ? !geometricMLP : attentionBackend != 6u) continue;
            uint32_t metadata = p[base + (matrix == nvValue ? 33u : 10u + matrix * 2u)];
            uint32_t rows = nvfp4Rows(l, matrix), cols = nvfp4Columns(l, matrix);
            if ((metadata & 255u) != RT_NVFP4_TILED_TYPE || !supportsNVFP4Shape(rows, cols)) continue;
            nvfp4Matrices[l] |= 1u << matrix;
            tablePerToken = std::max<uint64_t>(tablePerToken, uint64_t(cols) * nvfp4TableWords);
            partialsPerToken = std::max<uint64_t>(partialsPerToken, uint64_t(rows) * nvfp4Tiles(cols, RT_NVFP4_PLANES ? RT_PAIR_COLUMNS : RT_NVFP4_COLUMN_TILE));
        }
    }
    nvfp4Head = (p[15] & 255u) == RT_NVFP4_TILED_TYPE && supportsNVFP4Shape(MODEL_V, MODEL_D);
    if (!nvfp4Head && !tablePerToken) return;

    uint64_t maxWords = std::min<uint64_t>(deviceLimits.maxStorageBufferRange, e.maxMemoryAllocationSize) / sizeof(float);
    // Scratch capacity is independent of the general matrix shader's row tile.
    // Keep a complete diagnostic/decode batch resident between consumers.
    uint32_t batchRows = 32u;
    if (const char *value = std::getenv("RT_NVFP4_BATCH_ROWS"))
    {
        const std::string requested(value);
        if (requested == "8") batchRows = 8u;
        else if (requested == "16") batchRows = 16u;
        else if (requested == "32") batchRows = 32u;
        else throw std::runtime_error("RT_NVFP4_BATCH_ROWS must be 8, 16 or 32");
    }
    nvfp4BatchRows = std::min({workRows, batchRows, deviceLimits.maxComputeWorkGroupCount[1]});
    if (tablePerToken)
        nvfp4BatchRows = uint32_t(std::min<uint64_t>(nvfp4BatchRows, maxWords / std::max(tablePerToken, partialsPerToken)));
    // The LM head consumes only the final token of a prompt.
    uint64_t tableWords = std::max<uint64_t>(tablePerToken * nvfp4BatchRows, nvfp4Head ? uint64_t(MODEL_D) * nvfp4TableWords : 0u);
    uint64_t partialWords = std::max<uint64_t>(partialsPerToken * nvfp4BatchRows,
        nvfp4Head ? uint64_t(MODEL_V) * nvfp4Tiles(MODEL_D, RT_NVFP4_PLANES ? RT_PAIR_COLUMNS : RT_NVFP4_COLUMN_TILE) : 0u);
    if (!nvfp4BatchRows || tableWords > maxWords || partialWords > maxWords)
        throw std::runtime_error("NVFP4 geometry projection exceeds the device storage range");
    if (RT_NVFP4_PLANES)
    {
        pairPlanes = std::make_unique<RTPairPlanes>(e);
        geometrySpace->residentBytes += pairPlanes->mesh.sceneBytes() + sizeof(pairPlanes->addresses) + pairPrefixBytes;
        // Limit the leaf cache independently of the partial sums. The geometric
        // tree applies this same budget to its vertex buffer, excluding the BVH.
        const uint64_t header = sizeof(pairPlanes->addresses) + pairPrefixBytes + nvfp4BatchRows * sizeof(uint32_t);
        const uint64_t budget = std::min<uint64_t>(maxWords * sizeof(float), 64u << 20u);
        if (budget < header) throw std::runtime_error("NVFP4 tree header exceeds the device storage range");
#if RT_GEOMETRIC_TREE
        // Keep one input row live across its consumers. The SSBO only needs
        // classification flags and group exponents, never a second leaf copy.
        const uint64_t maxCols = std::max<uint64_t>(tablePerToken / nvfp4TableWords, nvfp4Head ? MODEL_D : 0u);
        const uint64_t triangles = std::min(maxCols / 2u * RT_TREE_ROUTES, budget / (9u * sizeof(float)));
        if (!triangles) throw std::runtime_error("No space for NVFP4 leaf triangles");
        leafScene = std::make_unique<ShapeMesh>(e, 1u, uint32_t(triangles * 3u), 1u, false, true,
                                              VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR);
        geometrySpace->residentBytes += leafScene->sceneBytes();
        const uint64_t desired = maxCols / 16u * sizeof(uint32_t);
#else
        const uint64_t desired = tableWords / nvfp4TableWords / 2u * RT_PAIR_CACHE_ROUTES * sizeof(float);
#endif
        const uint64_t cacheBytes = RT_RESIDENT_OPTIMIZED && budget > header ? std::min(desired, budget - header) : 0u;
        nvfp4Table = e.buffer(header + cacheBytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        e.upload(nvfp4Table, pairPlanes->addresses.data(), sizeof(pairPlanes->addresses));
#if RT_GEOMETRIC_TREE
        VkAccelerationStructureDeviceAddressInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        info.accelerationStructure = leafScene->tops[0];
        const VkDeviceAddress address = e.asAddress(e.device, &info);
        e.upload(nvfp4Table, &address, sizeof(address), sizeof(pairPlanes->addresses) + pairCodeBytes + treeDigitBytes);
#endif
#if RT_PAIR_CODE_WORDS
        const auto codes = rt_pair_codebook::build();
        static_assert(sizeof(codes) == pairCodeBytes);
        e.upload(nvfp4Table, codes.data(), pairCodeBytes, sizeof(pairPlanes->addresses));
#endif
    }
    else nvfp4Table = e.buffer(tableWords * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    nvfp4Partials = e.buffer(partialWords * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

bool hasNVFP4(uint32_t layer, uint32_t matrix) const { return (nvfp4Matrices[layer] & (1u << matrix)) != 0; }

#include "resident_shader_tensor.inl"

void nvfp4Dispatch(VkCommandBuffer c, ResidentConfig cfg, uint32_t stage, uint32_t x, uint32_t y, uint32_t z,
                   VkDescriptorSet target, bool synchronize = true)
{
    cfg.stage = stage;
    if (geometryQueryStatsEnabled) cfg.debug |= 0x80000000u;
    bindCompute(c, nvfp4Pipelines[stage], target);
    vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
    vkCmdDispatch(c, x, y, z);
    if (synchronize) syncCompute(c);
}

#if RT_CACHED_TREE
// Only immutable digit results cross requests. Construct them on the live
// device and verify the entire digit table before allowing its first use.
void initializeTreeDigits()
{
    static_assert(RT_TREE_TABLE_WORDS == 64u && RT_TREE_SETUP_HITS == 16u);
    static_assert(RT_PAIR_COLUMNS == 256u && RT_PAIR_LANES == 4u * RT_TREE_CHANNELS);
    for (uint32_t stage : {RT_TREE_INIT, RT_TREE_LEAVES, RT_TREE_TILE})
        nvfp4Pipelines[stage] = e.pipeline("resident_rt_function_nvfp4", layout, stage);
    auto cmd = e.command();
    begin(cmd);
    ResidentConfig pre{};
    pre.debug = 0x80000000u;
    nvfp4Dispatch(cmd, pre, RT_TREE_INIT, nvfp4Tiles(RT_TREE_SETUP_HITS, RT_PAIR_LANES), 1u, 1u, set);
    check(vkEndCommandBuffer(cmd), "build RT digit tables");
    e.submit(cmd);
    vkFreeCommandBuffers(e.device, e.pool, 1u, &cmd);
    const auto status = e.download<uint32_t>(geometryStatus, 8u);
    if (status[0] || status[5] != RT_TREE_SETUP_HITS)
        throw std::runtime_error("Invalid RT digit table hit count");
    const auto digits = e.download<uint32_t>(nvfp4Table, RT_TREE_TABLE_WORDS, sizeof(pairPlanes->addresses) + pairCodeBytes);
    for (uint32_t word = 0; word < digits.size(); ++word)
    {
        const uint32_t value = word * RT_TREE_DIGIT_FACTOR;
        if (digits[word] != value)
            throw std::runtime_error("Invalid RT digit table entry " + std::to_string(word));
    }
    // QK shares the verified row, appended after the eight status counters.
    e.upload(geometryStatus, digits.data(), RT_TREE_TABLE_WORDS * sizeof(uint32_t), 32u);
}
#endif

// Grouped projections share the same input. Classify each row once (or build
// its lookup table) and keep the batch live until all consumers finish.
void projectNVFP4(VkCommandBuffer c, ResidentConfig cfg, std::initializer_list<uint32_t> matricesToProject,
                  uint32_t bucket, VkDescriptorSet target = VK_NULL_HANDLE)
{
    uint32_t firstMatrix = *matricesToProject.begin(), cols = nvfp4Columns(cfg.layer, firstMatrix);
    uint32_t tokenCount = firstMatrix == nvHead ? 1u : cfg.rows;
    uint32_t firstToken = firstMatrix == nvHead ? cfg.rows - 1u : 0u;
    VkDescriptorSet selected = target ? target : layerSets[cfg.layer];
    uint32_t stamp = startRT(c, bucket);
    if (RT_SHADER_TENSOR && projectTensor(c, cfg, matricesToProject, cols, selected)) {
        endRT(c, stamp);
        return;
    }
    uint32_t batch = nvfp4BatchRows;
    bool reusePairs = false;
    bool digitTree = false;
    if (pairPlanes && RT_RESIDENT_OPTIMIZED && cols / (2u * RT_PAIR_BUILD_BATCH) <= deviceLimits.maxComputeWorkGroupCount[0])
    {
        uint64_t consumers = 0;
        for (uint32_t matrix : matricesToProject)
            if (matrix == nvHead || hasNVFP4(cfg.layer, matrix)) consumers += nvfp4Rows(cfg.layer, matrix);
        const uint64_t available = (nvfp4Table->size - sizeof(pairPlanes->addresses) - pairPrefixBytes) / sizeof(uint32_t) - nvfp4BatchRows;
        // A shared input must use a single table layout across all its consumers.
        digitTree = RT_CACHED_TREE && cols > RT_PAIR_COLUMNS && cols % RT_PAIR_COLUMNS == 0u;
        for (uint32_t matrix : matricesToProject)
            if ((matrix == nvHead || hasNVFP4(cfg.layer, matrix)) && nvfp4Rows(cfg.layer, matrix) % RT_TREE_CHANNELS)
                digitTree = false;
#if RT_GEOMETRIC_TREE
        // Ineligible shapes go directly to the original online plane tree.
        // Do not let the exponent-only allocation masquerade as a leaf SSBO.
        digitTree = digitTree && consumers > RT_PAIR_LEAF_JOBS && available >= cols / 16u
                    && uint64_t(cols / 2u) * RT_TREE_ROUTES <= leafScene->perInstance / 3u;
        reusePairs = digitTree;
        if (digitTree) batch = 1u;
#else
        const uint64_t required = digitTree ? uint64_t(cols / 2u) * RT_TREE_ROUTES + cols / 16u : pairTableWords(cols);
        if (consumers > RT_PAIR_LEAF_JOBS && available >= required)
        {
            reusePairs = true;
            batch = uint32_t(std::min<uint64_t>(batch, available / required));
        }
        else digitTree = false;
#endif
    }
    for (uint32_t first = 0; first < tokenCount; first += batch)
    {
        cfg.rows = std::min(batch, tokenCount - first);
        cfg.checkpoint = firstToken + first;
        cfg.padding0 = sparseRouting ? 1u : 2u;
        cfg.index = firstMatrix;
        cfg.step = 0u;
        if (!RT_NVFP4_INLINE_INPUT || cfg.rows != 1u)
            nvfp4Dispatch(c, cfg, 0u, pairPlanes ? 1u : nvfp4BuildGroups(cols), cfg.rows, 1u, selected);
        if (digitTree)
        {
            nvfp4Dispatch(c, cfg, RT_TREE_LEAVES, cols / 16u, cfg.rows, 1u, selected);
#if RT_GEOMETRIC_TREE
            buildTriangleScene(c, *leafScene, cols / 2u * RT_TREE_ROUTES);
#endif
        }
        else if (reusePairs)
            nvfp4Dispatch(c, cfg, 3u, cols / (2u * RT_PAIR_BUILD_BATCH), cfg.rows,
                          RT_PAIR_LEAF_JOBS * RT_PAIR_BUILD_BATCH / RT_PAIR_LANES, selected);
        // In decode the same input table feeds all these matrices. Combine
        // them when complete row tiles fit the already allocated scratch.
        if (!pairPlanes && RT_RESIDENT_OPTIMIZED && cfg.rows == 1u && matricesToProject.size() > 1u)
        {
            uint32_t total = 0u;
            bool aligned = true;
            for (uint32_t matrix : matricesToProject)
            {
                const uint32_t count = nvfp4Rows(cfg.layer, matrix);
                if (!count) continue;
                if (!hasNVFP4(cfg.layer, matrix) || count % RT_NVFP4_TILE_ROWS) aligned = false;
                total += count;
            }
            const uint32_t tiles = nvfp4Tiles(cols, RT_NVFP4_COLUMN_TILE);
            const uint32_t groups = total / RT_NVFP4_TILE_ROWS;
            if (aligned && groups && groups <= deviceLimits.maxComputeWorkGroupCount[0]
                && uint64_t(total) * tiles * sizeof(float) <= nvfp4Partials->size)
            {
                cfg.index = firstMatrix == nvGate ? RT_NVFP4_GROUP_MLP : RT_NVFP4_GROUP_ATTENTION;
                nvfp4Dispatch(c, cfg, RT_NVFP4_GROUP_PROJECT, groups, 1u, tiles, selected);
                // A single lane now owns both gate and up for one channel.
                uint32_t finishGroups = firstMatrix == nvGate ? groups / 2u : groups;
                nvfp4Dispatch(c, cfg, RT_NVFP4_GROUP_FINISH, finishGroups, 1u, 1u, selected);
                continue;
            }
        }
        for (uint32_t matrix : matricesToProject)
        {
            uint32_t rows = nvfp4Rows(cfg.layer, matrix);
            if (!rows || (matrix != nvHead && !hasNVFP4(cfg.layer, matrix))) continue;
            cfg.index = matrix;
            if (pairPlanes)
            {
                // A workgroup owns 128 adjacent pairs. Each lane stores its
                // result at the leftmost leaf it owns, so no level aliases its
                // sibling. Only tile roots cross a dispatch boundary.
                uint32_t nodes = nvfp4Tiles(cols, RT_PAIR_COLUMNS);
                cfg.position = 1u; // stride between the roots of completed subtrees
                for (uint32_t stage = 1u; ; stage = 2u)
                {
                    cfg.padding1 = stage == 1u ? uint32_t(reusePairs) : nodes;
                    uint32_t groups = stage == 1u ? nodes : nvfp4Tiles(nodes, RT_PAIR_LANES);
                    // Pack independent roots into one workgroup. The shader
                    // rounds the width to the same next power of two.
                    uint32_t channelsPerGroup = RT_PAIR_CHANNELS;
                    if (stage == 2u && groups == 1u)
                        while (channelsPerGroup * 2u * nodes <= RT_PAIR_LANES * RT_PAIR_CHANNELS) channelsPerGroup *= 2u;
                    // Only a complete, cached, non-root tile uses this specialization.
                    // A classified wide row is evaluated by the final root dispatch.
                    const bool cachedTile = stage == 1u && reusePairs && groups > 1u &&
                        cols % RT_PAIR_COLUMNS == 0u && rows % (RT_PAIR_CHANNELS * RT_PAIR_LOCAL_LEAVES) == 0u;
                    if (cachedTile) channelsPerGroup = digitTree ? RT_TREE_CHANNELS : RT_PAIR_CHANNELS * RT_PAIR_LOCAL_LEAVES;
                    const uint32_t pipeline = cachedTile ? (digitTree ? RT_TREE_TILE : RT_PAIR_CACHE_STAGE) : stage;
                    const uint32_t workgroups = nvfp4Tiles(rows, channelsPerGroup);
                    for (uint32_t offset = 0; offset < workgroups; )
                    {
                        uint32_t count = std::min(workgroups - offset, deviceLimits.maxComputeWorkGroupCount[0]);
                        cfg.step = offset * channelsPerGroup;
                        offset += count;
                        // Channel slices write disjoint roots. Only the next level consumes them.
                        nvfp4Dispatch(c, cfg, pipeline, count, cfg.rows, groups, selected, offset == workgroups);
                    }
                    if (groups == 1u) break;
                    if (stage == 2u) cfg.position *= RT_PAIR_LANES;
                    nodes = groups;
                }
                continue;
            }
            uint32_t rowTiles = nvfp4Tiles(rows, RT_NVFP4_TILE_ROWS);
            uint32_t tokenTile = cfg.rows == 1u ? 1u : nvfp4TokenTile ? nvfp4TokenTile
                : cfg.rows >= 3u ? 4u : 1u;
            if (tokenTile > 1u && nvfp4Tiles(rows, nvfp4BatchWidth) > deviceLimits.maxComputeWorkGroupCount[0]) tokenTile = 1u;
            while (tokenTile > 1u && !nvfp4Pipelines[tokenTile == 2u ? 3u : tokenTile == 4u ? 4u : 5u]) tokenTile /= 2u;
            const uint32_t consumer = tokenTile == 1u ? 1u : tokenTile == 2u ? 3u : tokenTile == 4u ? 4u : 5u;
            nvfp4Dispatch(c, cfg, consumer, tokenTile == 1u ? rowTiles : nvfp4Tiles(rows, nvfp4BatchWidth), nvfp4Tiles(cfg.rows, tokenTile), nvfp4Tiles(cols, RT_NVFP4_COLUMN_TILE), selected);
            nvfp4Dispatch(c, cfg, 2u, rowTiles, cfg.rows, 1u, selected);
        }
    }
    endRT(c, stamp);
}

void allocateGeometryKeys()
{
    if (RT_SHADER_TENSOR || attentionBackend != 6u || !MODEL_FULL) return;
    constexpr auto buildFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    constexpr uint32_t keyWords = ((MODEL_GQA + 255u) / 256u) * (144u / 4u);
    uint64_t classBytes = (1u + uint64_t(capacity) * (3u + keyWords) + 2u * geometryKeyMergeInterval) * sizeof(uint32_t);
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(e.physical,&properties);
    if (classBytes > properties.limits.maxStorageBufferRange)
        throw std::runtime_error("Geometry key classes exceed the device storage range");
    for (auto &keys : geometryKeyLayers)
    {
        e.release(keys.classes);
        keys.classes = e.buffer(classBytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        keys.scene = std::make_unique<ShapeMesh>(e,1u,capacity*3u,1u,false,true,buildFlags);
        keys.primitiveCount = 0u;
        keys.pendingWrites = 0u;
        keys.indexed = false;
    }
    if (!geometryKeyBatch)
    {
        geometryKeyWork = e.buffer(uint64_t(workRows)*4u*sizeof(uint32_t),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        geometryKeyBatch = std::make_unique<ShapeMesh>(e,1u,workRows*3u,1u,false,true,buildFlags);
    }
}

enum GeometryKeyStage : uint32_t { resetKeys, releaseKeys, lookupKeys, assignKeys, publishKeys };

void dispatchGeometryKeys(VkCommandBuffer c, ResidentConfig cfg, GeometryKeyStage stage)
{
    cfg.stage = stage;
    bindCompute(c,geometryKeyPipeline,layerSets[cfg.layer]);
    vkCmdPushConstants(c,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(cfg),&cfg);
    vkCmdDispatch(c,(cfg.rows+127u)/128u,1u,1u);
    syncCompute(c);
}

static void buildTriangleScene(VkCommandBuffer c, ShapeMesh &scene, uint32_t triangles)
{
    Engine::barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                    VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR|VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    scene.build(c,1u,true,false,0u,~0u,triangles);
}

void updateGeometryKeys(VkCommandBuffer c, ResidentConfig cfg)
{
    auto &keys = geometryKeyLayers[fullIndex(cfg.layer)];
    // Expose the live prefix of the pending entries and whether a BVH has been built.
    cfg.padding0 = keys.pendingWrites;
    cfg.padding1 = keys.indexed;
    dispatchGeometryKeys(c,cfg,releaseKeys);
    // IDs start at zero and each incoming row can allocate at most one new ID.
    keys.primitiveCount = std::min(capacity,keys.primitiveCount+cfg.rows);
    if (cfg.rows == 1u)
    {
        if (++keys.pendingWrites < geometryKeyMergeInterval) return;
    }
    if (cfg.rows > 1u)
    {
        dispatchGeometryKeys(c,cfg,lookupKeys);
        buildTriangleScene(c,*geometryKeyBatch,cfg.rows);
        dispatchGeometryKeys(c,cfg,assignKeys);
        dispatchGeometryKeys(c,cfg,publishKeys);
    }
    buildTriangleScene(c,*keys.scene,keys.primitiveCount);
    keys.indexed = true;
    keys.pendingWrites = 0u;
}

void resetGeometryKeyLayer(VkCommandBuffer c, uint32_t layer)
{
    auto &keys = geometryKeyLayers[fullIndex(layer)];
    keys.primitiveCount = 0u;
    keys.pendingWrites = 0u;
    keys.indexed = false;
    ResidentConfig cfg{0u,capacity,layer,0u,0u,2u,0u,capacity,depth,0u,0u,0u,0u};
    dispatchGeometryKeys(c,cfg,resetKeys);
}

void rebuildGeometryKeys(VkCommandBuffer c, uint32_t count)
{
    for (uint32_t layer : MODEL_FULL_LAYERS)
    {
        resetGeometryKeyLayer(c,layer);
        for (uint32_t first = 0; first < count; first += workRows)
        {
            ResidentConfig cfg{0u,std::min(workRows,count-first),layer,first,0u,2u,0u,capacity,depth,0u,0u,0u,0u};
            updateGeometryKeys(c,cfg);
        }
    }
}

void geometryDispatch(VkCommandBuffer c, ResidentConfig cfg, uint32_t operation,
                      uint32_t x, uint32_t y=1u, uint32_t z=1u, VkDescriptorSet target=VK_NULL_HANDLE)
{
    cfg.stage=operation;
    if (geometryQueryStatsEnabled) cfg.debug |= 0x80000000u;
    cfg.padding0=2u;
    cfg.padding1=geometryScoreStride;
    if(operation==5u){y=(x+RT_FUNCTION_DISPATCH_STRIDE-1u)/RT_FUNCTION_DISPATCH_STRIDE;x=std::min(x,RT_FUNCTION_DISPATCH_STRIDE);}
    else if(operation<=2u||operation==4u){z=(x+RT_FUNCTION_DISPATCH_STRIDE-1u)/RT_FUNCTION_DISPATCH_STRIDE;x=std::min(x,RT_FUNCTION_DISPATCH_STRIDE);}
    bindCompute(c,geometryPipelines[operation],target?target:layerSets[cfg.layer]);
    vkCmdPushConstants(c,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(cfg),&cfg);
    uint32_t bucket=operation>=5u&&operation<=7u?1u:operation==4u||operation<=1u?2u:0u;
    uint32_t stamp=startRT(c,bucket);
    vkCmdDispatch(c,x,y,z);
    syncCompute(c);
    endRT(c,stamp);
}

bool projectGeometryAttention(VkCommandBuffer c, ResidentConfig cfg, VkDescriptorSet target)
{
    uint32_t groups = (cfg.rows + matrixBatchRows - 1u) / matrixBatchRows;
    if (cfg.index == 2u && hasNVFP4(cfg.layer, nvOutput))
        projectNVFP4(c, cfg, {nvOutput}, 0u, target);
    else if (cfg.index == 5u && (nvfp4Matrices[cfg.layer] & nvfp4AttentionInputMask))
    {
        projectNVFP4(c, cfg, {nvQuery, nvKey, nvAttentionGate, nvValue}, 0u, target);
        for (uint32_t kind : {nvQuery, nvKey, nvAttentionGate, nvValue})
        {
            uint32_t rows = nvfp4Rows(cfg.layer, kind);
            if (rows && !hasNVFP4(cfg.layer, kind))
            {
                cfg.index = kind;
                geometryDispatch(c, cfg, 4u, rows, groups, 1u, target);
            }
        }
    }
    else if (fullLayer(cfg.layer))
    {
        uint32_t channels = cfg.index == 2u ? MODEL_D : MODEL_Q + 2u * MODEL_GQA + RT_ATTENTION_GATE * MODEL_Q;
        geometryDispatch(c, cfg, 4u, channels, groups, 1u, target);
    }
    else return false;
    return true;
}

void prepareGeometryAttention(uint32_t rows,uint32_t position,uint32_t origin)
{
    uint32_t last=position+rows-1u;
    if(!rows||last<origin)throw std::runtime_error("Invalid geometry attention interval");
    geometryScoreStride=std::min(last-origin+1u,capacity);
    uint64_t scoreRowBytes=uint64_t(geometryScoreStride)*RT_ATTENTION_HEADS*4u;
    uint64_t historyRowBytes=(uint64_t(geometryScoreStride)+capacity)*sizeof(uint32_t);
    uint64_t limit=deviceLimits.maxStorageBufferRange;
    // The second plane holds either a shared reciprocal or E times the
    // Q6_K scale. Keep the scalar path if even one double row cannot fit.
    constexpr uint32_t channelsPerHead = nvfp4Tiles(RT_ATTENTION_HEAD_DIM, RT_PV_CHANNELS);
    geometryParallelPV = (RT_RESIDENT_OPTIMIZED || RT_FUSION)
        && uint64_t(RT_ATTENTION_HEADS) * channelsPerHead <= deviceLimits.maxComputeWorkGroupCount[0]
        && scoreRowBytes <= limit / 2u;
    const uint64_t scorePlanes = geometryParallelPV ? 2u : 1u;
    scoreRowBytes *= scorePlanes;
    uint32_t dispatchRows=deviceLimits.maxComputeWorkGroupCount[1]/RT_ATTENTION_HEADS;
    geometryScoreRows=uint32_t(std::min<uint64_t>({rows,32u,dispatchRows,limit/std::max(scoreRowBytes,historyRowBytes)}));
    if(!geometryScoreRows)throw std::runtime_error("Geometry attention row exceeds the device storage or dispatch limit");
    uint64_t factor=std::min<uint64_t>(capacity,std::min<uint64_t>(uint64_t(geometryScoreStride)*8u,
        std::max<uint64_t>(uint64_t(geometryScoreStride)*4u,4096u)));
    bool rebound=false;
    auto reserve=[&](Buffer *&buffer,uint64_t rowBytes,uint64_t reserveRowBytes) {
        if(rowBytes*geometryScoreRows<=buffer->size)return;
        uint64_t wanted=std::min(limit,reserveRowBytes*geometryScoreRows);
        e.release(buffer);
        buffer=e.buffer(wanted,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        rebound=true;
    };
    reserve(geometryScores,scoreRowBytes,scorePlanes*factor*RT_ATTENTION_HEADS*sizeof(float));
    if (!RT_SHADER_TENSOR) reserve(attentionReceipts,historyRowBytes,(factor+capacity)*sizeof(uint32_t));
    if(!rebound)return;
    for(uint32_t layer=0;layer<depth;layer++)bind(layerSets[layer],false,layer);
    bind(initialSet,true);
}

void executeGeometryMLP(VkCommandBuffer c,ResidentConfig cfg)
{
    // The gate writer publishes the full row count once. No per-layer
    // transfer or clear is needed. Generation totals are reset per request.
    if(cfg.debug==4u)
        completedTimestamp(c,1u);
    uint32_t rows=(cfg.rows+matrixBatchRows-1u)/matrixBatchRows;
    if (hasNVFP4(cfg.layer, nvGate) && hasNVFP4(cfg.layer, nvUp))
        projectNVFP4(c, cfg, {nvGate, nvUp}, 2u);
    else for(uint32_t pass=0u;pass<2u;pass++)
    {
        uint32_t matrix = pass ? nvUp : nvGate;
        if (hasNVFP4(cfg.layer, matrix))
            projectNVFP4(c, cfg, {matrix}, 2u);
        else
        {
            ResidentConfig part=cfg;
            part.mode=pass;
            geometryDispatch(c,part,0u,MODEL_FF,rows);
        }
    }
    if(cfg.debug==4u)
        completedTimestamp(c,2u);
    if (hasNVFP4(cfg.layer, nvDown))
        projectNVFP4(c, cfg, {nvDown}, 2u);
    else
        geometryDispatch(c,cfg,1u,MODEL_D,rows);
    if(cfg.debug==4u)
        completedTimestamp(c,3u);
}

void executeGeometryAttention(VkCommandBuffer c,ResidentConfig cfg,VkDeviceSize weightsOffset=VK_WHOLE_SIZE)
{
    for(uint32_t first=0;first<cfg.rows;first+=geometryScoreRows)
    {
        uint32_t rows=std::min(geometryScoreRows,cfg.rows-first);
        ResidentConfig part=cfg;
        part.index=first;
        part.step = uint32_t(weightsOffset != VK_WHOLE_SIZE);
#if !RT_SHADER_TENSOR
        Engine::barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(c,attentionReceipts->handle,0u,uint64_t(rows)*(geometryScoreStride+capacity)*sizeof(uint32_t),0xffffffffu);
        Engine::barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        constexpr uint32_t historyPositionsPerGroup=128u*RT_HISTORY_MICRO_SEGMENT;
        geometryDispatch(c,part,RT_HISTORY_OP,(geometryScoreStride+historyPositionsPerGroup-1u)/historyPositionsPerGroup,rows);
#endif
        geometryDispatch(c,part,2u,(geometryScoreStride+RT_FUNCTION_SCORE_SEGMENT-1u)/RT_FUNCTION_SCORE_SEGMENT,RT_ATTENTION_HEADS*rows);
        if (geometryParallelPV)
        {
            geometryDispatch(c,part,RT_SOFTMAX_OP,RT_ATTENTION_HEADS,rows);
            geometryDispatch(c,part,RT_PV_OP,RT_ATTENTION_HEADS * nvfp4Tiles(RT_ATTENTION_HEAD_DIM, RT_PV_CHANNELS),rows);
        }
        else geometryDispatch(c,part,3u,RT_ATTENTION_HEADS,rows);
        if(weightsOffset!=VK_WHOLE_SIZE)
        {
            sync(c);
            copy(c,geometryScores,uint64_t(rows)*RT_ATTENTION_HEADS*geometryScoreStride*4u,
                 weightsOffset+uint64_t(first)*RT_ATTENTION_HEADS*geometryScoreStride*4u);
            sync(c);
        }
    }
}

void executeGeometryWord(VkCommandBuffer c,ResidentConfig cfg)
{
    bool coverageDiagnostic = cfg.checkpoint == 0xffffffffu;
    cfg.checkpoint = 0u;
    wordMark(c,cfg,0u);
    // The non-optimized head checks the block mask on every decode.
    // Optimized workers create the word scene only for coverage diagnostics.
    if (!RT_RESIDENT_OPTIMIZED || coverageDiagnostic)
        wordTrace(c,cfg);
    wordMark(c,cfg,1u);
    if (nvfp4Head)
        projectNVFP4(c, cfg, {nvHead}, 1u);
    else
        geometryDispatch(c,cfg,5u,MODEL_V);
    geometryDispatch(c,cfg,6u,128u);
    wordMark(c,cfg,2u);
    geometryDispatch(c,cfg,7u,1u);
    wordMark(c,cfg,3u);
}

void geometryStatistics()
{
    if(!geometrySpace)throw std::runtime_error("Geometry statistics require rt_function");
    auto counters=e.download<uint32_t>(geometryStatus,8u);
    uint64_t queries=uint64_t(counters[1])|(uint64_t(counters[2])<<32u);
    uint64_t historyQueries=uint64_t(counters[3])|(uint64_t(counters[4])<<32u);
    std::vector<char> response;
    append(response,std::vector<uint64_t>{queries,historyQueries,geometrySpace->residentBytes,geometryScores->size,
        RTArithmeticSpace::exponentialSegments,1u,geometryScoreStride,geometryScoreRows,counters[0]});
    if (leafScene) append(response, std::vector<uint64_t>{uint64_t(counters[6]) | (uint64_t(counters[7]) << 32u)});
    if (RT_SHADER_TENSOR) append(response, std::vector<uint64_t>{tensorDispatches, tensorAttentionDispatches});
    reply(response);
}

void geometryAttentionCheck(uint32_t rows,uint32_t count,uint32_t layer,uint32_t queryStart,uint32_t historyStart,
                            const std::vector<float>& q,const std::vector<float>& k,
                            const std::vector<float>& v,const std::vector<float>& gate)
{
    uint32_t initial[8]{0u,0u,1u,0u,0xffffffffu,0xffffffffu,0u,0u};
    e.upload(control,initial,sizeof(initial));
    setup();
    std::vector<uint32_t> marks(size_t(std::max(1u,MODEL_FULL))*capacity*2u,0u);
    for(size_t slot=0;slot<marks.size()/2u;slot++)marks[slot*2u]=0xffffffffu;
    uint32_t historyBase=fullIndex(layer)*capacity;
    for(uint32_t row=0;row<count;row++)marks[(historyBase+(historyStart+row)%capacity)*2u]=historyStart+row;
    e.upload(slots,marks.data(),marks.size()*4u);
    for(uint32_t first=0;first<count;first+=workRows)
    {
        uint32_t batch=std::min(workRows,count-first);
        std::vector<float> keyRows(size_t(batch)*MODEL_A,0.f),valueRows(size_t(batch)*MODEL_W,0.f);
        for(uint32_t row=0;row<batch;row++)for(uint32_t head=0;head<RT_ATTENTION_HEADS;head++)
            for(uint32_t axis=0;axis<RT_ATTENTION_HEAD_DIM;axis++)
            {
                uint32_t compact=(head/(RT_ATTENTION_HEADS/(MODEL_GQA/RT_ATTENTION_HEAD_DIM)))*RT_ATTENTION_HEAD_DIM+axis;
                keyRows[size_t(row)*MODEL_A+head*RT_ATTENTION_HEAD_DIM+axis]=k[size_t(first+row)*MODEL_GQA+compact];
                valueRows[size_t(row)*MODEL_W+MODEL_Q+head*RT_ATTENTION_HEAD_DIM+axis]=v[size_t(first+row)*MODEL_GQA+compact];
            }
        e.upload(key,keyRows.data(),keyRows.size()*4u);
        e.upload(feedForward,valueRows.data(),valueRows.size()*4u);
        auto c=e.command();begin(c);
        ResidentConfig cfg{34u,batch,layer,historyStart+first,0u,2u,0u,capacity,depth,0u,2u,0u,historyStart};
        if (first == 0u && geometryKeyBatch) resetGeometryKeyLayer(c,layer);
        launch(c,math,cfg,1u,batch);
        if (geometryKeyBatch) updateGeometryKeys(c,cfg);
        check(vkEndCommandBuffer(c),"end geometry debug history packing");
        e.submit(c);vkFreeCommandBuffers(e.device,e.pool,1u,&c);
    }
    std::vector<float> queryRows(size_t(rows)*MODEL_A,0.f),gateRows(size_t(rows)*MODEL_W,0.f);
    for(uint32_t row=0;row<rows;row++)
    {
        std::copy_n(q.data()+size_t(row)*MODEL_Q,MODEL_Q,queryRows.data()+size_t(row)*MODEL_A);
        std::copy_n(gate.data()+size_t(row)*MODEL_Q,MODEL_Q,gateRows.data()+size_t(row)*MODEL_W);
    }
    e.upload(query,queryRows.data(),queryRows.size()*4u);
    e.upload(feedForward,gateRows.data(),gateRows.size()*4u);
    prepareGeometryAttention(rows,queryStart,historyStart);
    uint64_t outputBytes=uint64_t(rows)*MODEL_Q*4u,physicalBytes=uint64_t(rows)*RT_ATTENTION_HEADS*8u;
    uint64_t weightBytes=uint64_t(rows)*RT_ATTENTION_HEADS*geometryScoreStride*4u;
    uint64_t packetBytes=uint64_t(count)*HISTORY_BYTES,total=outputBytes+physicalBytes+weightBytes+packetBytes+32u;
    if(total>0xffffffffu-4u)throw std::runtime_error("Geometry debug response exceeds its protocol size");
    ensureReadback(size_t(total+4u));
    e.ensureTimestamps(2u);
    auto c=e.command();begin(c);
    recordRT=false;
    vkCmdResetQueryPool(c,e.timestamps,0u,2u);
    vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,e.timestamps,0u);
    ResidentConfig cfg{0u,rows,layer,queryStart,0u,2u,0u,capacity,depth,0u,2u,0u,historyStart};
    executeGeometryAttention(c,cfg,outputBytes+physicalBytes);
    completedTimestamp(c,1u);
    for(uint32_t row=0;row<rows;row++)
    {
        copy(c,detector,MODEL_Q*4u,uint64_t(row)*MODEL_Q*4u,uint64_t(row)*MODEL_A*4u);
        copy(c,physical,RT_ATTENTION_HEADS*8u,outputBytes+uint64_t(row)*RT_ATTENTION_HEADS*8u,
             uint64_t(row)*std::max(MODEL_STATE_HEADS,uint32_t(RT_ATTENTION_HEADS))*8u);
    }
    uint64_t packetOffset=outputBytes+physicalBytes+weightBytes;
    for(uint32_t row=0;row<count;row++)copy(c,keyGeometry,HISTORY_BYTES,packetOffset+uint64_t(row)*HISTORY_BYTES,
        uint64_t(historyBase+(historyStart+row)%capacity)*HISTORY_BYTES);
    copy(c,geometryStatus,32u,packetOffset+packetBytes);
    copy(c,control,4u,total,12u);hostBarrier(c);
    check(vkEndCommandBuffer(c),"end geometry attention debug");
    auto started=Clock::now();e.submit(c);
    uint64_t times[2]{};
    check(vkGetQueryPoolResults(e.device,e.timestamps,0u,2u,sizeof(times),times,8u,VK_QUERY_RESULT_64_BIT),"geometry attention debug timing");
    vkFreeCommandBuffers(e.device,e.pool,1u,&c);
    uint32_t error=*reinterpret_cast<uint32_t*>(static_cast<char*>(readback->map)+total);
    if(error)throw std::runtime_error("Geometry attention error "+std::to_string(error));
    std::vector<char> response;
    append(response,std::vector<uint32_t>{0x41544731u,rows,count,RT_ATTENTION_HEADS,MODEL_GQA/RT_ATTENTION_HEAD_DIM,
        RT_ATTENTION_HEAD_DIM,HISTORY_BYTES,RT_HISTORY_MICRO_SEGMENT,geometryScoreStride,0u,0u,error});
    append(response,std::vector<double>{e.timestampMs(times[0],times[1]),0.0,0.0,ms(started)});
    auto* data=static_cast<char*>(readback->map);response.insert(response.end(),data,data+total);
    reply(response);
}
