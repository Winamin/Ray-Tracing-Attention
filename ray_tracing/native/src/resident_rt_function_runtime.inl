static constexpr uint32_t geometryTraceHistoryOp = 11u;
static constexpr uint32_t geometryKeyMergeInterval = 16u;

// These indices are shared with resident_rt_function_nvfp4.comp and the asset descriptors.
enum NVFP4Matrix : uint32_t { nvQuery, nvKey, nvOutput, nvGate, nvDown, nvUp, nvAttentionGate, nvHead, nvValue };
static constexpr uint32_t nvfp4Magnitudes = 8u;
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
    uint32_t columnTiles = nvfp4Tiles(cols, RT_NVFP4_COLUMN_TILE);
    return rows && cols && cols % RT_NVFP4_BLOCK_COLUMNS == 0u
        && nvfp4Tiles(rows, RT_NVFP4_TILE_ROWS) <= deviceLimits.maxComputeWorkGroupCount[0]
        && nvfp4BuildGroups(cols) <= deviceLimits.maxComputeWorkGroupCount[0]
        && columnTiles <= deviceLimits.maxComputeWorkGroupCount[2]
        && uint64_t(cols) * nvfp4Magnitudes <= maxWords && uint64_t(rows) * columnTiles <= maxWords;
}

void allocateNVFP4(const std::vector<uint32_t> &p)
{
    if (!subgroupShuffle) return;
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
            tablePerToken = std::max<uint64_t>(tablePerToken, uint64_t(cols) * nvfp4Magnitudes);
            partialsPerToken = std::max<uint64_t>(partialsPerToken, uint64_t(rows) * nvfp4Tiles(cols, RT_NVFP4_COLUMN_TILE));
        }
    }
    nvfp4Head = (p[15] & 255u) == RT_NVFP4_TILED_TYPE && supportsNVFP4Shape(MODEL_V, MODEL_D);
    if (!nvfp4Head && !tablePerToken) return;

    uint64_t maxWords = deviceLimits.maxStorageBufferRange / sizeof(float);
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
    uint64_t tableWords = std::max<uint64_t>(tablePerToken * nvfp4BatchRows, nvfp4Head ? uint64_t(MODEL_D) * nvfp4Magnitudes : 0u);
    uint64_t partialWords = std::max<uint64_t>(partialsPerToken * nvfp4BatchRows,
        nvfp4Head ? uint64_t(MODEL_V) * nvfp4Tiles(MODEL_D, RT_NVFP4_COLUMN_TILE) : 0u);
    if (!nvfp4BatchRows || tableWords > maxWords || partialWords > maxWords)
        throw std::runtime_error("NVFP4 geometry projection exceeds the device storage range");
    nvfp4Table = e.buffer(tableWords * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    nvfp4Partials = e.buffer(partialWords * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

bool hasNVFP4(uint32_t layer, uint32_t matrix) const { return (nvfp4Matrices[layer] & (1u << matrix)) != 0; }

void nvfp4Dispatch(VkCommandBuffer c, ResidentConfig cfg, uint32_t stage, uint32_t x, uint32_t y, uint32_t z, VkDescriptorSet target)
{
    cfg.stage = stage;
    if (geometryQueryStatsEnabled) cfg.debug |= 0x80000000u;
    bindCompute(c, nvfp4Pipelines[stage], target);
    vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
    vkCmdDispatch(c, x, y, z);
    syncCompute(c);
}

// Projections grouped in a call have the same input. Keep its table live until
// all consumers finish, including when prefill spans several scratch batches.
void projectNVFP4(VkCommandBuffer c, ResidentConfig cfg, std::initializer_list<uint32_t> matricesToProject,
                  uint32_t bucket, VkDescriptorSet target = VK_NULL_HANDLE)
{
    uint32_t firstMatrix = *matricesToProject.begin(), cols = nvfp4Columns(cfg.layer, firstMatrix);
    uint32_t tokenCount = firstMatrix == nvHead ? 1u : cfg.rows;
    uint32_t firstToken = firstMatrix == nvHead ? cfg.rows - 1u : 0u;
    VkDescriptorSet selected = target ? target : layerSets[cfg.layer];
    uint32_t stamp = startRT(c, bucket);
    for (uint32_t first = 0; first < tokenCount; first += nvfp4BatchRows)
    {
        cfg.rows = std::min(nvfp4BatchRows, tokenCount - first);
        cfg.checkpoint = firstToken + first;
        cfg.padding0 = sparseRouting ? 1u : 2u;
        cfg.index = firstMatrix;
        nvfp4Dispatch(c, cfg, 0u, nvfp4BuildGroups(cols), cfg.rows, 1u, selected);
        for (uint32_t matrix : matricesToProject)
        {
            uint32_t rows = nvfp4Rows(cfg.layer, matrix);
            if (!rows || (matrix != nvHead && !hasNVFP4(cfg.layer, matrix))) continue;
            cfg.index = matrix;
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
    if (attentionBackend != 6u || !MODEL_FULL) return;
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

static void buildGeometryKeyScene(VkCommandBuffer c, ShapeMesh &scene, uint32_t triangles)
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
        buildGeometryKeyScene(c,*geometryKeyBatch,cfg.rows);
        dispatchGeometryKeys(c,cfg,assignKeys);
        dispatchGeometryKeys(c,cfg,publishKeys);
    }
    buildGeometryKeyScene(c,*keys.scene,keys.primitiveCount);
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
    uint32_t stamp=operation==8u?~0u:startRT(c,bucket);
    vkCmdDispatch(c,x,y,z);
    syncCompute(c);
    endRT(c,stamp);
}

void geometryPublishError(VkCommandBuffer c, ResidentConfig cfg)
{
    geometryDispatch(c,cfg,8u,1u);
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
    geometryPublishError(c, cfg);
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
    reserve(geometryScores,scoreRowBytes,factor*RT_ATTENTION_HEADS*sizeof(float));
    reserve(attentionReceipts,historyRowBytes,(factor+capacity)*sizeof(uint32_t));
    if(!rebound)return;
    for(uint32_t layer=0;layer<depth;layer++)bind(layerSets[layer],false,layer);
    bind(initialSet,true);
}

void executeGeometryMLP(VkCommandBuffer c,ResidentConfig cfg)
{
    // Geometry MLP consumes only the row counter. The queue and bitmap belong
    // to the legacy routed path and are not read by this backend.
    VkDeviceSize featureRowBytes = sparseRouting
        ? uint64_t(16u + MODEL_FF * 2u) * sizeof(uint32_t)
        : 16u * sizeof(uint32_t);
    vkCmdFillBuffer(c,featureWork->handle,0u,featureRowBytes * cfg.rows,0u);
    sync(c);
    if(cfg.debug==4u)
        vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,e.timestamps,1u);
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
        vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,e.timestamps,2u);
    if (hasNVFP4(cfg.layer, nvDown))
        projectNVFP4(c, cfg, {nvDown}, 2u);
    else
        geometryDispatch(c,cfg,1u,MODEL_D,rows);
    if(cfg.debug==4u)
        vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,e.timestamps,3u);
    geometryPublishError(c,cfg);
}

void executeGeometryAttention(VkCommandBuffer c,ResidentConfig cfg,VkDeviceSize weightsOffset=VK_WHOLE_SIZE)
{
    for(uint32_t first=0;first<cfg.rows;first+=geometryScoreRows)
    {
        uint32_t rows=std::min(geometryScoreRows,cfg.rows-first);
        ResidentConfig part=cfg;
        part.index=first;
        Engine::barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(c,attentionReceipts->handle,0u,uint64_t(rows)*(geometryScoreStride+capacity)*sizeof(uint32_t),0xffffffffu);
        Engine::barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        constexpr uint32_t historyPositionsPerGroup=128u*RT_HISTORY_MICRO_SEGMENT;
        geometryDispatch(c,part,geometryTraceHistoryOp,(geometryScoreStride+historyPositionsPerGroup-1u)/historyPositionsPerGroup,rows);
        geometryDispatch(c,part,2u,(geometryScoreStride+RT_FUNCTION_SCORE_SEGMENT-1u)/RT_FUNCTION_SCORE_SEGMENT,RT_ATTENTION_HEADS*rows);
        geometryDispatch(c,part,3u,RT_ATTENTION_HEADS,rows);
        if(weightsOffset!=VK_WHOLE_SIZE)
        {
            sync(c);
            copy(c,geometryScores,uint64_t(rows)*RT_ATTENTION_HEADS*geometryScoreStride*4u,
                 weightsOffset+uint64_t(first)*RT_ATTENTION_HEADS*geometryScoreStride*4u);
            sync(c);
        }
    }
    geometryPublishError(c,cfg);
}

void executeGeometryWord(VkCommandBuffer c,ResidentConfig cfg)
{
    bool coverageDiagnostic = cfg.checkpoint == 0xffffffffu;
    cfg.checkpoint = 0u;
    wordMark(c,cfg,0u);
    if (coverageDiagnostic)
        wordTrace(c,cfg);
    wordMark(c,cfg,1u);
    if (nvfp4Head)
        projectNVFP4(c, cfg, {nvHead}, 1u);
    else
        geometryDispatch(c,cfg,5u,MODEL_V);
    geometryDispatch(c,cfg,6u,128u);
    wordMark(c,cfg,2u);
    geometryDispatch(c,cfg,7u,1u);
    geometryPublishError(c,cfg);
    wordMark(c,cfg,3u);
}

void geometryBench(uint32_t threads,uint32_t mode)
{
    if(!geometrySpace)throw std::runtime_error("Geometry benchmark requires rt_function");
    if(!threads)threads=65536u;
    uint32_t totalGroups = threads / 128u + uint32_t(threads % 128u != 0u);
    auto c=e.command();begin(c);
    vkCmdFillBuffer(c,geometryStatus->handle,0u,32u,0u);sync(c);
    ResidentConfig cfg{0u,1u,0u,0u,0u,2u,threads,capacity,depth,mode,2u,0u,0u};
    for (uint32_t first = 0; first < totalGroups;)
    {
        uint32_t groups = std::min(totalGroups - first, deviceLimits.maxComputeWorkGroupCount[0]);
        cfg.checkpoint = first * 128u;
        geometryDispatch(c,cfg,mode?10u:9u,groups);
        first += groups;
    }
    check(vkEndCommandBuffer(c),"end geometry benchmark");
    auto started=Clock::now();e.submit(c);
    auto counters=e.download<uint32_t>(geometryStatus,8u);
    vkFreeCommandBuffers(e.device,e.pool,1u,&c);
    std::vector<char> response;
    append(response,std::vector<uint64_t>{uint64_t(counters[1]) | (uint64_t(counters[2]) << 32u),
                                          uint64_t(counters[3]) | (uint64_t(counters[4]) << 32u)});
    append(response,std::vector<double>{ms(started)});
    reply(response);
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
        if (first == 0u) resetGeometryKeyLayer(c,layer);
        launch(c,math,cfg,1u,batch);
        updateGeometryKeys(c,cfg);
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
    vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,e.timestamps,1u);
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
    append(response,std::vector<double>{double(times[1]-times[0])*e.period/1e6,0.0,0.0,ms(started)});
    auto* data=static_cast<char*>(readback->map);response.insert(response.end(),data,data+total);
    reply(response);
}
