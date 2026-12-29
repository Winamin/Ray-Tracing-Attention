uvec2 rtPairAddress(uint bank) { return planeAddresses[bank]; }
#include "rt_pair_planes.glsl"

#if RT_FUSION
#include "rt_two_sums.glsl"
#define RTNode vec2
#if RT_CACHED_TREE
#define addNodes treeAddRoots
#else
#define addNodes rtSumTwo
#endif
#else
#define RTNode float
#define addNodes rtPlaneSum
#endif
shared RTNode nodes[RT_PAIR_LANES];
shared uint wide;

// Scan once per input row. Extreme exponents need the exact integer path
// because rounding a subtree to FP32 may overflow or lose a subnormal.
void classifyRow(Projection p, uint token) {
    uint lane = gl_LocalInvocationIndex;
    if (lane == 0u) wide = 0u;
    barrier();
    for (uint axis = lane; axis < p.columns; axis += RT_PAIR_LANES) {
        float x = projectionInput(cfg.checkpoint + token, axis, coefficientMode(p.format));
        uint mag = floatBitsToUint(x) & RT_MAGNITUDE;
        if (!rtFinite(x)) rtError(8u);
        if (mag != 0u && (mag < 0x10000000u || mag >= 0x67800000u)) atomicOr(wide, 1u);
    }
    barrier();
    if (lane == 0u) pairData[token] = wide;
}

uint leafAt(uint columns, uint token, uint pair, uint route) {
    return cfg.rows + (token * (columns / 2u) + pair) * RT_PAIR_CACHE_ROUTES + route;
}

#include "rt_pair_leaves.glsl"
#if RT_CACHED_TREE
#include "resident_rt_cached_tree.glsl"
vec2 treeAddRoots(vec2 a, vec2 b) {
    if (operation != 2u) return rtSumTwo(a, b);
    return vec2(treeAddFloat(a.x, b.x), treeAddFloat(a.y, b.y));
}
#endif

void buildLeaves(Projection p, uint token) {
    if (pairData[token] != 0u) return;
#if RT_FUSION
    // Eight workgroups fill the tilted charts for eight input pairs.
    // The ninth group fills all their single-term charts (16 lanes/pair).
    bool single = gl_WorkGroupID.z == RT_PAIR_BUILD_BATCH;
    uint lane = gl_LocalInvocationIndex;
    uint pair = gl_WorkGroupID.x * RT_PAIR_BUILD_BATCH + (single ? lane >> 4u : gl_WorkGroupID.z);
#else
    uint pair = gl_WorkGroupID.x;
    uint route = gl_WorkGroupID.z * RT_PAIR_LANES + gl_LocalInvocationIndex;
#endif
    uint mode = coefficientMode(p.format);
    float x = projectionInput(cfg.checkpoint + token, 2u * pair, mode);
    float y = projectionInput(cfg.checkpoint + token, 2u * pair + 1u, mode);
#if RT_FUSION
    uint base = leafAt(p.columns, token, pair, 0u);
    if (single) {
        uint digits = (lane >> 1u) & 7u, anchor = lane & 1u;
        vec2 terms = rtSingleTerms(x, y, digits, anchor);
        uint at = base + (digits << 6u) + (anchor << 3u);
        pairData[at] = floatBitsToUint(terms.x);
        pairData[at + 32u] = floatBitsToUint(terms.x);
        pairData[at + 16u] = floatBitsToUint(terms.y);
        pairData[at + 48u] = floatBitsToUint(-terms.y);
    } else {
        uvec3 targets;
        vec3 values = rtTripleTerms(x, y, lane >> 4u, lane & 15u, targets);
        pairData[base + targets.x] = floatBitsToUint(values.x);
        pairData[base + targets.y] = floatBitsToUint(values.y);
        pairData[base + targets.z] = floatBitsToUint(values.z);
    }
#else
    float value = rtPlanePair(x, y, cachedCodes(route), 56u + (route >> 7u));
    pairData[leafAt(p.columns, token, pair, route)] = floatBitsToUint(value);
#endif
}

#if RT_PAIR_CODE_WORDS
float restoreLeaf(uint bits, uint decoded) {
    // The smallest multiplier is 2^-9. Preserve software rounding if
    // the scaled value might underflow on a device flushing denormals.
    if ((bits & RT_MAGNITUDE) < 0x05000000u) {
        if ((bits & RT_MAGNITUDE) == 0u) return 0.0;
        int exponent = int((decoded >> 10u) & 31u) - 15;
        return rtScale(uintBitsToFloat(bits ^ ((decoded & 0x8000u) << 16u)), exponent);
    }
    return uintBitsToFloat(bits) * unpackHalf2x16(decoded & 0xfc00u).x;
}

// In a 16-weight group the low nibbles of the eight bytes encode
// axes 0..7. The high nibbles encode axes 8..15.
uvec3 loadGroup(Projection p, uint channel, uint axis) {
    uint row = physicalWeightRow(coefficientMode(p.format), channel);
    uint bank = uint(cfg.index == 7u);
    uint block = (axis / 64u) * RT_NVFP4_BLOCK_WORDS;
    uint group = (axis >> 4u) & 3u;
    uint word = block + 1u + 2u * group;
    uint scales = nvfp4LoadWord(bank, nvfp4WordAddress(p.weight, p.format, row, p.columns, block));
    uint lo = nvfp4LoadWord(bank, nvfp4WordAddress(p.weight, p.format, row, p.columns, word));
    uint hi = nvfp4LoadWord(bank, nvfp4WordAddress(p.weight, p.format, row, p.columns, word + 1u));
    uint scale = (scales >> (group * 8u)) & 255u;
    return uvec3(lo, hi, pairCodes[scale] >> 16u);
}

uint pairAt(uvec3 data, uint index) {
    uint shift = ((index & 1u) << 4u) + (index & 4u);
    uint word = ((index & 2u) == 0u ? data.x : data.y) >> shift;
    return (word & 15u) | ((word >> 4u) & 240u);
}

float decodeLeaf(uint base, uint codes, uint scaleBits) {
    if ((codes & 0x77u) == 0u || scaleBits == 0u) return 0.0;
    uint decoded = (pairCodes[codes] & 65535u) + scaleBits;
    uint bits = pairData[base + (decoded & (RT_PAIR_CACHE_ROUTES - 1u))];
    return restoreLeaf(bits, decoded);
}

vec2 cachedPair(uvec3 first, uvec3 second, uint base, uint index) {
    uint at = base + index * RT_PAIR_CACHE_ROUTES;
    return vec2(decodeLeaf(at, pairAt(first, index), first.z),
                decodeLeaf(at, pairAt(second, index), second.z));
}
#endif

float weightedLeaf(Projection p, uint token, uint channel, uint axis) {
    uint mode = coefficientMode(p.format);
    uint row = physicalWeightRow(mode, channel);
    uint bank = uint(cfg.index == 7u);
    uint block = (axis / 64u) * RT_NVFP4_BLOCK_WORDS;
    uint group = (axis >> 4u) & 3u;
    uint word = block + 1u + 2u * group + ((axis >> 2u) & 1u);
    uint scales = nvfp4LoadWord(bank, nvfp4WordAddress(p.weight, p.format, row, p.columns, block));
    uint packed = nvfp4LoadWord(bank, nvfp4WordAddress(p.weight, p.format, row, p.columns, word));
    uint shift = (axis & 3u) * 8u + ((axis >> 3u) & 1u) * 4u;
    uint codes = ((packed >> shift) & 15u) | (((packed >> (shift + 8u)) & 15u) << 4u);
    uint scale = (scales >> (group * 8u)) & 255u;
#if RT_PAIR_CODE_WORDS
    uint scaleBits = pairCodes[scale] >> 16u;
    if ((codes & 0x77u) == 0u || scaleBits == 0u) return 0.0;
    uint decoded = (pairCodes[codes] & 65535u) + scaleBits;
    uint route = decoded & (RT_PAIR_CACHE_ROUTES - 1u);
#else
    uint digits;
    int exponent;
    if ((codes & 0x77u) == 0u || !rtPairScale(scale, digits, exponent)) return 0.0;
    uint route = leafRoute(codes, digits, exponent);
#endif
    uint bits;
#if !RT_GEOMETRIC_TREE
    if (operation == RT_PAIR_CACHE_STAGE || cfg.padding1 != 0u) {
        bits = pairData[leafAt(p.columns, token, axis / 2u, route)];
    } else
#endif
    {
        float x = projectionInput(cfg.checkpoint + token, axis, mode);
        float y = projectionInput(cfg.checkpoint + token, axis + 1u, mode);
#if RT_FUSION
        // Apply the same canonical chart even when no cache fits.
        bits = floatBitsToUint(rtDirectLeaf(x, y, route));
#else
        return rtPlanePair(x, y, codes, scale);
#endif
    }
#if RT_PAIR_CODE_WORDS
    return restoreLeaf(bits, decoded);
#else
    if ((bits & RT_MAGNITUDE) == 0u) return 0.0;
    return rtScale(uintBitsToFloat(bits ^ ((codes & 8u) << 28u)), exponent);
#endif
}

RTNode leafNode(Projection p, uint token, uint channel, uint axis) {
    float first = weightedLeaf(p, token, channel, axis);
#if RT_FUSION
    float second = operation == RT_PAIR_CACHE_STAGE || channel + 1u < p.channels
                 ? weightedLeaf(p, token, channel + 1u, axis) : 0.0;
    return vec2(first, second);
#else
    return first;
#endif
}

void publishRoot(Projection p, uint token, uint channel, float value) {
    if (!rtFinite(value)) rtError(0x40000u);
    if (cfg.index == 7u) wordResult[8192u + channel] = floatBitsToUint(value);
    else geometryStoreProjection(cfg.index, p.full, cfg.checkpoint + token, channel, value);
}

// Parents overwrite their own left child. The last barrier can be omitted
// because the only invocation reading the root is the one that wrote it.
void reduceNodes(uint start, uint lane, uint activeCount, bool valid) {
    for (uint step = 1u; step < activeCount; step <<= 1u) {
        barrier();
        uint left = 2u * step * lane;
        if (valid && left + step < activeCount)
            nodes[start + left] = addNodes(nodes[start + left], nodes[start + left + step]);
    }
}

void storeNodes(uint base, uint tiles, uint channel, uint channels, RTNode result) {
#if RT_FUSION
    fp4Partials[base] = result.x;
    if (operation == RT_PAIR_CACHE_STAGE || channel + 1u < channels) fp4Partials[base + tiles] = result.y;
#else
    fp4Partials[base] = result;
#endif
}

// This specialization has no direct-ray leaf branch and no wide integer
// accumulator. The host only dispatches complete tiles, followed by a
// separate root dispatch which still handles classified wide rows.
void cachedSubtree(Projection p, uint token) {
    if (pairData[token] != 0u) return;
    const uint span = RT_PAIR_LANES / RT_PAIR_LOCAL_LEAVES;
    uint rank = gl_LocalInvocationIndex % RT_PAIR_LOCAL_LEAVES;
    uint lane = gl_LocalInvocationIndex / RT_PAIR_LOCAL_LEAVES;
    uint channel = cfg.step + (gl_WorkGroupID.x * RT_PAIR_LOCAL_LEAVES + rank) * RT_PAIR_CHANNELS;
    uint tile = gl_WorkGroupID.z;
    uint axis = tile * RT_PAIR_COLUMNS + lane * 2u * RT_PAIR_LOCAL_LEAVES;
    // Preserve the original balanced binary tree for all eight leaves.
#if RT_PAIR_CODE_WORDS
    uvec3 first = loadGroup(p, channel, axis), second = loadGroup(p, channel + 1u, axis);
    uint tableBase = leafAt(p.columns, token, axis / 2u, 0u);
    RTNode a = addNodes(cachedPair(first, second, tableBase, 0u), cachedPair(first, second, tableBase, 1u));
    RTNode b = addNodes(cachedPair(first, second, tableBase, 2u), cachedPair(first, second, tableBase, 3u));
    RTNode c = addNodes(cachedPair(first, second, tableBase, 4u), cachedPair(first, second, tableBase, 5u));
    RTNode d = addNodes(cachedPair(first, second, tableBase, 6u), cachedPair(first, second, tableBase, 7u));
#else
    RTNode a = addNodes(leafNode(p, token, channel, axis),       leafNode(p, token, channel, axis + 2u));
    RTNode b = addNodes(leafNode(p, token, channel, axis + 4u),  leafNode(p, token, channel, axis + 6u));
    RTNode c = addNodes(leafNode(p, token, channel, axis + 8u),  leafNode(p, token, channel, axis + 10u));
    RTNode d = addNodes(leafNode(p, token, channel, axis + 12u), leafNode(p, token, channel, axis + 14u));
#endif
    uint start = rank * span;
    nodes[start + lane] = addNodes(addNodes(a, b), addNodes(c, d));
    reduceNodes(start, lane, span, true);
    if (lane == 0u) {
        uint tiles = gl_NumWorkGroups.z;
        uint base = (token * p.channels + channel) * tiles + tile;
        storeNodes(base, tiles, channel, p.channels, nodes[start]);
    }
}

void runSubtree(Projection p, uint token) {
    uint tile = gl_WorkGroupID.z;
    bool leaf = operation == 1u;
    bool root = gl_NumWorkGroups.z == 1u;
    uint span = !leaf && root ? 1u << uint(findMSB(cfg.padding1 - 1u) + 1) : RT_PAIR_LANES;
    uint lane = gl_LocalInvocationIndex % span;
    uint start = gl_LocalInvocationIndex - lane;
    uint channel = cfg.step + RT_PAIR_CHANNELS * (gl_WorkGroupID.x * (RT_PAIR_LANES / span) + gl_LocalInvocationIndex / span);
    bool valid = channel < p.channels;
#if !RT_RESIDENT_OPTIMIZED
    if (leaf && lane == 0u && cfg.index == 7u) {
        for (uint i = 0u; i < RT_PAIR_CHANNELS && channel + i < p.channels; ++i)
            if (!wordBlockHit(channel + i, tile)) rtError(64u);
    }
#endif
    if (pairData[token] != 0u) {
        if (valid && root && lane == 0u)
            for (uint i = 0u; i < RT_PAIR_CHANNELS && channel + i < p.channels; ++i)
                publishRoot(p, token, channel + i, wideProjection(p, token, channel + i));
        return;
    }
    uint width = leaf ? p.columns / 2u : cfg.padding1;
    uint activeCount = min(RT_PAIR_LANES, width - tile * RT_PAIR_LANES);
    uint stride = leaf ? 1u : cfg.position;
    uint tiles = (p.columns + RT_PAIR_COLUMNS - 1u) / RT_PAIR_COLUMNS;
    uint base = (token * p.channels + channel) * tiles;
    uint index = tile * RT_PAIR_LANES + lane;
    if (valid && lane < activeCount) {
        if (leaf) nodes[start + lane] = leafNode(p, token, channel, index * 2u);
#if RT_FUSION
        else nodes[start + lane] = vec2(fp4Partials[base + index * stride],
            channel + 1u < p.channels ? fp4Partials[base + tiles + index * stride] : 0.0);
#else
        else nodes[start + lane] = fp4Partials[base + index * stride];
#endif
    }
    reduceNodes(start, lane, activeCount, valid);
    // Lane zero of each span produced its own root and is its only reader.
    if (valid && lane == 0u) {
        if (root) {
#if RT_FUSION
            publishRoot(p, token, channel, nodes[start].x);
            if (channel + 1u < p.channels) publishRoot(p, token, channel + 1u, nodes[start].y);
#else
            publishRoot(p, token, channel, nodes[start]);
#endif
        } else {
            uint at = base + (leaf ? tile : tile * RT_PAIR_LANES * stride);
            storeNodes(at, tiles, channel, p.channels, nodes[start]);
        }
    }
}

void main() {
#if RT_CACHED_TREE
    if (operation == RT_TREE_INIT) {
        buildTreeDigits();
        return;
    }
#endif
    if (stopped()) return;
    Projection p = projection(cfg.index);
    uint token = gl_WorkGroupID.y;
    if (operation == 0u) classifyRow(p, token);
#if RT_CACHED_TREE
    else if (operation == RT_TREE_LEAVES) buildCompactLeaves(p, token);
    else if (operation == RT_TREE_TILE) digitSubtree(p, token);
#endif
#if !RT_GEOMETRIC_TREE
    else if (operation == 3u) buildLeaves(p, token);
    else if (operation == RT_PAIR_CACHE_STAGE) cachedSubtree(p, token);
#endif
    else runSubtree(p, token);
#if RT_RESIDENT_OPTIMIZED
    if ((cfg.debug & 0x80000000u) == 0u) return;
#endif
#if RT_GEOMETRIC_TREE
    if (operation == RT_TREE_TILE) {
        uint hits = subgroupAdd(geometricLeafHits);
        if (subgroupElect() && hits != 0u) {
            uint old = atomicAdd(arithmeticStatus[6], hits);
            if (old > 0xffffffffu - hits) atomicAdd(arithmeticStatus[7], 1u);
        }
    }
#endif
    uint count = subgroupAdd(rtLocalQueries);
    if (subgroupElect() && count != 0u) {
        uint old = atomicAdd(arithmeticStatus[1], count);
        if (old > 0xffffffffu - count) atomicAdd(arithmeticStatus[2], 1u);
    }
}
