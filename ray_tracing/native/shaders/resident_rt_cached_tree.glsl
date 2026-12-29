#if RT_GEOMETRIC_TREE
#include "rt_geometric_leaves.glsl"
#endif
#include "rt_digit_tables.glsl"

shared uint treeAxes[16u * 8u];
shared uint treeLargest;
shared float treeSums[RT_PAIR_LANES];

uint treePairBase(uint token, uint cols, uint pair) {
    uint slot = (token * (cols / 2u) + pair) * RT_TREE_ROUTES;
#if RT_GEOMETRIC_TREE
    return slot;
#else
    return cfg.rows + slot;
#endif
}

uint treeGroupExponent(uint token, uint cols, uint group) {
#if RT_GEOMETRIC_TREE
    return cfg.rows + token * (cols / 16u) + group;
#else
    return treePairBase(cfg.rows, cols, 0u) + token * (cols / 16u) + group;
#endif
}

// Every nonzero E2M1 magnitude is a power of two times 1 or 3.
// The digit table supplies 12*m, hence 1.5*x after exponent
// restoration. classifyRow guarantees a normal result for nonzero x.
float treeTripleHalf(float x) {
    uint bits = floatBitsToUint(x);
    uint m = (bits & 0x7fffffu) | 0x800000u;
    uint product = treeDigitProductAt(m, 0u);
    uint restored = floatBitsToUint(float(product)) + ((bits & 0xff800000u) - (153u << 23u));
    return (bits & RT_MAGNITUDE) == 0u ? x : uintBitsToFloat(restored);
}

// Factor the two-axis leaf into signed multiples. Quantize each axis
// once, then form all 128 canonical pairs with integer addition. Even
// 16 * 6 * 2^22 + 16 * 0.5 fits in a signed 30-bit group subtotal.
void buildCompactLeaves(Projection p, uint token) {
    if (pairData[token] != 0u) return;
    uint lane = gl_LocalInvocationIndex, group = gl_WorkGroupID.x;
    if (lane == 0u) treeLargest = 0u;
    barrier();
    float x = 0.0, tripleHalf = 0.0;
    if (lane < 16u) {
        x = projectionInput(cfg.checkpoint + token, group * 16u + lane, coefficientMode(p.format));
        atomicMax(treeLargest, floatBitsToUint(abs(x)));
        tripleHalf = treeTripleHalf(x);
    }
    barrier();
    int shift = treeLargest == 0u ? 0 : int(treeLargest >> 23u) - 126 - 22;
    if (lane == 0u) pairData[treeGroupExponent(token, p.columns, group)] = uint(shift);
    if (lane < 16u) {
        float scale = uintBitsToFloat(uint(127 - shift) << 23u);
        float levels[8] = float[8](0.0, x * 0.5, x, tripleHalf, x * 2.0, tripleHalf * 2.0, x * 4.0, tripleHalf * 4.0);
        [[unroll]] for (uint i = 0u; i < 8u; ++i)
            treeAxes[lane * 8u + i] = uint(int(roundEven(levels[i] * scale)));
    }
    barrier();
    uint pair = lane >> 4u;
    uint base = treePairBase(token, p.columns, group * 8u + pair);
    uint a = treeAxes[pair * 8u + (lane & 7u)];
    if ((lane & 8u) != 0u) a = 0u - a;
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        uint b = treeAxes[(pair + 8u) * 8u + i];
        uint slot = base + (lane & 15u) + i * 16u;
#if RT_GEOMETRIC_TREE
        writeGeometricLeaf(slot, int(a + b));
#else
        pairData[slot] = a + b;
#endif
    }
}

float treeGroup(uint base, int shift, uint bank, uint block, uint stride, uint group) {
    uint scale = (nvfp4LoadWord(bank, block) >> (group * 8u)) & 255u;
    uint lo = nvfp4LoadWord(bank, block + (1u + 2u * group) * stride);
    uint hi = nvfp4LoadWord(bank, block + (2u + 2u * group) * stride);
#if RT_GEOMETRIC_TREE
    vec2 v[8];
#else
    uint v[8];
#endif
    // Fold the high sign into both nibbles in four bytes at once. Each
    // multiplier byte is 0 or 1, so the product cannot cross a byte.
    uvec2 packed = uvec2(lo, hi);
    uvec2 negative = (packed & 0x80808080u) >> 7u;
    uvec2 keys = packed ^ (negative * 136u);
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        uint bit = 8u * (i & 3u);
        uint key = (keys[i >> 2u] >> bit) & 255u;
        uint slot = base + i * RT_TREE_ROUTES + key;
        bool negate = ((negative[i >> 2u] >> bit) & 1u) != 0u;
#if RT_GEOMETRIC_TREE
        vec2 value = traceGeometricLeaf(slot);
        v[i] = negate ? -value : value;
#else
        uint value = pairData[slot];
        v[i] = negate ? 0u - value : value;
#endif
    }
#if RT_GEOMETRIC_TREE
    return treeScaleGroup(reduceGeometricLeaves(v), shift, scale);
#else
    uint bits = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    return treeScaleGroup(int(bits), shift, scale);
#endif
}

// Each of 32 channels has four lanes with four 16-element groups per
// lane. The next dispatch merges 256-column roots in the same binary order.
void digitSubtree(Projection p, uint token) {
    if (pairData[token] != 0u) return;
    uint at = gl_LocalInvocationIndex;
    uint rank = at % RT_TREE_CHANNELS, lane = at / RT_TREE_CHANNELS;
    uint channel = cfg.step + gl_WorkGroupID.x * RT_TREE_CHANNELS + rank;
    uint tile = gl_WorkGroupID.z;
    uint bank = uint(cfg.index == 7u);
    uint row = physicalWeightRow(coefficientMode(p.format), channel);
    uint base = nvfp4WordAddress(p.weight, p.format, row, p.columns, 0u);
    uint stride = nvfp4WordAddress(p.weight, p.format, row, p.columns, 1u) - base;
    uint block = tile * 4u + lane;
    uint address = base + block * RT_NVFP4_BLOCK_WORDS * stride;
    float partials[4];
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        uint group = block * 4u + i;
        uint leaf = treePairBase(token, p.columns, group * 8u);
        int shift = int(pairData[treeGroupExponent(token, p.columns, group)]);
        partials[i] = treeGroup(leaf, shift, bank, address, stride, i);
    }
    treeSums[at] = treeAddFloat(treeAddFloat(partials[0], partials[1]), treeAddFloat(partials[2], partials[3]));
    barrier();
    if ((lane & 1u) == 0u) treeSums[at] = treeAddFloat(treeSums[at], treeSums[at + RT_TREE_CHANNELS]);
    barrier();
    if (lane == 0u) {
        float total = treeAddFloat(treeSums[rank], treeSums[rank + 2u * RT_TREE_CHANNELS]);
        fp4Partials[(token * p.channels + channel) * gl_NumWorkGroups.z + tile] = total;
    }
}
