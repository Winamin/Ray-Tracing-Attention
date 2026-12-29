// Dispatch 12 publishes softmax data before dispatch 8 reads any channel.
// Each head fits in a Q6_K block unless it straddles a 256-channel boundary.
#if RT_FUSION
bool geometrySharedScale(uint head) {
#if 256 % RT_ATTENTION_HEAD_DIM == 0
    return true;
#else
    uint first = sharedAxis(head * RT_ATTENTION_HEAD_DIM);
    return first / 256u == (first + RT_ATTENTION_HEAD_DIM - 1u) / 256u;
#endif
}

uint geometryValueBlock(uint axis) {
    return (RT_GQA_WIDTH + 255u) / 256u * 144u + (axis / 256u) * 210u;
}

float geometryValueFactor(uint slot, uint channel, bool sharedScale) {
    if (!sharedScale) return geometryHistory(slot, channel, true);
    uint axis = sharedAxis(channel);
    geometryHistoryWordBase = slot * (GEOMETRY_HISTORY_BYTES / 4u);
    return geometryQ6Factor(2u, geometryValueBlock(axis), axis % 256u);
}

// E = exp(score - max). One hit supplies both E and E*d, where d is the
// FP16 scale of the whole V block. For crossing heads keep d inside V.
vec2 geometryEnergy(float delta, uint slot, uint head) {
    float d = 1.0;
    if (geometrySharedScale(head)) {
        geometryHistoryWordBase = slot * (GEOMETRY_HISTORY_BYTES / 4u);
        d = geometryCoefficientHalf(2u, geometryValueBlock(sharedAxis(head * RT_ATTENTION_HEAD_DIM)) + 208u);
    }
    if (!rtFinite(d) || d < 0.0 || isnan(delta) || delta > 0.0) return vec2(rtInvalid(8u));
    if (delta == 0.0) return vec2(1.0, d);
#if RT_FUSION == RT_FUSION_RAY
    if (delta <= -RT_SWIGLU_LIMIT) {
        float energy = rtExp(delta);
        return vec2(energy, rtMultiply(energy, d));
    }
    RTBinaryOperand scale = rtEncode(d);
    vec2 hit = rtChartHit(RT_ENERGY_FIELD, delta, max(1.0, scale.significand), 1.0);
    return vec2(hit.x, d == 0.0 ? 0.0 : rtScale(hit.y, scale.exponent + 2));
#else
    float energy = exp(delta);
    return vec2(energy, energy * d);
#endif
}

// Compute numerator * sigmoid(gate) / sum(E). The ray's z direction
// absorbs the denominator, so no per-position division is needed in PV.
float geometryReadout(float numerator, float denominator, float gate) {
#if RT_SHADER_TENSOR
    return numerator / denominator * (RT_ATTENTION_GATE == 0 ? 1.0 : detectorSigmoid(gate));
#else
    if (RT_ATTENTION_GATE == 0) return rtDivide(numerator, denominator);
    if (!rtFinite(gate) || !rtFinite(numerator) || !(denominator > 0.0 && rtFinite(denominator)))
        return rtInvalid(8u);
    if ((floatBitsToUint(numerator) & RT_MAGNITUDE) == 0u) return numerator;
    if (rtMagnitude(gate) >= RT_SWIGLU_LIMIT)
        return rtMultiply(rtDivide(numerator, denominator), rtSigmoid(gate));
    RTBinaryOperand a = rtEncode(numerator), b = rtEncode(denominator);
    vec2 hit = rtChartHit(RT_SIGMOID_FIELD, gate, a.significand, b.significand);
    float result = rtScale(hit.y, a.exponent - b.exponent + 2);
    return uintBitsToFloat(floatBitsToUint(result) | (floatBitsToUint(numerator) & RT_SIGN));
#endif
}
#endif

void storeAttentionValue(uint row, uint channel, float value) {
#if RT_FUSION
    uint head = channel / RT_ATTENTION_HEAD_DIM;
    float denominator = physical[(row * max(H, uint(RT_ATTENTION_HEADS)) + head) * 2u + 1u];
    float gate = RT_ATTENTION_GATE == 1 ? feedForward[row * W + channel] : 0.0;
    value = geometryReadout(value, denominator, gate);
#else
    if (RT_ATTENTION_GATE == 1)
        value = rtMultiply(value, rtSigmoid(feedForward[row * W + channel]));
#endif
    detector[row * A + channel] = value;
}

void geometryValues() {
    const uint width = RT_PV_WIDTH, positions = RT_PV_LANES / width;
    const uint tiles = (RT_ATTENTION_HEAD_DIM + RT_PV_CHANNELS - 1u) / RT_PV_CHANNELS;
    uint lane = gl_LocalInvocationIndex, head = gl_WorkGroupID.x / tiles;
    uint axis = (gl_WorkGroupID.x % tiles) * width + lane % width;
    uint channel = head * RT_ATTENTION_HEAD_DIM + axis;
    uint row = gl_WorkGroupID.y + cfg.index;
    uint first = geometryHistoryFirst(row), time = absolute(row);
    if (first > time) return;
    uint count = time - first + 1u;
    uint base = (gl_WorkGroupID.y * RT_ATTENTION_HEADS + head) * cfg.padding1;
    uint secondPlane = gl_NumWorkGroups.y * RT_ATTENTION_HEADS * cfg.padding1;
    uint layerBase = parameters[blockBase() + 41u] * cfg.capacity;
#if RT_FUSION
    const uint axes = RT_ATTENTION_HEAD_DIM / 2u;
    vec2 sum = vec2(0.0);
    if (axis < axes) {
        bool sharedScale = geometrySharedScale(head);
        // Accumulate one strided subsequence per lane before exchanging
        // partials. Both axes belong to this head and share the same energy.
        for (uint chunk = lane / width; chunk < count; chunk += 2u * positions) {
            [[unroll]] for (uint i = 0u; i < 2u; ++i) {
                uint index = chunk + i * positions;
                if (i == 0u || index < count) {
                    uint slot = layerBase + (first + index) % cfg.capacity;
                    float energy = geometryScores[secondPlane + base + index];
                    vec2 v = vec2(geometryValueFactor(slot, channel, sharedScale),
                                  geometryValueFactor(slot, channel + axes, sharedScale));
#if RT_OP_PV
                    sum = rtSumTwo(sum, rtPairScale(v, energy));
#else
                    sum += v * energy;
#endif
                }
            }
        }
    }
    geometryWork[lane] = sum.x;
    geometryWork[lane + RT_PV_LANES] = sum.y;
    barrier();
    if (lane < width && axis < axes) {
#if RT_OP_PV
        for (uint i = 1u; i < min(positions, count); ++i) {
            uint index = i * width + lane;
            sum = rtSumTwo(sum, vec2(geometryWork[index], geometryWork[index + RT_PV_LANES]));
        }
#else
        [[unroll]] for (uint i = 1u; i < positions; ++i) {
            sum.x += geometryWork[i * width + lane];
            sum.y += geometryWork[i * width + lane + RT_PV_LANES];
        }
#endif
        storeAttentionValue(row, channel, sum.x);
        storeAttentionValue(row, channel + axes, sum.y);
    }
#else
    // Off mode parallelizes only the products. Add in the original causal
    // order, using the same prepared multiplier for every value channel.
    float sum = 0.0;
    for (uint chunk = 0u; chunk < count; chunk += positions) {
        uint index = chunk + lane / width;
        float product = 0.0;
        if (axis < RT_ATTENTION_HEAD_DIM && index < count) {
            uint slot = layerBase + (first + index) % cfg.capacity;
            float weight = geometryScores[base + index];
            float inverse = geometryScores[secondPlane + base + index];
            RTPreparedMultiplier beam = RTPreparedMultiplier(inverse, rtEncode(weight).exponent, floatBitsToUint(weight));
            product = rtMultiplyPrepared(geometryHistory(slot, channel, true), beam);
        }
        geometryWork[lane] = product;
        barrier();
        if (lane < width) {
            [[unroll]] for (uint i = 0u; i < positions; ++i)
                sum += geometryWork[i * width + lane];
        }
        barrier();
    }
    if (lane < width && axis < RT_ATTENTION_HEAD_DIM) storeAttentionValue(row, channel, sum);
#endif
}
