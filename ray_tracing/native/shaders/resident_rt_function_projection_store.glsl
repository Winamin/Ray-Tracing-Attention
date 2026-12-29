// This backend evaluates every feature. Only one invocation per row
// writes the row count and increments the two request-wide counters.
void geometryCountGate(uint row, uint channel) {
    if (channel != 0u) return;
    featureWork[featureBase(row)] = FEATURE_WIDTH;
    atomicAdd(featureWork[featureGlobal() + 8u], FEATURE_WIDTH);
    atomicAdd(featureWork[featureGlobal() + 9u], FEATURE_WIDTH);
}

// Store one logical output coordinate for both the packed and legacy geometry paths.
void geometryStoreProjection(uint index, bool full, uint row, uint channel, float signal) {
    if (index == 3u) {
        feedForward[row * W + channel] = signal;
        geometryCountGate(row, channel);
    } else if (index == 5u) {
        uint at = row * W + channel;
        feedForward[at] = rtSwiGLU(feedForward[at], signal);
    } else if (index == 2u || index == 4u) {
        uint at = row * D + channel;
#if RT_FUSION == RT_FUSION_HYBRID
        // An ordinary shader add can flush subnormals to zero, even when
        // the other operand is zero. Lift both inputs by the same exact
        // power of two before adding and restore the exponent in bits.
        // Above 2^-100 a subnormal cannot change the larger rounded value
        // and even cancellation of adjacent FP32 values stays normal.
        float previous = state[at];
        uint largest = max(floatBitsToUint(previous) & RT_MAGNITUDE, floatBitsToUint(signal) & RT_MAGNITUDE);
        float result;
        if (largest < 0x0d800000u)
            result = rtScale(rtScale(previous, 32) + rtScale(signal, 32), -32);
        else
            result = previous + signal;
        state[at] = rtFinite(result) ? result : rtInvalid(8u);
#else
        state[at] = rtAdd(state[at], signal);
#endif
    } else if (index == 0u) {
        uint width = full ? Q : RT_STATE_KEY_WIDTH;
        uint copies = full ? 1u : RT_STATE_HEADS / RT_STATE_KEY_HEADS;
        for (uint i = 0u; i < copies; ++i) queries[row * A + channel + i * width] = signal;
    } else if (index == 6u) {
        feedForward[row * W + channel] = signal;
    } else {
        uint target = full ? (channel / RT_ATTENTION_HEAD_DIM) * (RT_QUERY_WIDTH / RT_GQA_WIDTH)
                    * RT_ATTENTION_HEAD_DIM + channel % RT_ATTENTION_HEAD_DIM : channel;
        if (index == 1u) {
            uint copies = full ? RT_QUERY_WIDTH / RT_GQA_WIDTH : RT_STATE_HEADS / RT_STATE_KEY_HEADS;
            uint step = full ? RT_ATTENTION_HEAD_DIM : RT_STATE_KEY_WIDTH;
            for (uint i = 0u; i < copies; ++i) keys[row * A + target + i * step] = signal;
        } else if (index == 8u) {
            uint copies = full ? RT_QUERY_WIDTH / RT_GQA_WIDTH : 1u;
            uint at = row * W + (full ? Q : S) + target;
            for (uint i = 0u; i < copies; ++i) feedForward[at + i * RT_ATTENTION_HEAD_DIM] = signal;
        }
    }
}
