// Store one logical output coordinate for both the packed and legacy geometry paths.
void geometryStoreProjection(uint index, bool full, uint row, uint channel, float signal, uint gateCount) {
    if (index == 3u) {
        feedForward[row * W + channel] = signal;
        if (gateCount != 0u) {
            atomicAdd(featureWork[featureBase(row)], gateCount);
            atomicAdd(featureWork[featureGlobal() + 8u], gateCount);
            atomicAdd(featureWork[featureGlobal() + 9u], gateCount);
        }
    } else if (index == 5u) {
        uint at = row * W + channel;
        feedForward[at] = rtSwiGLU(feedForward[at], signal);
    } else if (index == 2u || index == 4u) {
        uint at = row * D + channel;
        state[at] = rtAdd(state[at], signal);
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
