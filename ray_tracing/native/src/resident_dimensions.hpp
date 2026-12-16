#pragma once
#include <cstdint>
#include "rt_model_config.h"
#include "rt_layer_map.hpp"
constexpr uint32_t MODEL_D = RT_HIDDEN_SIZE, MODEL_LAYERS = RT_LAYER_COUNT, MODEL_FF = RT_MIDDLE_SIZE, MODEL_STATE_HEADS = RT_STATE_HEADS, MODEL_GQA = RT_GQA_WIDTH;
constexpr uint32_t MODEL_V = RT_VOCABULARY_SIZE, MODEL_Q = RT_QUERY_WIDTH, MODEL_S = RT_STATE_WIDTH, MODEL_A = RT_WORKING_WIDTH, MODEL_W = RT_FF_STRIDE;
constexpr uint32_t MODEL_FULL = RT_FULL_COUNT, MODEL_RECURRENT = RT_RECURRENT_COUNT;
// A mixed-format layer may time the four Q/K/gate/V projections separately,
// plus output and three MLP projections, for each of 64 decode steps.
constexpr uint32_t RT_FUNCTION_QUERY_PAIRS = (3u * MODEL_FULL + 8u * MODEL_LAYERS + 8u) * 64u + 1u;
constexpr uint32_t RT_QUERY_PAIRS = RT_FUNCTION_QUERY_PAIRS > 4095u ? RT_FUNCTION_QUERY_PAIRS : 4095u;
constexpr uint32_t RT_RECOVERY_QUERY = RT_QUERY_PAIRS * 2u, RT_TIMESTAMP_COUNT = RT_RECOVERY_QUERY + 2u;
constexpr uint32_t HISTORY_BYTES = ((MODEL_GQA + 255u) / 256u * (144u + 210u) + 7u) / 8u * 8u, HISTORY_SLOT_BITS = 20u, HISTORY_SLOT_MASK = (1u << HISTORY_SLOT_BITS) - 1u;
constexpr uint32_t fullIndex(uint32_t layer) { return MODEL_FULL_INDEX[layer]; }
constexpr bool fullLayer(uint32_t layer)
{
    for (uint32_t i = 0; i < MODEL_FULL; i++)
        if (MODEL_FULL_LAYERS[i] == layer)
            return true;
    return false;
}
