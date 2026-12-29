// Shared by the matrix-vector and cooperative matrix decoders.
uint physicalWeightRow(uint mode, uint row) {
    uint head = row / RT_ATTENTION_HEAD_DIM;
    uint inHead = row % RT_ATTENTION_HEAD_DIM;
    if (mode == 1u || mode == 2u)
        return (2u * head + mode - 1u) * RT_ATTENTION_HEAD_DIM + originalRotaryAxis(inHead);
    if (mode == 3u)
        return head * RT_ATTENTION_HEAD_DIM + originalRotaryAxis(inHead);
    if (mode == 5u)
        return row % RT_STATE_KEY_WIDTH;
    return row;
}
