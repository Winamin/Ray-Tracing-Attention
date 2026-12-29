#pragma once
#include <array>
#include <cstdint>

// E2M1 magnitudes doubled are 0,1,2,3,4,6,8,12. One coefficient
// is odd after removal of a shared power of two. Store the sign and
// exponent increment at their binary16 positions, and route in bits 0..5.
// Both signed zero codes are valid. Check the zero pair before use.
namespace rt_pair_codebook
{
inline uint32_t pair(uint32_t codes)
{
    if (!(codes & 0x77u)) return 0u;
    constexpr uint32_t doubled[] = {0, 1, 2, 3, 4, 6, 8, 12};
    uint32_t a = codes & 7u, b = (codes >> 4u) & 7u;
    uint32_t x = doubled[a], y = doubled[b], power = 0u;
    while (((x | y) & 1u) == 0u)
    {
        x >>= 1u;
        y >>= 1u;
        ++power;
    }
    while (doubled[a] != x) --a;
    while (doubled[b] != y) --b;
    const uint32_t index = (x & 1u) ? (a - 1u) * 4u + b : 16u + (b - 1u) * 4u + a;
    const uint32_t relative = ((codes >> 3u) ^ (codes >> 7u)) & 1u;
    return ((codes & 8u) << 12u) | (power << 10u) | (relative << 5u) | index;
}

// Match nvfp4Scale even for bytes outside the normal 7-bit UE4M3 range.
// The biased exponent occupies bits 10..14 and the chart fraction 6..8.
inline uint32_t scale(uint32_t byte)
{
    if ((byte & 127u) == 0u || byte == 127u) return 0u;
    int exponent = int((byte >> 3u) & 15u) - 7;
    uint32_t fraction = byte & 7u;
    if (exponent == -7)
    {
        exponent = -6;
        while (fraction < 8u)
        {
            fraction <<= 1u;
            --exponent;
        }
        fraction -= 8u;
    }
    return (uint32_t(exponent + 15) << 10u) | (fraction << 6u);
}

inline std::array<uint32_t, 256> build()
{
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < table.size(); ++i)
        table[i] = pair(i) | (scale(i) << 16u);
    return table;
}
}
