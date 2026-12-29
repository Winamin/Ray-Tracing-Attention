// Each 6-bit digit product fits ten bits. Reconstruct the 24-bit
// significand product from two disjoint pairs of RT table entries.
uint treeDigitProductAt(uint x, uint at) {
    uint a = RT_PRODUCT_TABLE[at + (x & 63u)];
    uint b = RT_PRODUCT_TABLE[at + ((x >> 6u) & 63u)];
    uint c = RT_PRODUCT_TABLE[at + ((x >> 12u) & 63u)];
    uint d = RT_PRODUCT_TABLE[at + (x >> 18u)];
    return (a | (c << 12u)) + ((b | (d << 12u)) << 6u);
}
