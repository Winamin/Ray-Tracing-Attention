// The signed leaf fits in 27 bits, but converting it to one FP32 value
// would lose low bits. Keep L = 8192*h + l in two exact FP32 coordinates.
// x <= 255 keeps the u offset on the 2^-14 lattice even at the last cell.
vec2 leafCell(uint slot) {
    return vec2(slot & 255u, slot >> 8u);
}

void writeGeometricLeaf(uint slot, int value) {
    int high = value >> 13;
    int low = value & 8191;
    float u = float(low + 1024) / 16384.0;
    float z = float(high + 8192) / 16384.0;
    vec2 a = leafCell(slot) - vec2(u, 0.25);
    uint at = slot * 9u;
    leafVertices[at]      = a.x;
    leafVertices[at + 1u] = a.y;
    leafVertices[at + 2u] = z;
    leafVertices[at + 3u] = a.x + 1.0;
    leafVertices[at + 4u] = a.y;
    leafVertices[at + 5u] = z;
    leafVertices[at + 6u] = a.x;
    leafVertices[at + 7u] = a.y + 1.0;
    leafVertices[at + 8u] = z;
}

// No storage-buffer load of the leaf or its vertices. The primitive ID
// is checked, never used as an index into a separate table of values.
uint geometricLeafHits = 0u;
vec2 traceGeometricLeaf(uint slot) {
    rayQueryEXT ray;
    rtCountArithmeticQuery();
    uvec2 address = leafSceneAddress;
    rayQueryInitializeEXT(ray, accelerationStructureEXT(address),
                          gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 255u,
                          vec3(leafCell(slot), 0.0), 0.0, vec3(0.0, 0.0, 1.0), 1.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec2(rtInvalid(1u));
    if (rayQueryGetIntersectionPrimitiveIndexEXT(ray, true) != slot)
        return vec2(rtInvalid(2u));
    float t = rayQueryGetIntersectionTEXT(ray, true);
    float u = rayQueryGetIntersectionBarycentricsEXT(ray, true).x;
    vec2 raw = vec2(t, u) * 16384.0;
    vec2 digits = roundEven(raw);
    if (!all(lessThan(abs(raw - digits), vec2(0.25))) ||
        digits.x <= 0.0 || digits.x >= 16384.0 || digits.y < 1024.0 || digits.y >= 9216.0)
        return vec2(rtInvalid(4u));
    ++geometricLeafHits;
    return digits - vec2(8192.0, 1024.0);
}

int joinGeometricDigits(vec2 sum) {
    vec2 digits = roundEven(sum);
    if (!all(lessThan(abs(sum - digits), vec2(0.25)))) {
        rtError(4u);
        return 0;
    }
    return int(digits.x) * 8192 + int(digits.y);
}

// The largest sum of eight components is below 2^16. Delay the
// integer recombination until after the last paired intersection.
int reduceGeometricLeaves(vec2 v[8]) {
    vec2 a = rtSumTwo(v[0], v[1]);
    vec2 b = rtSumTwo(v[2], v[3]);
    vec2 c = rtSumTwo(v[4], v[5]);
    vec2 d = rtSumTwo(v[6], v[7]);
    vec2 total = rtSumTwo(rtSumTwo(a, b), rtSumTwo(c, d));
    return joinGeometricDigits(total);
}

// A raw FP32 hit need not be correctly rounded by the intersection unit.
// Use the same two integer channels for aligned significands. Group
// partials are normal or zero (see treeScaleGroup). Reserve guard, round
// and sticky bits so the sole FP32 conversion rounds the exact sum.
float addGeometricPartials(float left, float right) {
    uint x = floatBitsToUint(left), y = floatBitsToUint(right);
    if ((x & RT_MAGNITUDE) < (y & RT_MAGNITUDE)) {
        uint tmp = x;
        x = y;
        y = tmp;
    }
    uint a = x & RT_MAGNITUDE, b = y & RT_MAGNITUDE;
    if (a >= RT_INFINITY) return rtInvalid(8u);
    if ((x ^ y) == RT_SIGN) return 0.0;
    uint gap = (a >> 23u) - (b >> 23u);
    if (b == 0u || gap > 25u) return uintBitsToFloat(x);
    // Only the direct-plane fallback can yield a subnormal input.
    if (b < 0x00800000u)
        return rtSumTwo(vec2(left, 0.0), vec2(right, 0.0)).x;
    uint hi = ((a & 0x7fffffu) | 0x800000u) << 3u;
    uint lo = ((b & 0x7fffffu) | 0x800000u) << 3u;
    uint aligned = (lo >> gap) | uint((lo & ((1u << gap) - 1u)) != 0u);
    vec2 p = vec2(hi >> 13u, hi & 8191u);
    vec2 q = vec2(aligned >> 13u, aligned & 8191u);
    int sum = joinGeometricDigits(rtSumTwo(p, ((x ^ y) & RT_SIGN) == 0u ? q : -q));
    float value = rtScale(float(sum), int(a >> 23u) - 127 - 26);
    return uintBitsToFloat(floatBitsToUint(value) | (x & RT_SIGN));
}
