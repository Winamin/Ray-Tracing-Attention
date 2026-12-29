// Normalized FP32 inputs are in [0, 2). Near the zero line a triangle
// intersection may lose all significant bits, including its sign. Use a
// second coordinate chart on the SAME plane. For doubled slopes (m,-n),
// translating by any multiple of (n,m) changes neither height nor sign.
// Only subtract cell offsets from each coordinate, never the two terms.
// Inputs within four binary exponents have an exact 2^-27 fixed-point
// representation. Further apart, the largest level ratio (12) precludes
// cancellation. Scalar mode keeps its original overlapping 2^-16 cells.
bool rtRebasePair(RTBinaryOperand a, RTBinaryOperand b, uint first, uint second,
                  inout vec3 origin, inout int shift, out uint reverse) {
    // With a gap of five or more, even the 12:1 slope ratio cannot flip the sign.
    reverse = uint(b.exponent > a.exponent);
    if (abs(a.exponent - b.exponent) > 4) return false;
    const uint levels[8] = uint[8](0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u);
    uvec2 cellSize = uvec2(levels[second], levels[first]);
    uvec2 bits = floatBitsToUint(vec2(a.significand, b.significand));
    uvec2 xy = ((bits & 0x7fffffu) | 0x800000u) <<
               uvec2(a.exponent - shift + 4, b.exponent - shift + 4);
    // Route the ray, without subtracting the terms. Both unsigned comparison
    // keys fit in 32 bits: (2^28 - 1) * 12 < 2^32. The hit supplies the value.
    uvec2 key = xy * cellSize.yx;
    if (key.x == key.y) return true;
    reverse = uint(key.y > key.x);
#if RT_FUSION
    // For the difference of two almost equal products, move all the way
    // along the zero line on the exact Q27 lattice. At least one remainder
    // is smaller than its cell size. Both cannot vanish after the key test.
    uvec2 cell = xy / cellSize;
    uvec2 local = xy - min(cell.x, cell.y) * cellSize;
    int high = findMSB(max(local.x, local.y)) + 1;
    origin.xy = vec2(rtScale(float(local.x), -high), rtScale(float(local.y), -high));
    shift += high - 27;
#else
    uvec2 cell = (xy >> 11u) / cellSize;
    if (abs(int(cell.x) - int(cell.y)) > 1) return false;
    uvec2 local = xy - (min(cell.x, cell.y) << 11u) * cellSize;
    origin.xy = vec2(rtScale(float(local.x), -15), rtScale(float(local.y), -15));
    shift -= 12;
#endif
    return false;
}

// A returned positive distance is accepted only from the selected plane.
float rtTracePlane(vec3 origin, uint id, uint sx, uint reverse, int shift) {
    if (any(greaterThanEqual(origin.xy, vec2(2.0)))) return rtInvalid(0x10000u);
    uvec2 address = rtPairAddress(id / RT_PAIR_BANK_SIZE);
    rayQueryEXT ray;
    rtCountArithmeticQuery();
    rayQueryInitializeEXT(ray, accelerationStructureEXT(address),
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
        1u << (id % RT_PAIR_BANK_SIZE), origin, 0.0,
        vec3(0.0, 0.0, reverse == 0u ? 1.0 : -1.0), 64.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) == gl_RayQueryCommittedIntersectionNoneEXT) return rtInvalid(0x80000u);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT ||
        rayQueryGetIntersectionInstanceCustomIndexEXT(ray, true) != id ||
        rayQueryGetIntersectionPrimitiveIndexEXT(ray, true) >= 4u)
        return rtInvalid(0x20000u);
    float distance = rayQueryGetIntersectionTEXT(ray, true);
    if (!rtFinite(distance) || distance < 0.0) return rtInvalid(4u);
    if (distance == 0.0) return rtInvalid(0x80000u);
    float value = rtScale(distance, shift);
    if (!rtFinite(value)) return rtInvalid(0x40000u);
    return (floatBitsToUint(value) & RT_MAGNITUDE) == 0u ? 0.0 :
           uintBitsToFloat(floatBitsToUint(value) ^ ((sx ^ reverse) << 31u));
}

// Both direct and shared leaves use the same UE4M3 normalization.
bool rtPairScale(uint scaleByte, out uint digits, out int exponent) {
    digits = scaleByte & 7u;
    exponent = int((scaleByte >> 3u) & 15u) - 7;
    if (scaleByte == 127u || (exponent == -7 && digits == 0u)) return false;
    if (exponent == -7) {
        int top = findMSB(digits);
        digits = (digits << uint(3 - top)) & 7u;
        exponent = top - 9;
    }
    return true;
}

// Plane IDs are [UE4M3 fraction:3 | relative sign:1 | E2M1 magnitudes:3+3].
float rtPlanePair(float x, float y, uint codes, uint scaleByte) {
    if (!rtFinite(x) || !rtFinite(y)) return rtInvalid(8u);
    uint digits;
    int exponent;
    if (!rtPairScale(scaleByte, digits, exponent)) return 0.0;
    uint first = codes & 7u, second = (codes >> 4u) & 7u;
    uint sx = (floatBitsToUint(x) >> 31u) ^ ((codes >> 3u) & 1u);
    uint sy = (floatBitsToUint(y) >> 31u) ^ ((codes >> 7u) & 1u);
    if (first == 0u) x = 0.0;
    if (second == 0u) y = 0.0;
    RTBinaryOperand a = rtEncode(x), b = rtEncode(y);
    if (a.significand == 0.0 && b.significand == 0.0) return 0.0;
    if (a.significand == 0.0) { a.exponent = b.exponent; sx = sy; }
    if (b.significand == 0.0) { b.exponent = a.exponent; sy = sx; }
    int shift = max(a.exponent, b.exponent);
    vec3 origin = vec3(rtScale(a.significand, a.exponent - shift),
                       rtScale(b.significand, b.exponent - shift), 0.0);
    // The sign mismatch implies both coefficients and both inputs are nonzero.
    uint reverse = 0u;
    if (sx != sy && rtRebasePair(a, b, first, second, origin, shift, reverse)) return 0.0;
#if RT_FUSION
    // Zero coefficients have already placed the matching coordinate on
    // its zero axis. Any nonzero slope now gives the same height. Leave
    // the zero-coefficient plane slots free for the multi-output charts.
    first = max(first, 1u);
    second = max(second, 1u);
#endif
    uint id = (digits << 7u) | ((sx ^ sy) << 6u) | (first << 3u) | second;
    return rtTracePlane(origin, id, sx, reverse, shift + exponent);
}

// All internal nodes have unit slopes. Here a cell spans 4096 fixed-point
// units in both coordinates. Equal magnitudes with opposite signs are zero.
float rtPlaneSum(float x, float y) {
    uvec2 bits = floatBitsToUint(vec2(x, y));
    uvec2 mag = bits & RT_MAGNITUDE;
    if (any(greaterThanEqual(mag, uvec2(RT_INFINITY)))) return rtInvalid(8u);
    if (mag.x == 0u) return mag.y == 0u ? 0.0 : y;
    if (mag.y == 0u) return x;
    bool opposite = ((bits.x ^ bits.y) & RT_SIGN) != 0u;
    if (opposite && mag.x == mag.y) return 0.0;
    uint sign = bits.x >> 31u;
    uint reverse = uint(opposite && mag.y > mag.x);
    // Aligned subtraction of exponent fields is exact when both
    // normalized coordinates are representable without underflow.
    int shift = int(max(mag.x, mag.y) >> 23u) - 127;
    uvec2 e = mag >> 23u;
    vec3 origin;
    if (min(e.x, e.y) > uint(max(shift, 0))) {
        origin = vec3(uintBitsToFloat(mag - (uint(shift) << 23u)), 0.0);
    } else {
        RTBinaryOperand a = rtEncode(x), b = rtEncode(y);
        shift = max(a.exponent, b.exponent);
        origin = vec3(rtScale(a.significand, a.exponent - shift),
                      rtScale(b.significand, b.exponent - shift), 0.0);
    }
    if (opposite && min(origin.x, origin.y) >= 0.5) {
        uvec2 sig = floatBitsToUint(origin.xy);
        // In [0.5, 2), the significand needs 3 or 4 shifts for Q27.
        uvec2 xy = ((sig & 0x7fffffu) | 0x800000u) << ((sig >> 23u) - 123u);
        uvec2 cells = xy >> 12u;
        if (abs(int(cells.x) - int(cells.y)) <= 1) {
            uvec2 local = xy - (min(cells.x, cells.y) << 12u);
            origin.xy = vec2(rtScale(float(local.x), -15), rtScale(float(local.y), -15));
            shift -= 12;
        }
    }
    return rtTracePlane(origin, (2u << 3u) | 2u | (uint(opposite) << 6u), sign, reverse, shift);
}
