// Independent additions x0+y0, x1+y1 share a single hit. Per axis place
// the larger magnitude in [1/4,1/2) and encode the smaller signed operand
// in the direction. At z=0, t=1. The barycentrics are the two aligned
// sums divided by four. No ray is sent through a cancellation boundary.
vec2 rtSumTwo(vec2 left, vec2 right) {
    uvec2 x = floatBitsToUint(left), y = floatBitsToUint(right);
    uvec2 a = x & RT_MAGNITUDE, b = y & RT_MAGNITUDE;
    uvec2 hi = max(a, b), lo = min(a, b);
    if (any(greaterThanEqual(hi, uvec2(RT_INFINITY)))) return vec2(rtInvalid(8u));
    uvec2 sign = mix(x, y, greaterThan(b, a)) & RT_SIGN;
    uvec2 opposite = (x ^ y) & RT_SIGN;
    bvec2 cancel = equal(x ^ y, uvec2(RT_SIGN));
    bvec2 trace = greaterThan(mix(lo, uvec2(0u), cancel), uvec2(0u));
    uvec2 simple = mix(hi | sign, uvec2(0u), cancel);
    if (!any(trace)) return uintBitsToFloat(simple);

    ivec2 shift = ivec2(hi >> 23u) - 125;
    vec2 origin = uintBitsToFloat((hi & 0x7fffffu) | (125u << 23u));
    // An exponent gap of 125 or more cannot affect the rounded larger
    // operand. A zero or exactly cancelling pair uses a dummy interior hit.
    uvec2 aligned = lo - (uvec2(shift) << 23u);
    aligned = mix(uvec2(0u), aligned, greaterThan(ivec2(lo >> 23u), shift));
    vec2 direction = uintBitsToFloat(mix(uvec2(0u), aligned | opposite, trace));
    if (any(lessThan(lo, uvec2(0x00800000u)))) {
        for (int i = 0; i < 2; ++i) {
            if (!trace[i] || lo[i] >= 0x00800000u) continue;
            RTBinaryOperand big = rtEncode(uintBitsToFloat(hi[i]));
            RTBinaryOperand small = rtEncode(uintBitsToFloat(lo[i]));
            shift[i] = big.exponent + 2;
            origin[i] = big.significand * 0.25;
            float slope = rtScale(small.significand, small.exponent - shift[i]);
            direction[i] = uintBitsToFloat(floatBitsToUint(slope) | opposite[i]);
        }
    }

    rtCountArithmeticQuery();
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_TWO_SUM_FIELD, vec3(origin, -1.0), 0.0, vec3(direction, 1.0), 2.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec2(rtInvalid(1u | (128u << RT_TWO_SUM_FIELD)));
    vec2 uv = rayQueryGetIntersectionBarycentricsEXT(ray, true);
    if (!all(greaterThan(uv, vec2(0.0))) || !all(lessThan(uv, vec2(0.5))))
        return vec2(rtInvalid(4u));
    vec2 sums = vec2(rtScale(uv.x, shift.x + 2), rtScale(uv.y, shift.y + 2));
    return uintBitsToFloat(mix(simple, floatBitsToUint(sums) | sign, trace));
}
