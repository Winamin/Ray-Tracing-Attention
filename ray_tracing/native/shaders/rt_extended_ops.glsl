// Field 3 handles products and sums. Static lookups use a disjoint area of field 1.
#if RT_OP_PV || RT_OP_STATE
// At z=0, t is the normalized multiplier. The two barycentrics
// give both products divided by 16, with no division in the shader.
vec2 rtPairScale(vec2 values, float factor) {
    uvec2 bits = floatBitsToUint(values);
    uint f = floatBitsToUint(factor);
    uvec2 mag = bits & RT_MAGNITUDE;
    if ((f & RT_MAGNITUDE) >= RT_INFINITY || any(greaterThanEqual(mag, uvec2(RT_INFINITY))))
        return vec2(rtInvalid(8u));
    if ((f & RT_MAGNITUDE) == 0u || all(equal(mag, uvec2(0u)))) return values * factor;
    // Use a nonzero dummy mantissa for zero components, to avoid edge hits.
    vec2 m = uintBitsToFloat((bits & 0x7fffffu) | 0x3f800000u);
    float a = uintBitsToFloat((f & 0x7fffffu) | 0x3f800000u);
    ivec2 shifts = ivec2(mag >> 23u) + int((f & RT_MAGNITUDE) >> 23u) - 254;
    if ((f & RT_MAGNITUDE) < 0x800000u ||
        any(lessThan(mag - 1u, uvec2(0x7fffffu))) ||
        any(lessThan(shifts, ivec2(-126))) || any(greaterThan(shifts, ivec2(125))))
        return values * factor;
    rayQueryEXT ray;
    rtCountArithmeticQuery();
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_TWO_SUM_FIELD, vec3(0.0, 0.0, -a), 0.0, vec3(m * 0.25, 1.0), 2.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec2(rtInvalid(1u));
    vec2 p = rayQueryGetIntersectionBarycentricsEXT(ray, true) * 16.0;
    if (!all(greaterThanEqual(p, vec2(1.0))) || !all(lessThanEqual(p, vec2(4.0))))
        return vec2(rtInvalid(4u));
    uvec2 result = floatBitsToUint(p) + (uvec2(shifts) << 23u);
    return uintBitsToFloat(mix(result, uvec2(0u), equal(mag, uvec2(0u))) | ((bits ^ f) & RT_SIGN));
}
#endif

#if RT_OP_ARGMAX
// Map floats to monotonically increasing unsigned words. A half-bin
// offset on each axis keeps the first differing limb off the diagonal.
uint rtLogitChoice(float left, float right) {
    uint a = floatBitsToUint(left), b = floatBitsToUint(right);
    if ((a & RT_MAGNITUDE) >= RT_INFINITY || (b & RT_MAGNITUDE) >= RT_INFINITY)
        return rtMaximumChoice(left, right);
    a ^= (a & RT_SIGN) != 0u ? 0xffffffffu : RT_SIGN;
    b ^= (b & RT_SIGN) != 0u ? 0xffffffffu : RT_SIGN;
    uint shift = (a >> 16u) == (b >> 16u) ? 0u : 16u;
    vec2 uv = (vec2((uvec2(a, b) >> shift) & 65535u) + 0.5) / 65536.0;
    rayQueryEXT ray;
    rtCountArithmeticQuery();
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_LOOKUP_FIELD, vec3(uv.x, 8.0 + uv.y, -1.0), 0.0, vec3(0,0,1), 2.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
        rtError(1u);
        return rtMaximumChoice(left, right);
    }
    uint id = rayQueryGetIntersectionPrimitiveIndexEXT(ray, true);
    if (id < RT_COMPARE_FIRST || id > RT_COMPARE_FIRST + 1u) rtError(2u);
    return uint(id == RT_COMPARE_FIRST);
}
#endif
