// Group rows by normalized UE4M3 fraction, relative sign, and two
// magnitudes. The sign of the first code is restored by the consumer.
#if RT_FUSION
// E2M1 levels doubled are 0,1,2,3,4,6,8,12. Strip common powers of two
// so one digit (the anchor) is 1 or 3. Zero does not restrict the shift.
uint digitPower(uint digit) {
    return digit == 0u ? 7u : (digit >> 1u) - uint(digit > 1u && (digit & 1u) != 0u);
}

uint removePower(uint digit, uint power, uint sharedPower) {
    if (digit == 0u) return 0u;
    return digit - 2u * sharedPower + uint(power == sharedPower && (digit & 1u) == 0u);
}
#endif

uint leafRoute(uint codes, uint digits, inout int exponent) {
    uint relative = ((codes >> 3u) ^ (codes >> 7u)) & 1u;
#if RT_FUSION
    uint a = codes & 7u, b = (codes >> 4u) & 7u;
    uint ax = digitPower(a), bx = digitPower(b), sharedPower = min(ax, bx);
    a = removePower(a, ax, sharedPower);
    b = removePower(b, bx, sharedPower);
    exponent += int(sharedPower);
    uint index = ax == sharedPower ? (a - 1u) * 4u + b : 16u + (b - 1u) * 4u + a;
    return (digits << 6u) | (relative << 5u) | index;
#else
    return (digits << 7u) | (relative << 6u) | ((codes >> 1u) & 56u) | (codes & 7u);
#endif
}

uint cachedCodes(uint route) {
#if RT_FUSION
    uint anchor = 1u + ((route >> 3u) & 1u) * 2u;
    uint other = route & 7u;
    uint codes = (route & 16u) == 0u ? anchor | (other << 4u) : other | (anchor << 4u);
    return codes | ((route & 32u) << 2u);
#else
    return (route & 7u) | ((route & 120u) << 1u);
#endif
}

#if RT_FUSION
// The same 16 charts drive the host's inverse matrices and the shader's
// output routing. Routes are defined on nonnegative X,Y. The input signs
// select the appropriate relative-sign slot and the overall sign.
const uint leafCharts[16] = uint[16](RT_LEAF_CHARTS);

uint relativeInputSign(float x, float y) {
    return ((floatBitsToUint(x) ^ floatBitsToUint(y)) >> 26u) & 32u;
}

float restoreTerm(float v, int shift, uint sign) {
    return uintBitsToFloat(floatBitsToUint(rtScale(v, shift)) ^ sign);
}

vec3 traceLeafChart(uint id, vec3 origin, out uint face) {
    rtCountArithmeticQuery();
    face = 0u;
    // Bind the bank address first; Adreno rejects an inlined
    // accelerationStructureEXT(rtPairAddress(...)) expression.
    uvec2 address = rtPairAddress(id / RT_PAIR_BANK_SIZE);
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, accelerationStructureEXT(address),
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 1u << (id % RT_PAIR_BANK_SIZE),
        origin, 0.0, vec3(0.0, 0.0, 1.0), RT_PAIR_CHART_SCALE);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec3(rtInvalid(0x80000u));
    face = rayQueryGetIntersectionPrimitiveIndexEXT(ray, true);
    if (rayQueryGetIntersectionInstanceCustomIndexEXT(ray, true) != id || face >= 4u)
        return vec3(rtInvalid(0x20000u));
    return vec3(rayQueryGetIntersectionBarycentricsEXT(ray, true), rayQueryGetIntersectionTEXT(ray, true));
}

// With one zero coefficient the two axes can have independent exponents.
// Use an interior dummy coordinate for an input of zero.
vec2 rtSingleTerms(float x, float y, uint digits, uint anchor) {
    RTBinaryOperand a = rtEncode(x), b = rtEncode(y);
    if (a.significand == 0.0 && b.significand == 0.0) return vec2(0.0);
    uint id = (digits << 7u) | (anchor << 6u) | 8u;
    uint face;
    vec3 hit = traceLeafChart(id, vec3(max(1.0, a.significand), max(1.0, b.significand), -1.0), face);
    if (face != 0u || !(hit.x > 0.0 && hit.y > 0.0 && hit.x < 0.5 && hit.y < 0.5))
        return vec2(rtInvalid(4u));
    return vec2(a.significand == 0.0 ? 0.0 : restoreTerm(hit.x, a.exponent + RT_PAIR_CHART_SHIFT, floatBitsToUint(x) & RT_SIGN),
                b.significand == 0.0 ? 0.0 : restoreTerm(hit.y, b.exponent + RT_PAIR_CHART_SHIFT, floatBitsToUint(y) & RT_SIGN));
}

// Return twice the smaller magnitude for each of the two nonzero pairs.
// One is always an anchor (1 or 3), so larger digits can be clamped at 3.
vec2 smallerDigits(uvec2 routes) {
    uvec2 anchors = 1u + ((routes >> 3u) & 1u) * 2u;
    return vec2(min(anchors, routes & 7u));
}

// For normalized nonnegative inputs X,Y, one vertical ray returns
//    64*u = |aX+bY|, 64*v = |cX+dY|, t = eX+fY.
// Each coefficient already includes the normalized UE4M3 fraction. The
// third pair is positive, so t never needs a sign test or a second chart.
vec3 rtTripleTerms(float x, float y, uint digits, uint job, out uvec3 targets) {
    uint packed = leafCharts[job];
    uvec3 routes = uvec3(packed, packed >> 6u, packed >> 12u) & 63u;
    targets = (routes ^ relativeInputSign(x, y)) | (digits << 6u);
    RTBinaryOperand a = rtEncode(x), b = rtEncode(y);
    if (a.significand == 0.0 && b.significand == 0.0) return vec3(0.0);
    int shift = a.significand == 0.0 ? b.exponent : b.significand == 0.0 ? a.exponent : max(a.exponent, b.exponent);
    vec3 origin = vec3(rtScale(a.significand, a.exponent - shift), rtScale(b.significand, b.exponent - shift), 0.0);
    uint face, id = (digits << 7u) | ((job & 8u) << 3u) | (job & 7u);
    vec3 hit = traceLeafChart(id, origin, face);
    if (!(hit.x >= 0.0 && hit.y >= 0.0 && hit.x < 0.5 && hit.y < 0.5 && hit.z > 0.0 && hit.z < RT_PAIR_CHART_SCALE))
        return vec3(rtInvalid(4u));
    uint sign = floatBitsToUint(x) & RT_SIGN;
    int scale = shift + RT_PAIR_CHART_SHIFT;
    vec3 result = vec3(restoreTerm(hit.x, scale, sign ^ ((face & 2u) << 30u)),
                       restoreTerm(hit.y, scale, sign ^ ((face & 1u) << 31u)),
                       restoreTerm(hit.z, shift, sign));
    // Near a difference's zero line, use the exact Q27 rebase on its
    // scalar plane. The threshold is half the smaller coefficient times
    // max(X,Y), in barycentric units (2 * 2 * 8 * 64 = 2048).
    vec2 bound = smallerDigits(routes.xy) * max(origin.x, origin.y) * float(8u + digits) * (1.0 / 2048.0);
    if ((routes.x & 32u) != 0u && hit.x < bound.x)
        result.x = rtPlanePair(x, y, cachedCodes(targets.x), 56u + digits);
    if ((routes.y & 32u) != 0u && hit.y < bound.y)
        result.y = rtPlanePair(x, y, cachedCodes(targets.y), 56u + digits);
    return result;
}

float rtDirectLeaf(float x, float y, uint route) {
    uint digits = route >> 6u;
    if ((route & 7u) == 0u) {
        vec2 terms = rtSingleTerms(x, y, digits, (route >> 3u) & 1u);
        return (route & 16u) == 0u ? terms.x : ((route & 32u) == 0u ? terms.y : -terms.y);
    }
    // Inverse chart table for the uncached path. Low four bits select
    // the chart, the remaining bits select u, v or t. Validate the inverse
    // against the shared chart before exposing the result.
    const uint inverseChart[64] = uint[64](
         0u,46u,35u,34u,33u, 1u,32u, 0u, 0u,38u,43u,47u,44u,40u, 3u, 2u,
         0u, 0u,41u, 0u,37u, 5u,36u, 4u, 0u, 0u,42u, 0u,45u,39u, 7u, 6u,
         0u,23u,15u,13u,11u,10u, 9u, 8u, 0u,29u,17u,19u,22u,20u,14u,12u,
         0u, 0u,16u, 0u,27u,26u,25u,24u, 0u, 0u,21u, 0u,18u,31u,30u,28u);
    uint role = inverseChart[(route & 63u) ^ relativeInputSign(x, y)];
    uvec3 targets;
    vec3 result = rtTripleTerms(x, y, digits, role & 15u, targets);
    if (targets[role >> 4u] != route) return rtInvalid(16u);
    return result[role >> 4u];
}
#endif
