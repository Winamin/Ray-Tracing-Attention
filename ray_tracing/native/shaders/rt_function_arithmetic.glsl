const uint RT_SIGN = 0x80000000u;
const uint RT_MAGNITUDE = 0x7fffffffu;
const uint RT_INFINITY = 0x7f800000u;

struct RTBinaryOperand {
    float significand;
    int exponent;
};

bool rtFinite(float v) { return (floatBitsToUint(v) & RT_MAGNITUDE) < RT_INFINITY; }

void rtError(uint flag) {
#ifdef RT_FUNCTION_PUBLISH_ERROR
    atomicOr(control[3], 8192u | flag);
#endif
    atomicOr(arithmeticStatus[0], flag);
}

float rtInvalid(uint flag) {
    rtError(flag);
    return uintBitsToFloat(0x7fc00000u);
}

float rtBad(uint flag, float a, float b) {
    return rtInvalid(flag);
}

float rtNegate(float value) {
    return uintBitsToFloat(floatBitsToUint(value) ^ RT_SIGN);
}

float rtMagnitude(float value) {
    return uintBitsToFloat(floatBitsToUint(value) & RT_MAGNITUDE);
}

RTBinaryOperand rtEncode(float value) {
    uint bits = floatBitsToUint(value) & RT_MAGNITUDE;
    uint encodedExponent = bits >> 23u;
    uint fraction = bits & 0x7fffffu;
    if (bits == 0u) return RTBinaryOperand(0.0, 0);
    if (encodedExponent == 0u) {
        int leading = findMSB(fraction);
        fraction = (fraction << uint(23 - leading)) & 0x7fffffu;
        return RTBinaryOperand(uintBitsToFloat(0x3f800000u | fraction), leading - 149);
    }
    return RTBinaryOperand(uintBitsToFloat(0x3f800000u | fraction), int(encodedExponent) - 127);
}

float rtScale(float value, int shift) {
    uint bits = floatBitsToUint(value);
    uint sign = bits & RT_SIGN;
    uint magnitude = bits & RT_MAGNITUDE;
    if (magnitude == 0u || magnitude >= RT_INFINITY) return value;
    uint encodedExponent = magnitude >> 23u;
    int scaledExponent = int(encodedExponent) + shift;
    if (encodedExponent != 0u && scaledExponent >= 1 && scaledExponent <= 254)
        return uintBitsToFloat(sign | (uint(scaledExponent) << 23u) | (magnitude & 0x7fffffu));
    RTBinaryOperand operand = rtEncode(value);
    uint fraction = floatBitsToUint(operand.significand) & 0x7fffffu;
    int exponent = operand.exponent + shift;
    if (exponent > 127) return uintBitsToFloat(sign | RT_INFINITY);
    if (exponent >= -126) {
        return uintBitsToFloat(sign | (uint(exponent + 127) << 23u) | fraction);
    }
    uint right = uint(-126 - exponent);
    if (right > 24u) return uintBitsToFloat(sign);
    uint significand = fraction | 0x800000u;
    uint rounded = significand >> right;
    uint remainder = significand & ((1u << right) - 1u);
    uint halfway = 1u << (right - 1u);
    if (remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)) rounded++;
    return uintBitsToFloat(sign | rounded);
}

void rtCountArithmeticQuery() {
#ifdef RT_MATH_COUNTER
    if ((cfg.debug & 0x80000000u) == 0u) return;
#endif
#ifdef RT_FUNCTION_LOCAL_COUNTER
#ifdef RT_FUNCTION_DISABLE_COUNTER
    if ((cfg.debug & 0x80000000u) == 0u) return;
#endif
    rtLocalQueries++;
#else
    uint old = atomicAdd(arithmeticStatus[1], 1u);
    if (old == 0xffffffffu) atomicAdd(arithmeticStatus[2], 1u);
#endif
}

float rtIntersection(uint operatorId, vec3 origin, vec3 direction) {
    rtCountArithmeticQuery();
    rayQueryEXT query;
    rayQueryInitializeEXT(query, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << operatorId, origin, 0.0, direction, 8.0);
    // Arithmetic acceleration structures contain only opaque triangles.
    // No candidate can be reported to the shader. One proceed completes
    // traversal, including a miss. History enumeration is separate.
    rayQueryProceedEXT(query);
    if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
        rtError(128u << operatorId);
        return rtInvalid(1u);
    }
    float distance = rayQueryGetIntersectionTEXT(query, true);
    uint bits = floatBitsToUint(distance);
    if ((bits & RT_SIGN) != 0u || (bits & RT_MAGNITUDE) >= RT_INFINITY)
        return rtInvalid(4u);
    return distance;
}

float rtAdd(float left, float right) {
    uint leftBits = floatBitsToUint(left), rightBits = floatBitsToUint(right);
    uint leftMagnitude = leftBits & RT_MAGNITUDE, rightMagnitude = rightBits & RT_MAGNITUDE;
    if (leftMagnitude >= RT_INFINITY || rightMagnitude >= RT_INFINITY) return rtBad(8u|(1u<<20),left,right);
    if (leftMagnitude == 0u) return right;
    if (rightMagnitude == 0u) return left;
    RTBinaryOperand a = rtEncode(left), b = rtEncode(right);
    int commonExponent = max(a.exponent, b.exponent);
    float alignedA = rtScale(a.significand, a.exponent - commonExponent);
    float alignedB = rtScale(b.significand, b.exponent - commonExponent);
    uint sign;
    float distance;
    if (((leftBits ^ rightBits) & RT_SIGN) == 0u) {
        distance = rtIntersection(0u, vec3(0.0, alignedB, rtNegate(alignedA)), vec3(0.0, 0.0, 1.0));
        if (!rtFinite(distance)) rtError(1u << 27);
        sign = leftBits & RT_SIGN;
    } else {
        if (leftMagnitude == rightMagnitude) return 0.0;
        if (alignedA == alignedB) return 0.0;
        bool leftLarger = leftMagnitude > rightMagnitude;
        float larger = leftLarger ? alignedA : alignedB;
        float smaller = leftLarger ? alignedB : alignedA;
        if (!rtFinite(larger) || !rtFinite(smaller)) return 0.0;
        if (!(larger > smaller)) return 0.0;
        uint largerBits = floatBitsToUint(larger), smallerBits = floatBitsToUint(smaller);
        if (((largerBits ^ smallerBits) & 0x7f800000u) == 0u) {
            uint delta = largerBits - smallerBits;
            int shift = int((largerBits >> 23u) & 0xffu) - 127 - 23 + commonExponent;
            return uintBitsToFloat(floatBitsToUint(rtScale(float(delta), shift)) | ((leftLarger ? leftBits : rightBits) & RT_SIGN));
        }
        // Opposite signs can also cancel across a power of two. For example
        // 1 - nextDown(1) puts the ray only 2^-24 from the plane. In the
        // adjacent exponent bin, align the significands on the smaller grid.
        // When larger <= 2*smaller the difference fits exactly in 24 bits.
        if ((smallerBits >> 23u) == 126u && larger <= 2.0 * smaller) {
            uint hi = (largerBits & 0x7fffffu) | 0x800000u;
            uint lo = (smallerBits & 0x7fffffu) | 0x800000u;
            float difference = rtScale(float(2u * hi - lo), commonExponent - 24);
            return uintBitsToFloat(floatBitsToUint(difference) | ((leftLarger ? leftBits : rightBits) & RT_SIGN));
        }
        distance = rtIntersection(0u, vec3(0.0, larger, smaller), vec3(0.0, 0.0, 1.0));
        if(!rtFinite(distance)) {
            rtError(1u << 28);
        }
        sign = (leftLarger ? leftBits : rightBits) & RT_SIGN;
    }
    return uintBitsToFloat(floatBitsToUint(rtScale(distance, commonExponent)) | sign);
}

float rtSubtract(float left, float right) {
    return rtAdd(left, rtNegate(right));
}

uint rtMaximumChoice(float left, float right) {
    uint leftBits = floatBitsToUint(left), rightBits = floatBitsToUint(right);
    if (leftBits == 0xff800000u) return 1u;
    if (rightBits == 0xff800000u) return 0u;
    uint leftMagnitude = leftBits & RT_MAGNITUDE, rightMagnitude = rightBits & RT_MAGNITUDE;
    if (leftMagnitude >= RT_INFINITY || rightMagnitude >= RT_INFINITY) { rtInvalid(8u|(2u<<20)); return 0u; }
    if (leftBits == rightBits) return 0u;
    if (((leftBits ^ rightBits) & RT_SIGN) != 0u)
        return (leftBits & RT_SIGN) == 0u ? 0u : 1u;
    bool negative = (leftBits & RT_SIGN) != 0u;
    if (leftMagnitude == 0u) return negative ? 0u : 1u;
    if (rightMagnitude == 0u) return negative ? 1u : 0u;
    // Same-sign finite non-zero values: IEEE magnitude order is a bit compare.
    return ((leftMagnitude > rightMagnitude) != negative) ? 0u : 1u;
}

float rtMaximum(float left, float right) {
    return rtMaximumChoice(left, right) == 0u ? left : right;
}

struct RTPreparedMultiplier { float inverse; int exponent; uint bits; };

RTPreparedMultiplier rtPrepareMultiplier(float value) {
    uint bits = floatBitsToUint(value), magnitude = bits & RT_MAGNITUDE;
    if (magnitude == 0u) return RTPreparedMultiplier(0.0, 0, bits);
    if (magnitude >= RT_INFINITY) return RTPreparedMultiplier(rtInvalid(8u|(3u<<20)), 0, bits);
    RTBinaryOperand operand = rtEncode(value);
    float inverse = rtIntersection(1u, vec3(0.0), vec3(0.0, 0.0, operand.significand));
    if (!rtFinite(inverse)) rtError(1u << 31);
    return RTPreparedMultiplier(inverse, operand.exponent, bits);
}

float rtMultiplyPrepared(float value, RTPreparedMultiplier weight) {
    uint bits = floatBitsToUint(value), magnitude = bits & RT_MAGNITUDE;
    uint sign = (bits ^ weight.bits) & RT_SIGN;
    if (magnitude >= RT_INFINITY || (weight.bits & RT_MAGNITUDE) >= RT_INFINITY || (floatBitsToUint(weight.inverse) & RT_MAGNITUDE) >= RT_INFINITY) return rtInvalid(8u|(4u<<20));
    if (magnitude == 0u || (weight.bits & RT_MAGNITUDE) == 0u) return uintBitsToFloat(sign);
    RTBinaryOperand operand = rtEncode(value);
    float product = rtIntersection(0u, vec3(0.0, operand.significand, 0.0), vec3(0.0, 0.0, weight.inverse));
    if (!rtFinite(product)) rtError(1u << 29);
    return uintBitsToFloat(floatBitsToUint(rtScale(product, operand.exponent + weight.exponent)) | sign);
}

struct RTPreparedPair {
    uvec2 digits;
    ivec2 exponent;
    uvec2 bits;
};

float rtDivide(float numerator,float denominator);

RTPreparedPair rtPreparePair(float first,float second) {
    uvec2 bits=uvec2(floatBitsToUint(first),floatBitsToUint(second));
    uvec2 magnitude=bits&uvec2(RT_MAGNITUDE);
    if(any(greaterThanEqual(magnitude,uvec2(RT_INFINITY))))rtInvalid(8u|(5u<<20));
    RTBinaryOperand a=rtEncode(first),b=rtEncode(second);
    uvec2 significand=uvec2(floatBitsToUint(a.significand),floatBitsToUint(b.significand))&uvec2(0x7fffffu);
    if(magnitude.x!=0u)significand.x|=0x800000u;else significand.x=0u;
    if(magnitude.y!=0u)significand.y|=0x800000u;else significand.y=0u;
    uvec2 digits=min((significand+uvec2(0x8000u))>>16u,uvec2(255u));
    return RTPreparedPair(digits,ivec2(a.exponent,b.exponent),bits);
}

#include "rt_function_triangle.glsl"

// Dynamic weights and earlier assets retain their original eight-bit coefficient.
// Each base-four digit selects one of {0, m, 2m, 3m}.
float rtDigitProduct(float mantissa, float triple, uint digit) {
    vec4 multiples = vec4(0.0, mantissa, 2.0 * mantissa, triple);
    float low = 4.0 * multiples[(digit >> 2u) & 3u] + multiples[digit & 3u];
    float high = 4.0 * multiples[digit >> 6u] + multiples[(digit >> 4u) & 3u];
    return 16.0 * high + low;
}

float rtDotPair(float first,float second,RTPreparedPair weights) {
    uvec2 bits=uvec2(floatBitsToUint(first),floatBitsToUint(second));
    uvec2 magnitude=bits&uvec2(RT_MAGNITUDE);
    if(any(greaterThanEqual(magnitude,uvec2(RT_INFINITY)))||
       any(greaterThanEqual(weights.bits&uvec2(RT_MAGNITUDE),uvec2(RT_INFINITY))))return rtInvalid(8u|(6u<<20));
    RTBinaryOperand a=rtEncode(first),b=rtEncode(second);
    uvec2 digits=weights.digits;
    if(magnitude.x==0u)digits.x=0u;
    if(magnitude.y==0u)digits.y=0u;
    ivec2 exponent=ivec2(a.exponent,b.exponent)+weights.exponent;
    uvec2 signs=bits^weights.bits;
    if (digits.x == 0u && digits.y == 0u) return 0.0;
    float m0 = digits.x != 0u ? 0.5 * a.significand : 0.5;
    float m1 = digits.y != 0u ? 0.5 * b.significand : 0.5;
    vec3 triple = rtMantissaTriple(m0, m1, 0.5);
    vec2 products = vec2(rtDigitProduct(m0, triple.x, digits.x),
                         rtDigitProduct(m1, triple.y, digits.y));
    if ((signs.x & RT_SIGN) != 0u) products.x = -products.x;
    if ((signs.y & RT_SIGN) != 0u) products.y = -products.y;
    // Align before adding so opposite large terms can cancel before rescaling.
    int commonExponent = digits.x == 0u ? exponent.y : digits.y == 0u ? exponent.x : max(exponent.x, exponent.y);
    float sum = rtScale(products.x, exponent.x - commonExponent) + rtScale(products.y, exponent.y - commonExponent);
    return rtScale(sum, commonExponent - 6);
}

float rtMultiply(float left, float right) {
    uint leftBits = floatBitsToUint(left), rightBits = floatBitsToUint(right);
    uint aMagnitude = leftBits & RT_MAGNITUDE, bMagnitude = rightBits & RT_MAGNITUDE;
    if (aMagnitude >= RT_INFINITY || bMagnitude >= RT_INFINITY) return rtInvalid(8u|(7u<<20));
    if (aMagnitude == 0u || bMagnitude == 0u) return uintBitsToFloat((leftBits ^ rightBits) & RT_SIGN);
    RTBinaryOperand a = rtEncode(left), b = rtEncode(right);
    float inverse = rtIntersection(1u, vec3(0.0), vec3(0.0, 0.0, b.significand));
    if (!rtFinite(inverse)) rtError(1u << 31);
    if ((floatBitsToUint(inverse) & RT_MAGNITUDE) >= RT_INFINITY) return inverse;
    float product = rtIntersection(0u, vec3(0.0, a.significand, 0.0), vec3(0.0, 0.0, inverse));
    uint sign = (leftBits ^ rightBits) & RT_SIGN;
    return uintBitsToFloat(floatBitsToUint(rtScale(product, a.exponent + b.exponent)) | sign);
}

float rtDivide(float numerator, float denominator) {
    uint aBits = floatBitsToUint(numerator), bBits = floatBitsToUint(denominator);
    uint aMagnitude = aBits & RT_MAGNITUDE, bMagnitude = bBits & RT_MAGNITUDE;
    if (aMagnitude >= RT_INFINITY || bMagnitude >= RT_INFINITY || bMagnitude == 0u) return rtBad(8u|(8u<<20),numerator,denominator);
    uint sign = (aBits ^ bBits) & RT_SIGN;
    if (aMagnitude == 0u) return uintBitsToFloat(sign);
    RTBinaryOperand a = rtEncode(numerator), b = rtEncode(denominator);
    float quotient = rtIntersection(0u, vec3(0.0, a.significand, 0.0), vec3(0.0, 0.0, b.significand));
    if (!rtFinite(quotient)) rtError(1u << 30);
    return uintBitsToFloat(floatBitsToUint(rtScale(quotient, a.exponent - b.exponent)) | sign);
}

float rtExp(float value) {
    uint bits = floatBitsToUint(value), magnitude = bits & RT_MAGNITUDE;
    bool negative = (bits & RT_SIGN) != 0u;
    if (magnitude > RT_INFINITY) return rtInvalid(8u|(9u<<20));
    if (magnitude == RT_INFINITY) return negative ? 0.0 : value;
    if (magnitude == 0u) return 1.0;
    if (negative && magnitude >= floatBitsToUint(103.97208404541016)) return 0.0;
    if (!negative && magnitude >= floatBitsToUint(88.72283935546875)) return uintBitsToFloat(RT_INFINITY);
    float binaryArgument = rtDivide(rtMagnitude(value), 0.6931471805599453);
    if ((floatBitsToUint(binaryArgument) & RT_MAGNITUDE) >= RT_INFINITY) return binaryArgument;
    uint whole = uint(binaryArgument);
    // A nonzero floor has the same exponent as the positive argument.
    // Their difference is exact (Sterbenz). Keep a tiny argument unchanged.
    float fraction = whole == 0u ? binaryArgument : binaryArgument - float(whole);
    if ((floatBitsToUint(fraction) & RT_MAGNITUDE) > 0x3f800000u) return rtInvalid(16u);
    float chartInput = negative ? rtNegate(rtMagnitude(fraction)) : rtMagnitude(fraction);
    float interpolated = rtIntersection(2u, vec3(chartInput, 0.0, 0.0), vec3(0.0, 0.0, 1.0));
    return rtScale(interpolated, negative ? -int(whole) : int(whole));
}

float rtSigmoid(float value) {
    float energy = rtExp(rtNegate(rtMagnitude(value)));
    float numerator = (floatBitsToUint(value) & RT_SIGN) == 0u ? 1.0 : energy;
    return rtDivide(numerator, rtAdd(1.0, energy));
}

#if RT_FUSION
// Extruded graph z=f(x), 0<=y<=L. The hit gives t=f(x)/denominator
// and y/L=t*mantissa/(4L). The two triangles use complementary edges.
vec2 rtChartHit(uint field, float x, float mantissa, float denominator) {
    rtCountArithmeticQuery();
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << field, vec3(x, 0.0, 0.0), 0.0,
                          vec3(0.0, mantissa * 0.25, denominator), RT_SWIGLU_LIMIT);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec2(rtInvalid(1u | (128u << field)));
    vec2 uv = rayQueryGetIntersectionBarycentricsEXT(ray, true);
    uint side = rayQueryGetIntersectionPrimitiveIndexEXT(ray, true) & 1u;
    float y = side == 0u ? uv.y : uv.x + uv.y;
    float t = rayQueryGetIntersectionTEXT(ray, true);
    if (!(y > 0.0 && y <= 1.0 && t > 0.0 && t <= RT_SWIGLU_LIMIT)) return vec2(rtInvalid(4u));
    return vec2(t, y);
}
#endif

float rtSwiGLU(float gate, float up) {
#if RT_SHADER_TENSOR && defined(RT_FUNCTION_PUBLISH_ERROR)
    return (gate * detectorSigmoid(gate)) * up;
#else
#if RT_FUSION
    // The ray hits z = |SiLU(g)| at t = z. With up = +/- m * 2^e,
    // y = t*m/4, so the normalized y barycentric times 2^(e+6)
    // gives the magnitude of the whole product, including up.
    uint g = floatBitsToUint(gate), b = floatBitsToUint(up);
    uint mag = g & RT_MAGNITUDE, scale = b & RT_MAGNITUDE;
    // Keep the scalar route for tiny gates, tails and exceptional exponents.
    if (mag >= 0x35800000u && mag < floatBitsToUint(RT_SWIGLU_LIMIT) &&
        scale >= 0x0d800000u && scale < 0x7c000000u) {
        float mantissa = uintBitsToFloat(0x3f800000u | (scale & 0x7fffffu));
        float y = rtChartHit(RT_SWIGLU_FIELD, gate, mantissa, 1.0).y;
        float product = rtScale(y, int(scale >> 23u) - 127 + 6);
        return uintBitsToFloat(floatBitsToUint(product) ^ ((g ^ b) & RT_SIGN));
    }
#endif
    return rtMultiply(rtMultiply(gate, rtSigmoid(gate)), up);
#endif
}

