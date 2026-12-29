// These stages share the resident arithmetic TLAS and status buffer.
layout(set=0,binding=46) uniform accelerationStructureEXT arithmeticAS;
layout(std430,binding=47) buffer MathStatus { uint arithmeticStatus[]; };
#define RT_FUNCTION_PUBLISH_ERROR
#define RT_MATH_COUNTER
#include "rt_function_arithmetic.glsl"
#include "rt_two_sums.glsl"
#include "rt_extended_ops.glsl"

#if RT_OP_NORM
// One ray per workgroup, rather than one identical ray per lane.
// x = m * 4^k, 1 <= m < 4. Refine the linear interpolant once.
shared float rtNormFactor;
float rtGroupInvSqrt(float x) {
    if (gl_LocalInvocationIndex == 0u) {
        if (x > 0.0 && rtFinite(x)) {
            RTBinaryOperand a = rtEncode(x);
            int k = a.exponent >> 1;
            float m = (a.exponent & 1) != 0 ? 2.0 * a.significand : a.significand;
            float z = rtIntersection(2u, vec3(m + 1.0, 0.0, 0.0), vec3(0,0,1));
            if (!(z > 0.49 && z < 1.01)) rtError(4u);
            rtNormFactor = rtScale(z * fma(-0.5 * m, z * z, 1.5), -k);
        } else {
            rtNormFactor = inversesqrt(x);
        }
    }
    barrier();
    float result = rtNormFactor;
    barrier();
    return result;
}
#endif

#if RT_OP_ROPE
vec2 rtRotate(vec2 inputPair, float phase) {
    if (phase == 0.0) return inputPair;
    // Keep range reduction and sine/cosine on the shader. One dual sum
    // computes both output components without a per-position BLAS.
    precise vec2 diagonal = inputPair * cos(phase);
    precise vec2 crossTerm = vec2(-inputPair.y, inputPair.x) * sin(phase);
    return rtSumTwo(diagonal, crossTerm);
}
#endif

#if RT_OP_EMBEDDING
vec2 rtEmbeddingPair(uint token, uint axis) {
    uint offset = parameters[14], meta = parameters[13];
    uint group = (axis >> 4u) & 3u;
    uint first = (axis / RT_NVFP4_BLOCK_COLUMNS) * RT_NVFP4_BLOCK_WORDS;
    uint scales = basisWord(nvfp4WordAddress(offset, meta, token, D, first));
    uint addr = first + 1u + 2u * group + ((axis >> 2u) & 1u);
    uint codes = basisWord(nvfp4WordAddress(offset, meta, token, D, addr));
    uint shift = (axis & 3u) * 8u + ((axis >> 3u) & 1u) * 4u;
    uvec2 pair = (uvec2(codes) >> uvec2(shift, shift + 8u)) & 15u;
    vec2 slot = vec2(8.0, 0.0) + 2.0 * vec2(pair & 7u);
    rayQueryEXT ray;
    rtCountArithmeticQuery();
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_LOOKUP_FIELD, vec3(slot, -1.0), 0.0, vec3(0,0,1), 2.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec2(rtInvalid(1u));
    uint expected = RT_EMBED_FIRST + (pair.x & 7u) + 8u * (pair.y & 7u);
    if (rayQueryGetIntersectionPrimitiveIndexEXT(ray, true) != expected)
        return vec2(rtInvalid(2u));
    vec2 raw = rayQueryGetIntersectionBarycentricsEXT(ray, true) * 32.0;
    vec2 digits = roundEven(raw);
    if (!all(lessThan(abs(raw - digits), vec2(0.25)))) return vec2(rtInvalid(4u));
    float scale = nvfp4Scale((scales >> (8u * group)) & 255u);
    vec2 magnitudes = (digits * 0.5 - 1.0) * scale;
    return uintBitsToFloat(floatBitsToUint(magnitudes) | ((pair & 8u) << 28u));
}
#endif
