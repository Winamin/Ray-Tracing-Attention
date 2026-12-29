#ifndef RT_FUNCTION_TRIANGLE_GLSL
#define RT_FUNCTION_TRIANGLE_GLSL
#include "../src/rt_function_layout.hpp"

#ifndef RT_MANTISSA_SHADER
#define RT_MANTISSA_SHADER 0
#endif

// Field 4 is the right triangle (0,0,0), (L,0,0), (0,L,0).
// One perpendicular ray returns three independent products for positive mantissas.
vec3 rtMantissaTriple(float first, float second, float third) {
#if RT_MANTISSA_SHADER
    return 3.0 * vec3(first, second, third);
#else
    rtCountArithmeticQuery();
    vec3 m = vec3(first, second, third);
#if RT_FUSION == RT_FUSION_HYBRID
    // m in [1/2, 1) is (64*h + l) * 2^-24. The triangle edge is
    // non-dyadic, so trace the upper 18 bits on a coarser grid.
    uvec3 low = floatBitsToUint(m) & uvec3(63u);
    m = uintBitsToFloat(floatBitsToUint(m) & uvec3(0xffffffc0u));
#endif
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_PRODUCT_FIELD, vec3(m.yz, -m.x), 0.0, vec3(0.0, 0.0, RT_PRODUCT_LEG), 1.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
        rtError(1u | (128u << RT_PRODUCT_FIELD));
        return vec3(uintBitsToFloat(0x7fc00000u));
    }
    vec3 products = RT_PRODUCT_SCALE * vec3(rayQueryGetIntersectionTEXT(ray, true),
                                             rayQueryGetIntersectionBarycentricsEXT(ray, true));
#if RT_FUSION == RT_FUSION_HYBRID
    // With scaled hit error below 2^-19 this recovers 3*h exactly.
    // Both terms are representable, with just one FP32 rounding on addition.
    vec3 high = roundEven(products * 262144.0);
    return high * (1.0 / 262144.0) + vec3(low) * (3.0 / 16777216.0);
#else
    return products;
#endif
#endif
}

#endif
