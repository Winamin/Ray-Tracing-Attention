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
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_PRODUCT_FIELD, vec3(second, third, -first), 0.0, vec3(0.0, 0.0, RT_PRODUCT_LEG), 1.0);
    while (rayQueryProceedEXT(ray)) {}
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
        atomicOr(arithmeticStatus[0], 1u | (128u << RT_PRODUCT_FIELD));
        return vec3(uintBitsToFloat(0x7fc00000u));
    }
    if (rayQueryGetIntersectionInstanceCustomIndexEXT(ray, true) != RT_PRODUCT_FIELD ||
        rayQueryGetIntersectionPrimitiveIndexEXT(ray, true) != 0u) {
        atomicOr(arithmeticStatus[0], 2u);
        return vec3(uintBitsToFloat(0x7fc00000u));
    }
    return RT_PRODUCT_SCALE * vec3(rayQueryGetIntersectionTEXT(ray, true),
                                  rayQueryGetIntersectionBarycentricsEXT(ray, true));
#endif
}

#endif
