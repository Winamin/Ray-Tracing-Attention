#ifndef RT_FUNCTION_TRIANGLE_GLSL
#define RT_FUNCTION_TRIANGLE_GLSL
#include "../src/rt_function_layout.hpp"

#ifndef RT_MANTISSA_SHADER
#define RT_MANTISSA_SHADER 0
#endif

#if !RT_MANTISSA_SHADER
#define GRID_SCENE arithmeticAS
#define GRID_MASK (1u << RT_PRODUCT_FIELD)
#include "rt_function_grid.glsl"
#undef GRID_MASK
#undef GRID_SCENE
#endif

// Field 4 contains a centered k=4 static grid at z=16. Every pair is
// read from its primitive identity and barycentrics, without low-bit repair.
vec3 rtMantissaTriple(float first, float second, float third) {
#if RT_MANTISSA_SHADER
    return 3.0 * vec3(first, second, third);
#else
    rtCountArithmeticQuery();
    vec2 pair = gridTriple(vec2(first, second), 0u);
    float last = 1.5;
    if (third != 0.5) {
        rtCountArithmeticQuery();
        last = gridTriple(vec2(third, 0.5), 0u).x;
    }
    vec3 products = vec3(pair, last);
    if (any(lessThan(products, vec3(0.0)))) {
        rtError(1u | (128u << RT_PRODUCT_FIELD));
        return vec3(uintBitsToFloat(0x7fc00000u));
    }
    return products;
#endif
}

#endif
