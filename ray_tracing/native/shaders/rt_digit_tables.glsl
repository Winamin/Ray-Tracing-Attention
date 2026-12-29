// Each barycentric encodes two digit products in 10-bit slots. The
// two axes give four independent entries from one triangle hit.
void buildTreeDigits() {
    uint task = gl_GlobalInvocationID.x;
    if (task >= RT_TREE_SETUP_HITS) return;
    uint step = RT_TREE_SETUP_HITS;
    uint mask = 0x3ffu;
    uvec2 lo = task + uvec2(0u, step);
    uvec2 hi = lo + 2u * step;
    uvec2 packed = lo | (hi << 10u);
    const float scale = 1.0 / 1048576.0;
    rayQueryEXT ray;
    rtCountArithmeticQuery();
    rayQueryInitializeEXT(ray, arithmeticAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          1u << RT_TWO_SUM_FIELD, vec3(0.0, 0.0, -float(RT_TREE_DIGIT_FACTOR) / 16.0),
                          0.0, vec3(vec2(packed) * (16.0 * scale), 1.0), 2.0);
    rayQueryProceedEXT(ray);
    if (rayQueryGetIntersectionTypeEXT(ray, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
        rtError(1u | (128u << RT_TWO_SUM_FIELD));
        return;
    }
    uvec2 uv = uvec2(roundEven(rayQueryGetIntersectionBarycentricsEXT(ray, true) * (4.0 / scale)));
    treeDigits[lo.x] = uv.x & mask;
    treeDigits[lo.y] = uv.y & mask;
    treeDigits[hi.x] = uv.x >> 10u;
    treeDigits[hi.y] = uv.y >> 10u;
    uint count = subgroupAdd(rtLocalQueries);
    if (subgroupElect()) atomicAdd(arithmeticStatus[5], count);
}

#define RT_PRODUCT_TABLE treeDigits
#include "rt_tree_digit_product.glsl"
#undef RT_PRODUCT_TABLE

// The input classifier bounds all nonzero group subtotals after scaling
// to the normal FP32 range. Multiplication by the block's power of two
// commutes with rounding in that range.
float treeScaleGroup(int subtotal, int shift, uint scale) {
    return ldexp(float(subtotal) * nvfp4Scale(scale), shift);
}

// Group partials are exact multiples of 2^-125 or coarser. Sums of
// supported projection partials are normal or zero, including cancellation.
float treeAddFloat(float a, float b) {
#if RT_GEOMETRIC_TREE
    return addGeometricPartials(a, b);
#else
    return a + b;
#endif
}
