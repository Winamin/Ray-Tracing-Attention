// Product Tables v2, Sections 8.1--8.4, k=4, centered midpoint shifts.
// Inputs are positive FP32 significands in [1/2,1). Output is RN(3*m).
// GRID_SCENE and GRID_MASK are supplied by the caller. Primitive zero is
// the legacy R3 triangle at z=0; 2048 grid triangles start at z=16.
// No retained low bits, product multiply, residual, roundEven, or FMA.
vec2 gridTriple(vec2 halfMantissa, uint suppress) {
    uvec2 bits=floatBitsToUint(halfMantissa);
    uvec2 M=(bits&0x7fffffu)|0x800000u;
    bvec2 low=lessThan(M,uvec2(11184811u));
    uvec2 rem=M&uvec2(low.x?3u:7u,low.y?3u:7u);
    vec2 shift=vec2(
      rem.x==(low.x?1u:2u)?uintBitsToFloat(0x33800000u):
      rem.x==(low.x?3u:6u)?uintBitsToFloat(0xb3800000u):0.,
      rem.y==(low.y?1u:2u)?uintBitsToFloat(0x33800000u):
      rem.y==(low.y?3u:6u)?uintBitsToFloat(0xb3800000u):0.);
    vec2 direction=uintBitsToFloat(bits+0x00800000u)-1.5;
    rayQueryEXT ray;
    rayQueryInitializeEXT(ray,GRID_SCENE,
      gl_RayFlagsOpaqueEXT|gl_RayFlagsTerminateOnFirstHitEXT,GRID_MASK,
      vec3(shift,13.),1.,vec3(direction,2.),2.);
    while(rayQueryProceedEXT(ray)){}
    if(rayQueryGetIntersectionTypeEXT(ray,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)
        return vec2(-1.);
    vec2 bary=rayQueryGetIntersectionBarycentricsEXT(ray,true);
    uint id=uint(rayQueryGetIntersectionPrimitiveIndexEXT(ray,true))-1u;
    if(suppress==1u)bary=vec2(0.);
    if(suppress==2u)id=0u;
    uint odd=id&1u;
    uvec2 cell=uvec2((id>>1u)&31u,id>>6u);
    precise vec2 W=vec2(cell+20u+odd)+(odd!=0u?-bary:bary);
    return uintBitsToFloat(floatBitsToUint(W)-0x02000000u);
}
