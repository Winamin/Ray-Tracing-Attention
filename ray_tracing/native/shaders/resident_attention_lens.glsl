void startReceiptLens(vec3 origin,vec3 direction){
    atomicAdd(rayInitializations,1u);
    rayQueryInitializeEXT(receiptRay,lensAS[0],gl_RayFlagsOpaqueEXT,1u,origin,.00001,direction,8.0);
}
vec3 receiptLensPoint(uint at){return vec3(lensVertices[at],lensVertices[at+1u],lensVertices[at+2u]);}
bool throughReceiptLens(uint row,out vec3 origin,out vec3 direction){
    vec4 emission=rays[row*rayStride()];
    if(any(isnan(emission))||any(isinf(emission)))return false;
    origin=vec3(emission.xy+vec2(float(cfg.layer)*4.0,0.0),0.0);
    direction=normalize(vec3(emission.zw,1.0));
    if(any(isnan(direction))||any(isinf(direction)))return false;
    uint parameterBase=parameters[blockBase()+5u],instance=lensIndex(cfg.layer,0u);
    float eta=1.0+.02/(1.0+exp(-pf(parameterBase+6u)));
    for(uint face=0u;face<2u;face++){
        startReceiptLens(origin,direction);
        while(rayQueryProceedEXT(receiptRay)){}
        if(rayQueryGetIntersectionTypeEXT(receiptRay,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)return false;
        uint primitive=rayQueryGetIntersectionPrimitiveIndexEXT(receiptRay,true);
        uint owner=rayQueryGetIntersectionInstanceCustomIndexEXT(receiptRay,true);
        if(owner!=cfg.layer*B||primitive/2u!=face)return false;
        uint at=(instance*12u+primitive*3u)*3u;
        vec3 normal=normalize(cross(receiptLensPoint(at+3u)-receiptLensPoint(at),receiptLensPoint(at+6u)-receiptLensPoint(at)));
        if(dot(normal,direction)>0.0)normal=-normal;
        origin+=rayQueryGetIntersectionTEXT(receiptRay,true)*direction;
        vec3 next=refract(direction,normal,face==0u?1.0/eta:eta);
        if(dot(next,next)<.5)return false;
        direction=normalize(next);origin+=.00001*direction;
        if(any(isnan(direction))||any(isinf(direction))||any(isnan(origin))||any(isinf(origin)))return false;
    }
    return direction.z>0.0&&finiteValue(direction.z);
}