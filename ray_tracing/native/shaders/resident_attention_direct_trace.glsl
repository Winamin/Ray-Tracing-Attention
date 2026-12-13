shared uint groupMissSlots[BLOCK],groupMissCount;
#include "resident_attention_core_common.glsl"
float finalHeadSignal(uint row,uint channel,float signal,float reference){
    precise float result=signal/max(reference,1e-30);
    if(RT_ATTENTION_GATE==1){
        float gate=feedForward[row*W+channel];
        if(!finiteValue(gate)){attentionFailure();return 0.0;}
        result*=detectorSigmoid(gate);
    }
    if(!finiteValue(result)){attentionFailure();return 0.0;}
    return result;
}
#include "resident_attention_record_common.glsl"

// A K workgroup owns disjoint historical slots and finishes every KV/head
// before publishing their stamps. Local RT's shared gaps need no global queue
// or a later V-side scan; the native K-to-V barrier publishes these receipts.
void finishPathScoreGroup(uint row,uint count,uint lane){
    if(row!=0u||!pathTargetReady(0u))return;
    memoryBarrierBuffer();barrier();
    if(groupFailure!=0u)return;
    bool sameQuery=pathScoreWork[3u]==1u;
    uint filled=sameQuery?groupMissCount:count;
    for(uint i=lane;i<filled;i+=gl_WorkGroupSize.x)
        publishPathScoreStamp(sameQuery?groupMissSlots[i]:localSlots[i]);
}

#include "resident_attention_lens.glsl"

#ifndef RT_PREFILL_VALUE
void traceGroup(uint row,uint group,uint count,uint lane){
    uint first=group*BLOCK,time=absolute(row);
    for(uint i=lane;i<BLOCK;i+=gl_WorkGroupSize.x)localSlots[i]=0xffffffffu;
    for(uint i=lane;i<COVERAGE_WORDS;i+=gl_WorkGroupSize.x)coverage[i]=0u;
    if(lane==0u){groupFailure=0u;uniqueHits=0u;rayInitializations=0u;groupMissCount=0u;}
    barrier();
    if(lane==0u){
        vec3 origin,direction;
        if(!throughReceiptLens(row,origin,direction))attentionFailure();
        historyOrigin=origin;historyDirection=direction;
    }
    barrier();
    if(groupFailure!=0u)return;
    beginPathScoreTraversal(row);
    uint subrays=(count+RT_HISTORY_MICRO_SEGMENT-1u)/RT_HISTORY_MICRO_SEGMENT;
    if(lane<subrays){
        uint rayFirst=first+lane*RT_HISTORY_MICRO_SEGMENT,rayCount=min(RT_HISTORY_MICRO_SEGMENT,count-lane*RT_HISTORY_MICRO_SEGMENT);
        vec3 direction=historyDirection;
        vec3 origin=historyRayOrigin(historyOrigin,direction,rayFirst);
        atomicAdd(rayInitializations,1u);
        rayQueryInitializeEXT(receiptRay,historyAS[0],gl_RayFlagsNoOpaqueEXT|gl_RayFlagsCullBackFacingTrianglesEXT,
            1u,origin,.00001,direction,RT_HISTORY_PLANE_STEP*float(rayCount)/direction.z);
        while(rayQueryProceedEXT(receiptRay)){
            if(rayQueryGetIntersectionTypeEXT(receiptRay,false)!=gl_RayQueryCandidateIntersectionTriangleEXT)continue;
            uint offset=rayQueryGetIntersectionPrimitiveIndexEXT(receiptRay,false)/RT_HISTORY_PLANE_TRIANGLES;
            if(offset>=rayCount){attentionFailure();continue;}
            uint relative=rayFirst+offset,age=time-relative;
            uint global=parameters[blockBase()+41u]*cfg.capacity+age%cfg.capacity;
            if(global>=uint(slots.length())||slots[global].x!=age){attentionFailure();continue;}
            uint local=relative-first,word=local/32u,bit=1u<<(local%32u);
            if((atomicOr(coverage[word],bit)&bit)!=0u)continue;
            bool cached=publishPathScores(row,global);
            if(pathTraversalSame&&!cached){
                uint missing=atomicAdd(groupMissCount,1u);
                if(missing<BLOCK)groupMissSlots[missing]=global;
                else attentionFailure();
            }
            localSlots[local]=global;atomicAdd(uniqueHits,1u);
            uint old=atomicOr(slots[global].y,1u);
            if((old&3u)==0u){uint queue=atomicAdd(control[6],1u);control[8u+queue]=global;}
        }
    }
    memoryBarrierBuffer();
    barrier();
    for(uint word=lane;word<COVERAGE_WORDS;word+=gl_WorkGroupSize.x){
        uint firstBit=word*32u,n=firstBit<count?min(32u,count-firstBit):0u;
        uint expected=n==32u?0xffffffffu:n==0u?0u:(1u<<n)-1u;
        if(coverage[word]!=expected)attentionFailure();
    }
    if(lane==0u){
        if(uniqueHits!=count||groupMissCount>count)attentionFailure();
        // Invalidate before K writes scores: same Q retains its generation
        // even when an immutable source has changed. One atomic per miss
        // group supplies local's verdict without a global occurrence queue.
        if(pathTraversalSame&&groupMissCount!=0u&&pathAggregateAllocated()){
            atomicOr(pathScoreWork[11u],1u);invalidatePathAggregate();
        }
        atomicAdd(hits[row*(cfg.capacity+1u)],uniqueHits);
    }
    barrier();
}

#else
// The preceding K dispatch completed and validated these RT hit slots. The
// command-buffer barrier publishes hits and ray counts before this pass starts.
void traceGroup(uint row,uint group,uint count,uint lane){
    if(lane==0u){groupFailure=0u;uniqueHits=count;rayInitializations=attentionReceipts[recordIndex(row,group,0u)*RECORD_WORDS+6u];}
    for(uint i=lane;i<BLOCK;i+=gl_WorkGroupSize.x)localSlots[i]=i<count?hits[row*(cfg.capacity+1u)+group*BLOCK+i+1u]:0xffffffffu;
    for(uint word=lane;word<COVERAGE_WORDS;word+=gl_WorkGroupSize.x){
        uint firstBit=word*32u,n=firstBit<count?min(32u,count-firstBit):0u;
        coverage[word]=n==32u?0xffffffffu:n==0u?0u:(1u<<n)-1u;
    }
    barrier();
}
#endif
