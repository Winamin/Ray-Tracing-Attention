#include "resident_attention_core_common.glsl"
void accurateAdd4(inout vec4 sum,inout vec4 correction,vec4 value){
    precise vec4 adjusted=value-correction,next=sum+adjusted;
    correction=(next-sum)-adjusted;sum=next;
}
float applyHeadGate(uint row,uint channel,float normalizedSignal){
    precise float result=normalizedSignal;
    if(RT_ATTENTION_GATE==1){
        float gate=feedForward[row*W+channel];
        if(!finiteValue(gate)){attentionFailure();return 0.0;}
        result*=detectorSigmoid(gate);
    }
    if(!finiteValue(result)){attentionFailure();return 0.0;}
    return result;
}
float finalHeadSignal(uint row,uint channel,float signal,float reference){
    precise float result=signal/max(reference,1e-30);
    return applyHeadGate(row,channel,result);
}
#include "resident_attention_record_common.glsl"
