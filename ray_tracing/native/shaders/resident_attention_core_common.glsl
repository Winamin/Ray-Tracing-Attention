bool finiteValue(float value){return !isnan(value)&&!isinf(value);}
void accurateAdd(inout float sum,inout float correction,float value){
    precise float adjusted=value-correction,next=sum+adjusted;
    correction=(next-sum)-adjusted;sum=next;
}
void attentionFailure(){atomicOr(groupFailure,1u);atomicOr(control[3],ATTENTION_ERROR);}
void statisticAdd(uint metric,uint value){
    if((cfg.debug&65536u)==0u)return;
    uint at=11u+cfg.capacity+65536u+parameters[blockBase()+41u]*32u+metric*2u;
    uint old=atomicAdd(control[at],value);if(old+value<old)atomicAdd(control[at+1u],1u);
}