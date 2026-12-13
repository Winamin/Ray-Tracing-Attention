void accurateAddHeads(inout vec4 sum,inout vec4 correction,vec4 value){
    precise vec4 adjusted=value-correction,next=sum+adjusted;
    correction=(next-sum)-adjusted;sum=next;
}
vec4 accurateReduceHeads(vec4 sum,vec4 correction){
    for(uint offset=16u;offset>0u;offset>>=1u){
        vec4 otherSum=subgroupShuffleXor(sum,offset),otherCorrection=subgroupShuffleXor(correction,offset);
        accurateAddHeads(sum,correction,otherSum);
        accurateAddHeads(sum,correction,-otherCorrection);
    }
    return sum-correction;
}