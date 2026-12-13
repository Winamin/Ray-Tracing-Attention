uint hashWord(uint h,uint x){return (h^x)*16777619u;}
uvec2 packetWord(uint slot,uint pair){return keyGeometry[slot*(HISTORY_RECORD_BYTES/8u)+pair];}
bool samePacket(uint a,uint b){
    for(uint i=0u;i<HISTORY_RECORD_BYTES/8u;i++)if(any(notEqual(packetWord(a,i),packetWord(b,i))))return false;
    return true;
}
bool sameColumn(uint kv,uint a,uint b,bool content){
    uint base=kv*Q_PER_KV*DH;
    for(uint i=0u;i<tokenCount;i++){
        uint slot=localSlots[tokenList[i]];
#ifdef RT_LOCAL_CLASSES
        if(classParent(classWord(slot,kv,a,content))!=classParent(classWord(slot,kv,b,content)))return false;
#else
        if(any(notEqual(coordinateSignature(slot,base+a,content),coordinateSignature(slot,base+b,content))))return false;
#endif
    }
    return true;
}
uint valueRank(uint kv,uint axis){uint rank=0u;for(uint a=0u;a<axis;a++)rank+=uint(valueMap[kv*DH+a]==a);return rank;}
uint receiptAxis(uint at,uint axis){return (attentionReceipts[at+MAP_OFFSET+axis/4u]>>((axis%4u)*8u))&255u;}
uint receiptRank(uint at,uint axis){
    uint rank=0u;
    for(uint w=0u;w<axis/32u;w++)rank+=bitCount(attentionReceipts[at+MASK_OFFSET+w]);
    uint bit=axis%32u;uint mask=bit==0u?0u:((1u<<bit)-1u);
    return rank+bitCount(attentionReceipts[at+MASK_OFFSET+axis/32u]&mask);
}