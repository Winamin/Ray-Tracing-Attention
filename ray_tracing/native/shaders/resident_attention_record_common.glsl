uint availablePositions(uint row){
    uint time=absolute(row);
    return time<cfg.checkpoint?0u:min(time-cfg.checkpoint+1u,cfg.capacity);
}
uint groupCount(uint row){return (availablePositions(row)+BLOCK-1u)/BLOCK;}
uint partialGroupSum(uint n){
    uint q=n/BLOCK,r=n%BLOCK;
    return BLOCK*q*(q+1u)/2u+r*(q+1u);
}
uint rowGroupPrefix(uint row){
    if(cfg.mode==1u)return row*groupCount(0u);
    uint time0=absolute(0u),start=time0-cfg.checkpoint;
    uint uncapped=min(row,cfg.capacity>start?cfg.capacity-start:0u);
    uint offset=start%BLOCK;
    return uncapped*(start/BLOCK)+partialGroupSum(offset+uncapped)-partialGroupSum(offset)
        +(row-uncapped)*((cfg.capacity+BLOCK-1u)/BLOCK);
}
uint recordIndex(uint row,uint group,uint head){
    return (rowGroupPrefix(row)+group)*headCount()+head;
}
bool recordFits(uint record){return record<uint(attentionReceipts.length())/RECORD_WORDS;}