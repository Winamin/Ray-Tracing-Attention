bool orderedFinite(float value){return !isnan(value)&&!isinf(value);}
void orderedFailure(){atomicOr(groupFailure,1u);atomicOr(control[3],DETECTOR_ERROR);}
bool orderedRecordFits(uint tile,uint head,uint heads){
    return tile*heads+head<uint(orderedDetectorCache.length())/RECORD_WORDS;
}
uint orderedRecord(uint tile,uint head,uint heads){return (tile*heads+head)*RECORD_WORDS;}