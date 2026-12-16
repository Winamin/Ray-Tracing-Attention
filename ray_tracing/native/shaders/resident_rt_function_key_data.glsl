layout(std430,binding=49) buffer GeometryKeyClasses { uint geometryKeyClasses[]; };

const uint missingGeometryKey = 0xffffffffu;
const uint geometryKeyPairs = ((RT_GQA_WIDTH + 255u) / 256u) * (144u / 8u);

uint geometrySlotClass(uint slot) { return 1u + slot % cfg.capacity; }
