#pragma once
// Vulkan extension ABI for headers preceding KHR cooperative matrices.
#ifndef VK_KHR_cooperative_matrix
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR
{
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrix, cooperativeMatrixRobustBufferAccess;
};
#endif
#ifndef VK_NV_cooperative_matrix_decode_vector
struct VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV
{
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixDecodeVector;
};
#endif
#ifndef VK_NV_cooperative_matrix2
struct VkPhysicalDeviceCooperativeMatrix2FeaturesNV
{
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixWorkgroupScope, cooperativeMatrixFlexibleDimensions,
        cooperativeMatrixReductions, cooperativeMatrixConversions,
        cooperativeMatrixPerElementOperations, cooperativeMatrixTensorAddressing, cooperativeMatrixBlockLoads;
};
// The older NV component and scope enums have the same ABI and numeric
// values as their KHR aliases. See VK_NV_cooperative_matrix2, revision 1.
struct VkCooperativeMatrixFlexibleDimensionsPropertiesNV
{
    VkStructureType sType;
    void *pNext;
    uint32_t MGranularity, NGranularity, KGranularity;
    VkComponentTypeNV AType, BType, CType, ResultType;
    VkBool32 saturatingAccumulation;
    VkScopeNV scope;
    uint32_t workgroupInvocations;
};
using PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV =
    VkResult (VKAPI_PTR *)(VkPhysicalDevice, uint32_t *, VkCooperativeMatrixFlexibleDimensionsPropertiesNV *);
#endif
