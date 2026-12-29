#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <vulkan/vulkan_core.h>
#include "cooperative_matrix.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "resident_pipeline_cache.hpp"

using Clock = std::chrono::steady_clock;
static void check(VkResult r, const char *label)
{
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(label) + ": Vulkan " + std::to_string(r));
}
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static double median(std::vector<double> x)
{
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}
struct Buffer
{
    VkBuffer handle{};
    VkDeviceMemory memory{};
    VkDeviceSize size{}, allocationSize{},poolOffset{};
    VkDeviceAddress address{};
    void *map{};
    bool ownsMemory = true, deviceLocal = false;
    uint32_t poolIndex = ~0u;
};
struct Leaf
{
    VkAccelerationStructureKHR handle{};
    VkAccelerationStructureGeometryKHR geometry{};
    Buffer *scratch{}, *storage{};
    uint32_t first{}, count{};
};
struct Measure
{
    double gpu{}, wall{};
};
class Engine
{
public:
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties memory{};
    uint32_t family{}, alignment{}, capacity{}, width{};
    uint32_t subgroupSize{}, timestampValidBits{};
    float period{};
    std::string deviceName;
    VkCommandPool pool{};
    VkFence fence{};
    VkQueryPool timestamps{};
    ResidentPipelineCache residentPipelines;
    uint32_t timestampCount{};
    bool cooperativeMatrix{}, cooperativeMatrix2{}, cooperativeF16Panel{};
    bool descriptorIndexing{}, asUpdateAfterBind{}, storageBufferUpdateAfterBind{}, ssboNonUniformIndexing{}, shaderFloat16{};
    VkDeviceSize maxMemoryAllocationSize{~VkDeviceSize(0)};
    uint32_t maxPerStageDescriptorAS{}, maxDescriptorSetAS{}, maxPerStageDescriptorUABAS{}, maxDescriptorSetUABAS{};
    bool updateAfterBind() const { return descriptorIndexing && asUpdateAfterBind && storageBufferUpdateAfterBind; }
    uint64_t timestampDelta(uint64_t start, uint64_t end) const
    {
        if (timestampValidBits >= 64u)
            return end - start;
        if (!timestampValidBits)
            return 0u;
        return (end - start) & ((uint64_t(1) << timestampValidBits) - 1u);
    }
    double timestampMs(uint64_t start, uint64_t end) const { return double(timestampDelta(start, end)) * period / 1e6; }
    uint32_t maxComputeInvocations{},maxComputeSizeX{},maxComputeSharedMemory{};
    bool supportsWorkgroup(uint32_t invocations,uint64_t sharedBytes)const{
        return invocations<=maxComputeInvocations&&invocations<=maxComputeSizeX&&sharedBytes<=maxComputeSharedMemory;
    }
    PFN_vkCreateAccelerationStructureKHR createAS{};
    PFN_vkDestroyAccelerationStructureKHR destroyAS{};
    PFN_vkGetAccelerationStructureBuildSizesKHR getSizes{};
    PFN_vkCmdBuildAccelerationStructuresKHR buildAS{};
    PFN_vkGetAccelerationStructureDeviceAddressKHR asAddress{};
    std::vector<std::unique_ptr<Buffer>> buffers;
    Buffer *uploadStaging{}, *downloadStaging{};
    struct MemoryPool
    {
        struct Range {VkDeviceSize offset,size;};
        VkDeviceMemory memory;
        VkDeviceSize size, used;
        uint32_t type, kind, live;
    std::vector<Range> free;
        bool take(VkDeviceSize bytes,VkDeviceSize alignment,VkDeviceSize& offset){
            for(size_t i=0;i<free.size();i++){
                auto range=free[i];auto at=(range.offset+alignment-1u)&~(alignment-1u);
                if(at-range.offset>range.size||bytes>range.size-(at-range.offset))continue;
                auto end=at+bytes,tail=range.offset+range.size-end;
                if(at>range.offset){free[i].size=at-range.offset;if(tail)free.insert(free.begin()+i+1,{end,tail});}
                else if(tail)free[i]={end,tail};else free.erase(free.begin()+i);
                offset=at;return true;
            }
            auto at=(used+alignment-1u)&~(alignment-1u);
            if(at>size||bytes>size-at)return false;
            if(at>used)free.push_back({used,at-used});
            used=at+bytes;offset=at;return true;
        }
        void give(VkDeviceSize offset,VkDeviceSize bytes){
            auto at=std::lower_bound(free.begin(),free.end(),offset,[](const Range& range,VkDeviceSize value){return range.offset<value;});
            at=free.insert(at,{offset,bytes});
            if(at!=free.begin()&&(at-1)->offset+(at-1)->size==at->offset){
                (at-1)->size+=at->size;at=free.erase(at)-1;
            }
            if(at+1!=free.end()&&at->offset+at->size==(at+1)->offset){at->size+=(at+1)->size;free.erase(at+1);}
            if(!free.empty()&&free.back().offset+free.back().size==used){used=free.back().offset;free.pop_back();}
        }
    };
    std::vector<MemoryPool> memoryPools;
    uint64_t allocated{}, physicalAllocated{}, physicalDeviceAllocated{};
    std::filesystem::path directory;
    VkPipelineLayout layout{};
    Buffer *buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host = false, bool standalone = false)
    {
        auto item = std::make_unique<Buffer>();
        auto *b = item.get();
        buffers.push_back(std::move(item));
        b->size = size;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = size;
        ci.usage = usage;
        check(vkCreateBuffer(device, &ci, nullptr, &b->handle), "create buffer");
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        requirements.pNext = &dedicated;
        VkBufferMemoryRequirementsInfo2 request{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
        request.buffer = b->handle;
        vkGetBufferMemoryRequirements2(device, &request, &requirements);
        auto req = requirements.memoryRequirements;
        b->allocationSize = req.size;
        if (size > maxMemoryAllocationSize || req.size > maxMemoryAllocationSize)
            throw std::runtime_error("Buffer exceeds device maxMemoryAllocationSize (" + std::to_string(uint64_t(maxMemoryAllocationSize)) + " bytes)");
        VkMemoryPropertyFlags want = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t type = ~0u;
        for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
            if ((req.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want)
            {
                type = i;
                break;
            }
        if (type == ~0u)
            throw std::runtime_error("No suitable Vulkan memory type");
        b->deviceLocal = (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        uint32_t kind = usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR ? 2u : (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) && !(usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) ? 1u
                                                                                                                                                                                                 : 0u;
        VkDeviceSize bindingOffset = 0;
        if (!host && !standalone && req.size < 16u * 1024u * 1024u && !dedicated.requiresDedicatedAllocation)
        {
            MemoryPool *selected = nullptr;
            for (auto &pool : memoryPools)
            if (pool.memory && pool.type == type && pool.kind == kind && pool.take(req.size ,req.alignment,bindingOffset))
                {
                    selected = &pool;
                    break;
                }
            if (!selected)
            {
                VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
                flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ai.pNext = &flags;
                ai.allocationSize = std::max<VkDeviceSize>(req.size, (kind == 1u ? 8u : 64u) * 1024u * 1024u);
                ai.memoryTypeIndex = type;
                VkDeviceMemory backing{};
                check(vkAllocateMemory(device, &ai, nullptr, &backing), "allocate optical memory pool");
                memoryPools.push_back({backing, ai.allocationSize, 0, type, kind, 0,{}});
                selected = &memoryPools.back();
                physicalAllocated += ai.allocationSize;
                physicalDeviceAllocated += ai.allocationSize;
                if(!selected->take(req.size,req.alignment,bindingOffset))throw std::runtime_error("New memory pool cannot fit its buffer");
            }
            b->memory = selected->memory;
            b->ownsMemory = false;
            b->poolIndex = uint32_t(selected - memoryPools.data());
            b->poolOffset= bindingOffset ;
            selected->live++;
        }
        else
        {
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            flags.flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
            VkMemoryDedicatedAllocateInfo standalone{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
            standalone.buffer = b->handle;
            if (dedicated.requiresDedicatedAllocation)
                flags.pNext = &standalone;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.pNext = &flags;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = type;
            check(vkAllocateMemory(device, &ai, nullptr, &b->memory), "allocate buffer");
            physicalAllocated += req.size;
            if (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                physicalDeviceAllocated += req.size;
        }
        allocated += req.size;
        check(vkBindBufferMemory(device, b->handle, b->memory, bindingOffset), "bind memory");
        if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
        {
            VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            bi.buffer = b->handle;
            b->address = vkGetBufferDeviceAddress(device, &bi);
        }
        if (host)
            check(vkMapMemory(device, b->memory, 0, size, 0, &b->map), "map staging");
        return b;
    }
    VkCommandBuffer command()
    {
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = pool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        VkCommandBuffer c{};
        check(vkAllocateCommandBuffers(device, &info, &c), "allocate command");
        return c;
    }
    void begin(VkCommandBuffer c)
    {
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(c, &info), "begin command");
    }
    double submit(VkCommandBuffer c)
    {
        auto start = Clock::now();
        check(vkResetFences(device, 1, &fence), "reset fence");
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &c;
        check(vkQueueSubmit(queue, 1, &info, fence), "submit command");
        VkResult waited;
        do
        {
            waited = vkWaitForFences(device, 1, &fence, VK_TRUE, 500'000'000ull);
        } while (waited == VK_TIMEOUT);
        check(waited, "wait command");
        return ms(start);
    }
    static void barrier(VkCommandBuffer c, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags from, VkAccessFlags to)
    {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = from;
        b.dstAccessMask = to;
        vkCmdPipelineBarrier(c, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
    }
    void release(Buffer *&current)
    {
        if (!current)
            return;
        if (current->map)
            vkUnmapMemory(device, current->memory);
        vkDestroyBuffer(device, current->handle, nullptr);
        allocated -= current->allocationSize;
        if (current->ownsMemory)
        {
            vkFreeMemory(device, current->memory, nullptr);
            physicalAllocated -= current->allocationSize;
            if (current->deviceLocal)
                physicalDeviceAllocated -= current->allocationSize;
        }
        else
        {
            auto &backing = memoryPools[current->poolIndex];
            backing.give(current->poolOffset,current->allocationSize);if (--backing.live == 0)
            {
                vkFreeMemory(device, backing.memory, nullptr);
                backing.memory = VK_NULL_HANDLE;backing.free.clear();
                physicalAllocated -= backing.size;
                physicalDeviceAllocated -= backing.size;
            }
        }
        buffers.erase(std::remove_if(buffers.begin(), buffers.end(), [&](const auto &item)
                                     { return item.get() == current; }),
                      buffers.end());
        current = nullptr;
    }
    Buffer *staging(Buffer *&current, VkDeviceSize size, VkBufferUsageFlags usage)
    {
        if (current && current->size >= size)
            return current;
        release(current);
        current = buffer(size, usage, true);
        return current;
    }
    void upload(Buffer *target, const void *data, VkDeviceSize size, VkDeviceSize targetOffset = 0)
    {
        auto *staging = this->staging(uploadStaging, std::min<VkDeviceSize>(size, 64u * 1024u * 1024u), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        for (VkDeviceSize offset = 0; offset < size;)
        {
            VkDeviceSize bytes = std::min(staging->size, size - offset);
            std::memcpy(staging->map, static_cast<const char *>(data) + offset, bytes);
            auto c = command();
            begin(c);
            VkBufferCopy copy{0, targetOffset + offset, bytes};
            vkCmdCopyBuffer(c, staging->handle, target->handle, 1, &copy);
            barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT);
            check(vkEndCommandBuffer(c), "end upload");
            submit(c);
            vkFreeCommandBuffers(device, pool, 1, &c);
            offset += bytes;
        }
    }
    template <class T>
    std::vector<T> download(Buffer *from, size_t count, VkDeviceSize offset = 0)
    {
        auto *staging = this->staging(downloadStaging, count * sizeof(T), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        auto c = command();
        begin(c);
        barrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy{offset, 0, count * sizeof(T)};
        vkCmdCopyBuffer(c, from->handle, staging->handle, 1, &copy);
        barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        check(vkEndCommandBuffer(c), "end download");
        submit(c);
        vkFreeCommandBuffers(device, pool, 1, &c);
        std::vector<T> data(count);
        std::memcpy(data.data(), staging->map, count * sizeof(T));
        return data;
    }
    VkPipeline pipeline(const char *name, VkPipelineLayout customLayout = VK_NULL_HANDLE, uint32_t operation = 0xffffffffu, uint32_t tile = 1u, uint32_t projection = 0xffffffffu, uint32_t spatialTile = 0xffffffffu, uint32_t localWidth = 0xffffffffu, uint32_t featureTile = 0xffffffffu, uint32_t readoutUnroll = 0xffffffffu, uint32_t readoutWords = 0xffffffffu, uint32_t coefficientFormat = 0xffffffffu, uint32_t upFormat = 0xffffffffu, uint32_t attentionTC = 0xffffffffu)
    {
        std::ifstream file(directory / (std::string(name) + ".spv"), std::ios::binary | std::ios::ate);
        if (!file)
            throw std::runtime_error("Missing SPIR-V");
        size_t bytes = size_t(file.tellg());
        file.seekg(0);
        std::vector<uint32_t> code(bytes / 4);
        file.read(reinterpret_cast<char *>(code.data()), bytes);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = code.data();
        VkShaderModule module{};
        check(vkCreateShaderModule(device, &mi, nullptr, &module), "create shader");
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.layout = customLayout ? customLayout : layout;
        pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = module;
        pi.stage.pName = "main";
        uint32_t constants[11]{operation, tile, projection, spatialTile, localWidth == 0xffffffffu ? 128u : localWidth, featureTile, readoutUnroll, readoutWords, coefficientFormat, upFormat, attentionTC};
        VkSpecializationMapEntry entries[11]{{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}, {5, 20, 4}, {6, 24, 4}, {7, 28, 4}, {8, 32, 4}, {9, 36, 4}, {10, 40, 4}};
        uint32_t constantCount = attentionTC != 0xffffffffu ? 11u : upFormat != 0xffffffffu        ? 10u
                                                                : coefficientFormat != 0xffffffffu ? 9u
                                                                : readoutWords != 0xffffffffu      ? 8u
                                                                : readoutUnroll != 0xffffffffu     ? 7u
                                                                : featureTile != 0xffffffffu       ? 6u
                                                                : localWidth != 0xffffffffu        ? 5u
                                                                : spatialTile != 0xffffffffu       ? 4u
                                                                : projection != 0xffffffffu        ? 3u
                                                                : tile == 1u                       ? 1u
                                                                                                   : 2u;
        VkSpecializationInfo specialization{constantCount, entries, size_t(constantCount) * 4u, constants};
        if (operation != 0xffffffffu)
            pi.stage.pSpecializationInfo = &specialization;
        VkPipeline result{};
        auto r = vkCreateComputePipelines(device, residentPipelines.handle, 1, &pi, nullptr, &result);
        if (r != VK_SUCCESS && std::getenv("RT_TRACE_PIPELINES"))
            std::cerr << "pipeline " << name << " failed: " << int(r) << std::endl;
        vkDestroyShaderModule(device, module, nullptr);
        check(r, "create pipeline");
        return result;
    }
    void initialize(const std::filesystem::path &dir, uint32_t cap)
    {
        directory = dir;
        capacity = cap;
        bool integerDot = false;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Qwen pure optical";
        uint32_t loaderVersion = VK_MAKE_VERSION(1, 2, 0);
        auto enumerateInstanceVersion =
            reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
        if (enumerateInstanceVersion)
            enumerateInstanceVersion(&loaderVersion);
        app.apiVersion = std::min(loaderVersion, VK_MAKE_VERSION(1, 3, 0));
        uint32_t instanceExtensionCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &instanceExtensionCount, nullptr);
        std::vector<VkExtensionProperties> availableInstanceExtensions(instanceExtensionCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &instanceExtensionCount, availableInstanceExtensions.data());
        const bool portabilityEnumeration =
            std::any_of(availableInstanceExtensions.begin(), availableInstanceExtensions.end(), [](const auto &p)
                        { return std::strcmp(p.extensionName, "VK_KHR_portability_enumeration") == 0; });
        std::vector<const char *> instanceExtensions;
        if (portabilityEnumeration)
            instanceExtensions.push_back("VK_KHR_portability_enumeration");
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ii.pApplicationInfo = &app;
        ii.flags = portabilityEnumeration ? 0x00000001u : 0u; // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        ii.enabledExtensionCount = uint32_t(instanceExtensions.size());
        ii.ppEnabledExtensionNames = instanceExtensions.empty() ? nullptr : instanceExtensions.data();
        check(vkCreateInstance(&ii, nullptr, &instance), "create Vulkan instance");
        uint32_t count{};
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "count GPU");
        std::vector<VkPhysicalDevice> gpus(count);
        check(vkEnumeratePhysicalDevices(instance, &count, gpus.data()), "list GPU");
        auto hasExtension = [](const std::vector<VkExtensionProperties> &list, const char *name)
        { return std::any_of(list.begin(), list.end(), [&](const auto &p) { return std::strcmp(p.extensionName, name) == 0; }); };
        auto supportsRtFunction = [&](VkPhysicalDevice gpu)
        {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(gpu, &p);
            if (p.apiVersion < VK_MAKE_VERSION(1, 2, 0))
                return false;
            uint32_t extensionCount = 0;
            vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensionCount, nullptr);
            std::vector<VkExtensionProperties> extensions(extensionCount);
            vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensionCount, extensions.data());
            for (const char *name : {"VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations"})
                if (!hasExtension(extensions, name))
                    return false;
            VkPhysicalDeviceBufferDeviceAddressFeatures address{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
            VkPhysicalDeviceAccelerationStructureFeaturesKHR as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
            rq.pNext = &as;
            as.pNext = &address;
            VkPhysicalDeviceFeatures2 queried{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            queried.pNext = &rq;
            vkGetPhysicalDeviceFeatures2(gpu, &queried);
            if (!rq.rayQuery || !as.accelerationStructure || !address.bufferDeviceAddress)
                return false;
            VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceFeatures2 queried12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            queried12.pNext = &v12;
            vkGetPhysicalDeviceFeatures2(gpu, &queried12);
            if (!v12.descriptorIndexing || !v12.shaderStorageBufferArrayNonUniformIndexing)
                return false;
            VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            properties.pNext = &subgroup;
            vkGetPhysicalDeviceProperties2(gpu, &properties);
            const VkSubgroupFeatureFlags required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                                                    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                                    VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
            if (!(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || (subgroup.supportedOperations & required) != required)
                return false;
            return subgroup.subgroupSize == 32u || subgroup.subgroupSize == 64u || subgroup.subgroupSize == 128u;
        };
        VkPhysicalDevice chosen{};
        for (auto gpu : gpus)
        {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(gpu, &p);
            if (p.vendorID == 0x10de && supportsRtFunction(gpu))
            {
                chosen = gpu;
                break;
            }
        }
        if (!chosen)
            for (auto gpu : gpus)
                if (supportsRtFunction(gpu))
                {
                    chosen = gpu;
                    break;
                }
        if (!chosen)
            throw std::runtime_error("Vulkan device with ray query, acceleration structures, buffer device address, and 32/64/128-lane arithmetic compute subgroups required");
        physical = chosen;
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR dotProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR};
        if (integerDot)
            subgroup.pNext = &dotProps;
        VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        asProps.pNext = &subgroup;
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &asProps;
        vkGetPhysicalDeviceProperties2(physical, &props);
        alignment = asProps.minAccelerationStructureScratchOffsetAlignment;
        period = props.properties.limits.timestampPeriod;
        deviceName = props.properties.deviceName;
        maxComputeInvocations=props.properties.limits.maxComputeWorkGroupInvocations;
        maxComputeSizeX=props.properties.limits.maxComputeWorkGroupSize[0];
        maxComputeSharedMemory=props.properties.limits.maxComputeSharedMemorySize;
        subgroupSize = subgroup.subgroupSize;
        const VkSubgroupFeatureFlags requiredSubgroup = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                                                        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                                        VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if ((subgroupSize != 32u && subgroupSize != 64u && subgroupSize != 128u) ||
            !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || (subgroup.supportedOperations & requiredSubgroup) != requiredSubgroup)
            throw std::runtime_error("Arithmetic, vote, ballot and shuffle compute subgroups of size 32, 64 or 128 required");
        maxPerStageDescriptorAS = asProps.maxPerStageDescriptorAccelerationStructures;
        maxDescriptorSetAS = asProps.maxDescriptorSetAccelerationStructures;
        maxPerStageDescriptorUABAS = asProps.maxPerStageDescriptorUpdateAfterBindAccelerationStructures;
        maxDescriptorSetUABAS = asProps.maxDescriptorSetUpdateAfterBindAccelerationStructures;
        VkPhysicalDeviceMaintenance3Properties maintenance3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceProperties2 memoryProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        memoryProps.pNext = &maintenance3;
        vkGetPhysicalDeviceProperties2(physical, &memoryProps);
        if (maintenance3.maxMemoryAllocationSize)
            maxMemoryAllocationSize = maintenance3.maxMemoryAllocationSize;
        if (integerDot && !dotProps.integerDotProduct4x8BitPackedSignedAccelerated)
            throw std::runtime_error("Hardware packed signed integer dot product required");
        VkPhysicalDeviceBufferDeviceAddressFeatures address{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
        uint32_t extensionCount = 0;
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> available(extensionCount);
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, available.data());
        bool hasCooperative = std::any_of(available.begin(), available.end(), [](const auto &p)
                                          { return std::strcmp(p.extensionName, VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0; });
        VkPhysicalDeviceShaderFloat16Int8Features half{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesNV coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV};
        bool hasCooperative2 = std::any_of(available.begin(), available.end(), [](const auto &p)
                                           { return std::strcmp(p.extensionName, "VK_NV_cooperative_matrix2") == 0; });
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopKHR{VkStructureType(1000506000)};
        VkPhysicalDeviceCooperativeMatrix2FeaturesNV coop2{VkStructureType(1000593000)};
        VkPhysicalDeviceMaintenance4FeaturesKHR maintenance{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES_KHR};
        VkPhysicalDevice16BitStorageFeatures storage16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        bool hasVector = std::any_of(available.begin(), available.end(), [](const auto &p)
                                     { return std::strcmp(p.extensionName, "VK_NV_cooperative_matrix_decode_vector") == 0; });
        VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV vectorDecode{VkStructureType(1000689000)};
        if (hasCooperative)
        {
            address.pNext = &half;
            half.pNext = &coop;
        }
        if (hasCooperative2)
        {
            coop.pNext = &coopKHR;
            coopKHR.pNext = &coop2;
            coop2.pNext = &maintenance;
            maintenance.pNext = &storage16;
        }
        if (hasVector)
            storage16.pNext = &vectorDecode;
        if (integerDot)
            address.pNext = &dot;
        rq.pNext = &as;
        as.pNext = &address;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext = &rq;
        vkGetPhysicalDeviceFeatures2(physical, &features);
        if (!rq.rayQuery || !as.accelerationStructure || !address.bufferDeviceAddress)
            throw std::runtime_error("Vulkan RT unavailable");
        VkPhysicalDeviceVulkan12Features v12Query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features12.pNext = &v12Query;
        vkGetPhysicalDeviceFeatures2(physical, &features12);
        descriptorIndexing = v12Query.descriptorIndexing != VK_FALSE;
        storageBufferUpdateAfterBind = v12Query.descriptorBindingStorageBufferUpdateAfterBind != VK_FALSE;
        ssboNonUniformIndexing = v12Query.shaderStorageBufferArrayNonUniformIndexing != VK_FALSE;
        shaderFloat16 = v12Query.shaderFloat16 != VK_FALSE;
        const bool vulkanMemoryModel = v12Query.vulkanMemoryModel != VK_FALSE && v12Query.vulkanMemoryModelDeviceScope != VK_FALSE;
        const char *fp16 = std::getenv("RT_SHADER_FP16");
        if (!fp16) fp16 = std::getenv("RT_FP16");
        if (fp16 && std::strcmp(fp16, "1") == 0 && !shaderFloat16)
            throw std::runtime_error("RT_SHADER_FP16=1 requires Vulkan shaderFloat16 support");
        asUpdateAfterBind = as.descriptorBindingAccelerationStructureUpdateAfterBind != VK_FALSE;
        if (integerDot && !dot.shaderIntegerDotProduct)
            throw std::runtime_error("Integer dot product unavailable");
        cooperativeMatrix = hasCooperative && half.shaderFloat16 && coop.cooperativeMatrix && vulkanMemoryModel;
        cooperativeMatrix2 = hasCooperative2 && maintenance.maintenance4 && storage16.storageBuffer16BitAccess && coopKHR.cooperativeMatrix && coop2.cooperativeMatrixWorkgroupScope && coop2.cooperativeMatrixFlexibleDimensions && coop2.cooperativeMatrixTensorAddressing && coop2.cooperativeMatrixBlockLoads && coop2.cooperativeMatrixReductions && coop2.cooperativeMatrixConversions && coop2.cooperativeMatrixPerElementOperations && vulkanMemoryModel;
        cooperativeMatrix2 = cooperativeMatrix2 && hasVector && vectorDecode.cooperativeMatrixDecodeVector && half.shaderFloat16 && features.features.shaderInt16 && features.features.shaderInt64 && (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT);
        if (cooperativeMatrix2)
        {
            // Feature bits alone do not guarantee a valid MMA shape.
            // The NVFP4 and causal attention panels are all multiples of
            // 32x32x32 with 256 lanes and non-saturating FP32 accumulation.
            auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
            uint32_t n = 0;
            if (get && get(physical, &n, nullptr) == VK_SUCCESS && n)
            {
                std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> shapes(n, {VkStructureType(1000593001)});
                if (get(physical, &n, shapes.data()) == VK_SUCCESS)
                    cooperativeF16Panel = std::any_of(shapes.begin(), shapes.begin() + n, [](const auto &p) {
                        return p.scope == VK_SCOPE_WORKGROUP_NV && p.workgroupInvocations == 256u &&
                            !p.saturatingAccumulation && p.AType == VK_COMPONENT_TYPE_FLOAT16_NV &&
                            p.BType == VK_COMPONENT_TYPE_FLOAT16_NV && p.CType == VK_COMPONENT_TYPE_FLOAT32_NV &&
                            p.ResultType == VK_COMPONENT_TYPE_FLOAT32_NV && p.MGranularity && p.NGranularity &&
                            p.KGranularity && !(32u % p.MGranularity) && !(32u % p.NGranularity) && !(32u % p.KGranularity);
                    });
            }
        }
        if (cooperativeMatrix)
        {
            auto get = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesNV");
            uint32_t n = 0;
            check(get(physical, &n, nullptr), "query cooperative matrix shapes");
            std::vector<VkCooperativeMatrixPropertiesNV> shapes(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_NV});
            check(get(physical, &n, shapes.data()), "query cooperative matrix shapes");
            cooperativeMatrix = std::any_of(shapes.begin(), shapes.end(), [](const auto &p)
                                            { return p.MSize == 16 && p.NSize == 8 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_NV && p.BType == VK_COMPONENT_TYPE_FLOAT16_NV && p.CType == VK_COMPONENT_TYPE_FLOAT32_NV && p.DType == VK_COMPONENT_TYPE_FLOAT32_NV && p.scope == VK_SCOPE_SUBGROUP_NV; });
        }
        rq = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        as = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        address = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        rq.rayQuery = as.accelerationStructure = address.bufferDeviceAddress = VK_TRUE;
        rq.pNext = &as;
        as.pNext = &address;
        if (cooperativeMatrix)
        {
            half = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
            half.shaderFloat16 = VK_TRUE;
            coop = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV};
            coop.cooperativeMatrix = VK_TRUE;
            address.pNext = &half;
            half.pNext = &coop;
        }
        if (cooperativeMatrix2)
        {
            coopKHR = {VkStructureType(1000506000)};
            coopKHR.cooperativeMatrix = VK_TRUE;
            coop2 = {VkStructureType(1000593000)};
            coop2.cooperativeMatrixWorkgroupScope = coop2.cooperativeMatrixFlexibleDimensions = coop2.cooperativeMatrixTensorAddressing = coop2.cooperativeMatrixBlockLoads = coop2.cooperativeMatrixReductions = coop2.cooperativeMatrixConversions = coop2.cooperativeMatrixPerElementOperations = VK_TRUE;
            coop.pNext = &coopKHR;
            coopKHR.pNext = &coop2;
            maintenance = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES_KHR};
            maintenance.maintenance4 = VK_TRUE;
            coop2.pNext = &maintenance;
            storage16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
            storage16.storageBuffer16BitAccess = VK_TRUE;
            maintenance.pNext = &storage16;
        }
        if (cooperativeMatrix2)
        {
            vectorDecode = {VkStructureType(1000689000)};
            vectorDecode.cooperativeMatrixDecodeVector = VK_TRUE;
            storage16.pNext = &vectorDecode;
        }
        const bool useUpdateAfterBind = updateAfterBind();
        VkPhysicalDeviceVulkan12Features v12Create{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        const bool useDescriptorIndexing = descriptorIndexing && ssboNonUniformIndexing;
        if (useDescriptorIndexing)
        {
            v12Create.descriptorIndexing = VK_TRUE;
            v12Create.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        }
        if (shaderFloat16)
            v12Create.shaderFloat16 = VK_TRUE;
        if (cooperativeMatrix || cooperativeMatrix2)
        {
            v12Create.vulkanMemoryModel = VK_TRUE;
            v12Create.vulkanMemoryModelDeviceScope = VK_TRUE;
        }
        if (useUpdateAfterBind)
        {
            v12Create.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
            as.descriptorBindingAccelerationStructureUpdateAfterBind = VK_TRUE;
        }
        if (integerDot)
            address.pNext = &dot;
        if (useDescriptorIndexing || shaderFloat16 || cooperativeMatrix || cooperativeMatrix2)
        {
            if (cooperativeMatrix2 && cooperativeMatrix)
                (hasVector ? vectorDecode.pNext : storage16.pNext) = &v12Create;
            else if (cooperativeMatrix)
                coop.pNext = &v12Create;
            else if (integerDot)
                dot.pNext = &v12Create;
            else
                address.pNext = &v12Create;
        }
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        family = ~0u;
        uint32_t bestTimestampBits = 0;
        for (uint32_t i = 0; i < count; i++)
        {
            if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || !families[i].timestampValidBits)
                continue;
            if (family == ~0u || families[i].timestampValidBits > bestTimestampBits)
            {
                family = i;
                bestTimestampBits = families[i].timestampValidBits;
            }
        }
        if (family == ~0u)
            throw std::runtime_error("Timestamp-capable compute queue unavailable");
        timestampValidBits = std::min(bestTimestampBits, 64u);
        float priority = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        std::vector<const char *> extensions{"VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations"};
        if (std::any_of(available.begin(), available.end(), [](const auto &p)
                        { return std::strcmp(p.extensionName, "VK_KHR_portability_subset") == 0; }))
            extensions.push_back("VK_KHR_portability_subset");
        if (integerDot)
            extensions.push_back("VK_KHR_shader_integer_dot_product");
        if (cooperativeMatrix)
            extensions.push_back(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME);
        if (cooperativeMatrix2)
        {
            extensions.push_back("VK_KHR_cooperative_matrix");
            extensions.push_back("VK_NV_cooperative_matrix2");
            extensions.push_back("VK_NV_cooperative_matrix_decode_vector");
        }
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.pNext = &rq;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = uint32_t(extensions.size());
        di.ppEnabledExtensionNames = extensions.data();
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderStorageBufferArrayDynamicIndexing = features.features.shaderStorageBufferArrayDynamicIndexing;
        di.pEnabledFeatures = &enabled;
        if (cooperativeMatrix2)
        {
            enabled.shaderInt16 = features.features.shaderInt16;
            enabled.shaderInt64 = features.features.shaderInt64;
        }
        check(vkCreateDevice(physical, &di, nullptr, &device), "create Vulkan device");
        vkGetDeviceQueue(device, family, 0, &queue);
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
#define LOAD(symbol, member)                                                           \
    member = reinterpret_cast<decltype(member)>(vkGetDeviceProcAddr(device, #symbol)); \
    if (!member)                                                                       \
    throw std::runtime_error(#symbol)
        LOAD(vkCreateAccelerationStructureKHR, createAS);
        LOAD(vkDestroyAccelerationStructureKHR, destroyAS);
        LOAD(vkGetAccelerationStructureBuildSizesKHR, getSizes);
        LOAD(vkCmdBuildAccelerationStructuresKHR, buildAS);
        LOAD(vkGetAccelerationStructureDeviceAddressKHR, asAddress);
#undef LOAD
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &cp, nullptr, &pool), "create command pool");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fi, nullptr, &fence), "create fence");
        VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp.queryCount = timestampCount = 2 + 64 * (RT_LAYER_COUNT * 7 + 4);
        check(vkCreateQueryPool(device, &qp, nullptr, &timestamps), "create query pool");
    }
    void ensureTimestamps(uint32_t count)
    {
        if (count <= timestampCount)
            return;
        check(vkDeviceWaitIdle(device), "wait for timestamp resize");
        vkDestroyQueryPool(device, timestamps, nullptr);
        timestamps = VK_NULL_HANDLE;
        VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp.queryCount = timestampCount = count;
        check(vkCreateQueryPool(device, &qp, nullptr, &timestamps), "resize timestamp pool");
    }
    Measure measure(VkCommandBuffer c, uint32_t repeats)
    {
        double wall = submit(c);
        uint64_t stamps[2];
        check(vkGetQueryPoolResults(device, timestamps, 0, 2, 16, stamps, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "read optical timing");
        return {timestampMs(stamps[0], stamps[1]), wall};
    }
    ~Engine()
    {
        if (!device)
            return;
        vkDeviceWaitIdle(device);
        residentPipelines.release(device);
        if (timestamps)
            vkDestroyQueryPool(device, timestamps, nullptr);
        if (fence)
            vkDestroyFence(device, fence, nullptr);
        if (pool)
            vkDestroyCommandPool(device, pool, nullptr);
        for (auto &b : buffers)
        {
            if (b->map)
                vkUnmapMemory(device, b->memory);
            vkDestroyBuffer(device, b->handle, nullptr);
            if (b->ownsMemory)
                vkFreeMemory(device, b->memory, nullptr);
        }
        for (auto &backing : memoryPools)
            if (backing.memory)
                vkFreeMemory(device, backing.memory, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
};
