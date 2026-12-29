#pragma once
#include <vulkan/vulkan_core.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// Driver binaries live next to the matching worker and SPIR-V. The cache
// never contains prompts, weights or KV data. It is optional even on a
// read-only installation. A failed load falls back to ordinary compilation.
struct ResidentPipelineCache
{
    VkPipelineCache handle{};
    size_t loadedBytes{};
    std::filesystem::path file;
    static constexpr size_t maxBytes = 64u << 20u;

    // Detect accidental truncation or corruption before passing a file to
    // the driver. The Vulkan header itself has no payload length or checksum.
    static uint64_t checksum(const std::vector<char> &bytes)
    {
        uint64_t value = 14695981039346656037ull;
        for (unsigned char b : bytes) value = (value ^ b) * 1099511628211ull;
        return value;
    }

    bool load(const VkPhysicalDeviceProperties &props, std::vector<char> &data) const
    {
        std::ifstream input(file, std::ios::binary | std::ios::ate);
        if (!input) return false;
        const auto bytes = input.tellg();
        uint64_t saved{};
        VkPipelineCacheHeaderVersionOne header{};
        if (bytes < std::streamoff(sizeof(header) + sizeof(saved)) ||
            bytes > std::streamoff(maxBytes + sizeof(saved))) return false;
        data.resize(size_t(bytes) - sizeof(saved));
        input.seekg(0);
        if (!input.read(data.data(), data.size()) ||
            !input.read(reinterpret_cast<char *>(&saved), sizeof(saved))) return false;
        std::memcpy(&header, data.data(), sizeof(header));
        return header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
               header.headerSize == sizeof(header) && header.vendorID == props.vendorID &&
               header.deviceID == props.deviceID &&
               !std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) &&
               saved == checksum(data);
    }

    void begin(VkDevice device, VkPhysicalDevice physical, const std::filesystem::path &dir)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        file = dir / ("rt-pipelines-" + std::to_string(props.driverVersion) + "-" +
                      std::to_string(sizeof(void *) * 8u) + ".bin");
        VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        std::vector<char> data;
        if (load(props, data))
        {
            info.initialDataSize = data.size();
            info.pInitialData = data.data();
            if (vkCreatePipelineCache(device, &info, nullptr, &handle) == VK_SUCCESS)
            {
                loadedBytes = data.size();
                return;
            }
            info.initialDataSize = 0;
            info.pInitialData = nullptr;
        }
        if (vkCreatePipelineCache(device, &info, nullptr, &handle) != VK_SUCCESS)
            handle = VK_NULL_HANDLE;
    }

    void save(VkDevice device) const
    {
        size_t bytes = 0;
        if (!handle || vkGetPipelineCacheData(device, handle, &bytes, nullptr) != VK_SUCCESS ||
            bytes <= sizeof(VkPipelineCacheHeaderVersionOne) || bytes > maxBytes || bytes == loadedBytes) return;
        std::vector<char> data(bytes);
        if (vkGetPipelineCacheData(device, handle, &bytes, data.data()) != VK_SUCCESS) return;
        data.resize(bytes);
        const uint64_t digest = checksum(data);
        auto temp = file;
        temp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
        std::ofstream output(temp, std::ios::binary | std::ios::trunc);
        if (!output) return;
        output.write(data.data(), data.size());
        output.write(reinterpret_cast<const char *>(&digest), sizeof(digest));
        output.close();
        std::error_code error;
        if (output) std::filesystem::rename(temp, file, error);
        if (!output || error) std::filesystem::remove(temp, error);
    }

    void release(VkDevice device)
    {
        if (handle) vkDestroyPipelineCache(device, handle, nullptr);
        handle = VK_NULL_HANDLE;
        loadedBytes = 0;
    }
};
