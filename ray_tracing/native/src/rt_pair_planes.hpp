#pragma once
#include "optical_geometry.hpp"
#include "rt_function_layout.hpp"
#if RT_PAIR_CODE_WORDS
#include "rt_pair_codebook.hpp"
#endif

// The scalar and fused routes share the same number of resident planes.
// Fused charts reuse slots where a scalar coefficient would be zero.
struct RTPairPlanes
{
    static constexpr uint32_t count = RT_PAIR_BANKS * RT_PAIR_BANK_SIZE;
    static_assert(RT_PAIR_CHART_SCALE == float(1u << RT_PAIR_CHART_SHIFT));
    static_assert(RT_PAIR_LEAF_JOBS * RT_PAIR_BUILD_BATCH % RT_PAIR_LANES == 0u);
    static_assert(64u % (2u * RT_PAIR_BUILD_BATCH) == 0u);
    static constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    ShapeMesh mesh;
    std::array<VkDeviceAddress, RT_PAIR_BANKS> addresses{};

#if RT_FUSION
    static void appendChart(std::vector<float> &vertices, uint32_t chart, float scale)
    {
        constexpr uint32_t charts[] = {RT_LEAF_CHARTS};
        const auto coefficients = [scale](uint32_t route)
        {
            const uint32_t anchor = (route & 8u) ? 3u : 1u, other = route & 7u;
            const double a = levels[(route & 16u) ? other : anchor] * scale;
            const double b = levels[(route & 16u) ? anchor : other] * scale;
            return std::array<double, 2>{a, (route & 32u) ? -b : b};
        };
        const uint32_t packed = charts[chart];
        const auto [a, b] = coefficients(packed);
        const auto [c, d] = coefficients(packed >> 6u);
        const auto [e, f] = coefficients(packed >> 12u);
        const double det = a * d - b * c;
        if (det == 0 || e <= 0 || f <= 0) throw std::logic_error("Invalid NVFP4 leaf chart");
        // B.xy and C.xy are the columns of 64 * inverse([[a,b],[c,d]]).
        // Four sign choices cover the full plane z=e*x+f*y. The primitive
        // bits recover the signs of the two barycentric coordinates.
        const double factor = RT_PAIR_CHART_SCALE / det;
        for (double u : {factor, -factor})
            for (double v : {factor, -factor})
            {
                const double bx = u * d, by = -u * c, cx = -v * b, cy = v * a;
                vertices.insert(vertices.end(), {0.f, 0.f, 0.f, float(bx), float(by), float(e * bx + f * by),
                                                 float(cx), float(cy), float(e * cx + f * cy)});
            }
    }
#endif

    explicit RTPairPlanes(Engine &e)
        : mesh(e, count, 12u, RT_PAIR_BANKS, false, true,
               VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
    {
        std::vector<float> vertices;
        vertices.reserve(count * 36u);
        for (uint32_t id = 0; id < count; ++id)
        {
            mesh.hostInstances[id].mask = 1u << (id % RT_PAIR_BANK_SIZE);
            const float scale = float(8u + (id >> 7u)) / 8.f;
            float a = levels[(id >> 3u) & 7u] * scale, leg = 8.f;
            const float b = levels[id & 7u] * scale * ((id & 64u) ? -1.f : 1.f);
#if RT_FUSION
            if ((id & 56u) == 0u)
            {
                appendChart(vertices, (id & 7u) | ((id >> 3u) & 8u), scale);
                continue;
            }
            if ((id & 63u) == 8u)
            {
                // Horizontal charts for the two single-term anchors.
                leg = RT_PAIR_CHART_SCALE / (scale * ((id & 64u) ? 1.5f : 0.5f));
                a = 0.f;
            }
#endif
            // Interior edges on both axes, with zero height at the origin.
            for (float x : {leg, -leg})
                for (float y : {leg, -leg})
                    vertices.insert(vertices.end(), {0.f,0.f,0.f, x,0.f,a*x, 0.f,y,b*y});
        }
        e.upload(mesh.vertices, vertices.data(), mesh.vertices->size);
        e.upload(mesh.instances, mesh.hostInstances.data(), mesh.instances->size);
        auto command = e.command();
        e.begin(command);
        Engine::barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        mesh.build(command, count, true);
        check(vkEndCommandBuffer(command), "end fixed pair plane build");
        e.submit(command);
        vkFreeCommandBuffers(e.device, e.pool, 1u, &command);
        mesh.releaseScratch();
        for (uint32_t i = 0; i < addresses.size(); ++i)
        {
            VkAccelerationStructureDeviceAddressInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            info.accelerationStructure = mesh.tops[i];
            addresses[i] = e.asAddress(e.device, &info);
            if (!addresses[i]) throw std::runtime_error("Invalid pair TLAS address");
        }
    }
};
