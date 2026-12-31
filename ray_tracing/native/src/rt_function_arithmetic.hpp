#pragma once
#include "optical_geometry.hpp"
#include "rt_pair_planes.hpp"

class RTArithmeticSpace
{
public:
    static constexpr uint32_t exponentialSegments = 4096u;
    Engine &e;
    Buffer *vertices{}, *instances{}, *topStorage{}, *topScratch{};
    static constexpr uint32_t fieldCount = 1u + (RT_FUSION == RT_FUSION_RAY ? RT_ENERGY_FIELD :
                                                RT_FUSION == RT_FUSION_HYBRID ? RT_SIGMOID_FIELD : RT_PRODUCT_FIELD);
    static_assert(fieldCount <= 8u, "One Vulkan instance mask bit per arithmetic field");
    std::array<Leaf, fieldCount> fields{};
    VkAccelerationStructureKHR top{};
    uint64_t residentBytes{};

    RTArithmeticSpace(Engine &engine) : e(engine)
    {
        std::vector<float> points;
        auto triangle = [&](const std::array<float, 3> &a, const std::array<float, 3> &b, const std::array<float, 3> &c)
        {
            for (const auto &point : {a, b, c}) points.insert(points.end(), point.begin(), point.end());
        };
        auto quad = [&](const std::array<float, 3> &a, const std::array<float, 3> &b,
                        const std::array<float, 3> &c, const std::array<float, 3> &d)
        {
            triangle(a, b, c);
            triangle(a, c, d);
        };
        quad({-3.f, -1.f, -1.f}, {1.f, -1.f, -1.f}, {1.f, 3.f, 3.f}, {-3.f, 3.f, 3.f});
        quad({-2.f, -2.f, 1.f}, {2.f, -2.f, 1.f}, {2.f, 2.f, 1.f}, {-2.f, 2.f, 1.f});
        std::array<uint32_t, fieldCount> triangleCounts{2u, 2u, exponentialSegments * 2u, 4u, 1u};
#if RT_OP_ARGMAX
        // Ordered word comparator at y in [8,9]. Primitive 2 is x < y-8.
        triangle({0.f,8.f,0.f}, {0.f,9.f,0.f}, {1.f,9.f,0.f});
        triangle({0.f,8.f,0.f}, {1.f,9.f,0.f}, {1.f,8.f,0.f});
        triangleCounts[RT_LOOKUP_FIELD] += 2u;
#endif
#if RT_OP_EMBEDDING
        // All E2M1 magnitude pairs share 64 static triangles. Two dyadic
        // offsets carry the unsigned levels, independent of the vocabulary size.
        constexpr float levels[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
        for (unsigned j=0; j<8; ++j)
            for (unsigned i=0; i<8; ++i)
            {
                const float x = 8.f + 2.f*i - (1.f+levels[i])/16.f;
                const float y = 2.f*j - (1.f+levels[j])/16.f;
                triangle({x,y,0.f}, {x+1.f,y,0.f}, {x,y+1.f,0.f});
                ++triangleCounts[RT_LOOKUP_FIELD];
            }
#endif
        for (uint32_t segment = 0; segment < exponentialSegments; segment++)
        {
            float x0 = -1.f + 2.f * float(segment) / float(exponentialSegments);
            float x1 = -1.f + 2.f * float(segment + 1u) / float(exponentialSegments);
            float z0 = float(std::exp2(double(x0))), z1 = float(std::exp2(double(x1)));
            quad({x0, -1.f, z0}, {x1, -1.f, z1}, {x1, 1.f, z1}, {x0, 1.f, z0});
        }
#if RT_OP_NORM
        // Same mask as exp2, disjoint x intervals. Include a cell on both
        // ends to keep rays away from the outer mesh boundary.
        for (int i = -1; i <= 3 * 1024; ++i)
        {
            const float a = 1.f + float(i) / 1024.f, b = a + 1.f / 1024.f;
            const float za = float(1. / std::sqrt(double(a))), zb = float(1. / std::sqrt(double(b)));
            quad({a+1.f, -1.f, za}, {b+1.f, -1.f, zb}, {b+1.f, 1.f, zb}, {a+1.f, 1.f, za});
            triangleCounts[2] += 2u;
        }
#endif
#if RT_FUSION
        // The maximum selector uses IEEE ordering. Reuse its field for
        // two independent additions on the two axes of a right triangle.
        triangle({0.f, 0.f, 0.f}, {4.f, 0.f, 0.f}, {0.f, 4.f, 0.f});
        triangleCounts[RT_TWO_SUM_FIELD] = 1u;
#else
        quad({-1.f, -1.f, -1.f}, {3.f, -1.f, 3.f}, {3.f, 3.f, 3.f}, {-1.f, 3.f, -1.f});
        quad({-1.f, -1.f, -1.f}, {3.f, -1.f, -1.f}, {3.f, 3.f, 3.f}, {-1.f, 3.f, 3.f});
#endif
        constexpr float leg = RT_PRODUCT_LEG;
        triangle({0.f, 0.f, 0.f}, {leg, 0.f, 0.f}, {0.f, leg, 0.f});
        // Primitive zero is reserved for historical replay. Current product
        // rays start at z=13 and only reach the centered grid at z=16.
        for (uint32_t j = 0; j < 32u; ++j)
            for (uint32_t i = 0; i < 32u; ++i)
            {
                const float x = -1.f + float(i) / 16.f, y = -1.f + float(j) / 16.f, d = 1.f / 16.f;
                triangle({x,y,16.f}, {x+d,y,16.f}, {x,y+d,16.f});
                triangle({x+d,y+d,16.f}, {x,y+d,16.f}, {x+d,y,16.f});
            }
        triangleCounts[RT_PRODUCT_FIELD] += 2048u;
#if RT_FUSION
        const auto strip = [&](uint32_t field, float width, float a, float b, float za, float zb)
        {
            // Even primitive: only C lies on y=width. Odd: both B and C do.
            triangle({a, 0.f, za}, {b, 0.f, zb}, {a, width, za});
            triangle({b, 0.f, zb}, {b, width, zb}, {a, width, za});
            triangleCounts[field] += 2u;
        };
        // Extrude |SiLU(x)| over y. No cell crosses zero. Near zero use
        // dyadic bands, then cap the step at 2^-10 on the exponential tail.
        const auto height = [](float x) { return float(std::abs(double(x)) / (1.0 + std::exp(-double(x)))); };
        for (int sign : {-1, 1})
        {
            float a = 0.f, za = 0.f;
            for (int band = -11; band <= 4; ++band)
            {
                const float start = a, end = std::ldexp(float(sign), band);
                const uint32_t steps = uint32_t(RT_CHART_STEPS) << std::max(0, band - 1);
                for (uint32_t i = 1; i <= steps; ++i)
                {
                    const float b = start + (end - start) * (float(i) / float(steps));
                    const float zb = height(b);
                    strip(RT_SWIGLU_FIELD, RT_SWIGLU_LIMIT, a, b, za, zb);
                    a = b;
                    za = zb;
                }
            }
        }
        // The attention gate needs sigmoid, while stable softmax only
        // visits the nonpositive part of exp. Both charts have unit width.
        for (uint32_t field = RT_SIGMOID_FIELD; field < fieldCount; ++field)
        {
            const auto sample = [field](double x)
            {
                return float(field == RT_SIGMOID_FIELD ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x));
            };
            constexpr int extent = int(RT_SWIGLU_LIMIT) * RT_CHART_STEPS;
            const int end = field == RT_SIGMOID_FIELD ? extent : 0;
            float a = -RT_SWIGLU_LIMIT, za = sample(a);
            for (int i = 1 - extent; i <= end; ++i)
            {
                const float b = float(i) / RT_CHART_STEPS, zb = sample(b);
                strip(field, 1.f, a, b, za, zb);
                a = b;
                za = zb;
            }
        }
#endif
        const auto inputUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        vertices = e.buffer(points.size() * sizeof(float), inputUsage);
        e.upload(vertices, points.data(), vertices->size);
        std::vector<VkAccelerationStructureInstanceKHR> roots(fields.size());
        uint32_t firstVertex = 0;
        for (uint32_t id = 0; id < fields.size(); id++)
        {
            auto &field = fields[id];
            field.count = triangleCounts[id];
            field.geometry = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            field.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            field.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
            auto &triangles = field.geometry.geometry.triangles;
            triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            triangles.vertexData.deviceAddress = vertices->address + uint64_t(firstVertex) * 12u;
            triangles.vertexStride = 12u;
            triangles.maxVertex = field.count * 3u - 1u;
            triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
            firstVertex += field.count * 3u;
            VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            info.geometryCount = 1u;
            info.pGeometries = &field.geometry;
            VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            e.getSizes(e.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &field.count, &sizes);
            field.storage = e.buffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            field.scratch = e.buffer(sizes.buildScratchSize + e.alignment,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            VkAccelerationStructureCreateInfoKHR create{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            create.type = info.type;
            create.buffer = field.storage->handle;
            create.size = field.storage->size;
            check(e.createAS(e.device, &create, nullptr, &field.handle), "create arithmetic triangle BLAS");
            VkAccelerationStructureDeviceAddressInfoKHR address{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            address.accelerationStructure = field.handle;
            auto &root = roots[id];
            root.transform.matrix[0][0] = root.transform.matrix[1][1] = root.transform.matrix[2][2] = 1.f;
            root.instanceCustomIndex = id;
            root.mask = 1u << id;
            root.accelerationStructureReference = e.asAddress(e.device, &address);
        }
        instances = e.buffer(roots.size()*sizeof(roots[0]), inputUsage);
        e.upload(instances, roots.data(), instances->size);
        VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        geometry.geometry.instances.data.deviceAddress = instances->address;
        VkAccelerationStructureBuildGeometryInfoKHR topInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        topInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        topInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        topInfo.geometryCount = 1u;
        topInfo.pGeometries = &geometry;
        uint32_t rootCount = uint32_t(roots.size());
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        e.getSizes(e.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &topInfo, &rootCount, &sizes);
        topStorage = e.buffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
        topScratch = e.buffer(sizes.buildScratchSize + e.alignment,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        VkAccelerationStructureCreateInfoKHR create{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create.type = topInfo.type;
        create.buffer = topStorage->handle;
        create.size = topStorage->size;
        check(e.createAS(e.device, &create, nullptr, &top), "create arithmetic TLAS");
        auto command = e.command();
        e.begin(command);
        Engine::barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        for (auto &field : fields)
        {
            VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.dstAccelerationStructure = field.handle;
            info.geometryCount = 1u;
            info.pGeometries = &field.geometry;
            info.scratchData.deviceAddress = (field.scratch->address + e.alignment - 1u) & ~VkDeviceAddress(e.alignment - 1u);
            VkAccelerationStructureBuildRangeInfoKHR range{field.count, 0u, 0u, 0u};
            const auto *ranges = &range;
            e.buildAS(command, 1u, &info, &ranges);
        }
        Engine::barrier(command, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        topInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        topInfo.dstAccelerationStructure = top;
        topInfo.scratchData.deviceAddress = (topScratch->address + e.alignment - 1u) & ~VkDeviceAddress(e.alignment - 1u);
        VkAccelerationStructureBuildRangeInfoKHR topRange{rootCount, 0u, 0u, 0u};
        const auto *topRanges = &topRange;
        e.buildAS(command, 1u, &topInfo, &topRanges);
        Engine::barrier(command, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        check(vkEndCommandBuffer(command), "end arithmetic BVH build");
        e.submit(command);
        vkFreeCommandBuffers(e.device, e.pool, 1u, &command);
        e.release(topScratch);
        residentBytes = vertices->size + instances->size + topStorage->size;
        for (auto &field : fields)
        {
            e.release(field.scratch);
            residentBytes += field.storage->size;
        }
    }

    ~RTArithmeticSpace()
    {
        vkDeviceWaitIdle(e.device);
        e.destroyAS(e.device, top, nullptr);
        for (auto &field : fields)
        {
            e.destroyAS(e.device, field.handle, nullptr);
            e.release(field.scratch);
            e.release(field.storage);
        }
        e.release(topScratch);
        e.release(topStorage);
        e.release(instances);
        e.release(vertices);
    }
};

class RTFunctionProgram
{
public:
    struct Config
    {
        uint32_t operation, rows, columns, channels, left, right, outputOffset, scratch, scale = 0xffffffffu;
    };
    struct Result
    {
        std::vector<float> values;
        uint64_t rays;
        double gpuMs, wallMs;
    };
    Engine &e;
    RTArithmeticSpace space;
    RTPairPlanes planes;
    Buffer *values{}, *status{}, *routes{};
    VkDescriptorSetLayout setLayout{};
    VkPipelineLayout layout{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    VkPipeline pipeline{};
    VkQueryPool timestamps{};

    RTFunctionProgram(Engine &engine) : e(engine), space(engine), planes(engine)
    {
        VkDescriptorSetLayoutBinding bindings[4]{
            {0u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        create.bindingCount = 4u;
        create.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(e.device, &create, nullptr, &setLayout), "arithmetic descriptor layout");
        VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(Config)};
        VkPipelineLayoutCreateInfo pipelineLayout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayout.setLayoutCount = 1u;
        pipelineLayout.pSetLayouts = &setLayout;
        pipelineLayout.pushConstantRangeCount = 1u;
        pipelineLayout.pPushConstantRanges = &constants;
        check(vkCreatePipelineLayout(e.device, &pipelineLayout, nullptr, &layout), "arithmetic pipeline layout");
        VkDescriptorPoolSize sizes[2]{{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3u}};
        VkDescriptorPoolCreateInfo descriptorPool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        descriptorPool.maxSets = 1u;
        descriptorPool.poolSizeCount = 2u;
        descriptorPool.pPoolSizes = sizes;
        check(vkCreateDescriptorPool(e.device, &descriptorPool, nullptr, &pool), "arithmetic descriptor pool");
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = pool;
        allocate.descriptorSetCount = 1u;
        allocate.pSetLayouts = &setLayout;
        check(vkAllocateDescriptorSets(e.device, &allocate, &set), "arithmetic descriptor set");
        routes = e.buffer(sizeof(planes.addresses), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        e.upload(routes, planes.addresses.data(), routes->size);
        space.residentBytes += planes.mesh.sceneBytes() + routes->size;
        status = e.buffer(4u * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        pipeline = e.pipeline("resident_rt_function_arithmetic", layout);
        VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queries.queryCount = 2u;
        check(vkCreateQueryPool(e.device, &queries, nullptr, &timestamps), "arithmetic timestamps");
    }

    static uint64_t dispatchWidth(const Config &config)
    {
        if (config.operation == 6u) return config.channels;
        if (config.operation == 3u || config.operation == 5u) return config.rows;
        uint64_t width = config.columns;
        if (config.operation == 8u || config.operation == 9u) width = (width + 1u) / 2u;
        return (uint64_t(config.rows) * width + 127u) / 128u;
    }

    Result run(const std::vector<float> &inputValues, uint32_t workspaceFloats,
               const std::vector<Config> &commands, uint32_t resultFirst, uint32_t resultCount)
    {
        auto started = Clock::now();
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(e.physical, &properties);
        uint64_t bytes = uint64_t(workspaceFloats) * sizeof(float);
        if (bytes > properties.limits.maxStorageBufferRange)
            throw std::runtime_error("Arithmetic workspace exceeds the device storage range");
        for (const auto &config : commands)
        {
            uint64_t groupsX = dispatchWidth(config);
            uint32_t groupsY = config.operation == 6u ? config.rows : 1u;
            if (groupsX > properties.limits.maxComputeWorkGroupCount[0] || groupsY > properties.limits.maxComputeWorkGroupCount[1])
                throw std::runtime_error("Arithmetic dispatch exceeds the device grid");
        }
        if (!values || values->size < bytes)
        {
            e.release(values);
            values = e.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            VkWriteDescriptorSetAccelerationStructureKHR acceleration{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            acceleration.accelerationStructureCount = 1u;
            acceleration.pAccelerationStructures = &space.top;
            VkDescriptorBufferInfo buffers[3]{{values->handle, 0u, values->size}, {status->handle, 0u, status->size}, {routes->handle, 0u, routes->size}};
            VkWriteDescriptorSet writes[4]{};
            for (uint32_t binding = 0; binding < 4u; binding++)
            {
                auto &write = writes[binding];
                write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                write.dstSet = set;
                write.dstBinding = binding;
                write.descriptorCount = 1u;
                write.descriptorType = binding == 0u ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                if (binding == 0u) write.pNext = &acceleration;
                else write.pBufferInfo = &buffers[binding - 1u];
            }
            vkUpdateDescriptorSets(e.device, 4u, writes, 0u, nullptr);
        }
        e.upload(values, inputValues.data(), inputValues.size() * sizeof(float));
        auto command = e.command();
        e.begin(command);
        vkCmdFillBuffer(command, status->handle, 0u, status->size, 0u);
        Engine::barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdResetQueryPool(command, timestamps, 0u, 2u);
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps, 0u);
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &set, 0u, nullptr);
        for (const auto &config : commands)
        {
            vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(config), &config);
            uint32_t groupsX = uint32_t(dispatchWidth(config));
            vkCmdDispatch(command, groupsX, config.operation == 6u ? config.rows : 1u, 1u);
            Engine::barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps, 1u);
        check(vkEndCommandBuffer(command), "end geometry arithmetic");
        e.submit(command);
        uint64_t times[2]{};
        check(vkGetQueryPoolResults(e.device, timestamps, 0u, 2u, sizeof(times), times, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "read arithmetic timestamps");
        vkFreeCommandBuffers(e.device, e.pool, 1u, &command);
        auto counters = e.download<uint32_t>(status, 4u);
        if (counters[0]) throw std::runtime_error("Geometry arithmetic intersection error " + std::to_string(counters[0]));
        auto output = e.download<float>(values, resultCount, uint64_t(resultFirst) * sizeof(float));
        return {std::move(output), uint64_t(counters[1]) | (uint64_t(counters[2]) << 32u), e.timestampMs(times[0], times[1]), ms(started)};
    }

    ~RTFunctionProgram()
    {
        vkDeviceWaitIdle(e.device);
        vkDestroyQueryPool(e.device, timestamps, nullptr);
        vkDestroyPipeline(e.device, pipeline, nullptr);
        vkDestroyDescriptorPool(e.device, pool, nullptr);
        vkDestroyPipelineLayout(e.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(e.device, setLayout, nullptr);
        e.release(routes);
        e.release(status);
        e.release(values);
    }
};

class RTFunctionWorker
{
public:
    Engine &e;
    std::unique_ptr<RTFunctionProgram> program;
    RTFunctionWorker(Engine &engine) : e(engine) {}

    static uint32_t size(uint64_t value)
    {
        if (!value || value > 0xffffffffu) throw std::runtime_error("Invalid arithmetic tensor size");
        return uint32_t(value);
    }

    std::vector<char> request(uint32_t operation, uint32_t rows, uint32_t mode)
    {
        if (!rows || operation < 16u || operation > 20u || (operation == 16u && mode > 7u))
            throw std::runtime_error("Invalid geometry arithmetic operation");
        std::vector<uint32_t> shape;
        input(shape, operation == 16u || operation >= 19u ? 2u : 3u);
        if (std::any_of(shape.begin(), shape.end(), [](uint32_t dimension) { return dimension == 0u; }))
            throw std::runtime_error("Arithmetic dimensions must be positive");
        uint32_t inputCount, workspaceCount, resultFirst, resultCount;
        std::vector<RTFunctionProgram::Config> commands;
        std::vector<float> inputValues;
        if (operation == 16u)
        {
            uint32_t columns = shape[0], channels = shape[1];
            uint32_t leftCount = size(uint64_t(rows) * columns);
            uint32_t rightCount = mode == 6u ? size(uint64_t(channels) * columns) : (mode == 0u || mode == 1u || mode == 2u || mode == 7u) ? leftCount : 0u;
            inputCount = size(uint64_t(leftCount) + rightCount);
            resultCount = mode == 3u ? rows : mode == 6u ? size(uint64_t(rows) * channels) : leftCount;
            resultFirst = inputCount;
            uint32_t scratch = size(uint64_t(resultFirst) + resultCount);
            workspaceCount = size(uint64_t(scratch) + (mode == 5u ? leftCount : 0u));
            commands.push_back({mode, rows, columns, channels, 0u, leftCount, resultFirst, scratch});
            input(inputValues, inputCount);
        }
        else if (operation >= 19u)
        {
            const uint32_t columns = shape[0], channels = shape[1];
            const bool weighted = operation == 20u;
            if (!weighted && channels != 1u) throw std::runtime_error("Invalid intersection sum shape");
            if (mode > 1u || (mode && !RT_FUSION))
                throw std::runtime_error("Paired diagnostics require fused RT arithmetic");
            const uint32_t inputs = size(uint64_t(rows) * columns);
            const uint32_t pairs = columns / 2u + columns % 2u;
            inputCount = size(inputs + (weighted ? uint64_t(channels) * pairs : 0u));
            resultCount = size(uint64_t(rows) * channels);
            uint32_t current = 0u, width = columns;
            workspaceCount = inputCount;
            for (bool leaf = weighted; leaf || width > 1u; leaf = false)
            {
                const uint32_t next = workspaceCount;
                commands.push_back({leaf ? 9u : 8u, resultCount, width, channels, current, inputs, next, 0u, mode});
                width = width / 2u + width % 2u;
                workspaceCount = size(uint64_t(next) + uint64_t(resultCount) * width);
                current = next;
            }
            resultFirst = current;
            input(inputValues, inputCount);
            for (uint32_t i = inputs; i < inputCount; ++i)
                if (!(inputValues[i] >= 0 && inputValues[i] < 32768 && inputValues[i] == std::floor(inputValues[i])))
                    throw std::runtime_error("Invalid NVFP4 route");
        }
        else if (operation == 17u)
        {
            uint32_t hidden = shape[0], middle = shape[1], outputWidth = shape[2];
            uint32_t inputRows = size(uint64_t(rows) * hidden);
            uint32_t matrix = size(uint64_t(middle) * hidden);
            uint32_t gate = inputRows, up = size(uint64_t(gate) + matrix), down = size(uint64_t(up) + matrix);
            inputCount = size(uint64_t(down) + uint64_t(outputWidth) * middle);
            uint32_t intermediate = size(uint64_t(rows) * middle);
            uint32_t gateResult = inputCount, upResult = size(uint64_t(gateResult) + intermediate);
            uint32_t activation = size(uint64_t(upResult) + intermediate), output = size(uint64_t(activation) + intermediate);
            uint32_t outputCount = size(uint64_t(rows) * outputWidth);
            workspaceCount = size(uint64_t(output) + outputCount);
            resultFirst = activation;
            resultCount = size(uint64_t(intermediate) + outputCount);
            commands = {{6u, rows, hidden, middle, 0u, gate, gateResult, 0u},
                        {6u, rows, hidden, middle, 0u, up, upResult, 0u},
                        {7u, rows, middle, 1u, gateResult, upResult, activation, 0u},
                        {6u, rows, middle, outputWidth, activation, down, output, 0u}};
            input(inputValues, inputCount);
        }
        else
        {
            uint32_t dimension = shape[0], history = shape[1], valueWidth = shape[2];
            uint32_t queries = size(uint64_t(rows) * dimension), keys = size(uint64_t(history) * dimension);
            uint32_t values = size(uint64_t(history) * valueWidth);
            uint32_t valueFirst = size(uint64_t(queries) + keys), scale = size(uint64_t(valueFirst) + values);
            input(inputValues, scale);
            inputValues.push_back(float(1.0 / std::sqrt(double(dimension))));
            inputCount = size(uint64_t(scale) + 1u);
            uint32_t scores = inputCount, scoreCount = size(uint64_t(rows) * history);
            uint32_t scratch = size(uint64_t(scores) + scoreCount), weights = size(uint64_t(scratch) + scoreCount);
            uint32_t output = size(uint64_t(weights) + scoreCount), outputCount = size(uint64_t(rows) * valueWidth);
            workspaceCount = size(uint64_t(output) + outputCount);
            resultFirst = weights;
            resultCount = size(uint64_t(scoreCount) + outputCount);
            commands = {{6u, rows, dimension, history, 0u, queries, scores, 0u, scale},
                        {5u, rows, history, 1u, scores, 0u, weights, scratch},
                        {6u, rows, history, valueWidth, weights, valueFirst, output, 0u}};
        }
        if (!std::all_of(inputValues.begin(), inputValues.end(), [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("Geometry arithmetic input must be finite");
        auto setup = Clock::now();
        if (!program) program = std::make_unique<RTFunctionProgram>(e);
        double setupMs = ms(setup);
        auto result = program->run(inputValues, workspaceCount, commands, resultFirst, resultCount);
        std::vector<char> response;
        append(response, std::vector<uint32_t>{0x52474131u, RTArithmeticSpace::exponentialSegments, 1u, resultCount});
        append(response, std::vector<uint64_t>{result.rays, program->space.residentBytes});
        append(response, std::vector<double>{setupMs, result.gpuMs, result.wallMs});
        append(response, result.values);
        return response;
    }

    void serve()
    {
        const uint32_t hello[4]{0x52544741u, 1u, RTArithmeticSpace::exponentialSegments, 10u};
        std::cout.write(reinterpret_cast<const char *>(hello), sizeof(hello));
        std::cout.flush();
        uint32_t operation;
        while (std::cin.read(reinterpret_cast<char *>(&operation), sizeof(operation)))
        {
            if (!operation) break;
            uint32_t rows, mode;
            if (!std::cin.read(reinterpret_cast<char *>(&rows), sizeof(rows)) ||
                !std::cin.read(reinterpret_cast<char *>(&mode), sizeof(mode)))
                throw std::runtime_error("Incomplete geometry arithmetic request");
            auto response = request(operation, rows, mode);
            if (response.size() > 0xffffffffu) throw std::runtime_error("Arithmetic response exceeds protocol size");
            uint32_t header[2]{0u, uint32_t(response.size())};
            std::cout.write(reinterpret_cast<const char *>(header), sizeof(header));
            std::cout.write(response.data(), response.size());
            std::cout.flush();
        }
    }
};
