// jot_vulkan_runtime.hpp -- v0.2.0 Zero-SDK Vulkan 1.3 Compute Driver Runtime (dynamic vulkan-1.dll / libvulkan.so.1)
//
// Zero Vulkan SDK headers or import libraries required: declares the stable Khronos Vulkan 1.0+ Compute C ABI
// and resolves entry points dynamically at run time (LoadLibraryA on Windows, dlopen on Linux).
//
// Zero-Trust Guarantee:
//   `VulkanCompute::dispatch_verified_spirv()` ALWAYS runs the independent Minimal TCB `JOT-SPIRV-CERT/1`
//   (`spirv::verify_spirv_kernel`) on the raw SPIR-V binary words BEFORE passing them to `vkCreateShaderModule`.
//   Uncertified or sabotaged SPIR-V binaries fail closed without ever reaching the GPU driver.
//
// Environment: JOT_VULKAN_DISABLE=1 or CUDA_VISIBLE_DEVICES=-1 disables live GPU probing (safe for CPU-only CI).
#pragma once

#include "jot_spirv_emit.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace jot::vk {

// ---- Stable Khronos Vulkan 1.0+ C ABI (64-bit LLP64 / LP64) --------------------------------------------------
using VkResult = int32_t;
using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;

using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkPipelineCache = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using VkSemaphore = uint64_t;

inline constexpr VkResult VK_SUCCESS = 0;
inline constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x00000002u;
inline constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u;
inline constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7u;
inline constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000080u;
inline constexpr uint32_t VK_SHARING_MODE_EXCLUSIVE = 0u;
inline constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u;
inline constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u;
inline constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1u;
inline constexpr uint32_t VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0u;
inline constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u;
inline constexpr uint32_t VK_COMMAND_POOL_CREATE_TRANSIENT_BIT = 0x00000001u;
inline constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u;
inline constexpr uint32_t VK_API_VERSION_1_3 = (1u << 22) | (3u << 12);

// VkStructureType values (Khronos spec)
inline constexpr uint32_t VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
inline constexpr uint32_t VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
inline constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
inline constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
inline constexpr uint32_t VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
inline constexpr uint32_t VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
inline constexpr uint32_t VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
inline constexpr uint32_t VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
inline constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
inline constexpr uint32_t VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
inline constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
inline constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
inline constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
inline constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
inline constexpr uint32_t VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
inline constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
inline constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
inline constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;

struct VkApplicationInfo {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};
struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t limits_and_sparse[600];  // oversized padding for VkPhysicalDeviceLimits + SparseProperties (actual 524 B)
};
struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};
struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};
struct VkExtent3D {
    uint32_t width, height, depth;
};
struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};
struct VkDeviceQueueCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};
struct VkShaderModuleCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
};
struct VkPipelineLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};
struct VkBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
};
struct VkMemoryAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};
struct VkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptorCount;
};
struct VkDescriptorPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};
struct VkWriteDescriptorSet {
    uint32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};
struct VkSubmitInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const VkSemaphore* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const VkSemaphore* pSignalSemaphores;
};

using PFN_vkVoidFunction = void (*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (*)(VkDevice, const char*);

struct VulkanDeviceInfo {
    std::string name;
    uint32_t api_major = 0, api_minor = 0, api_patch = 0;
    uint32_t vendor_id = 0, device_id = 0;
    uint32_t compute_queue_family = 0;
};

struct VulkanDispatchReport {
    bool ok = false;
    double gpu_ms = 0.0;
    uint64_t invocations = 0;
    std::string error;
};

class VulkanCompute {
public:
    static VulkanCompute& instance() {
        static VulkanCompute v;
        return v;
    }
    VulkanCompute(const VulkanCompute&) = delete;
    VulkanCompute& operator=(const VulkanCompute&) = delete;

    bool available() const noexcept { return available_ && !env_disables_gpu(); }
    const std::string& status() const noexcept { return status_; }
    const VulkanDeviceInfo& device_info() const noexcept { return info_; }

    // Zero-trust SPIR-V 1.3 dispatch on real Vulkan hardware:
    //   1. Independently certifies `words` with JOT-SPIRV-CERT/1 BEFORE vkCreateShaderModule.
    //   2. Uploads storage buffers, binds descriptor set, pushes PushConstants, dispatches `grid`, reads back.
    VulkanDispatchReport dispatch_verified_spirv(std::span<const uint32_t> words, std::array<uint32_t, 3> grid,
                                                 std::vector<std::vector<uint32_t>>& buffers,
                                                 std::span<const uint32_t> push_constants = {}) const {
        VulkanDispatchReport R;
        if (!available_) { R.error = "vulkan.unavailable: " + status_; return R; }

        // Gate 1: Zero-Trust Minimal TCB (JOT-SPIRV-CERT/1)
        spirv::SpirvPolicy pol;
        pol.unit = "vulkan_live";
        const spirv::SpirvCertificate cert = spirv::verify_spirv_kernel(words, pol);
        if (!cert.verified) {
            R.error = "vulkan.cert_denied: " + (cert.diagnostics.empty() ? std::string("invalid SPIR-V") : cert.diagnostics[0].message);
            return R;
        }
        if (buffers.size() != cert.binding_count) {
            R.error = std::format("vulkan.binding_mismatch: got {} buffers, SPIR-V declares {}", buffers.size(), cert.binding_count);
            return R;
        }
        if (push_constants.size() < cert.push_constant_count) {
            R.error = std::format("vulkan.push_const_short: got {}, SPIR-V declares {}", push_constants.size(), cert.push_constant_count);
            return R;
        }

        // Create VkShaderModule
        VkShaderModule shader = 0;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, words.size() * 4, words.data()};
        if (VkResult rc = api_.vkCreateShaderModule(dev_, &smi, nullptr, &shader); rc != VK_SUCCESS) {
            R.error = std::format("vkCreateShaderModule failed ({})", rc);
            return R;
        }

        // RAII cleanup bundle
        VkDescriptorSetLayout dsl = 0;
        VkPipelineLayout pl = 0;
        VkPipeline pipe = 0;
        VkDescriptorPool dpool = 0;
        std::vector<VkBuffer> vk_bufs(buffers.size(), 0);
        std::vector<VkDeviceMemory> vk_mems(buffers.size(), 0);
        struct Cleanup {
            const Api& a;
            VkDevice d;
            VkShaderModule& sm;
            VkDescriptorSetLayout& dsl;
            VkPipelineLayout& pl;
            VkPipeline& pipe;
            VkDescriptorPool& dp;
            std::vector<VkBuffer>& bs;
            std::vector<VkDeviceMemory>& ms;
            ~Cleanup() {
                if (pipe) a.vkDestroyPipeline(d, pipe, nullptr);
                if (pl) a.vkDestroyPipelineLayout(d, pl, nullptr);
                if (dp) a.vkDestroyDescriptorPool(d, dp, nullptr);
                if (dsl) a.vkDestroyDescriptorSetLayout(d, dsl, nullptr);
                for (size_t i = 0; i < bs.size(); ++i) {
                    if (bs[i]) a.vkDestroyBuffer(d, bs[i], nullptr);
                    if (ms[i]) a.vkFreeMemory(d, ms[i], nullptr);
                }
                if (sm) a.vkDestroyShaderModule(d, sm, nullptr);
            }
        } clean{api_, dev_, shader, dsl, pl, pipe, dpool, vk_bufs, vk_mems};

        // Allocate host-visible coherent storage buffers
        for (size_t i = 0; i < buffers.size(); ++i) {
            const VkDeviceSize sz = std::max<VkDeviceSize>(4u, buffers[i].size() * 4u);
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (VkResult rc = api_.vkCreateBuffer(dev_, &bci, nullptr, &vk_bufs[i]); rc != VK_SUCCESS) {
                R.error = std::format("vkCreateBuffer({}) failed ({})", i, rc);
                return R;
            }
            VkMemoryRequirements req{};
            api_.vkGetBufferMemoryRequirements(dev_, vk_bufs[i], &req);
            const auto mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (!mem_idx) { R.error = "vulkan.no_host_visible_memory"; return R; }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, *mem_idx};
            if (VkResult rc = api_.vkAllocateMemory(dev_, &mai, nullptr, &vk_mems[i]); rc != VK_SUCCESS) {
                R.error = std::format("vkAllocateMemory({}) failed ({})", i, rc);
                return R;
            }
            if (VkResult rc = api_.vkBindBufferMemory(dev_, vk_bufs[i], vk_mems[i], 0); rc != VK_SUCCESS) {
                R.error = std::format("vkBindBufferMemory({}) failed ({})", i, rc);
                return R;
            }
            if (!buffers[i].empty()) {
                void* mapped = nullptr;
                if (VkResult rc = api_.vkMapMemory(dev_, vk_mems[i], 0, sz, 0, &mapped); rc != VK_SUCCESS) {
                    R.error = std::format("vkMapMemory({}) failed ({})", i, rc);
                    return R;
                }
                std::memcpy(mapped, buffers[i].data(), buffers[i].size() * 4u);
                api_.vkUnmapMemory(dev_, vk_mems[i]);
            }
        }

        // DescriptorSetLayout & PipelineLayout
        std::vector<VkDescriptorSetLayoutBinding> dslb;
        dslb.reserve(buffers.size());
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            dslb.push_back(VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, uint32_t(dslb.size()), dslb.data()};
        if (VkResult rc = api_.vkCreateDescriptorSetLayout(dev_, &dslci, nullptr, &dsl); rc != VK_SUCCESS) {
            R.error = std::format("vkCreateDescriptorSetLayout failed ({})", rc);
            return R;
        }
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(cert.push_constant_count * 4u)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl,
                                        cert.push_constant_count > 0 ? 1u : 0u, cert.push_constant_count > 0 ? &pcr : nullptr};
        if (VkResult rc = api_.vkCreatePipelineLayout(dev_, &plci, nullptr, &pl); rc != VK_SUCCESS) {
            R.error = std::format("vkCreatePipelineLayout failed ({})", rc);
            return R;
        }

        // Create Compute Pipeline (this invokes the real GPU driver's SPIR-V -> native ISA compiler!)
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                                              shader, cert.entry.c_str(), nullptr};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage, pl, 0, -1};
        if (VkResult rc = api_.vkCreateComputePipelines(dev_, 0, 1, &cpci, nullptr, &pipe); rc != VK_SUCCESS) {
            R.error = std::format("vkCreateComputePipelines failed ({})", rc);
            return R;
        }

        // DescriptorPool & DescriptorSet
        VkDescriptorSet dset = 0;
        if (!buffers.empty()) {
            VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(buffers.size())};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
            if (VkResult rc = api_.vkCreateDescriptorPool(dev_, &dpci, nullptr, &dpool); rc != VK_SUCCESS) {
                R.error = std::format("vkCreateDescriptorPool failed ({})", rc);
                return R;
            }
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
            if (VkResult rc = api_.vkAllocateDescriptorSets(dev_, &dsai, &dset); rc != VK_SUCCESS) {
                R.error = std::format("vkAllocateDescriptorSets failed ({})", rc);
                return R;
            }
            std::vector<VkDescriptorBufferInfo> dbis(buffers.size());
            std::vector<VkWriteDescriptorSet> writes(buffers.size());
            for (size_t i = 0; i < buffers.size(); ++i) {
                dbis[i] = VkDescriptorBufferInfo{vk_bufs[i], 0, std::max<VkDeviceSize>(4u, buffers[i].size() * 4u)};
                writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, uint32_t(i), 0, 1,
                                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
            }
            api_.vkUpdateDescriptorSets(dev_, uint32_t(writes.size()), writes.data(), 0, nullptr);
        }

        // Record & submit one-shot command buffer
        VkCommandBuffer cmd = nullptr;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (VkResult rc = api_.vkAllocateCommandBuffers(dev_, &cbai, &cmd); rc != VK_SUCCESS) {
            R.error = std::format("vkAllocateCommandBuffers failed ({})", rc);
            return R;
        }
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        api_.vkBeginCommandBuffer(cmd, &cbbi);
        api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        if (dset) api_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        if (cert.push_constant_count > 0) {
            api_.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(cert.push_constant_count * 4u), push_constants.data());
        }
        api_.vkCmdDispatch(cmd, grid[0], grid[1], grid[2]);
        api_.vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        const auto t0 = std::chrono::steady_clock::now();
        if (VkResult rc = api_.vkQueueSubmit(queue_, 1, &si, 0); rc != VK_SUCCESS) {
            R.error = std::format("vkQueueSubmit failed ({})", rc);
            api_.vkFreeCommandBuffers(dev_, cpool_, 1, &cmd);
            return R;
        }
        api_.vkQueueWaitIdle(queue_);
        const auto t1 = std::chrono::steady_clock::now();
        api_.vkFreeCommandBuffers(dev_, cpool_, 1, &cmd);

        // Read back storage buffers
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (buffers[i].empty()) continue;
            void* mapped = nullptr;
            if (VkResult rc = api_.vkMapMemory(dev_, vk_mems[i], 0, buffers[i].size() * 4u, 0, &mapped); rc != VK_SUCCESS) {
                R.error = std::format("vkMapMemory readback({}) failed ({})", i, rc);
                return R;
            }
            std::memcpy(buffers[i].data(), mapped, buffers[i].size() * 4u);
            api_.vkUnmapMemory(dev_, vk_mems[i]);
        }

        R.ok = true;
        R.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        R.invocations = uint64_t(grid[0]) * grid[1] * grid[2] * cert.local_size[0] * cert.local_size[1] * cert.local_size[2];
        return R;
    }

private:
    struct Api {
        PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
        VkResult (*vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
        void (*vkDestroyInstance)(VkInstance, const void*) = nullptr;
        VkResult (*vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
        void (*vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
        void (*vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
        void (*vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
        VkResult (*vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
        PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
        void (*vkDestroyDevice)(VkDevice, const void*) = nullptr;
        void (*vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
        VkResult (*vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
        void (*vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
        VkResult (*vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
        void (*vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
        VkResult (*vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
        void (*vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
        VkResult (*vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
        void (*vkDestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
        VkResult (*vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
        void (*vkDestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
        void (*vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
        VkResult (*vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
        void (*vkFreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
        VkResult (*vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
        VkResult (*vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
        void (*vkUnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
        VkResult (*vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
        void (*vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
        VkResult (*vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
        void (*vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
        VkResult (*vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
        void (*vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
        VkResult (*vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
        void (*vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) = nullptr;
        VkResult (*vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
        VkResult (*vkEndCommandBuffer)(VkCommandBuffer) = nullptr;
        void (*vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
        void (*vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
        void (*vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
        void (*vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
        VkResult (*vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
        VkResult (*vkQueueWaitIdle)(VkQueue) = nullptr;
    };

    Api api_{};
    void* lib_ = nullptr;
    VkInstance inst_ = nullptr;
    VkPhysicalDevice phys_ = nullptr;
    VkDevice dev_ = nullptr;
    VkQueue queue_ = nullptr;
    VkCommandPool cpool_ = 0;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VulkanDeviceInfo info_{};
    bool available_ = false;
    std::string status_ = "not initialized";

    static bool env_disables_gpu() {
        auto is_off = [](const char* name, const char* bad_val) {
#if defined(_WIN32)
            char buf[32]{};
            DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
            return n > 0 && std::string_view(buf, n) == bad_val;
#else
            const char* v = std::getenv(name);
            return v && std::string_view(v) == bad_val;
#endif
        };
        return is_off("JOT_VULKAN_DISABLE", "1") || is_off("CUDA_VISIBLE_DEVICES", "-1");
    }

    std::optional<uint32_t> find_memory_type(uint32_t type_bits, VkFlags props) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount && i < 32u; ++i) {
            if ((type_bits & (1u << i)) != 0 && (mem_props_.memoryTypes[i].propertyFlags & props) == props) return i;
        }
        return std::nullopt;
    }

    VulkanCompute() { init(); }
    ~VulkanCompute() {
        if (dev_) {
            if (cpool_ && api_.vkDestroyCommandPool) api_.vkDestroyCommandPool(dev_, cpool_, nullptr);
            if (api_.vkDestroyDevice) api_.vkDestroyDevice(dev_, nullptr);
        }
        if (inst_ && api_.vkDestroyInstance) api_.vkDestroyInstance(inst_, nullptr);
    }

    void init() {
        if (env_disables_gpu()) { status_ = "disabled by environment"; return; }
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("vulkan-1.dll");
        if (!h) { status_ = "vulkan-1.dll not found"; return; }
        lib_ = reinterpret_cast<void*>(h);
        api_.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(h, "vkGetInstanceProcAddr"));
#else
        void* h = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) { status_ = "libvulkan.so.1 not found"; return; }
        lib_ = h;
        api_.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vkGetInstanceProcAddr"));
#endif
        if (!api_.vkGetInstanceProcAddr) { status_ = "vkGetInstanceProcAddr missing"; return; }
        auto load_i = [&](auto& fn, VkInstance inst, const char* name) {
            const PFN_vkVoidFunction raw = api_.vkGetInstanceProcAddr(inst, name);
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(reinterpret_cast<uintptr_t>(raw));
            return fn != nullptr;
        };
        if (!load_i(api_.vkCreateInstance, nullptr, "vkCreateInstance")) { status_ = "vkCreateInstance missing"; return; }

        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "jot", 1, "jot", 1, VK_API_VERSION_1_3};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        if (VkResult rc = api_.vkCreateInstance(&ici, nullptr, &inst_); rc != VK_SUCCESS) {
            status_ = std::format("vkCreateInstance failed ({})", rc);
            return;
        }
        if (!load_i(api_.vkDestroyInstance, inst_, "vkDestroyInstance") ||
            !load_i(api_.vkEnumeratePhysicalDevices, inst_, "vkEnumeratePhysicalDevices") ||
            !load_i(api_.vkGetPhysicalDeviceProperties, inst_, "vkGetPhysicalDeviceProperties") ||
            !load_i(api_.vkGetPhysicalDeviceMemoryProperties, inst_, "vkGetPhysicalDeviceMemoryProperties") ||
            !load_i(api_.vkGetPhysicalDeviceQueueFamilyProperties, inst_, "vkGetPhysicalDeviceQueueFamilyProperties") ||
            !load_i(api_.vkCreateDevice, inst_, "vkCreateDevice") ||
            !load_i(api_.vkGetDeviceProcAddr, inst_, "vkGetDeviceProcAddr")) {
            status_ = "instance proc resolution failed";
            return;
        }

        uint32_t ndev = 0;
        if (api_.vkEnumeratePhysicalDevices(inst_, &ndev, nullptr) != VK_SUCCESS || ndev == 0) {
            status_ = "no Vulkan physical devices";
            return;
        }
        std::vector<VkPhysicalDevice> devs(ndev);
        api_.vkEnumeratePhysicalDevices(inst_, &ndev, devs.data());

        // Prefer discrete GPU (deviceType == 2), else first compute-capable GPU
        uint32_t best_qf = UINT32_MAX;
        for (VkPhysicalDevice pd : devs) {
            VkPhysicalDeviceProperties props{};
            api_.vkGetPhysicalDeviceProperties(pd, &props);
            uint32_t nqf = 0;
            api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(nqf);
            api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
            uint32_t qf = UINT32_MAX;
            for (uint32_t i = 0; i < nqf; ++i) {
                if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) { qf = i; break; }
            }
            if (qf == UINT32_MAX) continue;
            if (!phys_ || props.deviceType == 2u) {
                phys_ = pd;
                best_qf = qf;
                info_.name = props.deviceName;
                info_.api_major = (props.apiVersion >> 22) & 0x7Fu;
                info_.api_minor = (props.apiVersion >> 12) & 0x3FFu;
                info_.api_patch = props.apiVersion & 0xFFFu;
                info_.vendor_id = props.vendorID;
                info_.device_id = props.deviceID;
                info_.compute_queue_family = qf;
                if (props.deviceType == 2u) break;
            }
        }
        if (!phys_ || best_qf == UINT32_MAX) { status_ = "no Vulkan compute queue"; return; }
        api_.vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, best_qf, 1, &prio};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
        if (VkResult rc = api_.vkCreateDevice(phys_, &dci, nullptr, &dev_); rc != VK_SUCCESS) {
            status_ = std::format("vkCreateDevice failed ({})", rc);
            return;
        }
        auto load_d = [&](auto& fn, const char* name) {
            const PFN_vkVoidFunction raw = api_.vkGetDeviceProcAddr(dev_, name);
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(reinterpret_cast<uintptr_t>(raw));
            return fn != nullptr;
        };
        const bool ok =
            load_d(api_.vkDestroyDevice, "vkDestroyDevice") &&
            load_d(api_.vkGetDeviceQueue, "vkGetDeviceQueue") &&
            load_d(api_.vkCreateShaderModule, "vkCreateShaderModule") &&
            load_d(api_.vkDestroyShaderModule, "vkDestroyShaderModule") &&
            load_d(api_.vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout") &&
            load_d(api_.vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout") &&
            load_d(api_.vkCreatePipelineLayout, "vkCreatePipelineLayout") &&
            load_d(api_.vkDestroyPipelineLayout, "vkDestroyPipelineLayout") &&
            load_d(api_.vkCreateComputePipelines, "vkCreateComputePipelines") &&
            load_d(api_.vkDestroyPipeline, "vkDestroyPipeline") &&
            load_d(api_.vkCreateBuffer, "vkCreateBuffer") &&
            load_d(api_.vkDestroyBuffer, "vkDestroyBuffer") &&
            load_d(api_.vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") &&
            load_d(api_.vkAllocateMemory, "vkAllocateMemory") &&
            load_d(api_.vkFreeMemory, "vkFreeMemory") &&
            load_d(api_.vkBindBufferMemory, "vkBindBufferMemory") &&
            load_d(api_.vkMapMemory, "vkMapMemory") &&
            load_d(api_.vkUnmapMemory, "vkUnmapMemory") &&
            load_d(api_.vkCreateDescriptorPool, "vkCreateDescriptorPool") &&
            load_d(api_.vkDestroyDescriptorPool, "vkDestroyDescriptorPool") &&
            load_d(api_.vkAllocateDescriptorSets, "vkAllocateDescriptorSets") &&
            load_d(api_.vkUpdateDescriptorSets, "vkUpdateDescriptorSets") &&
            load_d(api_.vkCreateCommandPool, "vkCreateCommandPool") &&
            load_d(api_.vkDestroyCommandPool, "vkDestroyCommandPool") &&
            load_d(api_.vkAllocateCommandBuffers, "vkAllocateCommandBuffers") &&
            load_d(api_.vkFreeCommandBuffers, "vkFreeCommandBuffers") &&
            load_d(api_.vkBeginCommandBuffer, "vkBeginCommandBuffer") &&
            load_d(api_.vkEndCommandBuffer, "vkEndCommandBuffer") &&
            load_d(api_.vkCmdBindPipeline, "vkCmdBindPipeline") &&
            load_d(api_.vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets") &&
            load_d(api_.vkCmdPushConstants, "vkCmdPushConstants") &&
            load_d(api_.vkCmdDispatch, "vkCmdDispatch") &&
            load_d(api_.vkQueueSubmit, "vkQueueSubmit") &&
            load_d(api_.vkQueueWaitIdle, "vkQueueWaitIdle");
        if (!ok) { status_ = "device proc resolution failed"; return; }

        api_.vkGetDeviceQueue(dev_, best_qf, 0, &queue_);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, best_qf};
        if (VkResult rc = api_.vkCreateCommandPool(dev_, &cpci, nullptr, &cpool_); rc != VK_SUCCESS) {
            status_ = std::format("vkCreateCommandPool failed ({})", rc);
            return;
        }
        available_ = true;
        status_ = "ok";
    }
};

}  // namespace jot::vk
