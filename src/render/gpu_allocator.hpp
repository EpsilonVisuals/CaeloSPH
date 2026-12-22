#pragma once
#include <volk.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace caelosph {

struct GpuAllocation {
    VkDeviceMemory memory{};
    VkDeviceSize offset{};
    VkDeviceSize size{};
    void* mapped{};
    std::uint32_t memory_type{};
    std::uint32_t block_id{};
    bool dedicated{};
    bool is_image{};
    bool device_local{};
    bool host_visible{};
    bool host_coherent{};

    explicit operator bool() const { return memory != VK_NULL_HANDLE; }
};

struct GpuAllocatorStats {
    std::uint64_t live_device_bytes{};
    std::uint64_t live_host_bytes{};
    std::uint64_t vk_device_bytes{};
    std::uint64_t vk_host_bytes{};
    std::uint64_t live_allocations{};
    std::uint64_t vk_allocations{};
    std::uint64_t live_bytes() const { return live_device_bytes + live_host_bytes; }
    std::uint64_t vk_bytes() const { return vk_device_bytes + vk_host_bytes; }
};

// Block-based Vulkan memory sub-allocator ported from Caelovista.
class GpuAllocator {
public:
    GpuAllocator() = default;
    ~GpuAllocator() { shutdown(); }
    GpuAllocator(const GpuAllocator&) = delete;
    GpuAllocator& operator=(const GpuAllocator&) = delete;

    void initialize(VkPhysicalDevice physical, VkDevice device);
    void shutdown();

    VkResult allocate(const VkMemoryRequirements& requirements,
                      std::uint32_t memory_type,
                      bool is_image,
                      bool map_host,
                      GpuAllocation& out);

    std::uint32_t find_memory_type(std::uint32_t type_bits,
                                   VkMemoryPropertyFlags required,
                                   VkMemoryPropertyFlags excluded = 0) const;
    std::uint32_t memory_type_count() const { return memory_properties_.memoryTypeCount; }
    VkMemoryPropertyFlags memory_type_flags(std::uint32_t type) const {
        return type < memory_properties_.memoryTypeCount ? memory_properties_.memoryTypes[type].propertyFlags : 0;
    }

    void free(GpuAllocation& allocation);
    void trim();
    VkResult flush(const GpuAllocation& allocation) const;
    VkResult invalidate(const GpuAllocation& allocation) const;
    GpuAllocatorStats stats() const;

private:
    struct Range {
        VkDeviceSize offset{};
        VkDeviceSize size{};
    };
    struct Block {
        std::uint32_t id{};
        VkDeviceMemory memory{};
        VkDeviceSize size{};
        VkDeviceSize used{};
        void* mapped{};
        bool device_local{};
        std::vector<Range> free_ranges;
    };
    struct PoolKey {
        std::uint32_t memory_type{};
        bool is_image{};
        bool mapped{};
        bool operator<(const PoolKey& o) const {
            if (memory_type != o.memory_type) return memory_type < o.memory_type;
            if (is_image != o.is_image) return is_image < o.is_image;
            return mapped < o.mapped;
        }
    };

    VkDeviceSize pool_block_size(std::uint32_t memory_type) const;
    void destroy_block(Block& block);

    VkPhysicalDevice physical_{};
    VkDevice device_{};
    VkPhysicalDeviceMemoryProperties memory_properties_{};
    VkDeviceSize non_coherent_atom_size_{1};
    mutable std::mutex mutex_;
    std::map<PoolKey, std::vector<Block>> pools_;
    std::uint32_t next_block_id_{1};
    GpuAllocatorStats stats_{};
};

} // namespace caelosph
