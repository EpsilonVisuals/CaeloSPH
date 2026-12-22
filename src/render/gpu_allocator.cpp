#include "render/gpu_allocator.hpp"
#include <algorithm>

namespace caelosph {
namespace {
constexpr VkDeviceSize kDedicatedThreshold = 8ull * 1024 * 1024;
constexpr VkDeviceSize kDefaultBlockSize   = 16ull * 1024 * 1024;
constexpr VkDeviceSize kSmallHeapBlockSize = 4ull * 1024 * 1024;
constexpr VkDeviceSize kSmallHeapLimit     = 512ull * 1024 * 1024;

VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment) {
    if (alignment <= 1) return value;
    return (value + alignment - 1) & ~(alignment - 1);
}
VkDeviceSize align_down(VkDeviceSize value, VkDeviceSize alignment) {
    if (alignment <= 1) return value;
    return value & ~(alignment - 1);
}
} // namespace

void GpuAllocator::initialize(VkPhysicalDevice physical, VkDevice device) {
    std::lock_guard lock(mutex_);
    physical_ = physical;
    device_ = device;
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory_properties_);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_, &props);
    non_coherent_atom_size_ = std::max<VkDeviceSize>(1, props.limits.nonCoherentAtomSize);
}

void GpuAllocator::shutdown() {
    std::lock_guard lock(mutex_);
    if (!device_) return;
    for (auto& [key, blocks] : pools_) {
        for (auto& block : blocks) destroy_block(block);
    }
    pools_.clear();
    device_ = VK_NULL_HANDLE;
    physical_ = VK_NULL_HANDLE;
}

std::uint32_t GpuAllocator::find_memory_type(std::uint32_t type_bits,
                                             VkMemoryPropertyFlags required,
                                             VkMemoryPropertyFlags excluded) const {
    for (std::uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
        const auto flags = memory_properties_.memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) && (flags & required) == required && (flags & excluded) == 0)
            return i;
    }
    return memory_properties_.memoryTypeCount;
}

VkDeviceSize GpuAllocator::pool_block_size(std::uint32_t memory_type) const {
    const auto heap_index = memory_properties_.memoryTypes[memory_type].heapIndex;
    const auto heap_size = memory_properties_.memoryHeaps[heap_index].size;
    if (heap_size > 0 && heap_size <= kSmallHeapLimit) return kSmallHeapBlockSize;
    return kDefaultBlockSize;
}

void GpuAllocator::destroy_block(Block& block) {
    if (!block.memory) return;
    if (block.mapped) {
        vkUnmapMemory(device_, block.memory);
        block.mapped = nullptr;
    }
    vkFreeMemory(device_, block.memory, nullptr);
    block.memory = VK_NULL_HANDLE;
    if (block.device_local) stats_.vk_device_bytes -= block.size;
    else stats_.vk_host_bytes -= block.size;
    --stats_.vk_allocations;
}

VkResult GpuAllocator::allocate(const VkMemoryRequirements& requirements,
                                std::uint32_t memory_type,
                                bool is_image,
                                bool map_host,
                                GpuAllocation& out) {
    out = {};
    if (!device_ || memory_type >= memory_properties_.memoryTypeCount || requirements.size == 0)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;

    const auto flags = memory_properties_.memoryTypes[memory_type].propertyFlags;
    const bool device_local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    const bool host_visible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool host_coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    const bool want_map = map_host && host_visible;

    std::lock_guard lock(mutex_);
    const VkDeviceSize block_cap = pool_block_size(memory_type);
    const bool use_dedicated = requirements.size > kDedicatedThreshold || requirements.size > block_cap / 2;

    if (use_dedicated) {
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        info.allocationSize = requirements.size;
        info.memoryTypeIndex = memory_type;
        VkDeviceMemory memory{};
        const VkResult res = vkAllocateMemory(device_, &info, nullptr, &memory);
        if (res != VK_SUCCESS) return res;
        void* mapped = nullptr;
        if (want_map) {
            const VkResult mres = vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
            if (mres != VK_SUCCESS) {
                vkFreeMemory(device_, memory, nullptr);
                return mres;
            }
        }
        out.memory = memory;
        out.offset = 0;
        out.size = requirements.size;
        out.mapped = mapped;
        out.memory_type = memory_type;
        out.dedicated = true;
        out.is_image = is_image;
        out.device_local = device_local;
        out.host_visible = host_visible;
        out.host_coherent = host_coherent;
        if (device_local) {
            stats_.live_device_bytes += requirements.size;
            stats_.vk_device_bytes += requirements.size;
        } else {
            stats_.live_host_bytes += requirements.size;
            stats_.vk_host_bytes += requirements.size;
        }
        ++stats_.live_allocations;
        ++stats_.vk_allocations;
        return VK_SUCCESS;
    }

    const PoolKey key{memory_type, is_image, want_map};
    auto& blocks = pools_[key];
    const VkDeviceSize align = std::max<VkDeviceSize>(1, requirements.alignment);

    auto try_fit = [&](Block& block) -> bool {
        for (std::size_t i = 0; i < block.free_ranges.size(); ++i) {
            const auto range = block.free_ranges[i];
            const VkDeviceSize aligned = align_up(range.offset, align);
            const VkDeviceSize end = aligned + requirements.size;
            if (end <= range.offset + range.size) {
                const VkDeviceSize range_end = range.offset + range.size;
                const VkDeviceSize lead = aligned - range.offset;
                const VkDeviceSize trail = range_end - end;
                if (lead > 0 && trail > 0) {
                    block.free_ranges[i] = {range.offset, lead};
                    block.free_ranges.insert(block.free_ranges.begin() + static_cast<std::ptrdiff_t>(i + 1), {end, trail});
                } else if (lead > 0) {
                    block.free_ranges[i] = {range.offset, lead};
                } else if (trail > 0) {
                    block.free_ranges[i] = {end, trail};
                } else {
                    block.free_ranges.erase(block.free_ranges.begin() + static_cast<std::ptrdiff_t>(i));
                }
                block.used += requirements.size;
                out.memory = block.memory;
                out.offset = aligned;
                out.size = requirements.size;
                out.mapped = block.mapped ? static_cast<unsigned char*>(block.mapped) + aligned : nullptr;
                out.memory_type = memory_type;
                out.block_id = block.id;
                out.dedicated = false;
                out.is_image = is_image;
                out.device_local = device_local;
                out.host_visible = host_visible;
                out.host_coherent = host_coherent;
                if (device_local) stats_.live_device_bytes += requirements.size;
                else stats_.live_host_bytes += requirements.size;
                ++stats_.live_allocations;
                return true;
            }
        }
        return false;
    };

    for (auto& block : blocks) {
        if (try_fit(block)) return VK_SUCCESS;
    }

    VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    info.allocationSize = block_cap;
    info.memoryTypeIndex = memory_type;
    VkDeviceMemory memory{};
    const VkResult res = vkAllocateMemory(device_, &info, nullptr, &memory);
    if (res != VK_SUCCESS) return res;
    void* mapped = nullptr;
    if (want_map) {
        const VkResult mres = vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        if (mres != VK_SUCCESS) {
            vkFreeMemory(device_, memory, nullptr);
            return mres;
        }
    }
    Block fresh{};
    fresh.id = next_block_id_++;
    fresh.memory = memory;
    fresh.size = block_cap;
    fresh.mapped = mapped;
    fresh.device_local = device_local;
    fresh.free_ranges.push_back({0, block_cap});
    if (device_local) stats_.vk_device_bytes += block_cap;
    else stats_.vk_host_bytes += block_cap;
    ++stats_.vk_allocations;
    blocks.push_back(std::move(fresh));
    if (!try_fit(blocks.back())) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return VK_SUCCESS;
}

void GpuAllocator::free(GpuAllocation& allocation) {
    if (!allocation.memory) {
        allocation = {};
        return;
    }
    std::lock_guard lock(mutex_);
    if (!device_) {
        allocation = {};
        return;
    }
    if (allocation.device_local) stats_.live_device_bytes -= allocation.size;
    else stats_.live_host_bytes -= allocation.size;
    --stats_.live_allocations;

    if (allocation.dedicated) {
        if (allocation.mapped) vkUnmapMemory(device_, allocation.memory);
        vkFreeMemory(device_, allocation.memory, nullptr);
        if (allocation.device_local) stats_.vk_device_bytes -= allocation.size;
        else stats_.vk_host_bytes -= allocation.size;
        --stats_.vk_allocations;
        allocation = {};
        return;
    }

    const PoolKey key{allocation.memory_type, allocation.is_image, allocation.mapped != nullptr};
    auto pool_it = pools_.find(key);
    if (pool_it != pools_.end()) {
        auto& blocks = pool_it->second;
        for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
            auto& block = blocks[bi];
            if (block.id != allocation.block_id) continue;
            block.used -= allocation.size;
            Range released{allocation.offset, allocation.size};
            auto pos = std::lower_bound(block.free_ranges.begin(), block.free_ranges.end(), released.offset,
                [](const Range& r, VkDeviceSize off) { return r.offset < off; });
            pos = block.free_ranges.insert(pos, released);
            if (pos + 1 != block.free_ranges.end() && pos->offset + pos->size == (pos + 1)->offset) {
                pos->size += (pos + 1)->size;
                block.free_ranges.erase(pos + 1);
            }
            if (pos != block.free_ranges.begin()) {
                auto prev = pos - 1;
                if (prev->offset + prev->size == pos->offset) {
                    prev->size += pos->size;
                    block.free_ranges.erase(pos);
                }
            }
            if (block.used == 0 && blocks.size() > 1) {
                destroy_block(block);
                blocks.erase(blocks.begin() + static_cast<std::ptrdiff_t>(bi));
            }
            break;
        }
    }
    allocation = {};
}

void GpuAllocator::trim() {
    std::lock_guard lock(mutex_);
    if (!device_) return;
    for (auto& [key, blocks] : pools_) {
        for (auto it = blocks.begin(); it != blocks.end();) {
            if (it->used == 0) {
                destroy_block(*it);
                it = blocks.erase(it);
            } else {
                ++it;
            }
        }
    }
}

VkResult GpuAllocator::flush(const GpuAllocation& allocation) const {
    if (!device_ || !allocation.memory || !allocation.host_visible || allocation.host_coherent)
        return VK_SUCCESS;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = allocation.memory;
    const VkDeviceSize start = align_down(allocation.offset, non_coherent_atom_size_);
    const VkDeviceSize end = align_up(allocation.offset + allocation.size, non_coherent_atom_size_);
    range.offset = start;
    range.size = allocation.dedicated ? VK_WHOLE_SIZE : (end - start);
    return vkFlushMappedMemoryRanges(device_, 1, &range);
}

VkResult GpuAllocator::invalidate(const GpuAllocation& allocation) const {
    if (!device_ || !allocation.memory || !allocation.host_visible || allocation.host_coherent)
        return VK_SUCCESS;
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = allocation.memory;
    const VkDeviceSize start = align_down(allocation.offset, non_coherent_atom_size_);
    const VkDeviceSize end = align_up(allocation.offset + allocation.size, non_coherent_atom_size_);
    range.offset = start;
    range.size = allocation.dedicated ? VK_WHOLE_SIZE : (end - start);
    return vkInvalidateMappedMemoryRanges(device_, 1, &range);
}

GpuAllocatorStats GpuAllocator::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

} // namespace caelosph
