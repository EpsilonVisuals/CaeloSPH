#include "render/descriptor_pools.hpp"
#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace caelosph::descriptor_pools {
namespace {
using Counts = std::map<VkDescriptorType, std::uint64_t>;
struct Block {
    VkDescriptorPool handle{};
    Counts used;
    unsigned sets{};
    Counts peak;
    unsigned peak_sets{};
};
struct Pool {
    Counts capacity;
    std::vector<VkDescriptorPoolSize> sizes;
    std::vector<Block> blocks;
    VkDescriptorPoolCreateFlags flags{};
    unsigned max_sets{}, limit{1};
    std::string owner, hardware;
    std::optional<VkAllocationCallbacks> callbacks;
    std::set<VkDescriptorSet> live;
};
struct Set {
    VkDescriptorPool root{};
    unsigned block{};
    Counts counts;
};
struct Device {
    std::map<VkDescriptorSetLayout, Counts> layouts;
    std::map<VkDescriptorPool, Pool> pools;
    std::map<VkDescriptorSet, Set> sets;
    std::string hardware;
};
std::map<VkDevice, Device> devices;
std::mutex mutex;

std::string where(std::source_location loc) {
    return std::string(loc.file_name()) + ':' + std::to_string(loc.line());
}
const char* type_name(VkDescriptorType type) {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return "combined_image_sampler";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return "storage_buffer";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return "uniform_buffer";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return "uniform_buffer_dynamic";
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return "storage_image";
    default: return "descriptor_type";
    }
}
std::string reason(VkResult result) {
    const char* name =
        result == VK_ERROR_OUT_OF_POOL_MEMORY ? "VK_ERROR_OUT_OF_POOL_MEMORY" :
        result == VK_ERROR_FRAGMENTED_POOL ? "VK_ERROR_FRAGMENTED_POOL" :
        result == VK_ERROR_OUT_OF_DEVICE_MEMORY ? "VK_ERROR_OUT_OF_DEVICE_MEMORY" :
        result == VK_ERROR_OUT_OF_HOST_MEMORY ? "VK_ERROR_OUT_OF_HOST_MEMORY" : "VkResult";
    return std::string(name) + " (" + std::to_string(result) + ')';
}
[[noreturn]] void error(const char* api, VkResult result, std::source_location loc) {
    throw std::runtime_error(std::string(api) + ": " + reason(result) + " at " + where(loc));
}
std::string status(const Pool& p, const Counts& request, unsigned sets, std::source_location loc) {
    std::ostringstream out;
    out << "vkAllocateDescriptorSets at " << where(loc) << "; pool created at " << p.owner
        << "; blocks=" << p.blocks.size() << '/' << p.limit << "; requested_sets=" << sets
        << "; maxSets/block=" << p.max_sets;
    for (std::size_t i = 0; i < p.blocks.size(); ++i) {
        const auto& b = p.blocks[i];
        out << "; block[" << i << "].live_sets=" << b.sets;
        for (const auto& [type, n] : request) {
            const auto used = b.used.find(type);
            const auto cap = p.capacity.find(type);
            out << ' ' << type_name(type) << '(' << int(type) << ") requested=" << n
                << " live=" << (used == b.used.end() ? 0 : used->second)
                << " capacity=" << (cap == p.capacity.end() ? 0 : cap->second);
        }
    }
    return out.str() + p.hardware;
}
bool fits(const Pool& p, const Block& b, const Counts& wanted, unsigned sets) {
    if (std::uint64_t(b.sets) + sets > p.max_sets) return false;
    for (const auto& [type, count] : wanted) {
        const auto cap = p.capacity.find(type);
        const auto used = b.used.find(type);
        if (cap == p.capacity.end() || count + (used == b.used.end() ? 0 : used->second) > cap->second)
            return false;
    }
    return true;
}
} // namespace

void register_device(VkDevice device, VkPhysicalDevice physical) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical, &properties);
    const auto& l = properties.limits;
    std::ostringstream out;
    out << "; gpu=" << properties.deviceName
        << "; maxPerStageDescriptorSamplers=" << l.maxPerStageDescriptorSamplers
        << " maxPerStageDescriptorStorageBuffers=" << l.maxPerStageDescriptorStorageBuffers;
    std::lock_guard lock(mutex);
    devices[device].hardware = out.str();
}

void unregister_device(VkDevice device) {
    if (!device) return;
    std::lock_guard lock(mutex);
    devices.erase(device);
}

VkResult create_pipeline_layout(VkDevice device, const VkPipelineLayoutCreateInfo* info,
                                const VkAllocationCallbacks* cb, VkPipelineLayout* output,
                                std::source_location loc) {
    const auto result = vkCreatePipelineLayout(device, info, cb, output);
    if (result != VK_SUCCESS) {
        std::lock_guard lock(mutex);
        throw std::runtime_error("vkCreatePipelineLayout: " + reason(result) + " at " + where(loc) + devices[device].hardware);
    }
    return result;
}

VkResult create_layout(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info,
                       const VkAllocationCallbacks* cb, VkDescriptorSetLayout* layout,
                       std::source_location loc) {
    std::lock_guard lock(mutex);
    const auto result = vkCreateDescriptorSetLayout(device, info, cb, layout);
    if (result != VK_SUCCESS) error("vkCreateDescriptorSetLayout", result, loc);
    Counts counts;
    for (unsigned i = 0; i < info->bindingCount; ++i)
        counts[info->pBindings[i].descriptorType] += info->pBindings[i].descriptorCount;
    devices[device].layouts.emplace(*layout, std::move(counts));
    return result;
}

void destroy_layout(VkDevice device, VkDescriptorSetLayout layout, const VkAllocationCallbacks* cb) {
    std::lock_guard lock(mutex);
    vkDestroyDescriptorSetLayout(device, layout, cb);
    if (auto d = devices.find(device); d != devices.end()) d->second.layouts.erase(layout);
}

VkResult create_pool(VkDevice device, const VkDescriptorPoolCreateInfo* info,
                     const VkAllocationCallbacks* cb, VkDescriptorPool* handle,
                     std::source_location loc) {
    std::lock_guard lock(mutex);
    const auto result = vkCreateDescriptorPool(device, info, cb, handle);
    if (result != VK_SUCCESS) error("vkCreateDescriptorPool", result, loc);
    Pool p;
    p.flags = info->flags;
    p.max_sets = info->maxSets;
    p.owner = where(loc);
    p.hardware = devices[device].hardware;
    if (cb) p.callbacks = *cb;
    if (info->poolSizeCount) p.sizes.assign(info->pPoolSizes, info->pPoolSizes + info->poolSizeCount);
    for (const auto& s : p.sizes) p.capacity[s.type] += s.descriptorCount;
    p.blocks.push_back({*handle, {}, 0, {}, 0});
    devices[device].pools.emplace(*handle, std::move(p));
    return result;
}

void allow_growth(VkDevice device, VkDescriptorPool handle, unsigned max_blocks) {
    std::lock_guard lock(mutex);
    devices.at(device).pools.at(handle).limit = std::max(1u, max_blocks);
}

VkResult allocate(VkDevice device, const VkDescriptorSetAllocateInfo* info,
                  VkDescriptorSet* output, std::source_location loc) {
    std::lock_guard lock(mutex);
    auto& d = devices.at(device);
    auto& p = d.pools.at(info->descriptorPool);
    std::fill_n(output, info->descriptorSetCount, VK_NULL_HANDLE);
    Counts wanted;
    for (unsigned i = 0; i < info->descriptorSetCount; ++i)
        for (const auto& [type, n] : d.layouts.at(info->pSetLayouts[i])) wanted[type] += n;
    VkResult last = VK_ERROR_OUT_OF_POOL_MEMORY;
    bool driver_failed = false;
    for (unsigned index = 0;; ++index) {
        if (index == p.blocks.size()) {
            if (p.blocks.size() >= p.limit || !fits(p, Block{}, wanted, info->descriptorSetCount)) {
                throw Exhausted(reason(last) + (driver_failed ? "; driver allocation failed; " : "; declared pool quota exhausted; ")
                    + status(p, wanted, info->descriptorSetCount, loc));
            }
            VkDescriptorPoolCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            create.flags = p.flags;
            create.maxSets = p.max_sets;
            create.poolSizeCount = static_cast<unsigned>(p.sizes.size());
            create.pPoolSizes = p.sizes.data();
            VkDescriptorPool next{};
            const auto result = vkCreateDescriptorPool(device, &create, p.callbacks ? &*p.callbacks : nullptr, &next);
            if (result != VK_SUCCESS)
                throw std::runtime_error("vkCreateDescriptorPool during growth: " + reason(result) + "; " + status(p, wanted, info->descriptorSetCount, loc));
            p.blocks.push_back({next, {}, 0, {}, 0});
        }
        auto& block = p.blocks[index];
        if (!fits(p, block, wanted, info->descriptorSetCount)) continue;
        auto allocate_info = *info;
        allocate_info.descriptorPool = block.handle;
        const auto result = vkAllocateDescriptorSets(device, &allocate_info, output);
        if (result == VK_ERROR_OUT_OF_POOL_MEMORY || result == VK_ERROR_FRAGMENTED_POOL) {
            last = result;
            driver_failed = true;
            continue;
        }
        if (result != VK_SUCCESS)
            throw std::runtime_error("vkAllocateDescriptorSets: " + reason(result) + "; " + status(p, wanted, info->descriptorSetCount, loc));
        for (unsigned i = 0; i < info->descriptorSetCount; ++i) {
            d.sets.emplace(output[i], Set{info->descriptorPool, index, d.layouts.at(info->pSetLayouts[i])});
            p.live.insert(output[i]);
        }
        block.sets += info->descriptorSetCount;
        block.peak_sets = std::max(block.peak_sets, block.sets);
        for (const auto& [type, n] : wanted) {
            block.used[type] += n;
            block.peak[type] = std::max(block.peak[type], block.used[type]);
        }
        return result;
    }
}

VkResult free(VkDevice device, VkDescriptorPool root, unsigned count, const VkDescriptorSet* sets,
              std::source_location loc) {
    std::lock_guard lock(mutex);
    auto& d = devices.at(device);
    auto& p = d.pools.at(root);
    std::map<unsigned, std::vector<VkDescriptorSet>> grouped;
    std::set<VkDescriptorSet> unique;
    for (unsigned i = 0; i < count; ++i) {
        if (!sets[i]) continue;
        if (!unique.insert(sets[i]).second)
            throw std::runtime_error("vkFreeDescriptorSets: duplicate set in batch at " + where(loc));
        const auto found = d.sets.find(sets[i]);
        if (found == d.sets.end())
            throw std::runtime_error("vkFreeDescriptorSets: unknown/already freed set at " + where(loc));
        const auto& set = found->second;
        if (set.root != root)
            throw std::runtime_error("vkFreeDescriptorSets: pool owner mismatch at " + where(loc));
        grouped[set.block].push_back(sets[i]);
    }
    for (const auto& [index, values] : grouped) {
        auto& block = p.blocks[index];
        const auto result = vkFreeDescriptorSets(device, block.handle, static_cast<unsigned>(values.size()), values.data());
        if (result != VK_SUCCESS) error("vkFreeDescriptorSets", result, loc);
        for (auto value : values) {
            for (const auto& [type, n] : d.sets.at(value).counts) block.used[type] -= n;
            --block.sets;
            d.sets.erase(value);
            p.live.erase(value);
        }
    }
    return VK_SUCCESS;
}

VkResult reset(VkDevice device, VkDescriptorPool root, VkDescriptorPoolResetFlags flags, std::source_location loc) {
    std::lock_guard lock(mutex);
    auto& d = devices.at(device);
    auto& p = d.pools.at(root);
    for (auto& block : p.blocks) {
        const auto result = vkResetDescriptorPool(device, block.handle, flags);
        if (result != VK_SUCCESS) error("vkResetDescriptorPool", result, loc);
        block.used.clear();
        block.sets = 0;
    }
    for (auto set : p.live) d.sets.erase(set);
    p.live.clear();
    return VK_SUCCESS;
}

void destroy_pool(VkDevice device, VkDescriptorPool root, const VkAllocationCallbacks* cb) {
    std::lock_guard lock(mutex);
    if (!root) return;
    auto& d = devices.at(device);
    auto& p = d.pools.at(root);
    for (const auto& block : p.blocks) vkDestroyDescriptorPool(device, block.handle, cb);
    for (auto set : p.live) d.sets.erase(set);
    d.pools.erase(root);
}

std::string report(VkDevice device) {
    std::lock_guard lock(mutex);
    const auto found = devices.find(device);
    if (found == devices.end()) return {};
    std::ostringstream out;
    for (const auto& [root, p] : found->second.pools) {
        (void)root;
        out << "descriptor_pool=" << p.owner << " blocks=" << p.blocks.size() << '/' << p.limit
            << " maxSets/block=" << p.max_sets << '\n';
        for (std::size_t i = 0; i < p.blocks.size(); ++i) {
            const auto& b = p.blocks[i];
            out << " block=" << i << " live_sets=" << b.sets << " peak_sets=" << b.peak_sets;
            for (const auto& [type, n] : p.capacity) {
                const auto live = b.used.find(type);
                const auto peak = b.peak.find(type);
                out << ' ' << type_name(type) << '=' << (live == b.used.end() ? 0 : live->second) << '/' << n
                    << " peak=" << (peak == b.peak.end() ? 0 : peak->second);
            }
            out << '\n';
        }
    }
    return out.str();
}

} // namespace caelosph::descriptor_pools
