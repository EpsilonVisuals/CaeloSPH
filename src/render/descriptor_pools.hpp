#pragma once
#include <volk.h>
#include <source_location>
#include <stdexcept>
#include <string>

namespace caelosph::descriptor_pools {
class Exhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void register_device(VkDevice, VkPhysicalDevice);
void unregister_device(VkDevice);
VkResult create_pipeline_layout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*,
    VkPipelineLayout*, std::source_location = std::source_location::current());
VkResult create_layout(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*,
    VkDescriptorSetLayout*, std::source_location = std::source_location::current());
void destroy_layout(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
VkResult create_pool(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*,
    VkDescriptorPool*, std::source_location = std::source_location::current());
void allow_growth(VkDevice, VkDescriptorPool, unsigned max_blocks);
VkResult allocate(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*,
    std::source_location = std::source_location::current());
VkResult free(VkDevice, VkDescriptorPool, unsigned, const VkDescriptorSet*,
    std::source_location = std::source_location::current());
VkResult reset(VkDevice, VkDescriptorPool, VkDescriptorPoolResetFlags,
    std::source_location = std::source_location::current());
void destroy_pool(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*);
std::string report(VkDevice);
} // namespace caelosph::descriptor_pools
