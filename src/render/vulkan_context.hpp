#pragma once
#include "render/gpu_allocator.hpp"
#include <volk.h>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

struct SDL_Window;
union SDL_Event;
struct ImFont;

namespace caelosph {

struct GpuBuffer {
    VkBuffer handle{};
    GpuAllocation allocation{};
    VkDeviceSize size{};
    explicit operator bool() const { return handle != VK_NULL_HANDLE; }
};

struct GpuImage {
    VkImage handle{};
    VkImageView view{};
    GpuAllocation allocation{};
    VkExtent2D extent{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    explicit operator bool() const { return handle != VK_NULL_HANDLE; }
};

class VulkanContext {
public:
    static constexpr unsigned kFramesInFlight = 2;

    VulkanContext() = default;
    ~VulkanContext() { shutdown(); }
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    void initialize(SDL_Window* window, bool validation, bool vsync);
    void shutdown();

    void handle_event(const SDL_Event& event);
    void request_resize() { resize_requested_ = true; }
    void set_vsync(bool enabled);
    bool vsync_enabled() const { return requested_vsync_; }
    bool immediate_present() const { return present_mode_ == VK_PRESENT_MODE_IMMEDIATE_KHR; }

    // Renders one frame: optionally runs record_compute(cmd) BEFORE dynamic rendering,
    // then invokes record_scene(cmd, extent) inside dynamic rendering (color + D32 depth),
    // then draws ImGui produced by build_ui() on top.
    bool draw_frame(const std::function<void(VkCommandBuffer, VkExtent2D)>& record_scene,
                    const std::function<void()>& build_ui,
                    const std::function<void(VkCommandBuffer)>& record_compute = {});

    void wait_previous_frame();
    void wait_idle();

    // Resource helpers
    GpuBuffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags required_mem, bool map_host = false);
    void destroy_buffer(GpuBuffer& buffer);
    void upload_to_buffer(const GpuBuffer& dst, const void* data, VkDeviceSize bytes);

    GpuImage create_image_2d(VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
                             VkImageAspectFlags aspect);
    GpuImage create_image_2d_array(VkExtent2D extent, std::uint32_t layers, VkFormat format,
                                   VkImageUsageFlags usage, VkImageAspectFlags aspect);
    GpuImage create_image_3d(VkExtent3D extent, VkFormat format, VkImageUsageFlags usage);
    void destroy_image(GpuImage& image);

    VkShaderModule create_shader_module(std::span<const std::uint32_t> spirv) const;
    void submit_immediate(const std::function<void(VkCommandBuffer)>& record);

    static void image_barrier(VkCommandBuffer cmd, VkImage image,
                              VkImageLayout old_layout, VkImageLayout new_layout,
                              VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                              VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                              VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);

    // Accessors
    VkPhysicalDevice physical_device() const { return physical_; }
    VkDevice device() const { return device_; }
    VkQueue queue() const { return queue_; }
    std::uint32_t queue_family() const { return queue_family_; }
    VkFormat swapchain_format() const { return format_; }
    VkFormat depth_format() const { return VK_FORMAT_D32_SFLOAT; }
    VkExtent2D extent() const { return extent_; }
    GpuAllocator& allocator() { return allocator_; }
    GpuAllocatorStats allocator_stats() const { return allocator_.stats(); }
    std::uint64_t device_local_heap_bytes() const { return device_local_heap_bytes_; }
    const std::string& device_name() const { return device_name_; }
    const std::string& driver_info() const { return driver_info_; }
    std::optional<double> last_gpu_ms() const { return last_gpu_ms_; }
    unsigned validation_errors() const { return validation_errors_; }
    unsigned validation_warnings() const { return validation_warnings_; }

    // Embedded CaeloSPH logo ImGui textures & bundled fonts
    VkDescriptorSet logo_64_texture() const { return logo_64_desc_; }
    VkDescriptorSet logo_256_texture() const { return logo_256_desc_; }
    ImFont* ui_font() const { return ui_font_; }
    ImFont* mono_font() const { return mono_font_; }

private:
    struct FrameSync {
        VkCommandPool pool{};
        VkCommandBuffer cmd{};
        VkSemaphore acquired{};
        VkFence in_flight{};
        VkQueryPool timestamps{};
        bool submitted{};
        bool profiled{};
    };
    struct SwapImage {
        VkImage handle{};
        VkImageView view{};
        VkSemaphore rendered{};
    };

    static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT* data,
        void* user_data);

    void create_instance(bool validation);
    void create_device();
    bool recreate_swapchain();
    void destroy_swapchain();
    void create_depth_target();
    void initialize_imgui();
    void upload_logo_textures();
    void destroy_logo_textures();
    void apply_caelosph_style(float scale);

    SDL_Window* window_{};
    VkInstance instance_{};
    VkDebugUtilsMessengerEXT messenger_{};
    VkSurfaceKHR surface_{};
    VkPhysicalDevice physical_{};
    VkDevice device_{};
    VkQueue queue_{};
    std::uint32_t queue_family_{};

    GpuAllocator allocator_;
    std::uint64_t device_local_heap_bytes_{};
    std::string device_name_;
    std::string driver_info_;

    VkSwapchainKHR swapchain_{};
    VkFormat format_{VK_FORMAT_UNDEFINED};
    VkExtent2D extent_{};
    VkPresentModeKHR present_mode_{VK_PRESENT_MODE_FIFO_KHR};
    bool requested_vsync_{true};
    bool resize_requested_{false};
    std::vector<SwapImage> swap_images_;
    GpuImage depth_image_;

    std::array<FrameSync, kFramesInFlight> frames_{};
    unsigned frame_index_{};
    VkCommandPool immediate_pool_{};
    VkFence immediate_fence_{};

    std::uint32_t timestamp_bits_{};
    float timestamp_period_ns_{};
    std::optional<double> last_gpu_ms_;

    bool imgui_context_{};
    bool imgui_sdl_{};
    bool imgui_vulkan_{};
    float ui_scale_{0.0f};
    ImFont* ui_font_{};
    ImFont* mono_font_{};

    GpuImage logo_64_img_;
    GpuImage logo_256_img_;
    VkDescriptorSet logo_64_desc_{};
    VkDescriptorSet logo_256_desc_{};

    unsigned validation_errors_{};
    unsigned validation_warnings_{};
};

} // namespace caelosph
