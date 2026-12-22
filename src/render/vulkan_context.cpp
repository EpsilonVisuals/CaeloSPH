#include "render/vulkan_context.hpp"
#include "render/descriptor_pools.hpp"
#include "embedded_logo.hpp"
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <imgui.h>
#include <imgui_freetype.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace caelosph {
namespace {
void vk_check(VkResult result, const char* op) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(op) + " failed (VkResult=" + std::to_string(result) + ")");
}

void imgui_vk_check(VkResult result) { vk_check(result, "ImGui Vulkan backend"); }

template <class T>
bool has_ext(const std::vector<T>& list, const char* name) {
    return std::any_of(list.begin(), list.end(), [name](const T& item) {
        return std::strcmp(item.extensionName, name) == 0;
    });
}
} // namespace

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanContext::debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data) {
    auto* self = static_cast<VulkanContext*>(user_data);
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++self->validation_errors_;
        std::cerr << "[Vulkan ERROR] " << (data && data->pMessage ? data->pMessage : "") << '\n';
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        ++self->validation_warnings_;
        std::cerr << "[Vulkan WARN] " << (data && data->pMessage ? data->pMessage : "") << '\n';
    }
    return VK_FALSE;
}

void VulkanContext::initialize(SDL_Window* window, bool validation, bool vsync) {
    window_ = window;
    requested_vsync_ = vsync;

    vk_check(volkInitialize(), "volkInitialize");
    create_instance(validation);

    if (!SDL_Vulkan_CreateSurface(window_, instance_, nullptr, &surface_)) {
        throw std::runtime_error(std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError());
    }

    create_device();
    allocator_.initialize(physical_, device_);
    descriptor_pools::register_device(device_, physical_);

    VkCommandPoolCreateInfo imm_pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    imm_pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    imm_pool.queueFamilyIndex = queue_family_;
    vk_check(vkCreateCommandPool(device_, &imm_pool, nullptr, &immediate_pool_), "create immediate command pool");

    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vk_check(vkCreateFence(device_, &fence_info, nullptr, &immediate_fence_), "create immediate fence");

    for (auto& f : frames_) {
        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool_info.queueFamilyIndex = queue_family_;
        vk_check(vkCreateCommandPool(device_, &pool_info, nullptr, &f.pool), "create frame command pool");

        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = f.pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(device_, &alloc, &f.cmd), "allocate frame command buffer");

        VkSemaphoreCreateInfo sem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vk_check(vkCreateSemaphore(device_, &sem, nullptr, &f.acquired), "create acquire semaphore");

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vk_check(vkCreateFence(device_, &fci, nullptr, &f.in_flight), "create frame fence");

        if (timestamp_bits_ > 0) {
            VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp.queryCount = 2;
            vk_check(vkCreateQueryPool(device_, &qp, nullptr, &f.timestamps), "create timestamp query pool");
        }
    }

    recreate_swapchain();
    initialize_imgui();
    upload_logo_textures();
}

void VulkanContext::shutdown() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        destroy_logo_textures();
        if (imgui_vulkan_) {
            ImGui_ImplVulkan_Shutdown();
            imgui_vulkan_ = false;
        }
        if (imgui_sdl_) {
            ImGui_ImplSDL3_Shutdown();
            imgui_sdl_ = false;
        }
        if (imgui_context_) {
            ImGui::DestroyContext();
            imgui_context_ = false;
        }
        destroy_swapchain();
        destroy_image(depth_image_);
        for (auto& f : frames_) {
            if (f.timestamps) vkDestroyQueryPool(device_, f.timestamps, nullptr);
            if (f.in_flight) vkDestroyFence(device_, f.in_flight, nullptr);
            if (f.acquired) vkDestroySemaphore(device_, f.acquired, nullptr);
            if (f.pool) vkDestroyCommandPool(device_, f.pool, nullptr);
            f = {};
        }
        if (immediate_fence_) vkDestroyFence(device_, immediate_fence_, nullptr);
        if (immediate_pool_) vkDestroyCommandPool(device_, immediate_pool_, nullptr);
        immediate_fence_ = VK_NULL_HANDLE;
        immediate_pool_ = VK_NULL_HANDLE;

        descriptor_pools::unregister_device(device_);
        allocator_.shutdown();
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (messenger_) {
        vkDestroyDebugUtilsMessengerEXT(instance_, messenger_, nullptr);
        messenger_ = VK_NULL_HANDLE;
    }
    if (instance_) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void VulkanContext::create_instance(bool validation) {
    std::uint32_t sdl_count = 0;
    const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&sdl_count);
    if (!sdl_exts) throw std::runtime_error(std::string("SDL_Vulkan_GetInstanceExtensions failed: ") + SDL_GetError());
    std::vector<const char*> extensions(sdl_exts, sdl_exts + sdl_count);

    std::uint32_t avail_count = 0;
    vk_check(vkEnumerateInstanceExtensionProperties(nullptr, &avail_count, nullptr), "enumerate instance extensions");
    std::vector<VkExtensionProperties> available(avail_count);
    vk_check(vkEnumerateInstanceExtensionProperties(nullptr, &avail_count, available.data()), "enumerate instance extensions");

    bool enable_validation = validation;
    if (enable_validation) {
        std::uint32_t layer_count = 0;
        vk_check(vkEnumerateInstanceLayerProperties(&layer_count, nullptr), "enumerate instance layers");
        std::vector<VkLayerProperties> layers(layer_count);
        vk_check(vkEnumerateInstanceLayerProperties(&layer_count, layers.data()), "enumerate instance layers");
        const bool has_khronos = std::any_of(layers.begin(), layers.end(), [](const auto& l) {
            return std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        });
        if (!has_khronos) {
            std::cerr << "[CaeloSPH] VK_LAYER_KHRONOS_validation unavailable; continuing without validation.\n";
            enable_validation = false;
        }
    }
    if (enable_validation && has_ext(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CaeloSPH";
    app.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app.pEngineName = "CaeloSPH";
    app.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debug.pfnUserCallback = debug_callback;
    debug.pUserData = this;

    const char* layer_name = "VK_LAYER_KHRONOS_validation";
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();
    ci.enabledLayerCount = enable_validation ? 1u : 0u;
    ci.ppEnabledLayerNames = enable_validation ? &layer_name : nullptr;
    if (enable_validation && has_ext(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        ci.pNext = &debug;
    }

    vk_check(vkCreateInstance(&ci, nullptr, &instance_), "vkCreateInstance (Vulkan 1.3)");
    volkLoadInstance(instance_);
    if (enable_validation && vkCreateDebugUtilsMessengerEXT) {
        vk_check(vkCreateDebugUtilsMessengerEXT(instance_, &debug, nullptr, &messenger_), "vkCreateDebugUtilsMessengerEXT");
    }
}

void VulkanContext::create_device() {
    std::uint32_t count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "enumerate physical devices");
    if (count == 0) throw std::runtime_error("No Vulkan physical device found.");
    std::vector<VkPhysicalDevice> gpus(count);
    vk_check(vkEnumeratePhysicalDevices(instance_, &count, gpus.data()), "enumerate physical devices");

    int best_score = -1;
    for (auto gpu : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        std::uint32_t ext_count = 0;
        vk_check(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &ext_count, nullptr), "enumerate device extensions");
        std::vector<VkExtensionProperties> exts(ext_count);
        vk_check(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &ext_count, exts.data()), "enumerate device extensions");
        if (!has_ext(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) continue;

        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(gpu, &f2);
        if (!f13.dynamicRendering || !f13.synchronization2 || !f13.shaderDemoteToHelperInvocation) continue;

        std::uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> families(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, families.data());
        for (std::uint32_t qi = 0; qi < qcount; ++qi) {
            VkBool32 present = VK_FALSE;
            vk_check(vkGetPhysicalDeviceSurfaceSupportKHR(gpu, qi, surface_, &present), "query present support");
            const auto flags = families[qi].queueFlags;
            if (!present || !(flags & VK_QUEUE_GRAPHICS_BIT) || !(flags & VK_QUEUE_COMPUTE_BIT)) continue;
            const int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 2 : 1;
            if (score > best_score) {
                best_score = score;
                physical_ = gpu;
                queue_family_ = qi;
                timestamp_bits_ = families[qi].timestampValidBits;
                timestamp_period_ns_ = props.limits.timestampPeriod;
            }
        }
    }
    if (!physical_) {
        throw std::runtime_error("Need a Vulkan 1.3 GPU with graphics, compute, present, dynamicRendering, and synchronization2.");
    }

    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &driver;
    vkGetPhysicalDeviceProperties2(physical_, &props2);
    device_name_ = props2.properties.deviceName;
    driver_info_ = std::string(driver.driverName) + " " + driver.driverInfo;

    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(physical_, &mem);
    device_local_heap_bytes_ = 0;
    for (std::uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
        if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            device_local_heap_bytes_ += mem.memoryHeaps[i].size;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    // Never require shaderFloat64: all GPU solvers & shaders use FP32 / DS-FP32.
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    f13.shaderDemoteToHelperInvocation = VK_TRUE;

    VkPhysicalDeviceFeatures supported{};
    vkGetPhysicalDeviceFeatures(physical_, &supported);
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f13;
    f2.features.samplerAnisotropy = supported.samplerAnisotropy;

    const char* enabled_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = enabled_exts;

    vk_check(vkCreateDevice(physical_, &dci, nullptr, &device_), "vkCreateDevice");
    volkLoadDevice(device_);
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
}

void VulkanContext::create_depth_target() {
    destroy_image(depth_image_);
    depth_image_ = create_image_2d(extent_, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
}

bool VulkanContext::recreate_swapchain() {
    int width = 0, height = 0;
    if (!SDL_GetWindowSizeInPixels(window_, &width, &height) || width <= 0 || height <= 0 ||
        (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED)) {
        return false;
    }

    wait_idle();

    VkSurfaceCapabilitiesKHR caps{};
    vk_check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps), "surface capabilities");
    VkExtent2D next = caps.currentExtent;
    if (next.width == std::numeric_limits<std::uint32_t>::max()) {
        next.width = std::clamp(static_cast<std::uint32_t>(width), caps.minImageExtent.width, caps.maxImageExtent.width);
        next.height = std::clamp(static_cast<std::uint32_t>(height), caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (!next.width || !next.height) return false;

    const auto old_format = format_;
    const auto old_count = swap_images_.size();
    destroy_swapchain();

    std::uint32_t fmt_count = 0;
    vk_check(vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &fmt_count, nullptr), "surface formats");
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    vk_check(vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &fmt_count, formats.data()), "surface formats");
    auto chosen = std::find_if(formats.begin(), formats.end(), [](const VkSurfaceFormatKHR& f) {
        return (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
               f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    });
    if (chosen == formats.end()) chosen = formats.begin();
    format_ = chosen->format;
    extent_ = next;

    std::uint32_t mode_count = 0;
    vk_check(vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &mode_count, nullptr), "present modes");
    std::vector<VkPresentModeKHR> modes(mode_count);
    vk_check(vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &mode_count, modes.data()), "present modes");
    VkPresentModeKHR desired = requested_vsync_ ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR;
    if (std::find(modes.begin(), modes.end(), desired) == modes.end()) {
        desired = VK_PRESENT_MODE_FIFO_KHR;
    }
    present_mode_ = desired;

    std::uint32_t min_images = std::max(2u, caps.minImageCount + 1);
    if (caps.maxImageCount > 0) min_images = std::min(min_images, caps.maxImageCount);

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = min_images;
    sci.imageFormat = format_;
    sci.imageColorSpace = chosen->colorSpace;
    sci.imageExtent = extent_;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
        ((caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = present_mode_;
    sci.clipped = VK_TRUE;

    vk_check(vkCreateSwapchainKHR(device_, &sci, nullptr, &swapchain_), "vkCreateSwapchainKHR");

    std::uint32_t img_count = 0;
    vk_check(vkGetSwapchainImagesKHR(device_, swapchain_, &img_count, nullptr), "get swapchain images");
    std::vector<VkImage> handles(img_count);
    vk_check(vkGetSwapchainImagesKHR(device_, swapchain_, &img_count, handles.data()), "get swapchain images");
    swap_images_.resize(img_count);
    for (std::uint32_t i = 0; i < img_count; ++i) {
        swap_images_[i].handle = handles[i];
        VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        iv.image = handles[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = format_;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk_check(vkCreateImageView(device_, &iv, nullptr, &swap_images_[i].view), "create swapchain view");

        VkSemaphoreCreateInfo sem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vk_check(vkCreateSemaphore(device_, &sem, nullptr, &swap_images_[i].rendered), "create render semaphore");
    }

    create_depth_target();

    if (imgui_vulkan_ && (old_format != format_ || old_count != swap_images_.size())) {
        if (logo_64_desc_) { ImGui_ImplVulkan_RemoveTexture(logo_64_desc_); logo_64_desc_ = {}; }
        if (logo_256_desc_) { ImGui_ImplVulkan_RemoveTexture(logo_256_desc_); logo_256_desc_ = {}; }
        ImGui_ImplVulkan_Shutdown();
        imgui_vulkan_ = false;
        initialize_imgui();
        if (logo_64_img_) logo_64_desc_ = ImGui_ImplVulkan_AddTexture(logo_64_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        if (logo_256_img_) logo_256_desc_ = ImGui_ImplVulkan_AddTexture(logo_256_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    resize_requested_ = false;
    return true;
}

void VulkanContext::destroy_swapchain() {
    for (auto& img : swap_images_) {
        if (img.rendered) vkDestroySemaphore(device_, img.rendered, nullptr);
        if (img.view) vkDestroyImageView(device_, img.view, nullptr);
    }
    swap_images_.clear();
    if (swapchain_) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

void VulkanContext::apply_caelosph_style(float scale) {
    ImGuiStyle& style = ImGui::GetStyle();
    style = ImGuiStyle{};
    ImGui::StyleColorsDark(&style);

    style.WindowRounding = 8.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 5.0f;
    style.PopupRounding = 6.0f;
    style.ScrollbarRounding = 6.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 5.0f;
    style.WindowBorderSize = 1.0f;
    style.FrameBorderSize = 0.0f;
    style.WindowPadding = ImVec2(12.0f, 10.0f);
    style.FramePadding = ImVec2(8.0f, 5.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);

    // Midnight navy + cyan + lilac palette harmonized with assets/CaeloSPH.svg
    auto& c = style.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.031f, 0.043f, 0.135f, 0.90f);
    c[ImGuiCol_ChildBg]          = ImVec4(0.025f, 0.035f, 0.110f, 0.65f);
    c[ImGuiCol_PopupBg]          = ImVec4(0.035f, 0.050f, 0.160f, 0.96f);
    c[ImGuiCol_Border]           = ImVec4(0.380f, 0.812f, 0.918f, 0.22f);
    c[ImGuiCol_TitleBg]          = ImVec4(0.024f, 0.032f, 0.105f, 0.96f);
    c[ImGuiCol_TitleBgActive]    = ImVec4(0.055f, 0.088f, 0.240f, 0.98f);
    c[ImGuiCol_MenuBarBg]        = ImVec4(0.025f, 0.036f, 0.120f, 0.95f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.060f, 0.095f, 0.230f, 0.75f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.100f, 0.175f, 0.360f, 0.85f);
    c[ImGuiCol_FrameBgActive]    = ImVec4(0.145f, 0.270f, 0.480f, 0.95f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.549f, 0.925f, 0.953f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.380f, 0.812f, 0.918f, 0.90f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.549f, 0.925f, 0.953f, 1.00f);
    c[ImGuiCol_Button]           = ImVec4(0.110f, 0.210f, 0.380f, 0.85f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.220f, 0.470f, 0.650f, 0.95f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.380f, 0.812f, 0.918f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.140f, 0.270f, 0.450f, 0.70f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.240f, 0.500f, 0.680f, 0.85f);
    c[ImGuiCol_HeaderActive]     = ImVec4(0.380f, 0.812f, 0.918f, 0.95f);
    c[ImGuiCol_Tab]              = ImVec4(0.055f, 0.085f, 0.210f, 0.86f);
    c[ImGuiCol_TabHovered]       = ImVec4(0.240f, 0.500f, 0.680f, 0.85f);
    c[ImGuiCol_TabSelected]      = ImVec4(0.160f, 0.350f, 0.540f, 1.00f);
    c[ImGuiCol_Separator]        = ImVec4(0.380f, 0.812f, 0.918f, 0.24f);
    c[ImGuiCol_Text]             = ImVec4(0.920f, 0.955f, 0.985f, 1.00f);
    c[ImGuiCol_TextDisabled]     = ImVec4(0.550f, 0.620f, 0.720f, 1.00f);

    style.ScaleAllSizes(scale);
}

void VulkanContext::initialize_imgui() {
    if (!imgui_context_) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        imgui_context_ = true;
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;

        const float scale = std::max(1.0f, SDL_GetWindowDisplayScale(window_));
        ui_scale_ = scale;

        auto find_font = [](const char* filename) -> std::filesystem::path {
            std::error_code ec;
            if (const char* base = SDL_GetBasePath()) {
                const std::filesystem::path exe_dir(base);
                auto p1 = exe_dir / "assets" / "fonts" / filename;
                if (std::filesystem::exists(p1, ec)) return p1;
                auto p2 = exe_dir / ".." / ".." / ".." / "assets" / "fonts" / filename;
                if (std::filesystem::exists(p2, ec)) return p2;
            }
            auto p3 = std::filesystem::path("assets") / "fonts" / filename;
            if (std::filesystem::exists(p3, ec)) return p3;
            return {};
        };

        const auto montserrat_path = find_font("Montserrat-Medium.ttf");
        const auto jetbrains_path  = find_font("JetBrainsMono-Medium.ttf");
        const auto noto_sc_path    = find_font("NotoSansSC-Medium.ttf");

        auto merge_cjk = [&](float px) {
            if (!noto_sc_path.empty()) {
                ImFontConfig cjk{};
                cjk.MergeMode = true;
                cjk.OversampleH = 2;
                cjk.OversampleV = 1;
                cjk.FontLoaderFlags = ImGuiFreeTypeBuilderFlags_LightHinting;
                io.Fonts->AddFontFromFileTTF(noto_sc_path.string().c_str(), px, &cjk,
                    io.Fonts->GetGlyphRangesChineseFull());
            } else if (std::filesystem::exists("C:/Windows/Fonts/msyh.ttc")) {
                ImFontConfig cjk{};
                cjk.MergeMode = true;
                cjk.OversampleH = 2;
                cjk.OversampleV = 1;
                cjk.FontLoaderFlags = ImGuiFreeTypeBuilderFlags_LightHinting;
                io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/msyh.ttc", px, &cjk,
                    io.Fonts->GetGlyphRangesChineseFull());
            }
        };

        // 1) Primary UI Font: Montserrat 500 + Noto Sans SC 500
        if (!montserrat_path.empty()) {
            ImFontConfig cfg{};
            cfg.OversampleH = 2;
            cfg.OversampleV = 2;
            cfg.FontLoaderFlags = ImGuiFreeTypeBuilderFlags_LightHinting;
            ui_font_ = io.Fonts->AddFontFromFileTTF(montserrat_path.string().c_str(), 16.0f * scale, &cfg,
                io.Fonts->GetGlyphRangesDefault());
            merge_cjk(16.0f * scale);
        } else if (std::filesystem::exists("C:/Windows/Fonts/segoeui.ttf")) {
            ImFontConfig cfg{};
            cfg.OversampleH = 2;
            cfg.OversampleV = 2;
            cfg.FontLoaderFlags = ImGuiFreeTypeBuilderFlags_LightHinting;
            ui_font_ = io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 16.0f * scale, &cfg,
                io.Fonts->GetGlyphRangesDefault());
            merge_cjk(16.0f * scale);
        } else {
            ImFontConfig cfg{};
            cfg.SizePixels = 14.0f * scale;
            ui_font_ = io.Fonts->AddFontDefault(&cfg);
        }

        // 2) Monospace Data Font: JetBrains Mono 500 + Noto Sans SC 500 fallback
        if (!jetbrains_path.empty()) {
            ImFontConfig mcfg{};
            mcfg.OversampleH = 2;
            mcfg.OversampleV = 2;
            mcfg.FontLoaderFlags = ImGuiFreeTypeBuilderFlags_LightHinting;
            mono_font_ = io.Fonts->AddFontFromFileTTF(jetbrains_path.string().c_str(), 15.0f * scale, &mcfg,
                io.Fonts->GetGlyphRangesDefault());
            merge_cjk(15.0f * scale);
        } else {
            mono_font_ = ui_font_;
        }

        apply_caelosph_style(scale);

        if (!ImGui_ImplSDL3_InitForVulkan(window_)) {
            throw std::runtime_error("ImGui_ImplSDL3_InitForVulkan failed");
        }
        imgui_sdl_ = true;
    }

    ImGui_ImplVulkan_InitInfo init{};
    init.ApiVersion = VK_API_VERSION_1_3;
    init.Instance = instance_;
    init.PhysicalDevice = physical_;
    init.Device = device_;
    init.QueueFamily = queue_family_;
    init.Queue = queue_;
    init.DescriptorPoolSize = 64;
    init.MinImageCount = 2;
    init.ImageCount = static_cast<std::uint32_t>(swap_images_.size());
    init.UseDynamicRendering = true;
    init.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    init.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    init.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    init.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &format_;
    init.PipelineInfoMain.PipelineRenderingCreateInfo.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    init.CheckVkResultFn = imgui_vk_check;
    if (!ImGui_ImplVulkan_Init(&init)) {
        throw std::runtime_error("ImGui_ImplVulkan_Init failed");
    }
    imgui_vulkan_ = true;
}

void VulkanContext::upload_logo_textures() {
    auto upload_one = [&](unsigned w, unsigned h, const unsigned char* rgba, GpuImage& img, VkDescriptorSet& desc) {
        img = create_image_2d({w, h}, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4;
        GpuBuffer staging = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        std::memcpy(staging.allocation.mapped, rgba, bytes);
        allocator_.flush(staging.allocation);

        submit_immediate([&](VkCommandBuffer cmd) {
            image_barrier(cmd, img.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {w, h, 1};
            vkCmdCopyBufferToImage(cmd, staging.handle, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            image_barrier(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });
        destroy_buffer(staging);
        desc = ImGui_ImplVulkan_AddTexture(img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    };

    upload_one(assets::logo_64_width, assets::logo_64_height, assets::logo_64_rgba, logo_64_img_, logo_64_desc_);
    upload_one(assets::logo_256_width, assets::logo_256_height, assets::logo_256_rgba, logo_256_img_, logo_256_desc_);
}

void VulkanContext::destroy_logo_textures() {
    if (logo_64_desc_ && imgui_vulkan_) ImGui_ImplVulkan_RemoveTexture(logo_64_desc_);
    if (logo_256_desc_ && imgui_vulkan_) ImGui_ImplVulkan_RemoveTexture(logo_256_desc_);
    logo_64_desc_ = VK_NULL_HANDLE;
    logo_256_desc_ = VK_NULL_HANDLE;
    destroy_image(logo_64_img_);
    destroy_image(logo_256_img_);
}

void VulkanContext::handle_event(const SDL_Event& event) {
    if (imgui_sdl_) ImGui_ImplSDL3_ProcessEvent(&event);
}

void VulkanContext::set_vsync(bool enabled) {
    if (requested_vsync_ != enabled) {
        requested_vsync_ = enabled;
        resize_requested_ = true;
    }
}

void VulkanContext::wait_previous_frame() {
    if (!device_) return;
    const unsigned prev = (frame_index_ + kFramesInFlight - 1) % kFramesInFlight;
    if (frames_[prev].submitted && frames_[prev].in_flight) {
        vk_check(vkWaitForFences(device_, 1, &frames_[prev].in_flight, VK_TRUE, UINT64_MAX), "wait previous frame fence");
    }
}

void VulkanContext::wait_idle() {
    if (device_) vk_check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");
}

bool VulkanContext::draw_frame(const std::function<void(VkCommandBuffer, VkExtent2D)>& record_scene,
                               const std::function<void()>& build_ui,
                               const std::function<void(VkCommandBuffer)>& record_compute) {
    if (resize_requested_ || !swapchain_) {
        if (!recreate_swapchain()) return false;
    }

    auto& frame = frames_[frame_index_];
    vk_check(vkWaitForFences(device_, 1, &frame.in_flight, VK_TRUE, UINT64_MAX), "wait frame fence");

    if (frame.profiled && frame.timestamps) {
        std::uint64_t queries[2]{};
        const VkResult qres = vkGetQueryPoolResults(device_, frame.timestamps, 0, 2,
            sizeof(queries), queries, sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
        if (qres == VK_SUCCESS && queries[1] >= queries[0]) {
            last_gpu_ms_ = static_cast<double>(queries[1] - queries[0]) * static_cast<double>(timestamp_period_ns_) * 1e-6;
        }
        frame.profiled = false;
    }

    std::uint32_t image_index = 0;
    const VkResult acq = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, frame.acquired, VK_NULL_HANDLE, &image_index);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        resize_requested_ = true;
        return false;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        vk_check(acq, "vkAcquireNextImageKHR");
    }

    vk_check(vkResetFences(device_, 1, &frame.in_flight), "reset frame fence");
    vk_check(vkResetCommandPool(device_, frame.pool, 0), "reset frame command pool");

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    if (build_ui) build_ui();
    ImGui::Render();

    VkCommandBuffer cmd = frame.cmd;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "begin command buffer");

    if (frame.timestamps) {
        vkCmdResetQueryPool(cmd, frame.timestamps, 0, 2);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, frame.timestamps, 0);
    }

    if (record_compute) {
        record_compute(cmd);
    }

    auto& target = swap_images_[image_index];
    image_barrier(cmd, target.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    image_barrier(cmd, depth_image_.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);

    // 1) 3D Scene Pass (color + D32 depth)
    VkRenderingAttachmentInfo color_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color_att.imageView = target.view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_att.clearValue.color = {{0.014f, 0.016f, 0.055f, 1.0f}}; // Deep space midnight navy

    VkRenderingAttachmentInfo depth_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth_att.imageView = depth_image_.view;
    depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth_att.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo scene_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    scene_ri.renderArea = {{0, 0}, extent_};
    scene_ri.layerCount = 1;
    scene_ri.colorAttachmentCount = 1;
    scene_ri.pColorAttachments = &color_att;
    scene_ri.pDepthAttachment = &depth_att;

    vkCmdBeginRendering(cmd, &scene_ri);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(extent_.width), static_cast<float>(extent_.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, extent_};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    if (record_scene) record_scene(cmd, extent_);
    vkCmdEndRendering(cmd);

    // 2) ImGui Overlay Pass (color only, LOAD)
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    VkRenderingInfo ui_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ui_ri.renderArea = {{0, 0}, extent_};
    ui_ri.layerCount = 1;
    ui_ri.colorAttachmentCount = 1;
    ui_ri.pColorAttachments = &color_att;
    vkCmdBeginRendering(cmd, &ui_ri);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRendering(cmd);

    image_barrier(cmd, target.handle,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);

    if (frame.timestamps) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, frame.timestamps, 1);
        frame.profiled = true;
    }

    vk_check(vkEndCommandBuffer(cmd), "end command buffer");

    VkSemaphoreSubmitInfo wait_sem{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait_sem.semaphore = frame.acquired;
    wait_sem.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkCommandBufferSubmitInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmd_info.commandBuffer = cmd;

    VkSemaphoreSubmitInfo sig_sem{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig_sem.semaphore = target.rendered;
    sig_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait_sem;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmd_info;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &sig_sem;

    vk_check(vkQueueSubmit2(queue_, 1, &submit, frame.in_flight), "vkQueueSubmit2");
    frame.submitted = true;

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &target.rendered;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &image_index;

    const VkResult pres = vkQueuePresentKHR(queue_, &present);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || acq == VK_SUBOPTIMAL_KHR) {
        resize_requested_ = true;
    } else if (pres != VK_SUCCESS) {
        vk_check(pres, "vkQueuePresentKHR");
    }

    frame_index_ = (frame_index_ + 1) % kFramesInFlight;
    return true;
}

GpuBuffer VulkanContext::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                       VkMemoryPropertyFlags required_mem, bool map_host) {
    GpuBuffer out{};
    out.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(device_, &bci, nullptr, &out.handle), "vkCreateBuffer");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.handle, &req);
    const std::uint32_t type = allocator_.find_memory_type(req.memoryTypeBits, required_mem);
    if (type == allocator_.memory_type_count()) {
        vkDestroyBuffer(device_, out.handle, nullptr);
        throw std::runtime_error("No matching Vulkan memory type for buffer.");
    }
    vk_check(allocator_.allocate(req, type, false, map_host, out.allocation), "GpuAllocator::allocate(buffer)");
    vk_check(vkBindBufferMemory(device_, out.handle, out.allocation.memory, out.allocation.offset), "vkBindBufferMemory");
    return out;
}

void VulkanContext::destroy_buffer(GpuBuffer& buffer) {
    if (buffer.handle && device_) vkDestroyBuffer(device_, buffer.handle, nullptr);
    allocator_.free(buffer.allocation);
    buffer = {};
}

void VulkanContext::upload_to_buffer(const GpuBuffer& dst, const void* data, VkDeviceSize bytes) {
    GpuBuffer staging = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    std::memcpy(staging.allocation.mapped, data, bytes);
    allocator_.flush(staging.allocation);
    submit_immediate([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{0, 0, bytes};
        vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &copy);
    });
    destroy_buffer(staging);
}

GpuImage VulkanContext::create_image_2d(VkExtent2D extent, VkFormat format,
                                        VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    return create_image_2d_array(extent, 1u, format, usage, aspect);
}

GpuImage VulkanContext::create_image_2d_array(VkExtent2D extent, std::uint32_t layers, VkFormat format,
                                              VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    GpuImage out{};
    out.extent = extent;
    out.format = format;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {extent.width, extent.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vk_check(vkCreateImage(device_, &ici, nullptr, &out.handle), "vkCreateImage");

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.handle, &req);
    const std::uint32_t type = allocator_.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == allocator_.memory_type_count()) {
        vkDestroyImage(device_, out.handle, nullptr);
        throw std::runtime_error("No device-local memory type for image.");
    }
    vk_check(allocator_.allocate(req, type, true, false, out.allocation), "GpuAllocator::allocate(image)");
    vk_check(vkBindImageMemory(device_, out.handle, out.allocation.memory, out.allocation.offset), "vkBindImageMemory");

    VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    iv.image = out.handle;
    iv.viewType = (layers > 1u) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    iv.format = format;
    iv.subresourceRange = {aspect, 0, 1, 0, layers};
    vk_check(vkCreateImageView(device_, &iv, nullptr, &out.view), "vkCreateImageView");
    return out;
}

GpuImage VulkanContext::create_image_3d(VkExtent3D extent, VkFormat format, VkImageUsageFlags usage) {
    GpuImage out{};
    out.extent = {extent.width, extent.height};
    out.format = format;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = format;
    ici.extent = extent;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vk_check(vkCreateImage(device_, &ici, nullptr, &out.handle), "vkCreateImage(3D)");

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.handle, &req);
    const std::uint32_t type = allocator_.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == allocator_.memory_type_count()) {
        vkDestroyImage(device_, out.handle, nullptr);
        throw std::runtime_error("No device-local memory type for 3D image.");
    }
    vk_check(allocator_.allocate(req, type, true, false, out.allocation), "GpuAllocator::allocate(image3D)");
    vk_check(vkBindImageMemory(device_, out.handle, out.allocation.memory, out.allocation.offset), "vkBindImageMemory(3D)");

    VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    iv.image = out.handle;
    iv.viewType = VK_IMAGE_VIEW_TYPE_3D;
    iv.format = format;
    iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_check(vkCreateImageView(device_, &iv, nullptr, &out.view), "vkCreateImageView(3D)");
    return out;
}

void VulkanContext::destroy_image(GpuImage& image) {
    if (image.view && device_) vkDestroyImageView(device_, image.view, nullptr);
    if (image.handle && device_) vkDestroyImage(device_, image.handle, nullptr);
    allocator_.free(image.allocation);
    image = {};
}

VkShaderModule VulkanContext::create_shader_module(std::span<const std::uint32_t> spirv) const {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = spirv.size_bytes();
    ci.pCode = spirv.data();
    VkShaderModule mod{};
    vk_check(vkCreateShaderModule(device_, &ci, nullptr, &mod), "vkCreateShaderModule");
    return mod;
}

void VulkanContext::submit_immediate(const std::function<void(VkCommandBuffer)>& record) {
    vk_check(vkResetCommandPool(device_, immediate_pool_, 0), "reset immediate pool");
    VkCommandBuffer cmd{};
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = immediate_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(device_, &ai, &cmd), "alloc immediate cmd");

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "begin immediate cmd");
    record(cmd);
    vk_check(vkEndCommandBuffer(cmd), "end immediate cmd");

    vk_check(vkResetFences(device_, 1, &immediate_fence_), "reset immediate fence");
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    vk_check(vkQueueSubmit2(queue_, 1, &si, immediate_fence_), "submit immediate");
    vk_check(vkWaitForFences(device_, 1, &immediate_fence_, VK_TRUE, UINT64_MAX), "wait immediate");
}

void VulkanContext::image_barrier(VkCommandBuffer cmd, VkImage image,
                                  VkImageLayout old_layout, VkImageLayout new_layout,
                                  VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                  VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                                  VkImageAspectFlags aspect) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, 1, 0, 1};

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace caelosph
