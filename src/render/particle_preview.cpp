#include "render/particle_preview.hpp"
#include "render/descriptor_pools.hpp"
#include "scene_spirv.hpp"
#include <SDL3/SDL.h>
#include <spng.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace caelosph {
namespace {
struct ParticlePush {
    std::array<float, 16> view_proj;
    std::array<float, 4> cam_pos_size;
    std::array<float, 4> cam_right_mode;
    std::array<float, 4> cam_up_exp;
    std::array<float, 4> sun_dir_flags;
};
static_assert(sizeof(ParticlePush) == 128);

struct SurfVertPush {
    std::array<float, 16> view_proj;
    std::array<float, 4> cam_pos_size;
    std::array<float, 4> cam_right_znear;
    std::array<float, 4> cam_up_zfar;
    std::array<float, 4> cam_fwd_mul;
};
static_assert(sizeof(SurfVertPush) == 128);

struct BilateralPush {
    std::int32_t width, height;
    std::int32_t dir_x, dir_y;
    std::int32_t radius_px;
    float range_scale;
};
static_assert(sizeof(BilateralPush) == 24);

struct ResolvePush {
    std::array<float, 4> cam_pos_tan;
    std::array<float, 4> cam_right_asp;
    std::array<float, 4> cam_up_exp;
    std::array<float, 4> cam_fwd_near;
    std::array<float, 4> sun_dir_far;
    std::array<float, 4> flags_mode;
};
static_assert(sizeof(ResolvePush) == 96);

struct SkyPush {
    std::array<float, 4> cam_fwd_tan;
    std::array<float, 4> cam_right_asp;
    std::array<float, 4> cam_up_exp;
};
static_assert(sizeof(SkyPush) == 48);

struct GridPush {
    std::array<float, 16> view_proj;
    std::array<float, 4> cam_pos;
};
static_assert(sizeof(GridPush) == 80);

struct BhSplatPush {
    std::array<float, 4> bh_pos_rs;
    std::array<float, 4> grid_extents;
};
static_assert(sizeof(BhSplatPush) == 32);

struct BhResolvePush {
    std::array<float, 4> params;
};
static_assert(sizeof(BhResolvePush) == 16);

struct KerrPush {
    std::array<float, 4> cam_pos_rs;
    std::array<float, 4> bh_pos_spin;
    std::array<float, 4> cam_fwd_tan;
    std::array<float, 4> cam_right_asp;
    std::array<float, 4> cam_up_exp;
    std::array<float, 4> render_params;
    std::array<float, 4> vol_extents;
};
static_assert(sizeof(KerrPush) == 112);

constexpr std::uint32_t kBhVolNX = 128u;
constexpr std::uint32_t kBhVolNY = 32u;
constexpr std::uint32_t kBhVolNZ = 128u;
constexpr float kBhVolHalfXZ = 18.0f; // in R_s units
constexpr float kBhVolHalfY  = 4.5f;  // in R_s units

void vk_check(VkResult r, const char* op) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(op) + " failed: " + std::to_string(r));
}

void barrier_layers(VkCommandBuffer cmd, VkImage image, std::uint32_t layers,
                    VkImageLayout old_layout, VkImageLayout new_layout,
                    VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                    VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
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
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

bool decode_png_rgba8(const std::filesystem::path& path, std::uint32_t& out_w, std::uint32_t& out_h,
                      std::vector<unsigned char>& out_rgba) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz <= 0) return false;
    std::vector<unsigned char> raw(static_cast<std::size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(raw.data()), sz);

    spng_ctx* sctx = spng_ctx_new(0);
    if (!sctx) return false;
    spng_ihdr ihdr{};
    std::size_t out_size = 0;
    bool ok = (spng_set_png_buffer(sctx, raw.data(), raw.size()) == 0) &&
              (spng_get_ihdr(sctx, &ihdr) == 0) &&
              (spng_decoded_image_size(sctx, SPNG_FMT_RGBA8, &out_size) == 0);
    if (ok) {
        std::vector<unsigned char> decoded(out_size);
        if (spng_decode_image(sctx, decoded.data(), decoded.size(), SPNG_FMT_RGBA8, 0) == 0) {
            out_w = ihdr.width;
            out_h = ihdr.height;
            out_rgba = std::move(decoded);
        } else {
            ok = false;
        }
    }
    spng_ctx_free(sctx);
    return ok;
}

std::filesystem::path find_asset(const char* filename) {
    if (const char* base = SDL_GetBasePath()) {
        const std::filesystem::path exe_dir(base);
        std::error_code ec;
        auto p1 = exe_dir / "assets" / filename;
        if (std::filesystem::exists(p1, ec)) return p1;
        auto p2 = exe_dir / ".." / ".." / ".." / "assets" / filename;
        if (std::filesystem::exists(p2, ec)) return p2;
    }
    auto p3 = std::filesystem::path("assets") / filename;
    std::error_code ec;
    if (std::filesystem::exists(p3, ec)) return p3;
    return {};
}
} // namespace

void ParticlePreviewRenderer::initialize(VulkanContext& ctx) {
    ctx_ = &ctx;
    VkDevice dev = ctx_->device();

    // Samplers
    {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vk_check(vkCreateSampler(dev, &sci, nullptr, &linear_wrap_sampler_), "create linear sampler");

        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vk_check(vkCreateSampler(dev, &sci, nullptr, &linear_clamp_sampler_), "create linear clamp sampler");

        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        vk_check(vkCreateSampler(dev, &sci, nullptr, &nearest_clamp_sampler_), "create nearest sampler");
    }

    // 1) Particle & Depth SSBO layout (5 SSBOs)
    {
        std::array<VkDescriptorSetLayoutBinding, 5> b{};
        for (std::uint32_t i = 0; i < 5; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 5;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &particle_set_layout_);
    }

    // 2) Splat layout (5 SSBOs + lin_depth + meta)
    {
        std::array<VkDescriptorSetLayoutBinding, 7> b{};
        for (std::uint32_t i = 0; i < 5; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        }
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 7;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &splat_set_layout_);
    }

    // 3) Bilateral compute layout (depth_in, meta, depth_out)
    {
        std::array<VkDescriptorSetLayoutBinding, 3> b{{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 3;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &bilateral_set_layout_);
    }

    // 4) Resolve layout (depth, meta, uv, phys, planet_array, pos_mass, lbvh_nodes)
    {
        std::array<VkDescriptorSetLayoutBinding, 7> b{{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 7;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &resolve_set_layout_);
    }

    // 5) Skybox layout (starmap sampler)
    {
        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 1;
        ci.pBindings = &b;
        descriptor_pools::create_layout(dev, &ci, nullptr, &sky_set_layout_);
    }

    // 6) Kerr Black Hole SPH Voxel Splat layout (4 particle SSBOs + voxel accum SSBO)
    {
        std::array<VkDescriptorSetLayoutBinding, 5> b{};
        for (std::uint32_t i = 0; i < 5; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 5;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &bh_splat_set_layout_);
    }

    // 7) Kerr Black Hole Voxel Resolve layout (voxel accum SSBO + 3D RGBA16F storage image)
    {
        std::array<VkDescriptorSetLayoutBinding, 2> b{{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 2;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &bh_resolve_set_layout_);
    }

    // 8) Kerr Black Hole RK4 Fragment layout (2K starmap + 3D SPH volume sampler)
    {
        std::array<VkDescriptorSetLayoutBinding, 2> b{{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 2;
        ci.pBindings = b.data();
        descriptor_pools::create_layout(dev, &ci, nullptr, &bh_kerr_set_layout_);
    }

    // Descriptor pool & set allocation
    std::array<VkDescriptorPoolSize, 3> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         48},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 40},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          12},
    }};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = 20;
    pci.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
    pci.pPoolSizes = pool_sizes.data();
    descriptor_pools::create_pool(dev, &pci, nullptr, &desc_pool_);

    auto alloc_pair = [&](VkDescriptorSetLayout layout, std::array<VkDescriptorSet, 2>& out) {
        std::array<VkDescriptorSetLayout, 2> ls{layout, layout};
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = desc_pool_;
        ai.descriptorSetCount = 2;
        ai.pSetLayouts = ls.data();
        descriptor_pools::allocate(dev, &ai, out.data());
    };
    alloc_pair(particle_set_layout_,  particle_sets_);
    alloc_pair(splat_set_layout_,     splat_sets_);
    alloc_pair(bilateral_set_layout_, bilateral_sets_);
    alloc_pair(resolve_set_layout_,   resolve_sets_);
    alloc_pair(bh_splat_set_layout_,  bh_splat_sets_);

    auto alloc_one = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = desc_pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        descriptor_pools::allocate(dev, &ai, &out);
    };
    alloc_one(sky_set_layout_,        sky_set_);
    alloc_one(bh_resolve_set_layout_, bh_resolve_set_);
    alloc_one(bh_kerr_set_layout_,    bh_kerr_set_);

    load_starmap_texture();
    load_planet_texture_array();
    create_black_hole_resources();
    create_pipelines();
    create_grid_geometry();
    ensure_surface_targets(ctx_->extent());
}

void ParticlePreviewRenderer::load_starmap_texture() {
    VkDevice dev = ctx_->device();
    std::uint32_t w = 1, h = 1;
    std::vector<unsigned char> rgba(4, 0);
    has_starmap_ = false;

    const auto path = find_asset("starmap_2020_2k.png");
    if (!path.empty()) {
        has_starmap_ = decode_png_rgba8(path, w, h, rgba);
    }
    if (!has_starmap_) {
        std::cerr << "[CaeloSPH] Optional starmap_2020_2k.png not found; using fallback background.\n";
    }

    sky_image_ = ctx_->create_image_2d({w, h}, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

    GpuBuffer staging = ctx_->create_buffer(rgba.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    std::memcpy(staging.allocation.mapped, rgba.data(), rgba.size());
    ctx_->allocator().flush(staging.allocation);

    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        VulkanContext::image_barrier(cmd, sky_image_.handle,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, staging.handle, sky_image_.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VulkanContext::image_barrier(cmd, sky_image_.handle,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
    ctx_->destroy_buffer(staging);

    VkDescriptorImageInfo dii{linear_wrap_sampler_, sky_image_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = sky_set_;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &dii;
    vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
}

void ParticlePreviewRenderer::load_planet_texture_array() {
    constexpr std::uint32_t kLayers = 5;
    const std::array<const char*, kLayers> files = {
        "earth_2k.png",
        "mercury_2k.png",
        "mars_2k.png",
        "moon_2k.png",
        "jupiter_2k.png",
    };
    const std::array<std::array<unsigned char, 4>, kLayers> fallback_cols = {{
        {55, 110, 185, 255},
        {135, 130, 125, 255},
        {175, 95, 58, 255},
        {150, 150, 154, 255},
        {195, 165, 130, 255},
    }};

    std::uint32_t target_w = 0, target_h = 0;
    std::array<std::vector<unsigned char>, kLayers> layers_data;
    std::array<bool, kLayers> loaded{};

    for (std::uint32_t i = 0; i < kLayers; ++i) {
        const auto path = find_asset(files[i]);
        std::uint32_t w = 0, h = 0;
        if (!path.empty() && decode_png_rgba8(path, w, h, layers_data[i])) {
            if (target_w == 0) {
                target_w = w;
                target_h = h;
                loaded[i] = true;
            } else if (w == target_w && h == target_h) {
                loaded[i] = true;
            }
        }
    }

    has_planet_maps_ = (target_w > 0 && target_h > 0);
    if (!has_planet_maps_) {
        target_w = 4;
        target_h = 2;
    }

    const VkDeviceSize layer_bytes = static_cast<VkDeviceSize>(target_w) * target_h * 4ull;
    const VkDeviceSize total_bytes = layer_bytes * kLayers;
    GpuBuffer staging = ctx_->create_buffer(total_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

    auto* dst_base = static_cast<unsigned char*>(staging.allocation.mapped);
    for (std::uint32_t i = 0; i < kLayers; ++i) {
        unsigned char* dst = dst_base + i * layer_bytes;
        if (loaded[i]) {
            std::memcpy(dst, layers_data[i].data(), layer_bytes);
        } else {
            for (std::size_t p = 0; p < static_cast<std::size_t>(target_w) * target_h; ++p) {
                std::memcpy(dst + p * 4, fallback_cols[i].data(), 4);
            }
        }
    }
    ctx_->allocator().flush(staging.allocation);

    planet_array_image_ = ctx_->create_image_2d_array({target_w, target_h}, kLayers, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        barrier_layers(cmd, planet_array_image_.handle, kLayers,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kLayers};
        region.imageExtent = {target_w, target_h, 1};
        vkCmdCopyBufferToImage(cmd, staging.handle, planet_array_image_.handle,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        barrier_layers(cmd, planet_array_image_.handle, kLayers,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
    ctx_->destroy_buffer(staging);
}

void ParticlePreviewRenderer::destroy_surface_targets() {
    if (!ctx_) return;
    ctx_->destroy_image(surf_depth_img_);
    ctx_->destroy_image(surf_depth_lin_);
    ctx_->destroy_image(surf_depth_tmp_);
    ctx_->destroy_image(surf_meta_img_);
    ctx_->destroy_image(surf_attr_uv_);
    ctx_->destroy_image(surf_attr_phys_);
    surf_extent_ = {};
}

void ParticlePreviewRenderer::ensure_surface_targets(VkExtent2D extent) {
    if (!ctx_ || extent.width == 0 || extent.height == 0) return;
    if (surf_extent_.width == extent.width && surf_extent_.height == extent.height && surf_depth_lin_) return;

    ctx_->wait_idle();
    destroy_surface_targets();
    surf_extent_ = extent;

    surf_depth_img_ = ctx_->create_image_2d(extent, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    surf_depth_lin_ = ctx_->create_image_2d(extent, VK_FORMAT_R32_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    surf_depth_tmp_ = ctx_->create_image_2d(extent, VK_FORMAT_R32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    surf_meta_img_ = ctx_->create_image_2d(extent, VK_FORMAT_R32_UINT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    surf_attr_uv_ = ctx_->create_image_2d(extent, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    surf_attr_phys_ = ctx_->create_image_2d(extent, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    update_surface_descriptors();
}

void ParticlePreviewRenderer::update_surface_descriptors() {
    if (!ctx_ || !surf_depth_lin_) return;
    VkDevice dev = ctx_->device();

    const VkDescriptorImageInfo lin_ro{nearest_clamp_sampler_, surf_depth_lin_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo tmp_ro{nearest_clamp_sampler_, surf_depth_tmp_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo meta_ro{nearest_clamp_sampler_, surf_meta_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo uv_ro{nearest_clamp_sampler_, surf_attr_uv_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo phys_ro{nearest_clamp_sampler_, surf_attr_phys_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo lin_rw{VK_NULL_HANDLE, surf_depth_lin_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo tmp_rw{VK_NULL_HANDLE, surf_depth_tmp_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo planets_ro{linear_wrap_sampler_, planet_array_image_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    // Bilateral ping-pong sets (0: lin -> tmp, 1: tmp -> lin)
    std::array<VkWriteDescriptorSet, 6> bwrites{};
    bwrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bilateral_sets_[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lin_ro, nullptr, nullptr};
    bwrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bilateral_sets_[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &meta_ro, nullptr, nullptr};
    bwrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bilateral_sets_[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &tmp_rw, nullptr, nullptr};
    bwrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bilateral_sets_[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &tmp_ro, nullptr, nullptr};
    bwrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bilateral_sets_[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &meta_ro, nullptr, nullptr};
    bwrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bilateral_sets_[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &lin_rw, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, static_cast<std::uint32_t>(bwrites.size()), bwrites.data(), 0, nullptr);

    if (!banks_bound_) return;

    for (std::uint32_t b = 0; b < 2u; ++b) {
        const auto& buf = cached_banks_[b];
        std::array<VkDescriptorBufferInfo, 5> ssbo{{
            {buf.pos_mass,  0, buf.pos_mass_size},
            {buf.vel_h,     0, buf.vel_h_size},
            {buf.thermo,    0, buf.thermo_size},
            {buf.mat_flags, 0, buf.mat_flags_size},
            {buf.visual,    0, buf.visual_size},
        }};

        // Splat set (5 SSBOs + lin_depth + meta)
        std::array<VkWriteDescriptorSet, 7> sw{};
        for (std::uint32_t i = 0; i < 5; ++i) {
            sw[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, splat_sets_[b], i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ssbo[i], nullptr};
        }
        sw[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, splat_sets_[b], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lin_ro, nullptr, nullptr};
        sw[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, splat_sets_[b], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &meta_ro, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, static_cast<std::uint32_t>(sw.size()), sw.data(), 0, nullptr);

        // Resolve set (depth, meta, uv, phys, planet_array, pos_mass, lbvh)
        std::array<VkWriteDescriptorSet, 7> rw{};
        rw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lin_ro, nullptr, nullptr};
        rw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &meta_ro, nullptr, nullptr};
        rw[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &uv_ro, nullptr, nullptr};
        rw[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &phys_ro, nullptr, nullptr};
        rw[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &planets_ro, nullptr, nullptr};
        rw[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ssbo[0], nullptr};
        rw[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resolve_sets_[b], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cached_lbvh_, nullptr};
        vkUpdateDescriptorSets(dev, static_cast<std::uint32_t>(rw.size()), rw.data(), 0, nullptr);
    }
}

void ParticlePreviewRenderer::bind_solver_banks(const GpuSphSolver& solver) {
    banks_bound_ = false;
    render_only_banks_ = solver.render_only();
    if (!ctx_ || solver.particle_count() == 0) return;

    cached_lbvh_ = solver.lbvh_nodes_info();
    for (std::uint32_t b = 0; b < 2u; ++b) {
        const auto buffers = solver.bank_buffers(b);
        cached_banks_[b] = buffers;
        std::array<VkDescriptorBufferInfo, 5> infos{{
            {buffers.pos_mass,  0, buffers.pos_mass_size},
            {buffers.vel_h,     0, buffers.vel_h_size},
            {buffers.thermo,    0, buffers.thermo_size},
            {buffers.mat_flags, 0, buffers.mat_flags_size},
            {buffers.visual,    0, buffers.visual_size},
        }};
        std::array<VkWriteDescriptorSet, 5> writes{};
        for (std::uint32_t i = 0; i < 5; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = particle_sets_[b];
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(ctx_->device(), static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);

        // Bind particle bank + voxel accumulator for Kerr Black Hole 3D SPH splat
        if (bh_voxel_accum_) {
            std::array<VkDescriptorBufferInfo, 5> bh_infos{{
                {buffers.pos_mass,       0, buffers.pos_mass_size},
                {buffers.vel_h,          0, buffers.vel_h_size},
                {buffers.thermo,         0, buffers.thermo_size},
                {buffers.mat_flags,      0, buffers.mat_flags_size},
                {bh_voxel_accum_.handle, 0, bh_voxel_accum_.size},
            }};
            std::array<VkWriteDescriptorSet, 5> bh_w{};
            for (std::uint32_t i = 0; i < 5; ++i) {
                bh_w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                bh_w[i].dstSet = bh_splat_sets_[b];
                bh_w[i].dstBinding = i;
                bh_w[i].descriptorCount = 1;
                bh_w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bh_w[i].pBufferInfo = &bh_infos[i];
            }
            vkUpdateDescriptorSets(ctx_->device(), static_cast<std::uint32_t>(bh_w.size()), bh_w.data(), 0, nullptr);
        }
    }
    banks_bound_ = true;
    update_surface_descriptors();
}

void ParticlePreviewRenderer::create_black_hole_resources() {
    VkDevice dev = ctx_->device();
    const VkDeviceSize accum_bytes = static_cast<VkDeviceSize>(kBhVolNX) * kBhVolNY * kBhVolNZ * 2ull * sizeof(std::uint32_t);
    bh_voxel_accum_ = ctx_->create_buffer(accum_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    bh_volume_img_ = ctx_->create_image_3d(
        {kBhVolNX, kBhVolNY, kBhVolNZ},
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    // Initialize 3D volume layout cleanly to SHADER_READ_ONLY_OPTIMAL
    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        VulkanContext::image_barrier(cmd, bh_volume_img_.handle,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });

    // Write resolve compute descriptor set (accum SSBO -> 3D storage image)
    VkDescriptorBufferInfo accum_bi{bh_voxel_accum_.handle, 0, bh_voxel_accum_.size};
    VkDescriptorImageInfo vol_rw{VK_NULL_HANDLE, bh_volume_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    std::array<VkWriteDescriptorSet, 2> rw{};
    rw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bh_resolve_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &accum_bi, nullptr};
    rw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bh_resolve_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vol_rw, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, static_cast<std::uint32_t>(rw.size()), rw.data(), 0, nullptr);

    // Write Kerr fragment descriptor set (2K starmap + 3D SPH volume sampler)
    VkDescriptorImageInfo sky_ro{linear_wrap_sampler_, sky_image_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo vol_ro{linear_clamp_sampler_, bh_volume_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    std::array<VkWriteDescriptorSet, 2> kw{};
    kw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bh_kerr_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sky_ro, nullptr, nullptr};
    kw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bh_kerr_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &vol_ro, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, static_cast<std::uint32_t>(kw.size()), kw.data(), 0, nullptr);
}

void ParticlePreviewRenderer::shutdown() {
    if (!ctx_ || !ctx_->device()) return;
    VkDevice dev = ctx_->device();
    ctx_->wait_idle();

    destroy_surface_targets();
    ctx_->destroy_buffer(bh_voxel_accum_);
    ctx_->destroy_image(bh_volume_img_);
    ctx_->destroy_buffer(grid_vb_);
    ctx_->destroy_image(sky_image_);
    ctx_->destroy_image(planet_array_image_);

    if (linear_wrap_sampler_) vkDestroySampler(dev, linear_wrap_sampler_, nullptr);
    if (linear_clamp_sampler_) vkDestroySampler(dev, linear_clamp_sampler_, nullptr);
    if (nearest_clamp_sampler_) vkDestroySampler(dev, nearest_clamp_sampler_, nullptr);

    auto kill_p = [&](VkPipeline& p, VkPipelineLayout& pl) {
        if (p) vkDestroyPipeline(dev, p, nullptr);
        if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
        p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE;
    };
    kill_p(sky_pipeline_, sky_pipe_layout_);
    kill_p(bh_splat_pipeline_, bh_splat_pipe_layout_);
    kill_p(bh_resolve_pipeline_, bh_resolve_pipe_layout_);
    kill_p(bh_kerr_pipeline_, bh_kerr_pipe_layout_);
    kill_p(grid_pipeline_, grid_pipe_layout_);
    if (particle_pipeline_solid_) vkDestroyPipeline(dev, particle_pipeline_solid_, nullptr);
    if (particle_pipeline_add_) vkDestroyPipeline(dev, particle_pipeline_add_, nullptr);
    if (particle_pipe_layout_) vkDestroyPipelineLayout(dev, particle_pipe_layout_, nullptr);
    kill_p(surf_depth_pipeline_, surf_depth_pipe_layout_);
    kill_p(surf_splat_pipeline_, surf_splat_pipe_layout_);
    kill_p(surf_bilateral_pipeline_, surf_bilateral_pipe_layout_);
    kill_p(surf_resolve_pipeline_, surf_resolve_pipe_layout_);

    if (desc_pool_) descriptor_pools::destroy_pool(dev, desc_pool_, nullptr);
    if (sky_set_layout_) descriptor_pools::destroy_layout(dev, sky_set_layout_, nullptr);
    if (bh_splat_set_layout_) descriptor_pools::destroy_layout(dev, bh_splat_set_layout_, nullptr);
    if (bh_resolve_set_layout_) descriptor_pools::destroy_layout(dev, bh_resolve_set_layout_, nullptr);
    if (bh_kerr_set_layout_) descriptor_pools::destroy_layout(dev, bh_kerr_set_layout_, nullptr);
    if (particle_set_layout_) descriptor_pools::destroy_layout(dev, particle_set_layout_, nullptr);
    if (splat_set_layout_) descriptor_pools::destroy_layout(dev, splat_set_layout_, nullptr);
    if (bilateral_set_layout_) descriptor_pools::destroy_layout(dev, bilateral_set_layout_, nullptr);
    if (resolve_set_layout_) descriptor_pools::destroy_layout(dev, resolve_set_layout_, nullptr);

    linear_wrap_sampler_ = VK_NULL_HANDLE;
    linear_clamp_sampler_ = VK_NULL_HANDLE;
    nearest_clamp_sampler_ = VK_NULL_HANDLE;
    particle_pipeline_solid_ = VK_NULL_HANDLE;
    particle_pipeline_add_ = VK_NULL_HANDLE;
    particle_pipe_layout_ = VK_NULL_HANDLE;
    desc_pool_ = VK_NULL_HANDLE;
    sky_set_layout_ = VK_NULL_HANDLE;
    bh_splat_set_layout_ = VK_NULL_HANDLE;
    bh_resolve_set_layout_ = VK_NULL_HANDLE;
    bh_kerr_set_layout_ = VK_NULL_HANDLE;
    particle_set_layout_ = VK_NULL_HANDLE;
    splat_set_layout_ = VK_NULL_HANDLE;
    bilateral_set_layout_ = VK_NULL_HANDLE;
    resolve_set_layout_ = VK_NULL_HANDLE;
    banks_bound_ = false;
    ctx_ = nullptr;
}

void ParticlePreviewRenderer::create_pipelines() {
    VkDevice dev = ctx_->device();
    const VkFormat color_fmt = ctx_->swapchain_format();
    const VkFormat depth_fmt = ctx_->depth_format();

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    std::array<VkDynamicState, 2> dyn_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states.data();

    VkPipelineVertexInputStateCreateInfo empty_vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo tri_ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    tri_ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineRenderingCreateInfo swap_prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    swap_prci.colorAttachmentCount = 1;
    swap_prci.pColorAttachmentFormats = &color_fmt;
    swap_prci.depthAttachmentFormat = depth_fmt;

    // 1) Skybox Pipeline
    {
        VkPushConstantRange spcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SkyPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &sky_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &spcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &sky_pipe_layout_);

        VkShaderModule sv = ctx_->create_shader_module(shaders::skybox_vert);
        VkShaderModule sf = ctx_->create_shader_module(shaders::skybox_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, sv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, sf, "main", nullptr},
        }};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &swap_prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &empty_vi; ci.pInputAssemblyState = &tri_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = sky_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &sky_pipeline_), "create sky pipeline");
        vkDestroyShaderModule(dev, sv, nullptr);
        vkDestroyShaderModule(dev, sf, nullptr);
    }

    // 2) Smooth Surface Pass 1: Sphere Depth + Meta
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(SurfVertPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &particle_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &surf_depth_pipe_layout_);

        VkShaderModule dv = ctx_->create_shader_module(shaders::surf_depth_vert);
        VkShaderModule df = ctx_->create_shader_module(shaders::surf_depth_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, dv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, df, "main", nullptr},
        }};
        std::array<VkFormat, 2> fmts{VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT};
        VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        prci.colorAttachmentCount = 2; prci.pColorAttachmentFormats = fmts.data();
        prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        std::array<VkPipelineColorBlendAttachmentState, 2> cbas{};
        cbas[0].colorWriteMask = 0xF;
        cbas[1].colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas.data(), {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &empty_vi; ci.pInputAssemblyState = &tri_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = surf_depth_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &surf_depth_pipeline_), "create surf_depth pipeline");
        vkDestroyShaderModule(dev, dv, nullptr);
        vkDestroyShaderModule(dev, df, nullptr);
    }

    // 3) Smooth Surface Pass 2: EWA Weighted Advected UV + Phys Accumulation (Additive)
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(SurfVertPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &splat_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &surf_splat_pipe_layout_);

        VkShaderModule sv = ctx_->create_shader_module(shaders::surf_splat_vert);
        VkShaderModule sf = ctx_->create_shader_module(shaders::surf_splat_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, sv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, sf, "main", nullptr},
        }};
        std::array<VkFormat, 2> fmts{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
        VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        prci.colorAttachmentCount = 2; prci.pColorAttachmentFormats = fmts.data();

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState add_cba{};
        add_cba.blendEnable = VK_TRUE;
        add_cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; add_cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE; add_cba.colorBlendOp = VK_BLEND_OP_ADD;
        add_cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; add_cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; add_cba.alphaBlendOp = VK_BLEND_OP_ADD;
        add_cba.colorWriteMask = 0xF;
        std::array<VkPipelineColorBlendAttachmentState, 2> cbas{add_cba, add_cba};
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, cbas.data(), {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &empty_vi; ci.pInputAssemblyState = &tri_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = surf_splat_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &surf_splat_pipeline_), "create surf_splat pipeline");
        vkDestroyShaderModule(dev, sv, nullptr);
        vkDestroyShaderModule(dev, sf, nullptr);
    }

    // 4) Smooth Surface Pass 3: Bilateral Depth Filter Compute Pipeline
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BilateralPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &bilateral_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &surf_bilateral_pipe_layout_);

        VkShaderModule cm = ctx_->create_shader_module(shaders::surf_bilateral_comp);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cm, "main", nullptr};
        ci.layout = surf_bilateral_pipe_layout_;
        vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &surf_bilateral_pipeline_), "create bilateral pipeline");
        vkDestroyShaderModule(dev, cm, nullptr);
    }

    // 5) Smooth Surface Pass 4: Deferred 2K Textured + LBVH Shadow Resolve
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ResolvePush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &resolve_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &surf_resolve_pipe_layout_);

        VkShaderModule rv = ctx_->create_shader_module(shaders::surf_resolve_vert);
        VkShaderModule rf = ctx_->create_shader_module(shaders::surf_resolve_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, rv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, rf, "main", nullptr},
        }};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;

        VkPipelineColorBlendAttachmentState cba{};
        // Resolve outputs fractional coverage only at the outer particle mask.
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &swap_prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &empty_vi; ci.pInputAssemblyState = &tri_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = surf_resolve_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &surf_resolve_pipeline_), "create surf_resolve pipeline");
        vkDestroyShaderModule(dev, rv, nullptr);
        vkDestroyShaderModule(dev, rf, nullptr);
    }

    // 6) Direct Particle & Soft Thermal Plume Pipelines
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ParticlePush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &particle_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &particle_pipe_layout_);

        VkShaderModule pv = ctx_->create_shader_module(shaders::particles_vert);
        VkShaderModule pf = ctx_->create_shader_module(shaders::particles_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pf, "main", nullptr},
        }};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba_solid{};
        cba_solid.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba_solid, {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &swap_prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &empty_vi; ci.pInputAssemblyState = &tri_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = particle_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &particle_pipeline_solid_), "create solid particle pipeline");

        VkPipelineColorBlendAttachmentState cba_add{};
        cba_add.blendEnable = VK_TRUE;
        cba_add.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; cba_add.dstColorBlendFactor = VK_BLEND_FACTOR_ONE; cba_add.colorBlendOp = VK_BLEND_OP_ADD;
        cba_add.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba_add.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba_add.alphaBlendOp = VK_BLEND_OP_ADD;
        cba_add.colorWriteMask = 0xF;
        cb.pAttachments = &cba_add;
        ds.depthWriteEnable = VK_FALSE;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &particle_pipeline_add_), "create additive particle pipeline");
        vkDestroyShaderModule(dev, pv, nullptr);
        vkDestroyShaderModule(dev, pf, nullptr);
    }

    // 7) Reference Grid Pipeline
    {
        VkPushConstantRange gpcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GridPush)};
        VkPipelineLayoutCreateInfo gplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        gplci.pushConstantRangeCount = 1; gplci.pPushConstantRanges = &gpcr;
        descriptor_pools::create_pipeline_layout(dev, &gplci, nullptr, &grid_pipe_layout_);

        VkShaderModule gv = ctx_->create_shader_module(shaders::grid_vert);
        VkShaderModule gf = ctx_->create_shader_module(shaders::grid_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, gv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, gf, "main", nullptr},
        }};
        VkVertexInputBindingDescription vbd{0, sizeof(GridVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        std::array<VkVertexInputAttributeDescription, 2> attrs{{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 12},
        }};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbd;
        vi.vertexAttributeDescriptionCount = 2; vi.pVertexAttributeDescriptions = attrs.data();

        VkPipelineInputAssemblyStateCreateInfo line_ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        line_ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &swap_prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &vi; ci.pInputAssemblyState = &line_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = grid_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &grid_pipeline_), "create grid pipeline");
        vkDestroyShaderModule(dev, gv, nullptr);
        vkDestroyShaderModule(dev, gf, nullptr);
    }

    // 8) Kerr Black Hole SPH Voxel Splat & Resolve Compute Pipelines + NPGS Kerr RK4 Graphics Pipeline
    {
        VkPushConstantRange spcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BhSplatPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &bh_splat_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &spcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &bh_splat_pipe_layout_);

        VkShaderModule cs = ctx_->create_shader_module(shaders::bh_voxel_splat_comp);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
        ci.layout = bh_splat_pipe_layout_;
        vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &bh_splat_pipeline_), "create bh splat pipeline");
        vkDestroyShaderModule(dev, cs, nullptr);
    }
    {
        VkPushConstantRange rpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BhResolvePush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &bh_resolve_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &rpcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &bh_resolve_pipe_layout_);

        VkShaderModule cs = ctx_->create_shader_module(shaders::bh_voxel_resolve_comp);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cs, "main", nullptr};
        ci.layout = bh_resolve_pipe_layout_;
        vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &bh_resolve_pipeline_), "create bh resolve pipeline");
        vkDestroyShaderModule(dev, cs, nullptr);
    }
    {
        VkPushConstantRange kpcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(KerrPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &bh_kerr_set_layout_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &kpcr;
        descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &bh_kerr_pipe_layout_);

        VkShaderModule kv = ctx_->create_shader_module(shaders::skybox_vert);
        VkShaderModule kf = ctx_->create_shader_module(shaders::blackhole_kerr_frag);
        std::array<VkPipelineShaderStageCreateInfo, 2> st{{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, kv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, kf, "main", nullptr},
        }};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {}};

        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &swap_prci; ci.stageCount = 2; ci.pStages = st.data();
        ci.pVertexInputState = &empty_vi; ci.pInputAssemblyState = &tri_ia;
        ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dyn;
        ci.layout = bh_kerr_pipe_layout_;
        vk_check(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &bh_kerr_pipeline_), "create bh kerr pipeline");
        vkDestroyShaderModule(dev, kv, nullptr);
        vkDestroyShaderModule(dev, kf, nullptr);
    }
}

void ParticlePreviewRenderer::create_grid_geometry() {
    std::vector<GridVertex> verts;
    const int half = 16;
    const float extent = static_cast<float>(half);
    for (int i = -half; i <= half; ++i) {
        const float f = static_cast<float>(i);
        const bool major = (i % 2 == 0);
        const float alpha = (i == 0) ? 0.0f : (major ? 0.24f : 0.08f);
        if (alpha > 0.0f) {
            verts.push_back({-extent, f, 0.0f, 0.60f, 0.72f, 0.85f, alpha});
            verts.push_back({ extent, f, 0.0f, 0.60f, 0.72f, 0.85f, alpha});
            verts.push_back({f, -extent, 0.0f, 0.60f, 0.72f, 0.85f, alpha});
            verts.push_back({f,  extent, 0.0f, 0.60f, 0.72f, 0.85f, alpha});
        }
    }
    verts.push_back({-extent, 0.0f, 0.0f, 0.90f, 0.36f, 0.36f, 0.45f});
    verts.push_back({ extent, 0.0f, 0.0f, 0.90f, 0.36f, 0.36f, 0.45f});
    verts.push_back({0.0f, -extent, 0.0f, 0.36f, 0.85f, 0.50f, 0.45f});
    verts.push_back({0.0f,  extent, 0.0f, 0.36f, 0.85f, 0.50f, 0.45f});
    verts.push_back({0.0f, 0.0f, -2.0f, 0.45f, 0.65f, 1.00f, 0.45f});
    verts.push_back({0.0f, 0.0f,  2.0f, 0.45f, 0.65f, 1.00f, 0.45f});

    grid_vertex_count_ = static_cast<std::uint32_t>(verts.size());
    const VkDeviceSize bytes = verts.size() * sizeof(GridVertex);
    grid_vb_ = ctx_->create_buffer(bytes,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ctx_->upload_to_buffer(grid_vb_, verts.data(), bytes);
}

void ParticlePreviewRenderer::record_surface_prepass(VkCommandBuffer cmd, VkExtent2D extent, const Camera& camera,
                                                     std::uint32_t active_bank, std::uint32_t particle_count,
                                                     const RenderSettings& settings) {
    // Kerr Black Hole pre-pass: splat live GPU SPH accretion disk particles into 128x32x128 RGBA16F 3D volume
    if (settings.black_hole_active && banks_bound_ && particle_count > 0 && active_bank < 2u && bh_voxel_accum_ && bh_volume_img_) {
        vkCmdFillBuffer(cmd, bh_voxel_accum_.handle, 0, VK_WHOLE_SIZE, 0u);

        VkMemoryBarrier2 tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        tb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        tb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        tb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        tb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        VkDependencyInfo tdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        tdep.memoryBarrierCount = 1;
        tdep.pMemoryBarriers = &tb;
        vkCmdPipelineBarrier2(cmd, &tdep);

        const float a_phys = std::clamp(settings.kerr_spin, -0.985f, 0.985f) * 0.5f;
        const float r_horizon = 0.5f + std::sqrt(std::max(0.0f, 0.25f - a_phys * a_phys));
        BhSplatPush sp{};
        sp.bh_pos_rs = {settings.bh_pos_sim[0], settings.bh_pos_sim[1], settings.bh_pos_sim[2], settings.bh_rs_sim};
        sp.grid_extents = {kBhVolHalfXZ, kBhVolHalfY, static_cast<float>(particle_count), r_horizon};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bh_splat_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bh_splat_pipe_layout_,
            0, 1, &bh_splat_sets_[active_bank], 0, nullptr);
        vkCmdPushConstants(cmd, bh_splat_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cmd, (particle_count + 255u) / 256u, 1u, 1u);

        VkMemoryBarrier2 cb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        cb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        cb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        cb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        cb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        VkDependencyInfo cdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        cdep.memoryBarrierCount = 1;
        cdep.pMemoryBarriers = &cb;
        vkCmdPipelineBarrier2(cmd, &cdep);

        VulkanContext::image_barrier(cmd, bh_volume_img_.handle,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        BhResolvePush rp{};
        rp.params = {static_cast<float>(particle_count), 1.0f, 0.0f, 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bh_resolve_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bh_resolve_pipe_layout_,
            0, 1, &bh_resolve_set_, 0, nullptr);
        vkCmdPushConstants(cmd, bh_resolve_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
        vkCmdDispatch(cmd, kBhVolNX / 8u, kBhVolNY / 4u, kBhVolNZ / 8u);

        VulkanContext::image_barrier(cmd, bh_volume_img_.handle,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        return;
    }

    if (!settings.smooth_surface || settings.additive_blend || !banks_bound_ || particle_count == 0 ||
        !surf_depth_lin_ || surf_extent_.width != extent.width || surf_extent_.height != extent.height) {
        return;
    }

    const double aspect = static_cast<double>(extent.width) / static_cast<double>(extent.height);
    const auto vp_mat = camera.view_proj_relative(aspect);
    const auto cam_p = camera.world_position().to_float3();
    const auto cr = camera.right.to_float3();
    const auto cu = camera.up.to_float3();
    const auto cf = camera.forward.to_float3();

    VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, extent};

    // --- Pass 1: True 3D Sphere Depth + Front Body/Tex Meta ---
    VulkanContext::image_barrier(cmd, surf_depth_lin_.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VulkanContext::image_barrier(cmd, surf_meta_img_.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VulkanContext::image_barrier(cmd, surf_depth_img_.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);

    std::array<VkRenderingAttachmentInfo, 2> c_att{};
    c_att[0] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    c_att[0].imageView = surf_depth_lin_.view;
    c_att[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    c_att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    c_att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    c_att[0].clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};

    c_att[1] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    c_att[1].imageView = surf_meta_img_.view;
    c_att[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    c_att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    c_att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    c_att[1].clearValue.color.uint32[0] = 0xFFFFFFFFu;

    VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    d_att.imageView = surf_depth_img_.view;
    d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    d_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    d_att.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = scissor;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 2;
    ri.pColorAttachments = c_att.data();
    ri.pDepthAttachment = &d_att;

    SurfVertPush svp{};
    svp.view_proj       = vp_mat;
    svp.cam_pos_size    = {cam_p[0], cam_p[1], cam_p[2], settings.particle_size};
    svp.cam_right_znear = {cr[0], cr[1], cr[2], static_cast<float>(camera.near_plane)};
    svp.cam_up_zfar     = {cu[0], cu[1], cu[2], static_cast<float>(camera.far_plane)};
    svp.cam_fwd_mul     = {cf[0], cf[1], cf[2], 1.50f};

    vkCmdBeginRendering(cmd, &ri);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, surf_depth_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, surf_depth_pipe_layout_,
        0, 1, &particle_sets_[active_bank], 0, nullptr);
    vkCmdPushConstants(cmd, surf_depth_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(svp), &svp);
    vkCmdDraw(cmd, 6, particle_count, 0, 0);
    vkCmdEndRendering(cmd);

    // Transition Pass 1 outputs to readable
    VulkanContext::image_barrier(cmd, surf_depth_lin_.handle,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    VulkanContext::image_barrier(cmd, surf_meta_img_.handle,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // --- Pass 2: EWA Weighted Advected Surface UV & Physical Attributes ---
    VulkanContext::image_barrier(cmd, surf_attr_uv_.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VulkanContext::image_barrier(cmd, surf_attr_phys_.handle,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    c_att[0].imageView = surf_attr_uv_.view;
    c_att[1].imageView = surf_attr_phys_.view;
    c_att[1].clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    ri.pDepthAttachment = nullptr;

    svp.cam_fwd_mul[3] = 2.15f; // Wider smooth EWA kernel blends advected UVs seamlessly across particles!

    vkCmdBeginRendering(cmd, &ri);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, surf_splat_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, surf_splat_pipe_layout_,
        0, 1, &splat_sets_[active_bank], 0, nullptr);
    vkCmdPushConstants(cmd, surf_splat_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(svp), &svp);
    vkCmdDraw(cmd, 6, particle_count, 0, 0);
    vkCmdEndRendering(cmd);

    VulkanContext::image_barrier(cmd, surf_attr_uv_.handle,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    VulkanContext::image_barrier(cmd, surf_attr_phys_.handle,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // --- Pass 3: 2x Separable Narrow-Range Bilateral Depth Smoothing (H -> V -> H -> V) ---
    const std::uint32_t gx = (extent.width + 15u) / 16u;
    const std::uint32_t gy = (extent.height + 15u) / 16u;
    const int rad = std::clamp(settings.smooth_radius_px, 2, 16);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, surf_bilateral_pipeline_);

    for (int iter = 0; iter < 2; ++iter) {
        // Horizontal: lin -> tmp
        VulkanContext::image_barrier(cmd, surf_depth_tmp_.handle,
            (iter == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        BilateralPush bp{static_cast<std::int32_t>(extent.width), static_cast<std::int32_t>(extent.height),
                         1, 0, rad, 0.14f};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, surf_bilateral_pipe_layout_,
            0, 1, &bilateral_sets_[0], 0, nullptr);
        vkCmdPushConstants(cmd, surf_bilateral_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp), &bp);
        vkCmdDispatch(cmd, gx, gy, 1);

        VulkanContext::image_barrier(cmd, surf_depth_tmp_.handle,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        VulkanContext::image_barrier(cmd, surf_depth_lin_.handle,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // Vertical: tmp -> lin
        bp.dir_x = 0;
        bp.dir_y = 1;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, surf_bilateral_pipe_layout_,
            0, 1, &bilateral_sets_[1], 0, nullptr);
        vkCmdPushConstants(cmd, surf_bilateral_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp), &bp);
        vkCmdDispatch(cmd, gx, gy, 1);

        VulkanContext::image_barrier(cmd, surf_depth_lin_.handle,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
}

void ParticlePreviewRenderer::draw(VkCommandBuffer cmd, VkExtent2D extent, const Camera& camera,
                                   std::uint32_t active_bank, std::uint32_t particle_count,
                                   const RenderSettings& settings) {
    if (extent.width == 0 || extent.height == 0) return;
    const double aspect = static_cast<double>(extent.width) / static_cast<double>(extent.height);
    const auto vp = camera.view_proj_relative(aspect);
    const auto cam_p = camera.world_position().to_float3();
    const auto cf = camera.forward.to_float3();
    const auto cr = camera.right.to_float3();
    const auto cu = camera.up.to_float3();
    const float tan_half = static_cast<float>(std::tan(0.5 * camera.vertical_fov_deg * (kPi / 180.0)));
    const Vec3 sun = Vec3{0.78, -0.52, 0.35}.normalized();
    const auto sun_f = sun.to_float3();

    // Kerr Black Hole relativistic RK4 raytracing pass (replaces flat skybox + unbent gas pass)
    if (settings.black_hole_active && banks_bound_ && particle_count > 0 && bh_kerr_pipeline_) {
        KerrPush kpc{};
        kpc.cam_pos_rs    = {cam_p[0], cam_p[1], cam_p[2], settings.bh_rs_sim};
        kpc.bh_pos_spin   = {settings.bh_pos_sim[0], settings.bh_pos_sim[1], settings.bh_pos_sim[2], settings.kerr_spin};
        kpc.cam_fwd_tan   = {cf[0], cf[1], cf[2], tan_half};
        kpc.cam_right_asp = {cr[0], cr[1], cr[2], static_cast<float>(aspect)};
        kpc.cam_up_exp    = {cu[0], cu[1], cu[2], settings.exposure};
        kpc.render_params = {
            has_starmap_ ? settings.sky_intensity : -settings.sky_intensity,
            settings.bh_quality,
            settings.bh_beaming,
            settings.bh_time_s
        };
        kpc.vol_extents   = {
            kBhVolHalfXZ,
            kBhVolHalfY,
            static_cast<float>(settings.color_mode),
            settings.show_skybox ? 1.0f : 0.0f
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bh_kerr_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bh_kerr_pipe_layout_,
            0, 1, &bh_kerr_set_, 0, nullptr);
        vkCmdPushConstants(cmd, bh_kerr_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(kpc), &kpc);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        if (settings.show_grid && grid_vb_) {
            GridPush gpc{};
            gpc.view_proj = vp;
            gpc.cam_pos = {cam_p[0], cam_p[1], cam_p[2], 0.0f};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grid_pipeline_);
            vkCmdPushConstants(cmd, grid_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(gpc), &gpc);
            const VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &grid_vb_.handle, &offset);
            vkCmdDraw(cmd, grid_vertex_count_, 1, 0, 0);
        }
        return;
    }

    // 1) NASA 2K Milky Way & Starfield Skybox
    if (settings.show_skybox) {
        SkyPush spc{};
        spc.cam_fwd_tan   = {cf[0], cf[1], cf[2], tan_half};
        spc.cam_right_asp = {cr[0], cr[1], cr[2], static_cast<float>(aspect)};
        spc.cam_up_exp    = {cu[0], cu[1], cu[2], has_starmap_ ? settings.sky_intensity : -settings.sky_intensity};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipe_layout_,
            0, 1, &sky_set_, 0, nullptr);
        vkCmdPushConstants(cmd, sky_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(spc), &spc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }

    // 2) Smooth 2K-Textured Planetary Isosurface Resolve (writes exact smoothed depth!)
    const bool use_smooth = settings.smooth_surface && !settings.additive_blend &&
                            banks_bound_ && particle_count > 0 &&
                            surf_depth_lin_ && surf_extent_.width == extent.width && surf_extent_.height == extent.height;
    if (use_smooth) {
        ResolvePush rpc{};
        rpc.cam_pos_tan   = {cam_p[0], cam_p[1], cam_p[2], tan_half};
        rpc.cam_right_asp = {cr[0], cr[1], cr[2], static_cast<float>(aspect)};
        rpc.cam_up_exp    = {cu[0], cu[1], cu[2], settings.exposure};
        rpc.cam_fwd_near  = {cf[0], cf[1], cf[2], static_cast<float>(camera.near_plane)};
        rpc.sun_dir_far   = {sun_f[0], sun_f[1], sun_f[2], static_cast<float>(camera.far_plane)};
        rpc.flags_mode    = {
            static_cast<float>(settings.color_mode),
            static_cast<float>(particle_count),
            has_planet_maps_ ? 1.0f : 0.0f,
            settings.eclipse_shadows && !render_only_banks_ ? 1.0f : 0.0f
        };

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, surf_resolve_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, surf_resolve_pipe_layout_,
            0, 1, &resolve_sets_[active_bank], 0, nullptr);
        vkCmdPushConstants(cmd, surf_resolve_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    } else if (particle_count > 0 && banks_bound_ && active_bank < 2u && !settings.additive_blend) {
        // Discrete particle fallback if user toggles Smooth Isosurface OFF
        ParticlePush ppc{};
        ppc.view_proj      = vp;
        ppc.cam_pos_size   = {cam_p[0], cam_p[1], cam_p[2], settings.particle_size};
        ppc.cam_right_mode = {cr[0], cr[1], cr[2], static_cast<float>(settings.color_mode)};
        ppc.cam_up_exp     = {cu[0], cu[1], cu[2], settings.exposure};
        ppc.sun_dir_flags  = {sun_f[0], sun_f[1], sun_f[2], 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_pipeline_solid_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_pipe_layout_,
            0, 1, &particle_sets_[active_bank], 0, nullptr);
        vkCmdPushConstants(cmd, particle_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ppc), &ppc);
        vkCmdDraw(cmd, 6, particle_count, 0, 0);
    }

    // 3) Reference Grid (depth-tested cleanly against the smooth planets!)
    if (settings.show_grid && grid_vb_) {
        GridPush gpc{};
        gpc.view_proj = vp;
        gpc.cam_pos = {cam_p[0], cam_p[1], cam_p[2], 0.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grid_pipeline_);
        vkCmdPushConstants(cmd, grid_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(gpc), &gpc);
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &grid_vb_.handle, &offset);
        vkCmdDraw(cmd, grid_vertex_count_, 1, 0, 0);
    }

    // 4) Soft Additive Thermal Vapor Plumes & Luminous Gas/Star Presets (depth-tested against smooth planets!)
    if (particle_count > 0 && banks_bound_ && active_bank < 2u) {
        ParticlePush ppc{};
        ppc.view_proj      = vp;
        ppc.cam_pos_size   = {cam_p[0], cam_p[1], cam_p[2], settings.particle_size};
        ppc.cam_right_mode = {cr[0], cr[1], cr[2], static_cast<float>(settings.color_mode)};
        ppc.cam_up_exp     = {cu[0], cu[1], cu[2], settings.exposure};
        ppc.sun_dir_flags  = {sun_f[0], sun_f[1], sun_f[2], 1.0f};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_pipeline_add_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_pipe_layout_,
            0, 1, &particle_sets_[active_bank], 0, nullptr);
        vkCmdPushConstants(cmd, particle_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ppc), &ppc);
        vkCmdDraw(cmd, 6, particle_count, 0, 0);
    }
}

} // namespace caelosph
