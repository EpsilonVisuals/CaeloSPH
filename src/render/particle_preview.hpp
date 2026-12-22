#pragma once
#include "app/camera.hpp"
#include "gpu/sph_solver.hpp"
#include "render/vulkan_context.hpp"
#include <array>
#include <cstdint>

namespace caelosph {

enum class ColorMode : int {
    Realistic   = 0,
    Temperature = 1,
    Velocity    = 2,
    Density     = 3,
    Material    = 4,
};

struct RenderSettings {
    ColorMode color_mode{ColorMode::Realistic};
    float particle_size{1.15f};
    float exposure{1.15f};
    float sky_intensity{1.0f};
    int smooth_radius_px{8};
    bool smooth_surface{true};
    bool eclipse_shadows{true};
    bool show_grid{true};
    bool show_skybox{true};
    bool additive_blend{false};

    // Kerr Black Hole (NPGS Kerr-Schild RK4 + Live SPH 3D Volume)
    bool black_hole_active{false};
    float kerr_spin{0.85f};        // Dimensionless spin a* in [-0.98, 0.98]
    float bh_quality{1.0f};        // RK4 integration quality (0.5..2.0)
    float bh_beaming{1.0f};        // Relativistic Doppler beaming strength (0.0..1.5)
    float bh_rs_sim{0.55f};        // Schwarzschild radius R_s in simulation units
    std::array<float, 3> bh_pos_sim{0.0f, 0.0f, 0.0f};
    float bh_time_s{0.0f};         // Animated accretion inflow time
};

class ParticlePreviewRenderer {
public:
    ParticlePreviewRenderer() = default;
    ~ParticlePreviewRenderer() { shutdown(); }
    ParticlePreviewRenderer(const ParticlePreviewRenderer&) = delete;
    ParticlePreviewRenderer& operator=(const ParticlePreviewRenderer&) = delete;

    void initialize(VulkanContext& ctx);
    void shutdown();

    // Bind both ping-pong SSBO banks + LBVH once after GpuSphSolver::upload_cloud (GPU idle).
    void bind_solver_banks(const GpuSphSolver& solver);

    // Ensure offscreen smooth-surface targets match the swapchain extent (call outside command recording).
    void ensure_surface_targets(VkExtent2D extent);

    // Pre-pass recorded BEFORE swapchain dynamic rendering:
    // Sphere depth -> EWA advected attribute splat -> Separable narrow-range bilateral depth smoothing.
    void record_surface_prepass(VkCommandBuffer cmd, VkExtent2D extent, const Camera& camera,
                                std::uint32_t active_bank, std::uint32_t particle_count,
                                const RenderSettings& settings);

    // Main pass recorded INSIDE swapchain dynamic rendering:
    // NASA 2K Milky Way skybox -> Smooth 2K-textured planetary resolve (or discrete fallback) -> Grid -> Soft thermal plumes.
    void draw(VkCommandBuffer cmd, VkExtent2D extent, const Camera& camera,
              std::uint32_t active_bank, std::uint32_t particle_count, const RenderSettings& settings);

private:
    struct GridVertex {
        float x, y, z;
        float r, g, b, a;
    };

    void create_pipelines();
    void create_black_hole_resources();
    void create_grid_geometry();
    void load_starmap_texture();
    void load_planet_texture_array();
    void destroy_surface_targets();
    void update_surface_descriptors();

    VulkanContext* ctx_{};
    VkDescriptorPool desc_pool_{};

    // Particle / depth / splat SSBO sets (2 ping-pong banks)
    VkDescriptorSetLayout particle_set_layout_{};
    std::array<VkDescriptorSet, 2> particle_sets_{};
    VkDescriptorSetLayout splat_set_layout_{};
    std::array<VkDescriptorSet, 2> splat_sets_{};
    VkDescriptorSetLayout bilateral_set_layout_{};
    std::array<VkDescriptorSet, 2> bilateral_sets_{}; // 0: lin->tmp, 1: tmp->lin
    VkDescriptorSetLayout resolve_set_layout_{};
    std::array<VkDescriptorSet, 2> resolve_sets_{};
    bool banks_bound_{false};
    bool render_only_banks_{false};

    // Cached bank/LBVH buffer info so resize can re-write surface descriptors cleanly
    std::array<ActiveParticleBuffers, 2> cached_banks_{};
    VkDescriptorBufferInfo cached_lbvh_{};

    // Skybox & 2K Planet 2D Texture Array
    VkDescriptorSetLayout sky_set_layout_{};
    VkDescriptorSet sky_set_{};
    VkSampler linear_wrap_sampler_{};
    VkSampler linear_clamp_sampler_{};
    VkSampler nearest_clamp_sampler_{};
    GpuImage sky_image_;
    bool has_starmap_{false};
    GpuImage planet_array_image_;
    bool has_planet_maps_{false};

    // Offscreen Screen-Space Smooth Isosurface targets
    VkExtent2D surf_extent_{};
    GpuImage surf_depth_img_;     // D32_SFLOAT
    GpuImage surf_depth_lin_;     // R32_SFLOAT (ping / final smooth)
    GpuImage surf_depth_tmp_;     // R32_SFLOAT (pong)
    GpuImage surf_meta_img_;      // R32_UINT (tex | body<<8 | mat<<16)
    GpuImage surf_attr_uv_;       // RGBA16F (weighted advected init_dir + weight)
    GpuImage surf_attr_phys_;     // RGBA16F (weighted temp, speed, density, shell)

    // Pipelines
    VkPipelineLayout particle_pipe_layout_{};
    VkPipeline particle_pipeline_solid_{};
    VkPipeline particle_pipeline_add_{};

    VkPipelineLayout surf_depth_pipe_layout_{};
    VkPipeline surf_depth_pipeline_{};
    VkPipelineLayout surf_splat_pipe_layout_{};
    VkPipeline surf_splat_pipeline_{};
    VkPipelineLayout surf_bilateral_pipe_layout_{};
    VkPipeline surf_bilateral_pipeline_{};
    VkPipelineLayout surf_resolve_pipe_layout_{};
    VkPipeline surf_resolve_pipeline_{};

    VkPipelineLayout sky_pipe_layout_{};
    VkPipeline sky_pipeline_{};

    // Kerr Black Hole (NPGS RK4 + Live SPH 3D Voxel Splat)
    VkDescriptorSetLayout bh_splat_set_layout_{};
    std::array<VkDescriptorSet, 2> bh_splat_sets_{};
    VkDescriptorSetLayout bh_resolve_set_layout_{};
    VkDescriptorSet bh_resolve_set_{};
    VkDescriptorSetLayout bh_kerr_set_layout_{};
    VkDescriptorSet bh_kerr_set_{};
    VkPipelineLayout bh_splat_pipe_layout_{};
    VkPipeline bh_splat_pipeline_{};
    VkPipelineLayout bh_resolve_pipe_layout_{};
    VkPipeline bh_resolve_pipeline_{};
    VkPipelineLayout bh_kerr_pipe_layout_{};
    VkPipeline bh_kerr_pipeline_{};
    GpuBuffer bh_voxel_accum_;
    GpuImage bh_volume_img_;

    VkPipelineLayout grid_pipe_layout_{};
    VkPipeline grid_pipeline_{};
    GpuBuffer grid_vb_;
    std::uint32_t grid_vertex_count_{};
};

} // namespace caelosph
