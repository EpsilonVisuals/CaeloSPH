#pragma once
#include "caelosph/body_setup.hpp"
#include "caelosph/cpu_sph_solver.hpp"
#include "caelosph/particle_state.hpp"
#include "render/vulkan_context.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace caelosph {

struct SimStatsSample {
    double sim_time_s{};
    double dt_s{};
    double momentum_si{};          // |P| [kg m s^-1]
    double angular_momentum_si{};  // |L| [kg m^2 s^-1]
    double kinetic_energy_j{};     // E_k [J]
    double potential_energy_j{};   // E_p [J]
    double thermal_energy_j{};     // E_th [J]
    double total_energy_j{};       // E_k + E_p + E_th [J]
    double max_speed_km_s{};
    std::array<std::uint32_t, 16> rad_hist{};
    std::array<std::uint32_t, 16> spd_hist{};
};

struct ActiveParticleBuffers {
    VkBuffer pos_mass{};
    VkBuffer vel_h{};
    VkBuffer thermo{};
    VkBuffer mat_flags{};
    VkBuffer visual{};
    VkDeviceSize pos_mass_size{};
    VkDeviceSize vel_h_size{};
    VkDeviceSize thermo_size{};
    VkDeviceSize mat_flags_size{};
    VkDeviceSize visual_size{};
    std::uint32_t count{};
    std::uint64_t generation{}; // increments whenever active bank or cloud changes
};

class GpuSphSolver {
public:
    GpuSphSolver() = default;
    ~GpuSphSolver() { shutdown(); }
    GpuSphSolver(const GpuSphSolver&) = delete;
    GpuSphSolver& operator=(const GpuSphSolver&) = delete;

    void initialize(VulkanContext& ctx);
    void shutdown();

    // Upload initial cloud and compute t=0 forces, LBVH, and initial statistics.
    void upload_cloud(const ParticleCloud& cloud, const SceneSetup& setup, bool render_only = false);

    // CPU mode: no GPU physics dispatches; stable-bank upload for rendering and UI telemetry.
    void update_cpu_snapshot(const CpuSphSolver& cpu, std::uint64_t step_count);
    bool render_only() const { return render_only_; }

    // Build cloud from SceneSetup with per-body isolated GPU hydrostatic relaxation
    // (cached per body physical signature so changing impact position/velocity is instant).
    // When setup.impact_target.active is set on a 2-planet collision, automatically recomputes
    // exact 2-body Keplerian initial positions & velocities using the actual post-relaxation radii.
    ParticleCloud build_relaxed_cloud(SceneSetup& setup, bool relax_planets,
                                      int relax_steps, bool force_recompute = false);
    void clear_relax_cache() { relax_cache_.clear(); }

    // Record one full KDK physical step into cmd (must run outside dynamic rendering).
    // Note: flips active_bank_ after Morton reorder; caller calls readback_stats() after GPU finishes.
    void record_step(VkCommandBuffer cmd, float relax_damping = 1.0f);

    // Synchronously run 1 step (used by automated numerical verification & relaxation).
    void step_sync(float relax_damping = 1.0f);

    // Profile one full step with per-stage Vulkan GPU timestamps (returns formatted breakdown string).
    std::string profile_step_gpu();

    // Readback workgroup-reduced stats from host-visible stats buffer (call after frame fence wait).
    void collect_stats();

    // Readback full current particle cloud (sorted back by original particle_id).
    ParticleCloud readback_full_cloud();

    // Readback current particle positions & accelerations sorted back by original particle_id (for testing).
    void readback_for_verification(std::vector<GpuPosMass>& out_pos,
                                   std::vector<GpuAccelDuDt>& out_acc);

    double last_relax_ms() const { return last_relax_ms_; }
    double last_relax_residual_km_s() const { return last_relax_residual_km_s_; }
    bool last_scene_relaxed() const { return last_scene_relaxed_; }

    ActiveParticleBuffers active_buffers() const;
    ActiveParticleBuffers bank_buffers(std::uint32_t bank) const;
    std::uint32_t active_bank_index() const { return active_bank_; }
    VkDescriptorBufferInfo lbvh_nodes_info() const { return {buf_lbvh_nodes_.handle, 0, buf_lbvh_nodes_.size}; }
    std::uint32_t particle_count() const { return count_; }
    std::uint64_t step_counter() const { return step_counter_; }
    double sim_time_s() const { return sim_time_s_; }
    double current_dt_s() const { return static_cast<double>(current_dt_sim_) * units_.time_s; }
    const UnitScale& units() const { return units_; }
    const SimStatsSample& latest_stats() const { return latest_stats_; }
    const std::vector<SimStatsSample>& history() const { return history_; }

    // Live tunable parameters
    float bh_theta{0.55f};
    float cfl_factor{0.25f};
    float alpha_visc{1.0f};
    float beta_visc{2.0f};
    float softening_scale{0.45f};
    float dt_multiplier{1.0f};
    bool enable_sph{true};

private:
    struct ParticleBank {
        GpuBuffer pos_mass;
        GpuBuffer vel_h;
        GpuBuffer thermo;
        GpuBuffer mat_flags;
        GpuBuffer visual;
        GpuBuffer accel_dudt;
    };

    struct alignas(16) GpuSimParams {
        std::uint32_t count{};
        std::uint32_t enable_sph{};
        std::uint32_t num_groups{};
        std::uint32_t radix_shift{};

        float dt{};
        float bh_theta{};
        float softening_scale{};
        float alpha_visc{};

        float beta_visc{};
        float cfl_factor{};
        float density_scale_si{};
        float energy_scale_si{};

        float pressure_scale_si{};
        float velocity_scale_si{};
        float h_min{};
        float h_max{};
    };
    static_assert(sizeof(GpuSimParams) == 64);

    struct alignas(16) GpuWorkgroupStats {
        float mom_ek[4];
        float ang_ep[4];
        float eth_dt_vmax[4];
        std::uint32_t rad_hist[16];
        std::uint32_t spd_hist[16];
    };
    static_assert(sizeof(GpuWorkgroupStats) == 176);

    void create_pipelines();
    void destroy_sim_buffers();
    void update_descriptors();
    void update_params_ubo();
    void record_tree_and_forces(VkCommandBuffer cmd, bool do_kick, float relax_damping = 1.0f);
    static void compute_barrier(VkCommandBuffer cmd);

    struct RelaxedTemplate {
        ParticleCloud cloud;
        double residual_km_s{};
        double eq_radius_sim{};
    };
    std::unordered_map<std::string, RelaxedTemplate> relax_cache_;
    double last_relax_ms_{0.0};
    double last_relax_residual_km_s_{0.0};
    bool last_scene_relaxed_{false};

    VulkanContext* ctx_{};
    std::uint32_t count_{};
    std::uint32_t num_groups_{};
    std::uint32_t active_bank_{0};
    std::uint64_t generation_{0};
    std::uint64_t step_counter_{0};
    double sim_time_s_{0.0};
    float current_dt_sim_{0.008f};
    float h_min_sim_{0.01f};
    float h_max_sim_{0.8f};
    UnitScale units_{};
    bool stats_dirty_{false};
    bool render_only_{false};

    SimStatsSample latest_stats_{};
    std::vector<SimStatsSample> history_;

    std::array<ParticleBank, 2> banks_{};
    GpuBuffer ubo_params_;
    GpuBuffer buf_partial_min_;
    GpuBuffer buf_partial_max_;
    GpuBuffer buf_global_bounds_;
    GpuBuffer buf_keys_a_;
    GpuBuffer buf_keys_b_;
    GpuBuffer buf_vals_a_;
    GpuBuffer buf_vals_b_;
    GpuBuffer buf_radix_hist_;
    GpuBuffer buf_radix_block_sums_;
    GpuBuffer buf_lbvh_nodes_;
    GpuBuffer buf_leaf_parent_;
    GpuBuffer buf_aux_sph_;
    GpuBuffer buf_wg_stats_; // host-visible coherent for lightweight readback

    VkDescriptorPool pool_{};

    // Layouts & Pipelines
    VkDescriptorSetLayout layout_drift_{};
    VkDescriptorSetLayout layout_bounds_{};
    VkDescriptorSetLayout layout_morton_{};
    VkDescriptorSetLayout layout_rhist_{};
    VkDescriptorSetLayout layout_rscan_{};
    VkDescriptorSetLayout layout_rscatter_{};
    VkDescriptorSetLayout layout_reorder_{};
    VkDescriptorSetLayout layout_lbvh_build_{};
    VkDescriptorSetLayout layout_lbvh_multi_{};
    VkDescriptorSetLayout layout_gravity_{};
    VkDescriptorSetLayout layout_sph_dens_{};
    VkDescriptorSetLayout layout_sph_force_{};
    VkDescriptorSetLayout layout_kick_stats_{};

    VkPipelineLayout pl_drift_{};
    VkPipelineLayout pl_bounds_{};
    VkPipelineLayout pl_morton_{};
    VkPipelineLayout pl_rhist_{};
    VkPipelineLayout pl_rscan_{};
    VkPipelineLayout pl_rscatter_{};
    VkPipelineLayout pl_reorder_{};
    VkPipelineLayout pl_lbvh_build_{};
    VkPipelineLayout pl_lbvh_multi_{};
    VkPipelineLayout pl_gravity_{};
    VkPipelineLayout pl_sph_dens_{};
    VkPipelineLayout pl_sph_force_{};
    VkPipelineLayout pl_kick_stats_{};

    VkPipeline pipe_drift_{};
    VkPipeline pipe_bounds_{};
    VkPipeline pipe_morton_{};
    VkPipeline pipe_rhist_{};
    VkPipeline pipe_rscan_{};
    VkPipeline pipe_rscatter_{};
    VkPipeline pipe_reorder_{};
    VkPipeline pipe_lbvh_build_{};
    VkPipeline pipe_lbvh_multi_{};
    VkPipeline pipe_gravity_{};
    VkPipeline pipe_sph_dens_{};
    VkPipeline pipe_sph_force_{};
    VkPipeline pipe_kick_stats_{};

    // Pre-allocated descriptor sets per bank (0 and 1) + ping-pong radix sets
    std::array<VkDescriptorSet, 2> set_drift_{};
    std::array<VkDescriptorSet, 2> set_bounds_{};
    std::array<VkDescriptorSet, 2> set_morton_{};
    std::array<VkDescriptorSet, 2> set_rhist_{};    // 0: keys_a, 1: keys_b
    VkDescriptorSet set_rscan_{};
    std::array<VkDescriptorSet, 2> set_rscatter_{}; // 0: a->b, 1: b->a
    std::array<VkDescriptorSet, 2> set_reorder_{};  // 0: bank0->bank1, 1: bank1->bank0
    VkDescriptorSet set_lbvh_build_{};
    std::array<VkDescriptorSet, 2> set_lbvh_multi_{};
    std::array<VkDescriptorSet, 2> set_gravity_{};
    std::array<VkDescriptorSet, 2> set_sph_dens_{};
    std::array<VkDescriptorSet, 2> set_sph_force_{};
    std::array<VkDescriptorSet, 2> set_kick_stats_{};
};

} // namespace caelosph
