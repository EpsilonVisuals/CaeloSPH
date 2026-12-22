#include "gpu/sph_solver.hpp"
#include "caelosph/initial_conditions.hpp"
#include "caelosph/math.hpp"
#include "render/descriptor_pools.hpp"
#include "scene_spirv.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace caelosph {
namespace {
constexpr std::uint32_t kWorkgroupSize = 256;

void vk_check(VkResult r, const char* op) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(op) + " failed (VkResult=" + std::to_string(r) + ")");
}

VkDescriptorSetLayout make_layout(VkDevice dev, const std::vector<VkDescriptorType>& types) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(types.size());
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(types.size()); ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = static_cast<std::uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    VkDescriptorSetLayout out{};
    descriptor_pools::create_layout(dev, &ci, nullptr, &out);
    return out;
}

void make_compute_pipeline(VulkanContext& ctx, VkDescriptorSetLayout set_layout, std::uint32_t push_bytes,
                           std::span<const std::uint32_t> spirv,
                           VkPipelineLayout& out_layout, VkPipeline& out_pipe) {
    VkDevice dev = ctx.device();
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout;
    plci.pushConstantRangeCount = push_bytes > 0 ? 1u : 0u;
    plci.pPushConstantRanges = push_bytes > 0 ? &pcr : nullptr;
    descriptor_pools::create_pipeline_layout(dev, &plci, nullptr, &out_layout);

    VkShaderModule mod = ctx.create_shader_module(spirv);
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
    cpci.layout = out_layout;
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_pipe), "vkCreateComputePipelines");
    vkDestroyShaderModule(dev, mod, nullptr);
}

void write_buffers(VkDevice dev, VkDescriptorSet set,
                   const std::vector<std::pair<VkDescriptorType, VkDescriptorBufferInfo>>& items) {
    std::vector<VkWriteDescriptorSet> writes(items.size());
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(items.size()); ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = items[i].first;
        writes[i].pBufferInfo = &items[i].second;
    }
    vkUpdateDescriptorSets(dev, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

VkDescriptorBufferInfo binfo(const GpuBuffer& b) { return {b.handle, 0, b.size}; }
} // namespace

void GpuSphSolver::compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void GpuSphSolver::initialize(VulkanContext& ctx) {
    ctx_ = &ctx;
    ubo_params_ = ctx_->create_buffer(sizeof(GpuSimParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    // CPU physics can start without creating the GPU simulation pipelines.
}

void GpuSphSolver::create_pipelines() {
    VkDevice dev = ctx_->device();
    constexpr auto UBO  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr auto SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;

    layout_drift_      = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO});
    layout_bounds_     = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO});
    layout_morton_     = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO});
    layout_rhist_      = make_layout(dev, {UBO, SSBO, SSBO});
    layout_rscan_      = make_layout(dev, {SSBO, SSBO});
    layout_rscatter_   = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO, SSBO});
    layout_reorder_    = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO});
    layout_lbvh_build_ = make_layout(dev, {UBO, SSBO, SSBO, SSBO});
    layout_lbvh_multi_ = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO});
    layout_gravity_    = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO, SSBO});
    layout_sph_dens_   = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO});
    layout_sph_force_  = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO});
    layout_kick_stats_ = make_layout(dev, {UBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO, SSBO});

    make_compute_pipeline(*ctx_, layout_drift_,      4,  shaders::kdk_drift_comp,         pl_drift_,      pipe_drift_);
    make_compute_pipeline(*ctx_, layout_bounds_,     4,  shaders::bounds_reduce_comp,     pl_bounds_,     pipe_bounds_);
    make_compute_pipeline(*ctx_, layout_morton_,     0,  shaders::morton_code_comp,       pl_morton_,     pipe_morton_);
    make_compute_pipeline(*ctx_, layout_rhist_,      4,  shaders::radix_hist_comp,        pl_rhist_,      pipe_rhist_);
    make_compute_pipeline(*ctx_, layout_rscan_,      8,  shaders::radix_scan_comp,        pl_rscan_,      pipe_rscan_);
    make_compute_pipeline(*ctx_, layout_rscatter_,   4,  shaders::radix_scatter_comp,     pl_rscatter_,   pipe_rscatter_);
    make_compute_pipeline(*ctx_, layout_reorder_,    0,  shaders::reorder_particles_comp, pl_reorder_,    pipe_reorder_);
    make_compute_pipeline(*ctx_, layout_lbvh_build_, 0,  shaders::lbvh_build_comp,        pl_lbvh_build_, pipe_lbvh_build_);
    make_compute_pipeline(*ctx_, layout_lbvh_multi_, 0,  shaders::lbvh_multipole_comp,    pl_lbvh_multi_, pipe_lbvh_multi_);
    make_compute_pipeline(*ctx_, layout_gravity_,    0,  shaders::gravity_bh_comp,        pl_gravity_,    pipe_gravity_);
    make_compute_pipeline(*ctx_, layout_sph_dens_,   0,  shaders::sph_density_comp,       pl_sph_dens_,   pipe_sph_dens_);
    make_compute_pipeline(*ctx_, layout_sph_force_,  0,  shaders::sph_forces_comp,        pl_sph_force_,  pipe_sph_force_);
    make_compute_pipeline(*ctx_, layout_kick_stats_, 8,  shaders::kdk_kick_stats_comp,    pl_kick_stats_, pipe_kick_stats_);

    std::array<VkDescriptorPoolSize, 2> sizes{{
        {UBO,  64},
        {SSBO, 256},
    }};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = 32;
    pci.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    pci.pPoolSizes = sizes.data();
    descriptor_pools::create_pool(dev, &pci, nullptr, &pool_);

    auto alloc = [&](VkDescriptorSetLayout layout) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet out{};
        descriptor_pools::allocate(dev, &ai, &out);
        return out;
    };

    for (int b = 0; b < 2; ++b) {
        set_drift_[b]      = alloc(layout_drift_);
        set_bounds_[b]     = alloc(layout_bounds_);
        set_morton_[b]     = alloc(layout_morton_);
        set_rhist_[b]      = alloc(layout_rhist_);
        set_rscatter_[b]   = alloc(layout_rscatter_);
        set_reorder_[b]    = alloc(layout_reorder_);
        set_lbvh_multi_[b] = alloc(layout_lbvh_multi_);
        set_gravity_[b]    = alloc(layout_gravity_);
        set_sph_dens_[b]   = alloc(layout_sph_dens_);
        set_sph_force_[b]  = alloc(layout_sph_force_);
        set_kick_stats_[b] = alloc(layout_kick_stats_);
    }
    set_rscan_      = alloc(layout_rscan_);
    set_lbvh_build_ = alloc(layout_lbvh_build_);
}

void GpuSphSolver::destroy_sim_buffers() {
    if (!ctx_) return;
    for (auto& bank : banks_) {
        ctx_->destroy_buffer(bank.pos_mass);
        ctx_->destroy_buffer(bank.vel_h);
        ctx_->destroy_buffer(bank.thermo);
        ctx_->destroy_buffer(bank.mat_flags);
        ctx_->destroy_buffer(bank.visual);
        ctx_->destroy_buffer(bank.accel_dudt);
    }
    ctx_->destroy_buffer(buf_partial_min_);
    ctx_->destroy_buffer(buf_partial_max_);
    ctx_->destroy_buffer(buf_global_bounds_);
    ctx_->destroy_buffer(buf_keys_a_);
    ctx_->destroy_buffer(buf_keys_b_);
    ctx_->destroy_buffer(buf_vals_a_);
    ctx_->destroy_buffer(buf_vals_b_);
    ctx_->destroy_buffer(buf_radix_hist_);
    ctx_->destroy_buffer(buf_radix_block_sums_);
    ctx_->destroy_buffer(buf_lbvh_nodes_);
    ctx_->destroy_buffer(buf_leaf_parent_);
    ctx_->destroy_buffer(buf_aux_sph_);
    ctx_->destroy_buffer(buf_wg_stats_);
    count_ = 0;
    num_groups_ = 0;
}

void GpuSphSolver::shutdown() {
    if (!ctx_ || !ctx_->device()) return;
    VkDevice dev = ctx_->device();
    ctx_->wait_idle();

    destroy_sim_buffers();
    ctx_->destroy_buffer(ubo_params_);

    auto kill_pipe = [&](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& dl) {
        if (p)  vkDestroyPipeline(dev, p, nullptr);
        if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
        if (dl) descriptor_pools::destroy_layout(dev, dl, nullptr);
        p = VK_NULL_HANDLE; pl = VK_NULL_HANDLE; dl = VK_NULL_HANDLE;
    };
    kill_pipe(pipe_drift_,      pl_drift_,      layout_drift_);
    kill_pipe(pipe_bounds_,     pl_bounds_,     layout_bounds_);
    kill_pipe(pipe_morton_,     pl_morton_,     layout_morton_);
    kill_pipe(pipe_rhist_,      pl_rhist_,      layout_rhist_);
    kill_pipe(pipe_rscan_,      pl_rscan_,      layout_rscan_);
    kill_pipe(pipe_rscatter_,   pl_rscatter_,   layout_rscatter_);
    kill_pipe(pipe_reorder_,    pl_reorder_,    layout_reorder_);
    kill_pipe(pipe_lbvh_build_, pl_lbvh_build_, layout_lbvh_build_);
    kill_pipe(pipe_lbvh_multi_, pl_lbvh_multi_, layout_lbvh_multi_);
    kill_pipe(pipe_gravity_,    pl_gravity_,    layout_gravity_);
    kill_pipe(pipe_sph_dens_,   pl_sph_dens_,   layout_sph_dens_);
    kill_pipe(pipe_sph_force_,  pl_sph_force_,  layout_sph_force_);
    kill_pipe(pipe_kick_stats_, pl_kick_stats_, layout_kick_stats_);

    if (pool_) {
        descriptor_pools::destroy_pool(dev, pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
    }
    ctx_ = nullptr;
}

void GpuSphSolver::upload_cloud(const ParticleCloud& cloud, const SceneSetup& setup, bool render_only) {
    if (!ctx_) return;
    ctx_->wait_idle();
    destroy_sim_buffers();
    render_only_ = render_only;
    stats_dirty_ = false;
    if (render_only_) last_scene_relaxed_ = false;

    count_ = static_cast<std::uint32_t>(cloud.count());
    active_bank_ = 0;
    step_counter_ = 0;
    sim_time_s_ = 0.0;
    units_ = cloud.units;
    enable_sph = setup.enable_sph;
    bh_theta = static_cast<float>(setup.bh_theta);
    cfl_factor = static_cast<float>(setup.cfl_factor);
    alpha_visc = static_cast<float>(setup.alpha_visc);
    beta_visc = static_cast<float>(setup.beta_visc);
    softening_scale = static_cast<float>(setup.softening_scale);
    history_.clear();
    latest_stats_ = {};

    if (count_ == 0) {
        num_groups_ = 0;
        last_scene_relaxed_ = false;
        return;
    }

    num_groups_ = (count_ + kWorkgroupSize - 1u) / kWorkgroupSize;

    // Estimate sensible h_min / h_max from initial particle smoothing lengths
    float min_h = 1e9f, max_h = 0.0f;
    for (const auto& vh : cloud.vel_h) {
        min_h = std::min(min_h, vh.h);
        max_h = std::max(max_h, vh.h);
    }
    h_min_sim_ = std::max(1e-3f, min_h * 0.35f);
    h_max_sim_ = std::max(h_min_sim_ * 4.0f, max_h * 4.0f);
    current_dt_sim_ = 0.004f;

    const VkBufferUsageFlags dev_ssbo =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    if (render_only_) {
        // Host writes are completed before the next queue submission; wait for previous
        // rendering before changing this stable bank. No tree or compute solver buffers needed.
        const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        auto make = [&](VkDeviceSize bytes) { return ctx_->create_buffer(bytes, dev_ssbo, host, true); };
        for (auto& bank : banks_) {
            bank.pos_mass = make(count_ * sizeof(GpuPosMass));
            bank.vel_h = make(count_ * sizeof(GpuVelH));
            bank.thermo = make(count_ * sizeof(GpuThermo));
            bank.mat_flags = make(count_ * sizeof(GpuMatFlags));
            bank.visual = make(count_ * sizeof(GpuVisual));
        }
        auto copy = [&](GpuBuffer& dst, const void* src) {
            std::memcpy(dst.allocation.mapped, src, static_cast<std::size_t>(dst.size));
            ctx_->allocator().flush(dst.allocation);
        };
        for (auto& bank : banks_) {
            copy(bank.pos_mass, cloud.pos_mass.data()); copy(bank.vel_h, cloud.vel_h.data());
            copy(bank.thermo, cloud.thermo.data()); copy(bank.mat_flags, cloud.mat_flags.data());
            copy(bank.visual, cloud.visual.data());
        }
        // The surface resolve descriptor must be valid even when eclipse tracing is disabled.
        buf_lbvh_nodes_ = make(64);
        std::array<std::uint8_t,64> zero{};
        copy(buf_lbvh_nodes_, zero.data());
        ++generation_;
        return;
    }

    if (!pipe_drift_) create_pipelines();
    for (auto& bank : banks_) {
        bank.pos_mass   = ctx_->create_buffer(count_ * sizeof(GpuPosMass),   dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bank.vel_h      = ctx_->create_buffer(count_ * sizeof(GpuVelH),      dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bank.thermo     = ctx_->create_buffer(count_ * sizeof(GpuThermo),    dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bank.mat_flags  = ctx_->create_buffer(count_ * sizeof(GpuMatFlags),  dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bank.visual     = ctx_->create_buffer(count_ * sizeof(GpuVisual),    dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bank.accel_dudt = ctx_->create_buffer(count_ * sizeof(GpuAccelDuDt), dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    // Upload initial cloud into bank 0
    ctx_->upload_to_buffer(banks_[0].pos_mass,  cloud.pos_mass.data(),  count_ * sizeof(GpuPosMass));
    ctx_->upload_to_buffer(banks_[0].vel_h,     cloud.vel_h.data(),     count_ * sizeof(GpuVelH));
    ctx_->upload_to_buffer(banks_[0].thermo,    cloud.thermo.data(),    count_ * sizeof(GpuThermo));
    ctx_->upload_to_buffer(banks_[0].mat_flags, cloud.mat_flags.data(), count_ * sizeof(GpuMatFlags));
    ctx_->upload_to_buffer(banks_[0].visual,    cloud.visual.data(),    count_ * sizeof(GpuVisual));
    std::vector<GpuAccelDuDt> zero_acc(count_);
    ctx_->upload_to_buffer(banks_[0].accel_dudt, zero_acc.data(), count_ * sizeof(GpuAccelDuDt));

    const std::uint32_t hist_len = 16u * num_groups_;
    const std::uint32_t scan_blocks = std::max(1u, (hist_len + 511u) / 512u);
    const std::uint32_t num_clusters = std::max(1u, (count_ + 7u) / 8u);
    const std::uint32_t total_lbvh_nodes = (num_clusters > 1u) ? (2u * num_clusters - 1u) : 1u;

    buf_partial_min_      = ctx_->create_buffer(num_groups_ * 16ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_partial_max_      = ctx_->create_buffer(num_groups_ * 16ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_global_bounds_    = ctx_->create_buffer(32ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_keys_a_           = ctx_->create_buffer(count_ * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_keys_b_           = ctx_->create_buffer(count_ * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_vals_a_           = ctx_->create_buffer(count_ * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_vals_b_           = ctx_->create_buffer(count_ * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_radix_hist_       = ctx_->create_buffer(hist_len * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_radix_block_sums_ = ctx_->create_buffer(scan_blocks * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_lbvh_nodes_       = ctx_->create_buffer(total_lbvh_nodes * 64ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_leaf_parent_      = ctx_->create_buffer(num_clusters * 4ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    buf_aux_sph_          = ctx_->create_buffer(count_ * 16ull, dev_ssbo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    buf_wg_stats_ = ctx_->create_buffer(num_groups_ * sizeof(GpuWorkgroupStats),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

    update_descriptors();
    update_params_ubo();

    // Evaluate t=0 forces, tree, and initial conserved quantities synchronously
    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        record_tree_and_forces(cmd, false);
    });
    stats_dirty_ = true;
    collect_stats();
    ++generation_;
}

void GpuSphSolver::update_cpu_snapshot(const CpuSphSolver& cpu, std::uint64_t step_count) {
    if (!render_only_ || !ctx_ || cpu.particles().size() != count_)
        throw std::logic_error("Invalid CPU render snapshot");
    ctx_->wait_previous_frame();
    // Convert only the three changing attributes; body IDs and visual coordinates stay fixed.
    auto& bank = banks_[0];
    auto* pos = static_cast<GpuPosMass*>(bank.pos_mass.allocation.mapped);
    auto* vel = static_cast<GpuVelH*>(bank.vel_h.allocation.mapped);
    auto* thermo = static_cast<GpuThermo*>(bank.thermo.allocation.mapped);
    SimStatsSample sample{};
    for (std::size_t i=0;i<cpu.particles().size();++i) {
        const auto& p = cpu.particles()[i];
        pos[i] = {float(p.position.x),float(p.position.y),float(p.position.z),float(p.mass)};
        vel[i] = {float(p.velocity.x),float(p.velocity.y),float(p.velocity.z),float(p.h)};
        thermo[i] = {float(p.density),float(p.internal_energy),float(p.temperature),float(p.pressure)};
        const auto rb = static_cast<std::size_t>(std::clamp(p.position.length()*4.0,0.0,15.0));
        const auto sb = static_cast<std::size_t>(std::clamp(p.velocity.length()*6.4,0.0,15.0));
        ++sample.rad_hist[rb]; ++sample.spd_hist[sb];
    }
    ctx_->allocator().flush(bank.pos_mass.allocation);
    ctx_->allocator().flush(bank.vel_h.allocation);
    ctx_->allocator().flush(bank.thermo.allocation);
    const auto st=cpu.stats();
    step_counter_=step_count; sim_time_s_=st.time_s;
    current_dt_sim_=static_cast<float>(cpu.suggested_dt());
    const double mom_scale=units_.mass_kg*units_.velocity_m_s;
    const double eng_scale=units_.mass_kg*units_.energy_j_kg;
    sample.sim_time_s=st.time_s; sample.dt_s=st.next_dt_s;
    sample.momentum_si=st.momentum.length()*mom_scale;
    sample.angular_momentum_si=st.angular_momentum.length()*mom_scale*units_.length_m;
    sample.kinetic_energy_j=st.kinetic*eng_scale;
    sample.potential_energy_j=st.potential*eng_scale;
    sample.thermal_energy_j=st.thermal*eng_scale;
    sample.total_energy_j=st.total_energy()*eng_scale;
    sample.max_speed_km_s=st.max_speed*units_.velocity_m_s*1e-3;
    latest_stats_=sample;
    if (history_.empty() || step_count%2==0) {
        history_.push_back(sample);
        if(history_.size()>600){
            std::vector<SimStatsSample> compacted;
            for(std::size_t i=0;i<history_.size();i+=2)compacted.push_back(history_[i]);
            history_=std::move(compacted);
        }
    }
    stats_dirty_=false;
}

void GpuSphSolver::update_descriptors() {
    VkDevice dev = ctx_->device();
    constexpr auto UBO  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr auto SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;

    for (int b = 0; b < 2; ++b) {
        const auto& src = banks_[b];
        const auto& dst = banks_[1 - b];

        write_buffers(dev, set_drift_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(src.vel_h)},
            {SSBO, binfo(src.thermo)},
            {SSBO, binfo(src.accel_dudt)},
        });
        write_buffers(dev, set_bounds_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(buf_partial_min_)},
            {SSBO, binfo(buf_partial_max_)},
            {SSBO, binfo(buf_global_bounds_)},
        });
        write_buffers(dev, set_morton_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(buf_global_bounds_)},
            {SSBO, binfo(buf_keys_a_)},
            {SSBO, binfo(buf_vals_a_)},
        });
        write_buffers(dev, set_reorder_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(buf_vals_a_)},
            {SSBO, binfo(src.pos_mass)}, {SSBO, binfo(src.vel_h)}, {SSBO, binfo(src.thermo)},
            {SSBO, binfo(src.mat_flags)}, {SSBO, binfo(src.visual)}, {SSBO, binfo(src.accel_dudt)},
            {SSBO, binfo(dst.pos_mass)}, {SSBO, binfo(dst.vel_h)}, {SSBO, binfo(dst.thermo)},
            {SSBO, binfo(dst.mat_flags)}, {SSBO, binfo(dst.visual)}, {SSBO, binfo(dst.accel_dudt)},
        });
        write_buffers(dev, set_lbvh_multi_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(src.vel_h)},
            {SSBO, binfo(buf_lbvh_nodes_)},
            {SSBO, binfo(buf_leaf_parent_)},
        });
        write_buffers(dev, set_gravity_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(src.vel_h)},
            {SSBO, binfo(buf_lbvh_nodes_)},
            {SSBO, binfo(src.accel_dudt)},
            {SSBO, binfo(buf_aux_sph_)},
        });
        write_buffers(dev, set_sph_dens_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(src.vel_h)},
            {SSBO, binfo(src.thermo)},
            {SSBO, binfo(src.mat_flags)},
            {SSBO, binfo(buf_lbvh_nodes_)},
            {SSBO, binfo(buf_aux_sph_)},
        });
        write_buffers(dev, set_sph_force_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(src.vel_h)},
            {SSBO, binfo(src.thermo)},
            {SSBO, binfo(buf_lbvh_nodes_)},
            {SSBO, binfo(buf_aux_sph_)},
            {SSBO, binfo(src.accel_dudt)},
        });
        write_buffers(dev, set_kick_stats_[b], {
            {UBO, binfo(ubo_params_)},
            {SSBO, binfo(src.pos_mass)},
            {SSBO, binfo(src.vel_h)},
            {SSBO, binfo(src.thermo)},
            {SSBO, binfo(src.mat_flags)},
            {SSBO, binfo(src.accel_dudt)},
            {SSBO, binfo(buf_aux_sph_)},
            {SSBO, binfo(buf_wg_stats_)},
        });
    }

    // Radix sort ping-pong sets (8 passes = even -> final sorted keys/vals end in A!)
    write_buffers(dev, set_rhist_[0], {{UBO, binfo(ubo_params_)}, {SSBO, binfo(buf_keys_a_)}, {SSBO, binfo(buf_radix_hist_)}});
    write_buffers(dev, set_rhist_[1], {{UBO, binfo(ubo_params_)}, {SSBO, binfo(buf_keys_b_)}, {SSBO, binfo(buf_radix_hist_)}});
    write_buffers(dev, set_rscan_,    {{SSBO, binfo(buf_radix_hist_)}, {SSBO, binfo(buf_radix_block_sums_)}});
    write_buffers(dev, set_rscatter_[0], {
        {UBO, binfo(ubo_params_)}, {SSBO, binfo(buf_keys_a_)}, {SSBO, binfo(buf_vals_a_)},
        {SSBO, binfo(buf_radix_hist_)}, {SSBO, binfo(buf_keys_b_)}, {SSBO, binfo(buf_vals_b_)}
    });
    write_buffers(dev, set_rscatter_[1], {
        {UBO, binfo(ubo_params_)}, {SSBO, binfo(buf_keys_b_)}, {SSBO, binfo(buf_vals_b_)},
        {SSBO, binfo(buf_radix_hist_)}, {SSBO, binfo(buf_keys_a_)}, {SSBO, binfo(buf_vals_a_)}
    });
    write_buffers(dev, set_lbvh_build_, {
        {UBO, binfo(ubo_params_)}, {SSBO, binfo(buf_keys_a_)},
        {SSBO, binfo(buf_lbvh_nodes_)}, {SSBO, binfo(buf_leaf_parent_)}
    });
}

void GpuSphSolver::update_params_ubo() {
    GpuSimParams p{};
    p.count = count_;
    p.enable_sph = enable_sph ? 1u : 0u;
    p.num_groups = num_groups_;
    p.radix_shift = 0u;
    p.dt = current_dt_sim_ * std::clamp(dt_multiplier, 0.05f, 3.0f);
    p.bh_theta = std::clamp(bh_theta, 0.1f, 1.2f);
    p.softening_scale = std::clamp(softening_scale, 0.05f, 2.0f);
    p.alpha_visc = alpha_visc;
    p.beta_visc = beta_visc;
    p.cfl_factor = std::clamp(cfl_factor, 0.05f, 0.6f);
    p.density_scale_si = static_cast<float>(units_.density_kg_m3);
    p.energy_scale_si = static_cast<float>(units_.energy_j_kg);
    p.pressure_scale_si = static_cast<float>(units_.pressure_pa);
    p.velocity_scale_si = static_cast<float>(units_.velocity_m_s);
    p.h_min = h_min_sim_;
    p.h_max = h_max_sim_;
    std::memcpy(ubo_params_.allocation.mapped, &p, sizeof(p));
    ctx_->allocator().flush(ubo_params_.allocation);
}

void GpuSphSolver::record_tree_and_forces(VkCommandBuffer cmd, bool do_kick, float relax_damping) {
    // 1) Bounds reduction (stage 0 -> stage 1)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bounds_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_bounds_, 0, 1, &set_bounds_[active_bank_], 0, nullptr);
    std::uint32_t stage = 0u;
    vkCmdPushConstants(cmd, pl_bounds_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &stage);
    vkCmdDispatch(cmd, num_groups_, 1, 1);
    compute_barrier(cmd);

    stage = 1u;
    vkCmdPushConstants(cmd, pl_bounds_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &stage);
    vkCmdDispatch(cmd, 1, 1, 1);
    compute_barrier(cmd);

    // 2) Morton codes -> keys_a, vals_a
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_morton_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_morton_, 0, 1, &set_morton_[active_bank_], 0, nullptr);
    vkCmdDispatch(cmd, num_groups_, 1, 1);
    compute_barrier(cmd);

    // 3) 30-bit 4-bit-per-pass GPU Radix Sort (8 passes: 0,4,8,12,16,20,24,28 -> finishes in keys_a/vals_a)
    const std::uint32_t hist_len = 16u * num_groups_;
    const std::uint32_t scan_blocks = std::max(1u, (hist_len + 511u) / 512u);
    for (std::uint32_t pass = 0; pass < 8u; ++pass) {
        const std::uint32_t shift = pass * 4u;
        const std::uint32_t ping = pass & 1u;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rhist_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rhist_, 0, 1, &set_rhist_[ping], 0, nullptr);
        vkCmdPushConstants(cmd, pl_rhist_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &shift);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        compute_barrier(cmd);

        // 2-level Blelloch exclusive prefix sum over hist_len entries
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rscan_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rscan_, 0, 1, &set_rscan_, 0, nullptr);
        std::uint32_t scan_pc[2] = {hist_len, 0u};
        vkCmdPushConstants(cmd, pl_rscan_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, scan_pc);
        vkCmdDispatch(cmd, scan_blocks, 1, 1);
        compute_barrier(cmd);

        if (scan_blocks > 1u) {
            scan_pc[0] = scan_blocks;
            scan_pc[1] = 1u;
            vkCmdPushConstants(cmd, pl_rscan_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, scan_pc);
            vkCmdDispatch(cmd, 1, 1, 1);
            compute_barrier(cmd);

            scan_pc[0] = hist_len;
            scan_pc[1] = 2u;
            vkCmdPushConstants(cmd, pl_rscan_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, scan_pc);
            vkCmdDispatch(cmd, scan_blocks, 1, 1);
            compute_barrier(cmd);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rscatter_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rscatter_, 0, 1, &set_rscatter_[ping], 0, nullptr);
        vkCmdPushConstants(cmd, pl_rscatter_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &shift);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        compute_barrier(cmd);
    }

    // 4) Reorder particles into Morton order (active_bank -> 1 - active_bank)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_reorder_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_reorder_, 0, 1, &set_reorder_[active_bank_], 0, nullptr);
    vkCmdDispatch(cmd, num_groups_, 1, 1);
    active_bank_ = 1u - active_bank_;
    ++generation_;
    compute_barrier(cmd);

    // 5) Build Karras 16-particle cluster LBVH + parallel cluster summarization & multipole aggregation
    const std::uint32_t num_clusters = std::max(1u, (count_ + 7u) / 8u);
    const std::uint32_t force_groups = (count_ + 127u) / 128u;
    if (count_ >= 2u) {
        if (num_clusters >= 2u) {
            const std::uint32_t node_groups = ((num_clusters - 1u) + kWorkgroupSize - 1u) / kWorkgroupSize;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lbvh_build_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_lbvh_build_, 0, 1, &set_lbvh_build_, 0, nullptr);
            vkCmdDispatch(cmd, node_groups, 1, 1);
            compute_barrier(cmd);
        }

        // 1 workgroup of 16 threads per leaf cluster
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lbvh_multi_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_lbvh_multi_, 0, 1, &set_lbvh_multi_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, num_clusters, 1, 1);
        compute_barrier(cmd);
    }

    // 6) Subgroup-collective Barnes-Hut self-gravity (local_size_x = 128)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gravity_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_gravity_, 0, 1, &set_gravity_[active_bank_], 0, nullptr);
    vkCmdDispatch(cmd, force_groups, 1, 1);
    compute_barrier(cmd);

    // 7-8) Workgroup-collective variable-h SPH density/EOS & hydrodynamic forces (local_size_x = 64)
    if (enable_sph) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_sph_dens_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sph_dens_, 0, 1, &set_sph_dens_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, force_groups, 1, 1);
        compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_sph_force_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sph_force_, 0, 1, &set_sph_force_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, force_groups, 1, 1);
        compute_barrier(cmd);
    }

    // 9) Second half-kick (if do_kick) + workgroup statistics & CFL dt reduction
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_kick_stats_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_kick_stats_, 0, 1, &set_kick_stats_[active_bank_], 0, nullptr);
    struct KickPush {
        std::uint32_t do_kick;
        float relax_damping;
    } kpc{do_kick ? 1u : 0u, relax_damping};
    vkCmdPushConstants(cmd, pl_kick_stats_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kpc), &kpc);
    vkCmdDispatch(cmd, num_groups_, 1, 1);
    compute_barrier(cmd);
}

void GpuSphSolver::record_step(VkCommandBuffer cmd, float relax_damping) {
    if (render_only_) throw std::logic_error("GPU physics called in CPU mode");
    if (count_ == 0) return;
    update_params_ubo();

    // KDK Step 1: half-kick + drift
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_drift_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_drift_, 0, 1, &set_drift_[active_bank_], 0, nullptr);
    const std::uint32_t hold_energy = (relax_damping < 0.999f) ? 1u : 0u;
    vkCmdPushConstants(cmd, pl_drift_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &hold_energy);
    vkCmdDispatch(cmd, num_groups_, 1, 1);
    compute_barrier(cmd);

    // KDK Step 2-9: rebuild LBVH, compute forces, complete second half-kick + stats
    record_tree_and_forces(cmd, true, relax_damping);

    const double step_dt = static_cast<double>(current_dt_sim_ * std::clamp(dt_multiplier, 0.05f, 3.0f)) * units_.time_s;
    sim_time_s_ += step_dt;
    ++step_counter_;
    stats_dirty_ = true;
}

void GpuSphSolver::step_sync(float relax_damping) {
    if (!ctx_ || count_ == 0) return;
    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        record_step(cmd, relax_damping);
    });
    collect_stats();
}

std::string GpuSphSolver::profile_step_gpu() {
    if (!ctx_ || count_ == 0 || render_only_) return {};
    VkDevice dev = ctx_->device();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx_->physical_device(), &props);
    const double ns_per_tick = static_cast<double>(props.limits.timestampPeriod);

    constexpr std::uint32_t kNumQueries = 12;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = kNumQueries;
    VkQueryPool qp{};
    vk_check(vkCreateQueryPool(dev, &qci, nullptr, &qp), "create profile query pool");

    update_params_ubo();
    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        auto stamp = [&](std::uint32_t idx) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, idx);
        };
        vkCmdResetQueryPool(cmd, qp, 0, kNumQueries);
        stamp(0);

        // 0->1: drift
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_drift_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_drift_, 0, 1, &set_drift_[active_bank_], 0, nullptr);
        std::uint32_t zero = 0u;
        vkCmdPushConstants(cmd, pl_drift_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        compute_barrier(cmd);
        stamp(1);

        // 1->2: bounds + morton
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bounds_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_bounds_, 0, 1, &set_bounds_[active_bank_], 0, nullptr);
        std::uint32_t stage = 0u;
        vkCmdPushConstants(cmd, pl_bounds_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &stage);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        compute_barrier(cmd);
        stage = 1u;
        vkCmdPushConstants(cmd, pl_bounds_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &stage);
        vkCmdDispatch(cmd, 1, 1, 1);
        compute_barrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_morton_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_morton_, 0, 1, &set_morton_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        compute_barrier(cmd);
        stamp(2);

        // 2->3: 8-pass radix sort
        const std::uint32_t hist_len = 16u * num_groups_;
        const std::uint32_t scan_blocks = std::max(1u, (hist_len + 511u) / 512u);
        for (std::uint32_t pass = 0; pass < 8u; ++pass) {
            const std::uint32_t shift = pass * 4u;
            const std::uint32_t ping = pass & 1u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rhist_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rhist_, 0, 1, &set_rhist_[ping], 0, nullptr);
            vkCmdPushConstants(cmd, pl_rhist_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &shift);
            vkCmdDispatch(cmd, num_groups_, 1, 1);
            compute_barrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rscan_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rscan_, 0, 1, &set_rscan_, 0, nullptr);
            std::uint32_t scan_pc[2] = {hist_len, 0u};
            vkCmdPushConstants(cmd, pl_rscan_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, scan_pc);
            vkCmdDispatch(cmd, scan_blocks, 1, 1);
            compute_barrier(cmd);
            if (scan_blocks > 1u) {
                scan_pc[0] = scan_blocks; scan_pc[1] = 1u;
                vkCmdPushConstants(cmd, pl_rscan_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, scan_pc);
                vkCmdDispatch(cmd, 1, 1, 1);
                compute_barrier(cmd);
                scan_pc[0] = hist_len; scan_pc[1] = 2u;
                vkCmdPushConstants(cmd, pl_rscan_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, scan_pc);
                vkCmdDispatch(cmd, scan_blocks, 1, 1);
                compute_barrier(cmd);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rscatter_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rscatter_, 0, 1, &set_rscatter_[ping], 0, nullptr);
            vkCmdPushConstants(cmd, pl_rscatter_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &shift);
            vkCmdDispatch(cmd, num_groups_, 1, 1);
            compute_barrier(cmd);
        }
        stamp(3);

        // 3->4: reorder
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_reorder_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_reorder_, 0, 1, &set_reorder_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        active_bank_ = 1u - active_bank_;
        ++generation_;
        compute_barrier(cmd);
        stamp(4);

        // 4->5: lbvh build
        const std::uint32_t num_clusters = std::max(1u, (count_ + 7u) / 8u);
        const std::uint32_t force_groups = (count_ + 127u) / 128u;
        if (num_clusters >= 2u) {
            const std::uint32_t node_groups = ((num_clusters - 1u) + kWorkgroupSize - 1u) / kWorkgroupSize;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lbvh_build_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_lbvh_build_, 0, 1, &set_lbvh_build_, 0, nullptr);
            vkCmdDispatch(cmd, node_groups, 1, 1);
            compute_barrier(cmd);
        }
        stamp(5);

        // 5->6: lbvh multipole
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lbvh_multi_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_lbvh_multi_, 0, 1, &set_lbvh_multi_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, num_clusters, 1, 1);
        compute_barrier(cmd);
        stamp(6);

        // 6->7: gravity BH
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gravity_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_gravity_, 0, 1, &set_gravity_[active_bank_], 0, nullptr);
        vkCmdDispatch(cmd, force_groups, 1, 1);
        compute_barrier(cmd);
        stamp(7);

        // 7->8: sph density
        if (enable_sph) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_sph_dens_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sph_dens_, 0, 1, &set_sph_dens_[active_bank_], 0, nullptr);
            vkCmdDispatch(cmd, force_groups, 1, 1);
            compute_barrier(cmd);
        }
        stamp(8);

        // 8->9: sph forces
        if (enable_sph) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_sph_force_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_sph_force_, 0, 1, &set_sph_force_[active_bank_], 0, nullptr);
            vkCmdDispatch(cmd, force_groups, 1, 1);
            compute_barrier(cmd);
        }
        stamp(9);

        // 9->10: kick + stats
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_kick_stats_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_kick_stats_, 0, 1, &set_kick_stats_[active_bank_], 0, nullptr);
        struct KickPush { std::uint32_t do_kick; float relax_damping; } kpc{1u, 1.0f};
        vkCmdPushConstants(cmd, pl_kick_stats_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kpc), &kpc);
        vkCmdDispatch(cmd, num_groups_, 1, 1);
        compute_barrier(cmd);
        stamp(10);
    });
    stats_dirty_ = true;
    collect_stats();

    std::uint64_t ts[kNumQueries]{};
    vkGetQueryPoolResults(dev, qp, 0, 11, sizeof(ts), ts, sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    vkDestroyQueryPool(dev, qp, nullptr);

    auto ms = [&](int a, int b) { return static_cast<double>(ts[b] - ts[a]) * ns_per_tick * 1e-6; };
    char buf[512]{};
    std::snprintf(buf, sizeof(buf),
        "N=%u | total=%.2fms | drift=%.2f | bounds+morton=%.2f | radix8=%.2f | reorder=%.2f | lbvh_build=%.2f | lbvh_multi=%.2f | gravity_bh=%.2f | sph_dens=%.2f | sph_force=%.2f | kick=%.2f | dt=%.2fs",
        count_, ms(0, 10), ms(0, 1), ms(1, 2), ms(2, 3), ms(3, 4), ms(4, 5), ms(5, 6), ms(6, 7), ms(7, 8), ms(8, 9), ms(9, 10), current_dt_s());
    return buf;
}

ParticleCloud GpuSphSolver::readback_full_cloud() {
    ParticleCloud out;
    if (!ctx_ || count_ == 0) return out;
    ctx_->wait_idle();

    const auto& bank = banks_[active_bank_];
    const VkDeviceSize sz16 = static_cast<VkDeviceSize>(count_) * 16ull;
    const VkMemoryPropertyFlags host_mem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    GpuBuffer stg_p = ctx_->create_buffer(sz16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem, true);
    GpuBuffer stg_v = ctx_->create_buffer(sz16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem, true);
    GpuBuffer stg_t = ctx_->create_buffer(sz16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem, true);
    GpuBuffer stg_m = ctx_->create_buffer(sz16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem, true);
    GpuBuffer stg_vis = ctx_->create_buffer(sz16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_mem, true);

    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        VkBufferCopy c{0, 0, sz16};
        vkCmdCopyBuffer(cmd, bank.pos_mass.handle,  stg_p.handle,   1, &c);
        vkCmdCopyBuffer(cmd, bank.vel_h.handle,     stg_v.handle,   1, &c);
        vkCmdCopyBuffer(cmd, bank.thermo.handle,    stg_t.handle,   1, &c);
        vkCmdCopyBuffer(cmd, bank.mat_flags.handle, stg_m.handle,   1, &c);
        vkCmdCopyBuffer(cmd, bank.visual.handle,    stg_vis.handle, 1, &c);
    });

    ctx_->allocator().invalidate(stg_p.allocation);
    ctx_->allocator().invalidate(stg_v.allocation);
    ctx_->allocator().invalidate(stg_t.allocation);
    ctx_->allocator().invalidate(stg_m.allocation);
    ctx_->allocator().invalidate(stg_vis.allocation);

    const auto* sp   = static_cast<const GpuPosMass*>(stg_p.allocation.mapped);
    const auto* sv   = static_cast<const GpuVelH*>(stg_v.allocation.mapped);
    const auto* st   = static_cast<const GpuThermo*>(stg_t.allocation.mapped);
    const auto* sm   = static_cast<const GpuMatFlags*>(stg_m.allocation.mapped);
    const auto* svis = static_cast<const GpuVisual*>(stg_vis.allocation.mapped);

    out.units = units_;
    out.sph_enabled = enable_sph;
    out.pos_mass.resize(count_);
    out.vel_h.resize(count_);
    out.thermo.resize(count_);
    out.mat_flags.resize(count_);
    out.visual.resize(count_);
    for (std::uint32_t i = 0; i < count_; ++i) {
        const std::uint32_t pid = sm[i].particle_id;
        const std::uint32_t dst = (pid < count_) ? pid : i;
        out.pos_mass[dst]  = sp[i];
        out.vel_h[dst]     = sv[i];
        out.thermo[dst]    = st[i];
        out.mat_flags[dst] = sm[i];
        out.visual[dst]    = svis[i];
    }

    ctx_->destroy_buffer(stg_p);
    ctx_->destroy_buffer(stg_v);
    ctx_->destroy_buffer(stg_t);
    ctx_->destroy_buffer(stg_m);
    ctx_->destroy_buffer(stg_vis);
    return out;
}

ParticleCloud GpuSphSolver::build_relaxed_cloud(SceneSetup& setup, bool relax_planets,
                                                int relax_steps, bool force_recompute) {
    const auto t0 = std::chrono::steady_clock::now();
    last_scene_relaxed_ = false;
    last_relax_residual_km_s_ = 0.0;

    if (!relax_planets || !setup.enable_sph || setup.bodies.empty()) {
        last_relax_ms_ = 0.0;
        return build_particle_cloud(setup, 42);
    }

    // Check if there are any spherical planet or isolated spherical star bodies to relax
    // (Roche-lobe binaries & exotic shapes like GoldNugget / Torus / Cube preserve their exact t=0 geometry!)
    bool has_relaxable = false;
    for (const auto& b : setup.bodies) {
        if ((b.kind == BodyKind::Planet && b.shape == BodyShape::Sphere) ||
            (b.kind == BodyKind::Star && b.texture != PlanetTextureId::RocheStar)) {
            has_relaxable = true;
            break;
        }
    }
    if (!has_relaxable) {
        last_relax_ms_ = 0.0;
        return build_particle_cloud(setup, 42);
    }

    relax_steps = std::clamp(relax_steps, 20, 600);
    const UnitScale scene_units = compute_scene_unit_scale(setup);

    ParticleCloud combined;
    combined.units = scene_units;
    combined.sph_enabled = setup.enable_sph;
    combined.suggested_camera_distance = setup.suggested_camera_dist;

    double worst_residual = 0.0;

    // Pass 1: Relax (or fetch cached relaxed template for) each Planet / Star body
    std::vector<const RelaxedTemplate*> planet_tmpls(setup.bodies.size(), nullptr);
    for (std::uint32_t bi = 0; bi < static_cast<std::uint32_t>(setup.bodies.size()); ++bi) {
        const auto& body = setup.bodies[bi];
        if (!(body.kind == BodyKind::Planet && body.shape == BodyShape::Sphere) &&
            !(body.kind == BodyKind::Star && body.texture != PlanetTextureId::RocheStar)) continue;

        // Cache key covers intrinsic physical structure + unit scale (independent of position/velocity/spin)
        char key_buf[320]{};
        std::snprintf(key_buf, sizeof(key_buf), "K=%u|UL=%.4e|UM=%.4e|R=%.4e|M=%.4e|D=%d|CF=%.3f|MM=%u|CM=%u|TS=%.0f|TC=%.0f|N=%u|S=%d",
            static_cast<unsigned>(body.kind), scene_units.length_m, scene_units.mass_kg,
            body.radius_m, body.mass_kg, body.differentiated ? 1 : 0, body.core_mass_fraction,
            static_cast<unsigned>(body.mantle_material), static_cast<unsigned>(body.core_material),
            body.surface_temp_K, body.core_temp_K, body.target_particles, relax_steps);
        const std::string key(key_buf);

        auto it = relax_cache_.find(key);
        if (force_recompute || it == relax_cache_.end()) {
            // Isolate body at origin with zero velocity/spin for clean hydrostatic equilibrium
            BodySpec iso = body;
            iso.position_m = {0.0, 0.0, 0.0};
            iso.velocity_m_s = {0.0, 0.0, 0.0};
            iso.spin_rad_s = 0.0;

            SceneSetup iso_setup = setup;
            iso_setup.bodies = {iso};
            iso_setup.impact_target.active = false;
            iso_setup.enable_sph = true;
            iso_setup.cfl_factor = 0.35; // Larger safe timestep during damped relaxation
            iso_setup.alpha_visc = 1.6;
            iso_setup.beta_visc  = 3.0;

            const ParticleCloud raw = build_particle_cloud(iso_setup, 42 + bi, &scene_units);
            upload_cloud(raw, iso_setup);

            const int settle_start = (relax_steps * 4) / 5;
            int done = 0;
            while (done < relax_steps) {
                const int batch = std::min(8, relax_steps - done);
                const float gamma = (done < settle_start) ? 3.2f : 7.5f;
                const float damp = std::clamp(std::exp(-gamma * current_dt_sim_), 0.85f, 0.985f);
                ctx_->submit_immediate([&](VkCommandBuffer cmd) {
                    for (int k = 0; k < batch; ++k) {
                        record_step(cmd, damp);
                    }
                });
                collect_stats();
                done += batch;
                if (done >= 120 && latest_stats_.max_speed_km_s < 0.04) break;
            }
            const double res_kms = latest_stats_.max_speed_km_s;
            ParticleCloud relaxed = readback_full_cloud();

            Vec3 com{};
            double m_tot = 0.0;
            for (const auto& pm : relaxed.pos_mass) {
                com.x += pm.x * pm.mass;
                com.y += pm.y * pm.mass;
                com.z += pm.z * pm.mass;
                m_tot += pm.mass;
            }
            if (m_tot > 0.0) com = com / m_tot;

            std::vector<double> radii(relaxed.count());
            for (std::size_t i = 0; i < relaxed.count(); ++i) {
                relaxed.pos_mass[i].x = static_cast<float>(relaxed.pos_mass[i].x - com.x);
                relaxed.pos_mass[i].y = static_cast<float>(relaxed.pos_mass[i].y - com.y);
                relaxed.pos_mass[i].z = static_cast<float>(relaxed.pos_mass[i].z - com.z);
                relaxed.vel_h[i].vx = 0.0f;
                relaxed.vel_h[i].vy = 0.0f;
                relaxed.vel_h[i].vz = 0.0f;
                radii[i] = std::hypot(relaxed.pos_mass[i].x, relaxed.pos_mass[i].y, relaxed.pos_mass[i].z);
            }
            auto sorted_r = radii;
            std::sort(sorted_r.begin(), sorted_r.end());
            const double r_surf = std::max(1e-4, sorted_r[(sorted_r.size() * 98) / 100]);
            const double r_99   = std::max(1e-4, sorted_r[(sorted_r.size() * 99) / 100]);
            const double mean_sp = r_99 * std::cbrt((4.0 * kPi / 3.0) / std::max<double>(64.0, static_cast<double>(relaxed.count())));
            const double eq_r_sim = r_99 + 0.45 * mean_sp;

            for (std::size_t i = 0; i < relaxed.count(); ++i) {
                const double r = radii[i];
                const Vec3 dir = (r > 1e-6)
                    ? Vec3{relaxed.pos_mass[i].x / r, relaxed.pos_mass[i].y / r, relaxed.pos_mass[i].z / r}
                    : Vec3{0.0, 0.0, 1.0};
                const double r_frac = std::clamp(r / r_surf, 0.0, 0.995);
                const float tex_floor = std::floor(relaxed.visual[i].tex_and_shell);
                relaxed.visual[i] = {static_cast<float>(dir.x), static_cast<float>(dir.y),
                                     static_cast<float>(dir.z), tex_floor + static_cast<float>(r_frac)};
            }

            it = relax_cache_.insert_or_assign(key, RelaxedTemplate{std::move(relaxed), res_kms, eq_r_sim}).first;
        }
        planet_tmpls[bi] = &it->second;
        worst_residual = std::max(worst_residual, it->second.residual_km_s);
    }

    // Pass 2: If a canonical 2-body impact target is active, recompute exact 2-body Keplerian
    // initial positions & velocities using the ACTUAL post-relaxation equilibrium radii!
    if (setup.impact_target.active && setup.bodies.size() >= 2 &&
        planet_tmpls[0] != nullptr && planet_tmpls[1] != nullptr) {
        const double r1_eq_m = planet_tmpls[0]->eq_radius_sim * scene_units.length_m;
        const double r2_eq_m = planet_tmpls[1]->eq_radius_sim * scene_units.length_m;
        apply_two_body_impact_kinematics(setup.bodies[0], setup.bodies[1], r1_eq_m, r2_eq_m, setup.impact_target);
    }

    // Pass 3: Assemble final particle cloud at exact positions, velocities, and spins
    for (std::uint32_t bi = 0; bi < static_cast<std::uint32_t>(setup.bodies.size()); ++bi) {
        const auto& body = setup.bodies[bi];
        if (!(body.kind == BodyKind::Planet && body.shape == BodyShape::Sphere) &&
            !(body.kind == BodyKind::Star && body.texture != PlanetTextureId::RocheStar)) {
            SceneSetup single = setup;
            single.bodies = {body};
            const auto part = build_particle_cloud(single, 42 + bi, &scene_units);
            const auto base_id = static_cast<std::uint32_t>(combined.count());
            for (std::size_t i = 0; i < part.count(); ++i) {
                combined.pos_mass.push_back(part.pos_mass[i]);
                combined.vel_h.push_back(part.vel_h[i]);
                combined.thermo.push_back(part.thermo[i]);
                auto mf = part.mat_flags[i];
                mf.body_id = bi;
                mf.particle_id = base_id + static_cast<std::uint32_t>(i);
                combined.mat_flags.push_back(mf);
                combined.visual.push_back(part.visual[i]);
            }
            continue;
        }

        const auto& tmpl = *planet_tmpls[bi];
        const Vec3 p0 = body.position_m / scene_units.length_m;
        const Vec3 v0 = body.velocity_m_s / scene_units.velocity_m_s;
        const double spin_sim = body.spin_rad_s * scene_units.time_s;
        const float tex_base = static_cast<float>(static_cast<std::uint32_t>(body.texture));
        const auto base_id = static_cast<std::uint32_t>(combined.count());

        for (std::size_t i = 0; i < tmpl.cloud.count(); ++i) {
            auto pm = tmpl.cloud.pos_mass[i];
            auto vh = tmpl.cloud.vel_h[i];
            const double lx = pm.x, ly = pm.y, lz = pm.z;
            pm.x = static_cast<float>(lx + p0.x);
            pm.y = static_cast<float>(ly + p0.y);
            pm.z = static_cast<float>(lz + p0.z);
            vh.vx = static_cast<float>(v0.x - ly * spin_sim);
            vh.vy = static_cast<float>(v0.y + lx * spin_sim);
            vh.vz = static_cast<float>(v0.z);

            auto mf = tmpl.cloud.mat_flags[i];
            mf.body_id = bi;
            mf.particle_id = base_id + static_cast<std::uint32_t>(i);

            auto vis = tmpl.cloud.visual[i];
            vis.tex_and_shell = tex_base + (vis.tex_and_shell - std::floor(vis.tex_and_shell));

            combined.pos_mass.push_back(pm);
            combined.vel_h.push_back(vh);
            combined.thermo.push_back(tmpl.cloud.thermo[i]);
            combined.mat_flags.push_back(mf);
            combined.visual.push_back(vis);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_relax_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_relax_residual_km_s_ = worst_residual;
    last_scene_relaxed_ = true;
    return combined;
}

void GpuSphSolver::collect_stats() {
    if (!stats_dirty_ || !buf_wg_stats_.allocation.mapped || num_groups_ == 0) return;
    ctx_->allocator().invalidate(buf_wg_stats_.allocation);
    const auto* wgs = static_cast<const GpuWorkgroupStats*>(buf_wg_stats_.allocation.mapped);

    double px = 0.0, py = 0.0, pz = 0.0;
    double lx = 0.0, ly = 0.0, lz = 0.0;
    double ek = 0.0, ep = 0.0, eth = 0.0;
    float min_dt = 0.08f;
    float max_speed = 0.0f;
    std::array<std::uint32_t, 16> rhist{};
    std::array<std::uint32_t, 16> shist{};

    for (std::uint32_t g = 0; g < num_groups_; ++g) {
        px  += wgs[g].mom_ek[0];
        py  += wgs[g].mom_ek[1];
        pz  += wgs[g].mom_ek[2];
        ek  += wgs[g].mom_ek[3];
        lx  += wgs[g].ang_ep[0];
        ly  += wgs[g].ang_ep[1];
        lz  += wgs[g].ang_ep[2];
        ep  += wgs[g].ang_ep[3];
        eth += wgs[g].eth_dt_vmax[0];
        if (wgs[g].eth_dt_vmax[1] > 0.0f) min_dt = std::min(min_dt, wgs[g].eth_dt_vmax[1]);
        max_speed = std::max(max_speed, wgs[g].eth_dt_vmax[2]);
        for (int b = 0; b < 16; ++b) {
            rhist[b] += wgs[g].rad_hist[b];
            shist[b] += wgs[g].spd_hist[b];
        }
    }

    // Smooth adaptive timestep update to avoid sudden step jumps
    const float clamped_dt = std::clamp(min_dt, 8e-4f, 0.04f);
    current_dt_sim_ = (step_counter_ == 0) ? clamped_dt : std::min(clamped_dt, current_dt_sim_ * 1.15f);

    const double mom_scale = units_.mass_kg * units_.velocity_m_s;
    const double ang_scale = units_.mass_kg * units_.length_m * units_.velocity_m_s;
    const double eng_scale = units_.mass_kg * units_.energy_j_kg;

    SimStatsSample s{};
    s.sim_time_s = sim_time_s_;
    s.dt_s = static_cast<double>(current_dt_sim_) * units_.time_s;
    s.momentum_si = std::hypot(px, py, pz) * mom_scale;
    s.angular_momentum_si = std::hypot(lx, ly, lz) * ang_scale;
    s.kinetic_energy_j = ek * eng_scale;
    s.potential_energy_j = ep * eng_scale;
    s.thermal_energy_j = eth * eng_scale;
    s.total_energy_j = (ek + ep + eth) * eng_scale;
    s.max_speed_km_s = static_cast<double>(max_speed) * units_.velocity_m_s * 1e-3;
    s.rad_hist = rhist;
    s.spd_hist = shist;

    latest_stats_ = s;
    if (history_.empty() || (step_counter_ % 2 == 0)) {
        history_.push_back(s);
        if (history_.size() > 600) {
            // Downsample cleanly by keeping every second older point
            std::vector<SimStatsSample> compacted;
            compacted.reserve(350);
            for (std::size_t i = 0; i < history_.size(); i += 2) compacted.push_back(history_[i]);
            history_ = std::move(compacted);
        }
    }
    stats_dirty_ = false;
}

void GpuSphSolver::readback_for_verification(std::vector<GpuPosMass>& out_pos,
                                             std::vector<GpuAccelDuDt>& out_acc) {
    out_pos.clear();
    out_acc.clear();
    if (!ctx_ || count_ == 0) return;
    ctx_->wait_idle();

    const auto& bank = banks_[active_bank_];
    const VkDeviceSize p_bytes = count_ * sizeof(GpuPosMass);
    const VkDeviceSize a_bytes = count_ * sizeof(GpuAccelDuDt);
    const VkDeviceSize m_bytes = count_ * sizeof(GpuMatFlags);

    GpuBuffer stg_p = ctx_->create_buffer(p_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    GpuBuffer stg_a = ctx_->create_buffer(a_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    GpuBuffer stg_m = ctx_->create_buffer(m_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

    ctx_->submit_immediate([&](VkCommandBuffer cmd) {
        VkBufferCopy cp{0, 0, p_bytes};
        VkBufferCopy ca{0, 0, a_bytes};
        VkBufferCopy cm{0, 0, m_bytes};
        vkCmdCopyBuffer(cmd, bank.pos_mass.handle,   stg_p.handle, 1, &cp);
        vkCmdCopyBuffer(cmd, bank.accel_dudt.handle, stg_a.handle, 1, &ca);
        vkCmdCopyBuffer(cmd, bank.mat_flags.handle,  stg_m.handle, 1, &cm);
    });

    ctx_->allocator().invalidate(stg_p.allocation);
    ctx_->allocator().invalidate(stg_a.allocation);
    ctx_->allocator().invalidate(stg_m.allocation);

    const auto* sp = static_cast<const GpuPosMass*>(stg_p.allocation.mapped);
    const auto* sa = static_cast<const GpuAccelDuDt*>(stg_a.allocation.mapped);
    const auto* sm = static_cast<const GpuMatFlags*>(stg_m.allocation.mapped);

    out_pos.resize(count_);
    out_acc.resize(count_);
    for (std::uint32_t i = 0; i < count_; ++i) {
        const std::uint32_t pid = sm[i].particle_id;
        if (pid < count_) {
            out_pos[pid] = sp[i];
            out_acc[pid] = sa[i];
        }
    }

    ctx_->destroy_buffer(stg_p);
    ctx_->destroy_buffer(stg_a);
    ctx_->destroy_buffer(stg_m);
}

ActiveParticleBuffers GpuSphSolver::bank_buffers(std::uint32_t bank) const {
    if (count_ == 0 || bank >= 2u) return {};
    const auto& b = banks_[bank];
    return {
        b.pos_mass.handle, b.vel_h.handle, b.thermo.handle, b.mat_flags.handle, b.visual.handle,
        b.pos_mass.size, b.vel_h.size, b.thermo.size, b.mat_flags.size, b.visual.size,
        count_, generation_
    };
}

ActiveParticleBuffers GpuSphSolver::active_buffers() const {
    return bank_buffers(active_bank_);
}

} // namespace caelosph
