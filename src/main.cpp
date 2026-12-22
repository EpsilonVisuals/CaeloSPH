#include "app/camera.hpp"
#include "app/controls.hpp"
#include "app/i18n.hpp"
#include "app/ui.hpp"
#include "caelosph/cpu_reference.hpp"
#include "caelosph/initial_conditions.hpp"
#include "gpu/sph_solver.hpp"
#include "platform/fatal_error.hpp"
#include "render/particle_preview.hpp"
#include "render/vulkan_context.hpp"
#include "embedded_logo.hpp"
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <future>
#include <memory>
#include <string>

int main(int argc, char** argv) {
    using namespace caelosph;
    fatal_error::install();

    bool validation = false;
    bool vsync = true;
    bool verify_gpu = false;
    bool verify_galaxy = false;
    bool profile_gpu = false;
    bool start_sim = false;
    bool start_cpu = false;
    int start_cpu_threads = 0;
    bool start_bh_preset = false;
    bool start_beta_lyrae = false;
    bool start_empty_preset = false;
    int max_frames = 0;
    int initial_k = 24;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--validation") == 0) validation = true;
        else if (std::strcmp(argv[i], "--no-vsync") == 0) vsync = false;
        else if (std::strcmp(argv[i], "--verify-gpu") == 0) verify_gpu = true;
        else if (std::strcmp(argv[i], "--verify-galaxy") == 0) verify_galaxy = true;
        else if (std::strcmp(argv[i], "--profile-gpu") == 0) profile_gpu = true;
        else if (std::strcmp(argv[i], "--start-sim") == 0) start_sim = true;
        else if (std::strcmp(argv[i], "--cpu") == 0) start_cpu = true;
        else if (std::strcmp(argv[i], "--cpu-threads") == 0 && i + 1 < argc) start_cpu_threads = std::clamp(std::atoi(argv[++i]), 0, 32);
        else if (std::strcmp(argv[i], "--preset-bh") == 0) start_bh_preset = true;
        else if (std::strcmp(argv[i], "--preset-beta-lyrae") == 0) start_beta_lyrae = true;
        else if (std::strcmp(argv[i], "--preset-empty") == 0) start_empty_preset = true;
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) max_frames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--particles-k") == 0 && i + 1 < argc) initial_k = std::atoi(argv[++i]);
    }

    try {
        fatal_error::stage(L"Initializing SDL3");
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
        }
        i18n::init_system_language();

        SDL_Window* window = SDL_CreateWindow(
            "CaeloSPH - Open-Source Astrophysical SPH Simulator",
            1520, 900,
            SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
        if (!window) {
            throw std::runtime_error(std::string("SDL_CreateWindow failed: ") + SDL_GetError());
        }

        SDL_Surface* icon = SDL_CreateSurfaceFrom(
            static_cast<int>(assets::logo_64_width),
            static_cast<int>(assets::logo_64_height),
            SDL_PIXELFORMAT_RGBA32,
            const_cast<unsigned char*>(assets::logo_64_rgba),
            static_cast<int>(assets::logo_64_width * 4));
        if (icon) {
            SDL_SetWindowIcon(window, icon);
            SDL_DestroySurface(icon);
        }

        fatal_error::stage(L"Initializing Vulkan 1.3 context");
        VulkanContext vk;
        vk.initialize(window, validation, vsync);

        fatal_error::stage(L"Initializing GPU SPH solver & renderer");
        GpuSphSolver solver;
        solver.initialize(vk);

        // Optional automated GPU Barnes-Hut LBVH vs CPU exact O(N^2) numerical verification
        if (verify_gpu) {
            SceneSetup test_setup = make_default_impact_scene(2048);
            test_setup.enable_sph = false;
            test_setup.bh_theta = 0.35; // tight theta for direct accuracy check
            const ParticleCloud cloud = build_particle_cloud(test_setup, 777);
            solver.upload_cloud(cloud, test_setup);

            std::vector<GpuPosMass> gpu_pos;
            std::vector<GpuAccelDuDt> gpu_acc;
            solver.readback_for_verification(gpu_pos, gpu_acc);
            const auto cpu_acc = compute_exact_gravity_cpu(cloud, test_setup.softening_scale);

            double sum_err2 = 0.0, sum_ref2 = 0.0;
            for (std::size_t i = 0; i < cloud.count(); ++i) {
                const Vec3 ga{gpu_acc[i].ax, gpu_acc[i].ay, gpu_acc[i].az};
                const Vec3 ca = cpu_acc[i];
                sum_err2 += (ga - ca).length_sq();
                sum_ref2 += ca.length_sq();
            }
            const double rel_l2 = std::sqrt(sum_err2 / std::max(1e-30, sum_ref2));

            // Test isolated Earth hydrostatic stability AFTER GPU critical-damping relaxation:
            // Relax Earth for 280 damped steps (~2 acoustic crossing times), then run 150 FREE undamped steps
            // and measure peak-to-peak radial breathing oscillation!
            SceneSetup earth_setup{};
            earth_setup.name = "Isolated Earth Stability";
            earth_setup.enable_sph = true;
            auto solo_earth = make_catalog_body("Earth", {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
            solo_earth.target_particles = 4096;
            earth_setup.bodies = {solo_earth};

            const ParticleCloud eq_cloud = solver.build_relaxed_cloud(earth_setup, true, 280, true);
            auto calc_r95 = [](const ParticleCloud& c) {
                std::vector<double> rs;
                rs.reserve(c.count());
                for (const auto& pm : c.pos_mass) rs.push_back(std::hypot(pm.x, pm.y, pm.z));
                std::sort(rs.begin(), rs.end());
                return rs[(rs.size() * 95) / 100];
            };
            const double r95_0 = calc_r95(eq_cloud);
            double r95_min = r95_0, r95_max = r95_0;
            double peak_vmax = 0.0;

            solver.upload_cloud(eq_cloud, earth_setup);
            for (int s = 1; s <= 150; ++s) {
                solver.step_sync(1.0f);
                peak_vmax = std::max(peak_vmax, solver.latest_stats().max_speed_km_s);
                if (s % 15 == 0) {
                    const double r_now = calc_r95(solver.readback_full_cloud());
                    r95_min = std::min(r95_min, r_now);
                    r95_max = std::max(r95_max, r_now);
                }
            }
            const auto& st = solver.latest_stats();
            const double p2p_osc = (r95_max - r95_min) / std::max(1e-6, r95_0);
            const bool stable_ok = std::isfinite(st.kinetic_energy_j) && std::isfinite(st.thermal_energy_j) &&
                                   p2p_osc < 0.025 && peak_vmax < 0.8;

            std::cout << "[CaeloSPH] GPU Verify: BH_rel_L2=" << rel_l2
                      << " relax_ms=" << solver.last_relax_ms()
                      << " relax_vres_kms=" << solver.last_relax_residual_km_s()
                      << " free_steps=" << solver.step_counter()
                      << " free_sim_s=" << solver.sim_time_s()
                      << " r95_0=" << r95_0 << " r95_range=[" << r95_min << "," << r95_max << "]"
                      << " p2p_osc=" << (p2p_osc * 100.0) << "%"
                      << " peak_free_vmax_kms=" << peak_vmax
                      << " stable=" << (stable_ok ? "true" : "false")
                      << " validation_errors=" << vk.validation_errors() << '\n';

            solver.shutdown();
            vk.shutdown();
            SDL_DestroyWindow(window);
            SDL_Quit();
            return (rel_l2 < 0.02 && stable_ok && vk.validation_errors() == 0) ? 0 : 2;
        }

        // Optional automated GPU Galaxy Merger trajectory & stability verification
        if (verify_galaxy) {
            const SceneSetup gsetup = make_galaxy_merger_scene(16000);
            const ParticleCloud gcloud = build_particle_cloud(gsetup, 42);
            solver.upload_cloud(gcloud, gsetup);

            auto measure_cores = [&](const ParticleCloud& c, double& out_sep, double& out_r80_stars) {
                Vec3 c0{}, c1{}, com{};
                double m0 = 0.0, m1 = 0.0, mt = 0.0;
                for (std::size_t i = 0; i < c.count(); ++i) {
                    const auto& pm = c.pos_mass[i];
                    const auto& mf = c.mat_flags[i];
                    const Vec3 p{pm.x, pm.y, pm.z};
                    com += p * pm.mass;
                    mt += pm.mass;
                    // Bulge stars have mat_id == Iron (1) and are visible ((flags & 4) == 0)
                    if (mf.material_id == static_cast<std::uint32_t>(MaterialId::Iron) && (mf.flags & 4u) == 0u) {
                        if (mf.body_id == 0u) { c0 += p * pm.mass; m0 += pm.mass; }
                        else                  { c1 += p * pm.mass; m1 += pm.mass; }
                    }
                }
                if (m0 > 0.0) c0 = c0 / m0;
                if (m1 > 0.0) c1 = c1 / m1;
                if (mt > 0.0) com = com / mt;
                out_sep = (c1 - c0).length();

                std::vector<double> rs;
                rs.reserve(c.count());
                for (std::size_t i = 0; i < c.count(); ++i) {
                    if ((c.mat_flags[i].flags & 4u) == 0u) {
                        const Vec3 p{c.pos_mass[i].x, c.pos_mass[i].y, c.pos_mass[i].z};
                        rs.push_back((p - com).length());
                    }
                }
                std::sort(rs.begin(), rs.end());
                out_r80_stars = rs.empty() ? 0.0 : rs[(rs.size() * 80) / 100];
            };

            double sep0 = 0.0, r80_0 = 0.0;
            measure_cores(gcloud, sep0, r80_0);
            const double E0 = solver.latest_stats().total_energy_j;
            std::cout << "[GalaxyVerify] step=0 t_Myr=0.0 sep_kpc=" << sep0
                      << " r80_kpc=" << r80_0 << " E0=" << E0 << '\n';

            double min_sep = sep0;
            double final_sep = sep0;
            double final_r80 = r80_0;
            constexpr int kTotalSteps = 1600;
            constexpr int kBatch = 16;
            for (int s = 0; s < kTotalSteps; s += kBatch) {
                vk.submit_immediate([&](VkCommandBuffer cmd) {
                    for (int k = 0; k < kBatch; ++k) solver.record_step(cmd, 1.0f);
                });
                solver.collect_stats();
                if ((s + kBatch) % 160 == 0) {
                    double sep = 0.0, r80 = 0.0;
                    measure_cores(solver.readback_full_cloud(), sep, r80);
                    min_sep = std::min(min_sep, sep);
                    final_sep = sep;
                    final_r80 = r80;
                    const double dE = (solver.latest_stats().total_energy_j - E0) / std::max(1e-30, std::abs(E0));
                    std::cout << "[GalaxyVerify] step=" << (s + kBatch)
                              << " t_Myr=" << (solver.sim_time_s() / 3.15576e13)
                              << " sep_kpc=" << sep << " r80_kpc=" << r80
                              << " dE=" << (dE * 100.0) << "%\n";
                }
            }
            const bool merged_ok = (final_sep < 3.0) && (final_r80 < 16.0) && (vk.validation_errors() == 0);
            std::cout << "[GalaxyVerify] SUMMARY sep0=" << sep0 << " min_sep=" << min_sep
                      << " final_sep=" << final_sep << " final_r80=" << final_r80
                      << " merged=" << (merged_ok ? "true" : "false") << '\n';

            solver.shutdown();
            vk.shutdown();
            SDL_DestroyWindow(window);
            SDL_Quit();
            return merged_ok ? 0 : 2;
        }

        if (profile_gpu) {
            for (std::uint32_t nk : {24000u, 60000u}) {
                SceneSetup psetup = make_theia_moon_forming_scene(nk);
                const ParticleCloud pcloud = build_particle_cloud(psetup, 42);
                solver.upload_cloud(pcloud, psetup);
                // Warm up 5 steps then profile 3 steps
                for (int w = 0; w < 5; ++w) solver.step_sync(1.0f);
                for (int r = 0; r < 3; ++r) {
                    std::cout << "[GPUProfile] " << solver.profile_step_gpu() << '\n';
                }
            }
            solver.shutdown();
            vk.shutdown();
            SDL_DestroyWindow(window);
            SDL_Quit();
            return 0;
        }

        ParticlePreviewRenderer preview;
        preview.initialize(vk);

        Camera camera;
        Controls controls;
        controls.auto_orbit = false;
        RenderSettings render_settings;
        UiState ui;
        ui.cpu_backend = start_cpu;
        ui.cpu_threads = start_cpu_threads;
        std::unique_ptr<CpuSphSolver> cpu;
        std::future<double> cpu_job;
        std::uint64_t cpu_steps = 0;
        bool cpu_single_pending = false;
        ui.particle_budget_k = std::clamp(initial_k, 4, 200);
        if (start_bh_preset) ui.active_preset = DemoPreset::AccretionDisk;
        if (start_beta_lyrae) ui.active_preset = DemoPreset::BetaLyrae;
        if (start_empty_preset) {
            ui.active_preset = DemoPreset::EmptySandbox;
            ui.selected_body = -1;
            ui.drawer = ActiveDrawer::Catalog;
        }
        ui.setup = make_preset_setup(ui.active_preset, static_cast<std::uint32_t>(ui.particle_budget_k) * 1000u);

        auto upload_current_setup = [&](bool reset_cam, bool force_relax = false) {
            if (cpu_job.valid()) cpu_job.get(); // finish any in-flight CPU step before replacing state
            cpu.reset();
            cpu_steps = 0; cpu_single_pending = false; ui.cpu_busy = false; ui.cpu_step_ms = 0.0;
            ui.single_step_requested = false;
            ParticleCloud cloud;
            if (ui.cpu_backend) {
                cloud = build_particle_cloud(ui.setup, 42);
                if (cloud.count() > 0) {
                    auto opts = CpuSphOptions::from_scene(ui.setup);
                    opts.threads = static_cast<unsigned>(ui.cpu_threads);
                    cpu = std::make_unique<CpuSphSolver>(cloud, opts);
                    cloud = cpu->snapshot();
                    solver.upload_cloud(cloud, ui.setup, true);
                    solver.dt_multiplier = std::min(solver.dt_multiplier, 1.0f);
                    solver.update_cpu_snapshot(*cpu, cpu_steps);
                } else {
                    solver.upload_cloud(cloud, ui.setup, true);
                }
            } else {
                cloud = solver.build_relaxed_cloud(ui.setup, ui.auto_relax_planets, ui.relax_steps, force_relax);
                solver.upload_cloud(cloud, ui.setup);
            }
            preview.bind_solver_banks(solver);
            ui.wallclock_s = 0.0;
            const bool is_bh = (!ui.setup.bodies.empty() && ui.setup.bodies[0].kind == BodyKind::AccretionDisk);
            render_settings.black_hole_active = is_bh;
            render_settings.additive_blend = (!ui.setup.bodies.empty() && ui.setup.bodies[0].kind != BodyKind::Planet && !is_bh);
            if (is_bh) {
                const Vec3 bh_p = ui.setup.bodies[0].position_m / std::max(1.0, solver.units().length_m);
                render_settings.bh_pos_sim = bh_p.to_float3();
                render_settings.bh_rs_sim = 0.55f;
            }
            if (reset_cam) {
                render_settings.show_grid = !is_bh;
                if (is_bh) {
                    camera.anchor = {0.0, 0.0, 0.0};
                    camera.offset = {0.0, -cloud.suggested_camera_distance, cloud.suggested_camera_distance * 0.22};
                } else if (!ui.setup.bodies.empty() && ui.setup.bodies[0].kind == BodyKind::Star) {
                    // Elevated orbital angle framing donor Roche lobe, L1 mass transfer stream, and companion disk
                    camera.anchor = {0.0, 0.0, 0.0};
                    camera.offset = {0.0, -cloud.suggested_camera_distance * 0.68, cloud.suggested_camera_distance * 0.72};
                } else if (ui.setup.impact_target.active && ui.setup.impact_target.com_frame) {
                    // Canonical oblique Moon-forming impact: view from elevated orbital angle to see tidal arm & disk!
                    camera.anchor = {0.0, 0.0, 0.0};
                    camera.offset = {0.0, -cloud.suggested_camera_distance * 0.45, cloud.suggested_camera_distance * 0.92};
                } else {
                    camera.anchor = {0.5, 0.0, 0.0};
                    camera.offset = {0.0, -cloud.suggested_camera_distance, cloud.suggested_camera_distance * 0.28};
                }
                camera.up = {0.0, 0.0, 1.0};
                camera.move_speed = std::max(0.5, cloud.suggested_camera_distance * 0.45);
                camera.look_at(camera.anchor);
            }
        };
        upload_current_setup(true);

        if (start_sim) {
            ui.sim_running = true;
        }

        fatal_error::stage(L"Running main loop");
        using Clock = std::chrono::steady_clock;
        auto last_time = Clock::now();
        double smooth_dt = 1.0 / 60.0;
        int rendered_frames = 0;
        bool is_fullscreen = false;

        while (!controls.quit_requested) {
            SDL_Event ev{};
            while (SDL_PollEvent(&ev)) {
                vk.handle_event(ev);
                if (ev.type == SDL_EVENT_WINDOW_RESIZED || ev.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                    vk.request_resize();
                }
                const auto& io = ImGui::GetIO();
                if (!io.WantCaptureKeyboard && ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat) {
                    if (ev.key.scancode == SDL_SCANCODE_SPACE) {
                        ui.sim_running = !ui.sim_running;
                        if (ui.sim_running) controls.auto_orbit = false;
                        continue;
                    }
                    if (ev.key.scancode == SDL_SCANCODE_H) {
                        ui.hide_hud = !ui.hide_hud;
                        continue;
                    }
                    if (ev.key.scancode == SDL_SCANCODE_F) {
                        ui.focus_selected_requested = true;
                        continue;
                    }
                    if (ev.key.scancode == SDL_SCANCODE_ESCAPE) {
                        if (ui.catalog_dragging_vel) {
                            ui.catalog_dragging_vel = false;
                            continue;
                        }
                        if (ui.drawer != ActiveDrawer::None) {
                            ui.drawer = ActiveDrawer::None;
                            continue;
                        }
                    }
                }
                const bool catalog_place_active =
                    (ui.drawer == ActiveDrawer::Catalog && ui.catalog_viewport_place);
                controls.handle_event(ev, camera, io.WantCaptureMouse, io.WantCaptureKeyboard, !catalog_place_active);
            }

            if (controls.toggle_fullscreen) {
                controls.toggle_fullscreen = false;
                is_fullscreen = !is_fullscreen;
                SDL_SetWindowFullscreen(window, is_fullscreen);
            }
            if (controls.reset_view_requested) {
                controls.reset_view_requested = false;
                camera.reset(ui.setup.suggested_camera_dist);
            }
            if (ui.load_preset_requested) {
                ui.load_preset_requested = false;
                ui.sim_running = false;
                ui.setup = make_preset_setup(ui.active_preset, static_cast<std::uint32_t>(ui.particle_budget_k) * 1000u);
                ui.selected_body = ui.setup.bodies.empty() ? -1 : 0;
                if (ui.active_preset == DemoPreset::EmptySandbox) {
                    ui.drawer = ActiveDrawer::Catalog;
                    ui.catalog_viewport_place = true;
                }
                upload_current_setup(true);
            }
            if (ui.focus_selected_requested) {
                ui.focus_selected_requested = false;
                if (ui.selected_body >= 0 && ui.selected_body < static_cast<int>(ui.setup.bodies.size())) {
                    const auto& b = ui.setup.bodies[ui.selected_body];
                    const double lu = std::max(1.0, solver.units().length_m);
                    const Vec3 target_sim = b.position_m / lu;
                    const double r_sim = std::max(0.25, b.radius_m / lu);
                    camera.anchor = target_sim;
                    const double cur_d = camera.distance_to_anchor();
                    const double ideal_d = std::clamp(cur_d, r_sim * 2.8, std::max(r_sim * 9.0, 6.0));
                    if (cur_d > 1e-6) camera.offset = camera.offset.normalized() * ideal_d;
                    else camera.offset = {0.0, -ideal_d, ideal_d * 0.35};
                    camera.look_at(camera.anchor);
                    controls.auto_orbit = false;
                }
            }
            if (ui.rebuild_cloud_requested) {
                ui.rebuild_cloud_requested = false;
                ui.sim_running = false;
                upload_current_setup(false, false);
            }
            if (ui.force_relax_requested) {
                ui.force_relax_requested = false;
                ui.sim_running = false;
                upload_current_setup(false, true);
            }
            if (ui.reset_sim_requested) {
                ui.reset_sim_requested = false;
                ui.sim_running = false;
                upload_current_setup(false, false);
            }

            const auto now = Clock::now();
            const double dt = std::clamp(std::chrono::duration<double>(now - last_time).count(), 1e-5, 0.1);
            last_time = now;
            smooth_dt = smooth_dt * 0.92 + dt * 0.08;
            ui.fps = 1.0 / std::max(1e-6, smooth_dt);
            ui.frame_ms = smooth_dt * 1000.0;

            controls.update(dt, camera, ImGui::GetIO().WantCaptureKeyboard);
            if (render_settings.black_hole_active) {
                render_settings.bh_time_s += static_cast<float>(ui.sim_running ? (dt * 2.2) : (dt * 0.45));
            }

            if (solver.particle_count() == 0) {
                ui.sim_running = false;
                ui.single_step_requested = false;
            }
            const bool should_step = ui.sim_running || ui.single_step_requested;
            const int n_steps = cpu ? 0 : (ui.single_step_requested ? 1 : (should_step ? std::clamp(ui.steps_per_frame, 1, 24) : 0));
            if (cpu) {
                using namespace std::chrono_literals;
                cpu_single_pending = cpu_single_pending || ui.single_step_requested;
                if (cpu_job.valid() && cpu_job.wait_for(0ms) == std::future_status::ready) {
                    ui.cpu_step_ms = cpu_job.get();
                    solver.update_cpu_snapshot(*cpu, ++cpu_steps);
                }
                if (!cpu_job.valid() && (ui.sim_running || cpu_single_pending)) {
                    cpu_single_pending = false;
                    auto opts = CpuSphOptions::from_scene(ui.setup);
                    opts.theta = solver.bh_theta;
                    opts.cfl = solver.cfl_factor;
                    opts.alpha_visc = solver.alpha_visc;
                    opts.beta_visc = solver.beta_visc;
                    opts.softening_scale = solver.softening_scale;
                    opts.sph = solver.enable_sph;
                    opts.threads = static_cast<unsigned>(ui.cpu_threads);
                    const double dt_scale = std::clamp(static_cast<double>(solver.dt_multiplier), 0.05, 1.0);
                    auto* engine = cpu.get();
                    // Worker only touches its own FP64 solver; Vulkan upload stays on the main thread.
                    cpu_job = std::async(std::launch::async, [engine, opts, dt_scale] {
                        auto t0 = Clock::now();
                        engine->set_options(opts);
                        engine->step(engine->suggested_dt() * dt_scale);
                        return std::chrono::duration<double, std::milli>(Clock::now()-t0).count();
                    });
                }
                ui.cpu_busy = cpu_job.valid();
                if (ui.cpu_busy || ui.sim_running) ui.wallclock_s += dt;
            }
            ui.single_step_requested = false;

            if (n_steps > 0) {
                // Serialize host UBO/stats access cleanly against the previous submission
                vk.wait_previous_frame();
                solver.collect_stats();
                ui.wallclock_s += dt;
            }

            preview.ensure_surface_targets(vk.extent());

            const bool drawn = vk.draw_frame(
                [&](VkCommandBuffer cmd, VkExtent2D extent) {
                    preview.draw(cmd, extent, camera, solver.active_bank_index(), solver.particle_count(), render_settings);
                },
                [&]() {
                    build_interface(vk, solver, camera, controls, render_settings, ui);
                },
                [&](VkCommandBuffer cmd) {
                    for (int s = 0; s < n_steps; ++s) {
                        solver.record_step(cmd);
                    }
                    preview.record_surface_prepass(cmd, vk.extent(), camera,
                        solver.active_bank_index(), solver.particle_count(), render_settings);
                });

            if (drawn) {
                ++rendered_frames;
                if (max_frames > 0 && rendered_frames >= max_frames) {
                    if (cpu_job.valid()) {
                        ui.cpu_step_ms = cpu_job.get();
                        solver.update_cpu_snapshot(*cpu, ++cpu_steps);
                    }
                    vk.wait_idle();
                    solver.collect_stats();
                    const auto& st = solver.latest_stats();
                    std::cout << "[CaeloSPH] Smoke run completed: solver=" << (cpu ? "CPU" : "GPU") << " frames=" << rendered_frames
                              << " steps=" << solver.step_counter()
                              << " sim_time_s=" << solver.sim_time_s()
                              << " gpu=" << vk.device_name()
                              << " particles=" << solver.particle_count()
                              << " max_speed_km_s=" << st.max_speed_km_s
                              << " validation_errors=" << vk.validation_errors()
                              << " validation_warnings=" << vk.validation_warnings() << '\n';
                    break;
                }
            }
        }

        fatal_error::stage(L"Shutting down");
        if (cpu_job.valid()) cpu_job.get();
        preview.shutdown();
        solver.shutdown();
        vk.shutdown();
        SDL_DestroyWindow(window);
        SDL_Quit();
        return (validation && vk.validation_errors() > 0) ? 2 : 0;
    } catch (const std::exception& e) {
        if (max_frames > 0 || verify_gpu) {
            std::cerr << "[CaeloSPH] Fatal: " << e.what() << '\n';
            return 1;
        }
        fatal_error::report(e.what());
        return 1;
    }
}
