#pragma once
#include "app/camera.hpp"
#include "app/controls.hpp"
#include "caelosph/body_setup.hpp"
#include "caelosph/initial_conditions.hpp"
#include "gpu/sph_solver.hpp"
#include "render/particle_preview.hpp"
#include "render/vulkan_context.hpp"

namespace caelosph {

enum class ActiveDrawer : int {
    None      = 0,
    Catalog   = 1, // Bottom horizontal Add-Body card tray
    Bodies    = 2, // Floating right inspector card for bodies & solver physics
    Telemetry = 3, // Floating 2x2 science telemetry & histograms overlay
    Optics    = 4, // Floating Optics, Surface, Camera & Display popover
};

enum class CatalogVelMode : int {
    Manual = 0,
    Zero   = 1,
    Orbit  = 2,
};

struct UiState {
    ActiveDrawer drawer{ActiveDrawer::None};
    bool hide_hud{false}; // H key toggles clean full-viewport cinematic mode

    // Interactive +Catalog placement state
    int catalog_selected_idx{1}; // default Mercury for quick placement
    bool catalog_viewport_place{true};
    bool catalog_snap_grid{false};
    CatalogVelMode catalog_vel_mode{CatalogVelMode::Orbit};
    Vec3 catalog_pos_re{2.5, 0.0, 0.0};
    Vec3 catalog_vel_kms{-3.0, 0.0, 0.0};
    bool catalog_dragging_vel{false};
    Vec3 catalog_drag_anchor_sim{};
    float catalog_drag_start_px[2]{0.0f, 0.0f};
    bool catalog_hover_valid{false};
    Vec3 catalog_hover_sim{};

    // 3D viewport click-to-select body state
    bool pick_lmb_armed{false};
    float pick_lmb_start_px[2]{0.0f, 0.0f};
    bool focus_selected_requested{false};

    DemoPreset active_preset{DemoPreset::EarthMercuryImpact};
    SceneSetup setup{};
    int selected_body{0};
    int particle_budget_k{24};

    bool cpu_backend{false}; // switch resets the scene, never converts a running GPU state
    int cpu_threads{0}; // zero = automatic
    bool cpu_busy{false};
    double cpu_step_ms{0.0};

    bool sim_running{false};
    bool single_step_requested{false};
    bool reset_sim_requested{false};
    bool rebuild_cloud_requested{false};
    bool force_relax_requested{false};
    bool load_preset_requested{false};
    bool auto_relax_planets{true};
    int relax_steps{280};
    bool show_about_modal{false};
    int steps_per_frame{1};

    double wallclock_s{0.0};
    double fps{0.0};
    double frame_ms{0.0};
};

void build_interface(VulkanContext& ctx, GpuSphSolver& solver,
                     Camera& camera, Controls& controls,
                     RenderSettings& render, UiState& ui);

} // namespace caelosph
