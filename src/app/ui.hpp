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

struct UiState {
    ActiveDrawer drawer{ActiveDrawer::None};
    bool hide_hud{false}; // H key toggles clean full-viewport cinematic mode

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
