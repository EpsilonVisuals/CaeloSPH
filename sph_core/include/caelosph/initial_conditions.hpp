#pragma once
#include "caelosph/body_setup.hpp"
#include "caelosph/particle_state.hpp"
#include <cstddef>
#include <cstdint>

namespace caelosph {

enum class DemoPreset : int {
    EarthMercuryImpact = 0,
    TheiaMoonImpact    = 1, // Hull et al. (2024) 500b073S Canonical Moon-Forming Impact
    TheiaTillotson     = 2, // Ruiz-Bonilla et al. (2021) Tillotson EOS Canonical Impact
    AccretionDisk      = 3,
    GalaxyMerger       = 4,
    BetaLyrae          = 5, // Beta Lyrae (Sheliak) real-data Roche-lobe overflow interacting binary
    EmptySandbox       = 6, // Blank orbital grid ready for +Catalog placement
};

const char* preset_name(DemoPreset preset);
UnitScale compute_scene_unit_scale(const SceneSetup& setup);
SceneSetup make_preset_setup(DemoPreset preset, std::uint32_t total_particles);
ParticleCloud build_particle_cloud(const SceneSetup& setup, std::uint64_t seed = 42,
                                   const UnitScale* override_units = nullptr);
ParticleCloud generate_demo_preset(DemoPreset preset, std::size_t target_particles, std::uint64_t seed = 42);

} // namespace caelosph
