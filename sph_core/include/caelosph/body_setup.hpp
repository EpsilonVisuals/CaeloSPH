#pragma once
#include "caelosph/material.hpp"
#include "caelosph/math.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace caelosph {

enum class BodyKind : std::uint32_t {
    Planet = 0,
    AccretionDisk = 1,
    Galaxy = 2,
    Star = 3,
};

enum class PlanetTextureId : std::uint32_t {
    Earth     = 0,
    Mercury   = 1,
    Mars      = 2,
    Moon      = 3,
    GasGiant  = 4,
    Star      = 5,
    RocheStar = 6, // Volumetric glowing stellar plasma + L1 stream + B-star core
};

enum class BodyShape : std::uint32_t {
    Sphere     = 0, // Standard spherical planet / star
    GoldNugget = 1, // Irregular 3D FBM-sculpted planetary gold nugget
    Torus      = 2, // Centrifugally balanced toroidal ("Donut") planet
    Cube       = 3, // Cube-shaped planet (collapses under self-gravity)
};

struct BodySpec {
    std::string name{"Earth"};
    BodyKind kind{BodyKind::Planet};
    BodyShape shape{BodyShape::Sphere};
    PlanetTextureId texture{PlanetTextureId::Earth};

    // Geometry & physical parameters in SI units
    double radius_m{kEarthRadius_m};
    double torus_minor_ratio{0.28};     // For BodyShape::Torus: r_minor / R_major
    double mass_kg{kEarthMass_kg};
    bool differentiated{true};          // Iron core + Silicate mantle
    double core_mass_fraction{0.32};    // Earth ~ 0.32, Mercury ~ 0.65
    MaterialId mantle_material{MaterialId::Silicate};
    MaterialId core_material{MaterialId::Iron};

    // Thermodynamics
    double surface_temp_K{288.0};
    double core_temp_K{5500.0};

    // Kinematics (SI: m, m/s, rad/s)
    Vec3 position_m{0.0, 0.0, 0.0};
    Vec3 velocity_m_s{0.0, 0.0, 0.0};
    double spin_rad_s{0.0};
    double tilt_rad{0.0};

    // Particle budget weight
    std::uint32_t target_particles{16384};
};

struct ImpactKinematicsTarget {
    bool active{false};
    double impact_b{0.73};        // b = sin(theta) at contact
    double contact_v_m_s{0.0};    // >0: fixed contact speed (m/s); <=0: use v_esc_multiplier * v_esc
    double v_esc_multiplier{1.0}; // multiple of mutual escape velocity sqrt(2G(M1+M2)/(R1+R2))
    double sep_r1_mult{3.0};      // initial center-to-center distance in multiples of R1
    bool com_frame{true};         // zero-momentum COM frame so merged Earth + disk stays centered
};

struct SceneSetup {
    std::string name{"Earth - Mercury Giant Impact"};
    std::vector<BodySpec> bodies;
    ImpactKinematicsTarget impact_target{};
    bool enable_sph{true};        // false = Pure N-Body gravity
    double bh_theta{0.55};        // Barnes-Hut opening angle
    double cfl_factor{0.25};      // Adaptive timestep CFL
    double alpha_visc{1.0};       // Monaghan artificial viscosity alpha
    double beta_visc{2.0};        // Monaghan artificial viscosity beta
    double softening_scale{0.45}; // Gravitational softening fraction of h
    double suggested_camera_dist{5.5};
};

// Exact 2-body Keplerian inverse solver: computes initial positions & velocities at d0 = sep_r1_mult * r1_m
// so two bodies with masses (b1.mass_kg, b2.mass_kg) and radii (r1_m, r2_m) collide at exact impact parameter b
// and exact contact velocity (fixed contact_v_m_s or v_esc_multiplier * v_esc).
void apply_two_body_impact_kinematics(BodySpec& b1, BodySpec& b2,
                                      double r1_m, double r2_m,
                                      const ImpactKinematicsTarget& target);

// Built-in catalog presets for Setup mode
BodySpec make_catalog_body(const std::string& catalog_id, Vec3 pos_m = {}, Vec3 vel_m_s = {});
SceneSetup make_default_impact_scene(std::uint32_t total_particles = 24000);
SceneSetup make_theia_moon_forming_scene(std::uint32_t total_particles = 60000);
SceneSetup make_theia_tillotson_scene(std::uint32_t total_particles = 60000);
SceneSetup make_accretion_disk_scene(std::uint32_t total_particles = 40000);
SceneSetup make_galaxy_merger_scene(std::uint32_t total_particles = 40000);
SceneSetup make_beta_lyrae_scene(std::uint32_t total_particles = 40000);

} // namespace caelosph
