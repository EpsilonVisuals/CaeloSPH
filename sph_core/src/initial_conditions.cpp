#include "caelosph/initial_conditions.hpp"
#include "caelosph/material.hpp"
#include "caelosph/math.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace caelosph {

const char* preset_name(DemoPreset preset) {
    switch (preset) {
    case DemoPreset::EarthMercuryImpact: return "Earth - Mercury Impact";
    case DemoPreset::TheiaMoonImpact:    return "Theia Moon Impact (Hull 2024)";
    case DemoPreset::TheiaTillotson:     return "Theia Canonical (Ruiz-Bonilla 2021)";
    case DemoPreset::AccretionDisk:      return "Black Hole Accretion Disk";
    case DemoPreset::GalaxyMerger:       return "Spiral Galaxy Merger";
    case DemoPreset::BetaLyrae:          return "Beta Lyrae (Roche Lobe)";
    case DemoPreset::EmptySandbox:       return "Empty Sandbox";
    default: return "Unknown";
    }
}

void apply_two_body_impact_kinematics(BodySpec& b1, BodySpec& b2,
                                      double r1_m, double r2_m,
                                      const ImpactKinematicsTarget& target) {
    const double m1 = std::max(1e15, b1.mass_kg);
    const double m2 = std::max(1e15, b2.mass_kg);
    const double m_tot = m1 + m2;
    const double r_c = std::max(1e4, r1_m + r2_m);
    const double d0 = std::max(1.25 * r_c, target.sep_r1_mult * std::max(1e4, r1_m));

    const double v_esc = std::sqrt(2.0 * kG_SI * m_tot / r_c);
    const double v_imp = (target.contact_v_m_s > 0.0)
        ? target.contact_v_m_s
        : (std::max(0.2, target.v_esc_multiplier) * v_esc);
    const double b = std::clamp(target.impact_b, 0.0, 0.98);

    // Exact 2-body conservation of orbital energy & angular momentum from d0 to contact r_c:
    //   v0^2 = v_imp^2 - 2*G*M_tot*(1/r_c - 1/d0)
    //   v0_t = r_c * v_imp * b / d0
    //   v0_r = -sqrt(v0^2 - v0_t^2)
    const double grav_gain = 2.0 * kG_SI * m_tot * (1.0 / r_c - 1.0 / d0);
    const double v0_sq = std::max(0.0, v_imp * v_imp - grav_gain);
    const double v0_t = (r_c * v_imp * b) / d0;
    const double v0_r = -std::sqrt(std::max(0.0, v0_sq - v0_t * v0_t));

    const Vec3 r_rel{d0, 0.0, 0.0};
    const Vec3 v_rel{v0_r, v0_t, 0.0};

    if (target.com_frame) {
        const double f1 = m2 / m_tot;
        const double f2 = m1 / m_tot;
        b1.position_m   = r_rel * (-f1);
        b2.position_m   = r_rel * ( f2);
        b1.velocity_m_s = v_rel * (-f1);
        b2.velocity_m_s = v_rel * ( f2);
    } else {
        b1.position_m   = {0.0, 0.0, 0.0};
        b2.position_m   = r_rel;
        b1.velocity_m_s = {0.0, 0.0, 0.0};
        b2.velocity_m_s = v_rel;
    }
}

BodySpec make_catalog_body(const std::string& catalog_id, Vec3 pos_m, Vec3 vel_m_s) {
    BodySpec b{};
    b.position_m = pos_m;
    b.velocity_m_s = vel_m_s;
    b.kind = BodyKind::Planet;

    if (catalog_id == "Mercury") {
        b.name = "Mercury";
        b.texture = PlanetTextureId::Mercury;
        b.radius_m = 2.4397e6;
        b.mass_kg = 3.3011e23;
        b.differentiated = true;
        b.core_mass_fraction = 0.65;
        b.mantle_material = MaterialId::Silicate;
        b.core_material = MaterialId::Iron;
        b.surface_temp_K = 440.0;
        b.core_temp_K = 2200.0;
        b.target_particles = 4096;
    } else if (catalog_id == "Mars") {
        b.name = "Mars";
        b.texture = PlanetTextureId::Mars;
        b.radius_m = 3.3895e6;
        b.mass_kg = 6.4171e23;
        b.differentiated = true;
        b.core_mass_fraction = 0.25;
        b.mantle_material = MaterialId::Silicate;
        b.core_material = MaterialId::Iron;
        b.surface_temp_K = 215.0;
        b.core_temp_K = 2500.0;
        b.target_particles = 6144;
    } else if (catalog_id == "Moon") {
        b.name = "Moon";
        b.texture = PlanetTextureId::Moon;
        b.radius_m = 1.7374e6;
        b.mass_kg = 7.342e22;
        b.differentiated = false;
        b.core_mass_fraction = 0.05;
        b.mantle_material = MaterialId::Silicate;
        b.core_material = MaterialId::Iron;
        b.surface_temp_K = 250.0;
        b.core_temp_K = 1600.0;
        b.target_particles = 3072;
    } else if (catalog_id == "GasGiant") {
        b.name = "Jovian Giant";
        b.texture = PlanetTextureId::GasGiant;
        b.radius_m = 2.5 * kEarthRadius_m;
        b.mass_kg = 12.0 * kEarthMass_kg;
        b.differentiated = false;
        b.mantle_material = MaterialId::IdealGas;
        b.core_material = MaterialId::IdealGas;
        b.surface_temp_K = 165.0;
        b.core_temp_K = 12000.0;
        b.target_particles = 12000;
    } else if (catalog_id == "GoldNugget") {
        b.name = "Gold Nugget";
        b.shape = BodyShape::GoldNugget;
        b.texture = PlanetTextureId::Moon; // Micro-roughness grain modulated by Gold metallic PBR shader
        b.radius_m = 0.65 * kEarthRadius_m;
        b.mass_kg = 1.05 * kEarthMass_kg;
        b.differentiated = false;
        b.mantle_material = MaterialId::Gold;
        b.core_material = MaterialId::Gold;
        b.surface_temp_K = 300.0;
        b.core_temp_K = 950.0;
        b.target_particles = 12000;
    } else if (catalog_id == "DonutPlanet") {
        b.name = "Donut Planet";
        b.shape = BodyShape::Torus;
        b.texture = PlanetTextureId::Earth;
        b.radius_m = 2.0 * kEarthRadius_m; // Major radius R_0 = 2.0 R_e, tube radius r_0 = 0.56 R_e
        b.torus_minor_ratio = 0.28;
        b.mass_kg = 1.65 * kEarthMass_kg;
        b.differentiated = false;
        b.mantle_material = MaterialId::Silicate;
        b.core_material = MaterialId::Iron;
        b.surface_temp_K = 288.0;
        b.core_temp_K = 1800.0;
        b.target_particles = 16384;
    } else if (catalog_id == "CubeEarth") {
        b.name = "Cube Earth";
        b.shape = BodyShape::Cube;
        b.texture = PlanetTextureId::Earth;
        b.radius_m = kEarthRadius_m;
        b.mass_kg = kEarthMass_kg;
        b.differentiated = true;
        b.core_mass_fraction = 0.32;
        b.mantle_material = MaterialId::Silicate;
        b.core_material = MaterialId::Iron;
        b.surface_temp_K = 288.0;
        b.core_temp_K = 5200.0;
        b.spin_rad_s = 7.2921e-5;
        b.target_particles = 16384;
    } else {
        b.name = "Earth";
        b.texture = PlanetTextureId::Earth;
        b.radius_m = kEarthRadius_m;
        b.mass_kg = kEarthMass_kg;
        b.differentiated = true;
        b.core_mass_fraction = 0.32;
        b.mantle_material = MaterialId::Silicate;
        b.core_material = MaterialId::Iron;
        b.surface_temp_K = 288.0;
        b.core_temp_K = 5500.0;
        b.spin_rad_s = 7.2921e-5;
        b.target_particles = 16384;
    }
    return b;
}

SceneSetup make_default_impact_scene(std::uint32_t total_particles) {
    SceneSetup s{};
    s.name = "Earth - Mercury Impact";
    s.enable_sph = true;
    s.bh_theta = 0.55;
    s.cfl_factor = 0.25;
    s.alpha_visc = 1.0;
    s.beta_visc = 2.0;
    s.softening_scale = 0.45;
    s.suggested_camera_dist = 4.6;

    const std::uint32_t n_merc = std::max(1500u, (total_particles * 22u) / 100u);
    const std::uint32_t n_earth = std::max(4000u, total_particles - n_merc);

    auto earth = make_catalog_body("Earth", {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    earth.target_particles = n_earth;

    auto mercury = make_catalog_body("Mercury", {2.35 * kEarthRadius_m, 0.42 * kEarthRadius_m, 0.0},
                                     {-4800.0, -750.0, 0.0});
    mercury.target_particles = n_merc;

    s.bodies.push_back(earth);
    s.bodies.push_back(mercury);
    return s;
}

SceneSetup make_theia_moon_forming_scene(std::uint32_t total_particles) {
    // Hull et al. (2024) PSJ 500b073S Canonical Moon-Forming Giant Impact (Table 1):
    //   Proto-Earth: 5.29e24 kg (0.88577 M_e), R = 6288.89 km (0.98711 R_e), 30% Iron core / 70% Silicate mantle
    //   Theia:       7.91e23 kg (0.13245 M_e), R = 3524.14 km (0.55315 R_e), 30% Iron core / 70% Silicate mantle
    //   Contact:     theta = 46.886 deg (b = 0.73), v_imp = 9.09777 km/s, initial sep = 3 * R1, zero spin
    //   Strict equal-mass SPH particle allocation (52,195 : 7,805 at 60k)
    SceneSetup s{};
    s.name = "Theia Moon Impact (Hull 2024)";
    s.enable_sph = true;
    s.bh_theta = 0.55;
    s.cfl_factor = 0.25;
    s.alpha_visc = 1.0;
    s.beta_visc = 2.0;
    s.softening_scale = 0.45;
    s.suggested_camera_dist = 7.2;

    const double m_proto = 5.29e24;
    const double m_theia = 7.91e23;
    const std::uint32_t tot = std::max(4096u, total_particles);
    const std::uint32_t n_theia = std::max(512u, static_cast<std::uint32_t>(std::round(tot * (m_theia / (m_proto + m_theia)))));
    const std::uint32_t n_proto = tot - n_theia;

    auto earth = make_catalog_body("Earth");
    earth.name = "Proto-Earth";
    earth.mass_kg = m_proto;
    earth.radius_m = 6288.89e3;
    earth.differentiated = true;
    earth.core_mass_fraction = 0.30;
    earth.mantle_material = MaterialId::Silicate;
    earth.core_material = MaterialId::Iron;
    earth.surface_temp_K = 500.0;
    earth.core_temp_K = 5000.0;
    earth.spin_rad_s = 0.0;
    earth.target_particles = n_proto;

    auto theia = make_catalog_body("Mars");
    theia.name = "Theia";
    theia.mass_kg = m_theia;
    theia.radius_m = 3524.14e3;
    theia.differentiated = true;
    theia.core_mass_fraction = 0.30;
    theia.mantle_material = MaterialId::Silicate;
    theia.core_material = MaterialId::Iron;
    theia.surface_temp_K = 500.0;
    theia.core_temp_K = 3200.0;
    theia.spin_rad_s = 0.0;
    theia.target_particles = n_theia;

    s.impact_target.active = true;
    s.impact_target.impact_b = 0.73;
    s.impact_target.contact_v_m_s = 9097.77;
    s.impact_target.v_esc_multiplier = 1.0;
    s.impact_target.sep_r1_mult = 3.0;
    s.impact_target.com_frame = true;
    apply_two_body_impact_kinematics(earth, theia, earth.radius_m, theia.radius_m, s.impact_target);

    s.bodies.push_back(earth);
    s.bodies.push_back(theia);
    return s;
}

SceneSetup make_theia_tillotson_scene(std::uint32_t total_particles) {
    // Ruiz-Bonilla et al. (2021) MNRAS 500:2861 — Tillotson EOS Canonical Moon-Forming Impact:
    //   Proto-Earth: 0.887 M_e, 30% Tillotson Iron core / 70% Tillotson Granite-Silicate mantle, T_surf ~ 500 K
    //   Theia:       0.133 M_e, 30% Tillotson Iron core / 70% Tillotson Granite-Silicate mantle, T_surf ~ 500 K
    //   Contact:     theta = 45.0 deg (b = sin 45), v_imp = 1.00 * v_esc (recomputed from post-relaxation radii!), zero spin
    //   Strict equal-mass SPH particle allocation
    SceneSetup s{};
    s.name = "Theia Canonical (Ruiz-Bonilla 2021)";
    s.enable_sph = true;
    s.bh_theta = 0.55;
    s.cfl_factor = 0.25;
    s.alpha_visc = 1.0;
    s.beta_visc = 2.0;
    s.softening_scale = 0.45;
    s.suggested_camera_dist = 7.2;

    const double m_proto = 0.887 * kEarthMass_kg;
    const double m_theia = 0.133 * kEarthMass_kg;
    const std::uint32_t tot = std::max(4096u, total_particles);
    const std::uint32_t n_theia = std::max(512u, static_cast<std::uint32_t>(std::round(tot * (m_theia / (m_proto + m_theia)))));
    const std::uint32_t n_proto = tot - n_theia;

    auto earth = make_catalog_body("Earth");
    earth.name = "Proto-Earth";
    earth.mass_kg = m_proto;
    earth.radius_m = 1.005 * kEarthRadius_m; // Initial guess; settled to exact Tillotson equilibrium by GPU relaxation
    earth.differentiated = true;
    earth.core_mass_fraction = 0.30;
    earth.mantle_material = MaterialId::Silicate;
    earth.core_material = MaterialId::Iron;
    earth.surface_temp_K = 500.0;
    earth.core_temp_K = 5000.0;
    earth.spin_rad_s = 0.0;
    earth.target_particles = n_proto;

    auto theia = make_catalog_body("Mars");
    theia.name = "Theia";
    theia.mass_kg = m_theia;
    theia.radius_m = 0.565 * kEarthRadius_m; // Initial guess; settled to exact Tillotson equilibrium by GPU relaxation
    theia.differentiated = true;
    theia.core_mass_fraction = 0.30;
    theia.mantle_material = MaterialId::Silicate;
    theia.core_material = MaterialId::Iron;
    theia.surface_temp_K = 500.0;
    theia.core_temp_K = 3200.0;
    theia.spin_rad_s = 0.0;
    theia.target_particles = n_theia;

    s.impact_target.active = true;
    s.impact_target.impact_b = std::sin(45.0 * kPi / 180.0);
    s.impact_target.contact_v_m_s = 0.0; // Use exact mutual escape velocity from post-relaxation radii
    s.impact_target.v_esc_multiplier = 1.0;
    s.impact_target.sep_r1_mult = 3.0;
    s.impact_target.com_frame = true;
    apply_two_body_impact_kinematics(earth, theia, earth.radius_m, theia.radius_m, s.impact_target);

    s.bodies.push_back(earth);
    s.bodies.push_back(theia);
    return s;
}

SceneSetup make_accretion_disk_scene(std::uint32_t total_particles) {
    SceneSetup s{};
    s.name = "Black Hole Accretion Disk";
    s.enable_sph = true;
    s.bh_theta = 0.60;
    s.cfl_factor = 0.30;
    s.alpha_visc = 0.45;
    s.beta_visc = 0.90;
    s.softening_scale = 0.45;
    s.suggested_camera_dist = 13.5;

    BodySpec disk{};
    disk.name = "Kerr Black Hole";
    disk.kind = BodyKind::AccretionDisk;
    disk.texture = PlanetTextureId::Star;
    disk.radius_m = 8.4e9;
    disk.mass_kg = kSolarMass_kg;
    disk.mantle_material = MaterialId::IdealGas;
    disk.core_material = MaterialId::IdealGas;
    disk.target_particles = std::max(4000u, total_particles);
    s.bodies.push_back(disk);
    return s;
}

SceneSetup make_galaxy_merger_scene(std::uint32_t total_particles) {
    SceneSetup s{};
    s.name = "Spiral Galaxy Merger";
    s.enable_sph = false; // Pure collisionless self-gravity N-Body (stars + live dark-matter halo)
    s.bh_theta = 0.62;
    s.cfl_factor = 0.30;
    s.softening_scale = 0.65;
    s.suggested_camera_dist = 23.0;

    constexpr double kKpc = 3.08567758149e19;
    const std::uint32_t n_a = std::max(3000u, (total_particles * 54u) / 100u);
    const std::uint32_t n_b = std::max(2500u, total_particles - n_a);

    // Gravitationally bound prograde-prograde Antennae-like encounter in exact COM frame:
    // Total mass M = 7.0e10 M_sun (including live dark-matter halos), separation d0 = 10.94 kpc,
    // v_esc ~ 235 km/s, initial relative speed v_rel ~ 91 km/s (< 0.39 v_esc -> deeply bound!).
    BodySpec g1{};
    g1.name = "Galaxy A";
    g1.kind = BodyKind::Galaxy;
    g1.texture = PlanetTextureId::Star;
    g1.radius_m = 4.5 * kKpc;
    g1.mass_kg = 4.0e10 * kSolarMass_kg;
    g1.position_m = {-4.50 * kKpc, -1.286 * kKpc, 0.257 * kKpc};
    g1.velocity_m_s = {3.38e4, -1.95e4, -0.18e4};
    g1.tilt_rad = 0.42;
    g1.target_particles = n_a;

    BodySpec g2 = g1;
    g2.name = "Galaxy B";
    g2.radius_m = 3.9 * kKpc;
    g2.mass_kg = 3.0e10 * kSolarMass_kg;
    g2.position_m = {6.00 * kKpc, 1.714 * kKpc, -0.343 * kKpc};
    g2.velocity_m_s = {-4.50e4, 2.61e4, 0.24e4};
    g2.tilt_rad = -0.55;
    g2.target_particles = n_b;

    s.bodies.push_back(g1);
    s.bodies.push_back(g2);
    return s;
}

SceneSetup make_beta_lyrae_scene(std::uint32_t total_particles) {
    // Sheliak / Beta Lyrae A (渐台二) — Semi-detached Roche-lobe overflow eclipsing binary
    // Exact spectro-interferometric benchmark parameters from Mourard et al. (2018, A&A 618:A112)
    // and Broz et al. (2020, A&A 645:A51, Tables 1, 2, 4):
    //   Donor  (Beta Lyr Aa2, B6-8 II): M1 = 2.909704 M_sun, R_L_eq = 15.148 R_sun (R_pole ~ 14.1 R_sun),
    //                                   T_eff = 13,300 K (T_pole ~ 14,300 K), synchronous P = 12.94 d
    //   Gainer (Beta Lyr Aa1, B0.5 V):  M2 = 13.048 M_sun, R2 = 5.987 R_sun, T_eff = 30,000 K
    //   Orbit:  a = 58.3967 R_sun (0.2716 AU), e = 0, q = M1/M2 = 0.2230, Omega = 5.61994e-6 rad/s
    //   L1:     x = +27.23 R_sun (20.52 R_sun from Donor center)
    //   Disk:   r_in = 8.7 R_sun (535 km/s, 30,000 K) .. r_out = 30.8 R_sun (284 km/s, 8,000 K),
    //           half-thickness H ~ 6.5 R_sun, M_disk = 1.0e-3 M_sun
    SceneSetup s{};
    s.name = "Beta Lyrae (Roche Lobe)";
    s.enable_sph = true;
    s.bh_theta = 0.55;
    s.cfl_factor = 0.28;
    s.alpha_visc = 1.0;
    s.beta_visc = 2.0;
    s.softening_scale = 0.45;
    s.suggested_camera_dist = 8.8;

    const std::uint32_t n_tot   = std::max(4096u, total_particles);
    const std::uint32_t n_donor = (n_tot * 58u) / 100u; // Donor core + 3D Roche envelope + ballistic L1 stream
    const std::uint32_t n_disk  = n_tot - n_donor;      // Gainer core + thick accretion disk

    BodySpec donor{};
    donor.name = "Beta Lyr Donor";
    donor.kind = BodyKind::Star;
    donor.texture = PlanetTextureId::RocheStar;
    donor.mass_kg = 2.909704 * kSolarMass_kg;
    donor.radius_m = 15.148 * kSolarRadius_m;
    donor.differentiated = false;
    donor.mantle_material = MaterialId::IdealGas;
    donor.core_material = MaterialId::IdealGas;
    donor.surface_temp_K = 13300.0;
    donor.core_temp_K = 2.5e6;
    donor.position_m = {47.74875 * kSolarRadius_m, 0.0, 0.0};
    donor.velocity_m_s = {0.0, 186687.78, 0.0};
    donor.spin_rad_s = 5.61994e-6;
    donor.target_particles = n_donor;

    BodySpec gainer{};
    gainer.name = "Beta Lyr Gainer";
    gainer.kind = BodyKind::AccretionDisk;
    gainer.texture = PlanetTextureId::RocheStar;
    gainer.mass_kg = 13.048 * kSolarMass_kg;
    gainer.radius_m = 5.987 * kSolarRadius_m;
    gainer.differentiated = false;
    gainer.mantle_material = MaterialId::IdealGas;
    gainer.core_material = MaterialId::IdealGas;
    gainer.surface_temp_K = 30000.0;
    gainer.core_temp_K = 30000.0;
    gainer.position_m = {-10.64797 * kSolarRadius_m, 0.0, 0.0};
    gainer.velocity_m_s = {0.0, -41631.37, 0.0};
    gainer.target_particles = n_disk;

    s.bodies.push_back(donor);
    s.bodies.push_back(gainer);
    return s;
}

SceneSetup make_empty_sandbox_scene() {
    SceneSetup s{};
    s.name = "Empty Sandbox";
    s.enable_sph = true;
    s.bh_theta = 0.55;
    s.cfl_factor = 0.25;
    s.alpha_visc = 1.0;
    s.beta_visc = 2.0;
    s.softening_scale = 0.45;
    s.suggested_camera_dist = 8.5;
    return s;
}

SceneSetup make_preset_setup(DemoPreset preset, std::uint32_t total_particles) {
    switch (preset) {
    case DemoPreset::EarthMercuryImpact: return make_default_impact_scene(total_particles);
    case DemoPreset::TheiaMoonImpact:    return make_theia_moon_forming_scene(total_particles);
    case DemoPreset::TheiaTillotson:     return make_theia_tillotson_scene(total_particles);
    case DemoPreset::AccretionDisk:      return make_accretion_disk_scene(total_particles);
    case DemoPreset::GalaxyMerger:       return make_galaxy_merger_scene(total_particles);
    case DemoPreset::BetaLyrae:          return make_beta_lyrae_scene(total_particles);
    case DemoPreset::EmptySandbox:       return make_empty_sandbox_scene();
    default: return make_default_impact_scene(total_particles);
    }
}

namespace {

// Build 1D radial hydrostatic equilibrium profile for a planet (core + mantle).
struct RadialProfile {
    static constexpr int kBins = 128;
    double core_radius_frac{0.5};
    std::array<double, kBins + 1> rho_si{};
    std::array<double, kBins + 1> u_si{};
    std::array<double, kBins + 1> enc_mass_frac{};
};

RadialProfile solve_planet_profile(const BodySpec& body) {
    RadialProfile prof{};
    const double R = std::max(1e4, body.radius_m);
    const double M = std::max(1e15, body.mass_kg);
    const double mean_rho = M / ((4.0 / 3.0) * kPi * R * R * R);

    const auto core_p = tillotson_params_si(body.core_material);
    const auto mantle_p = tillotson_params_si(body.mantle_material);

    if (body.differentiated && body.mantle_material != MaterialId::IdealGas) {
        const double f_m = std::clamp(body.core_mass_fraction, 0.05, 0.85);
        // Estimate core radius fraction from mass fraction and core/mantle reference densities
        const double ratio = (f_m / std::max(100.0, core_p.rho0)) /
                             ((f_m / std::max(100.0, core_p.rho0)) + ((1.0 - f_m) / std::max(100.0, mantle_p.rho0)));
        prof.core_radius_frac = std::clamp(std::cbrt(ratio), 0.18, 0.85);
    } else {
        prof.core_radius_frac = 0.0;
    }

    // Initial density & temperature guess: strictly equals surface_temp_K at x = 1.0
    // (steep outer thermal boundary layer so crust stays cool while core is hot).
    for (int i = 0; i <= RadialProfile::kBins; ++i) {
        const double x = static_cast<double>(i) / RadialProfile::kBins;
        const bool in_core = (x < prof.core_radius_frac);
        const double cool = std::pow(std::max(0.0, 1.0 - x * x), 1.6);
        const double temp = body.surface_temp_K + (body.core_temp_K - body.surface_temp_K) * cool;
        const MaterialId mat = in_core ? body.core_material : body.mantle_material;
        const double cv = (mat == MaterialId::IdealGas) ? 2.07e4 : tillotson_params_si(mat).cv;
        prof.u_si[i] = std::max(5e4, temp * cv);
        const double base_rho = (mat == MaterialId::IdealGas) ? mean_rho : tillotson_params_si(mat).rho0;
        prof.rho_si[i] = base_rho * (1.0 + 0.45 * (1.0 - x * x));
    }

    // 6 relaxation iterations aligning rho(r) with hydrostatic overburden pressure P(r).
    // Note: never rescale rho_si arbitrarily after EOS inversion (stiff Tillotson EOS would
    // jump by GPa!). Instead adjust core_radius_frac gently so integrated mass matches M naturally.
    const double dr = R / RadialProfile::kBins;
    for (int iter = 0; iter < 6; ++iter) {
        std::array<double, RadialProfile::kBins + 1> m_enc{};
        for (int i = 1; i <= RadialProfile::kBins; ++i) {
            const double r_mid = (i - 0.5) * dr;
            const double rho_mid = 0.5 * (prof.rho_si[i - 1] + prof.rho_si[i]);
            m_enc[i] = m_enc[i - 1] + 4.0 * kPi * r_mid * r_mid * dr * rho_mid;
        }
        const double total_m = std::max(1.0, m_enc[RadialProfile::kBins]);
        for (int i = 0; i <= RadialProfile::kBins; ++i) {
            prof.enc_mass_frac[i] = m_enc[i] / total_m;
        }
        if (body.mantle_material == MaterialId::IdealGas) {
            const double scale = M / total_m;
            for (int i = 0; i <= RadialProfile::kBins; ++i) prof.rho_si[i] *= scale;
            break;
        }

        // Gently nudge core_radius_frac on differentiated planets so EOS-equilibrium mass tracks target M
        if (body.differentiated && iter < 4) {
            const double m_ratio = M / total_m;
            if (m_ratio > 1.02) prof.core_radius_frac = std::min(0.86, prof.core_radius_frac + 0.04);
            else if (m_ratio < 0.98) prof.core_radius_frac = std::max(0.15, prof.core_radius_frac - 0.04);
        }

        // Integrate hydrostatic pressure inward from surface P(R) = 0 using actual target gravity scale
        const double g_scale = M / total_m;
        std::array<double, RadialProfile::kBins + 1> p_eq{};
        for (int i = RadialProfile::kBins - 1; i >= 0; --i) {
            const double r_mid = std::max(0.5 * dr, (i + 0.5) * dr);
            const double m_mid = 0.5 * (m_enc[i] + m_enc[i + 1]) * g_scale;
            const double rho_mid = 0.5 * (prof.rho_si[i] + prof.rho_si[i + 1]);
            const double g = kG_SI * m_mid / (r_mid * r_mid);
            p_eq[i] = p_eq[i + 1] + rho_mid * g * dr;
        }

        // Invert Tillotson EOS for rho at each bin using bisection
        for (int i = 0; i <= RadialProfile::kBins; ++i) {
            const double x = static_cast<double>(i) / RadialProfile::kBins;
            const MaterialId mat = (x < prof.core_radius_frac) ? body.core_material : body.mantle_material;
            const double rho0 = tillotson_params_si(mat).rho0;
            double lo = rho0 * 0.98;
            double hi = rho0 * 3.5;
            for (int b = 0; b < 16; ++b) {
                const double mid = 0.5 * (lo + hi);
                const double p_mid = evaluate_eos_si(mat, mid, prof.u_si[i]).pressure;
                if (p_mid < p_eq[i]) lo = mid;
                else hi = mid;
            }
            prof.rho_si[i] = 0.5 * (lo + hi);
        }
    }

    // Final CDF computation (keep equilibrium rho_si intact!)
    double m_sum = 0.0;
    prof.enc_mass_frac[0] = 0.0;
    for (int i = 1; i <= RadialProfile::kBins; ++i) {
        const double r_mid = (i - 0.5) * dr;
        const double rho_mid = 0.5 * (prof.rho_si[i - 1] + prof.rho_si[i]);
        m_sum += 4.0 * kPi * r_mid * r_mid * dr * rho_mid;
        prof.enc_mass_frac[i] = m_sum;
    }
    const double norm = 1.0 / std::max(1.0, m_sum);
    for (int i = 0; i <= RadialProfile::kBins; ++i) {
        prof.enc_mass_frac[i] *= norm;
    }
    return prof;
}

// Modified Bessel functions I0, I1, K0, K1 (Abramowitz & Stegun 9.8.1-9.8.8, ~1e-7 accuracy)
// Used for the exact Freeman (1970) exponential disk rotation curve.
double bessel_i0(double x) {
    const double ax = std::abs(x);
    if (ax < 3.75) {
        const double y = (x / 3.75) * (x / 3.75);
        return 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492 + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))));
    }
    const double y = 3.75 / ax;
    return (std::exp(ax) / std::sqrt(ax)) *
           (0.39894228 + y * (0.01328592 + y * (0.00225319 + y * (-0.00157565 + y * (0.00916281 +
            y * (-0.02057706 + y * (0.02635537 + y * (-0.01647633 + y * 0.00392377))))))));
}

double bessel_i1(double x) {
    const double ax = std::abs(x);
    double ans = 0.0;
    if (ax < 3.75) {
        const double y = (x / 3.75) * (x / 3.75);
        ans = ax * (0.5 + y * (0.87890594 + y * (0.51498869 + y * (0.15084934 + y * (0.02658733 + y * (0.00301532 + y * 0.00032411))))));
    } else {
        const double y = 3.75 / ax;
        ans = (std::exp(ax) / std::sqrt(ax)) *
              (0.39894228 + y * (-0.03988024 + y * (-0.00362018 + y * (0.00163801 + y * (-0.01031555 +
               y * (0.02282967 + y * (-0.02895312 + y * (0.01787654 - y * 0.00420059))))))));
    }
    return (x < 0.0) ? -ans : ans;
}

double bessel_k0(double x) {
    if (x <= 2.0) {
        const double y = (x * x) * 0.25;
        return (-std::log(x * 0.5) * bessel_i0(x)) +
               (-0.57721566 + y * (0.42278420 + y * (0.23069756 + y * (0.03488590 + y * (0.00262698 + y * (0.00010750 + y * 0.00000740))))));
    }
    const double y = 2.0 / x;
    return (std::exp(-x) / std::sqrt(x)) *
           (1.25331414 + y * (-0.07832358 + y * (0.02189568 + y * (-0.01062446 + y * (0.00587872 + y * (-0.00251540 + y * 0.00053208))))));
}

double bessel_k1(double x) {
    if (x <= 2.0) {
        const double y = (x * x) * 0.25;
        return (std::log(x * 0.5) * bessel_i1(x)) +
               (1.0 / x) * (1.0 + y * (0.15443144 + y * (-0.67278579 + y * (-0.18156897 + y * (-0.01919402 + y * (-0.00110404 - y * 0.00004686))))));
    }
    const double y = 2.0 / x;
    return (std::exp(-x) / std::sqrt(x)) *
           (1.25331414 + y * (0.23498619 + y * (-0.03655620 + y * (0.01504268 + y * (-0.00780353 + y * (0.00325614 - y * 0.00068245))))));
}

// Freeman (1970) softened exponential disk circular speed squared v_c^2(r) (G = 1).
double freeman_disk_vc2(double r, double M_d, double R_d, double soft_eff) {
    const double r_eff = std::hypot(r, soft_eff);
    const double y = r_eff / (2.0 * R_d);
    double bterm = 0.0;
    if (y < 24.0) {
        const double yc = std::max(1e-4, y);
        const double i0 = bessel_i0(yc), i1 = bessel_i1(yc);
        const double k0 = bessel_k0(yc), k1 = bessel_k1(yc);
        bterm = (2.0 * M_d / R_d) * yc * yc * std::max(0.0, i0 * k0 - i1 * k1);
    } else {
        bterm = M_d / r_eff;
    }
    return bterm * (r * r) / (r_eff * r_eff);
}

// Invert 1 - (1 + x) * exp(-x) = target (for 2D exponential surface density Sigma ~ exp(-r/Rd))
double invert_exp_disk_cdf(double target) {
    target = std::clamp(target, 1e-8, 0.999999);
    double x = 1.5;
    for (int it = 0; it < 16; ++it) {
        const double ex = std::exp(-x);
        const double f = 1.0 - (1.0 + x) * ex - target;
        const double df = std::max(1e-10, x * ex);
        x = std::max(1e-5, x - f / df);
    }
    return x;
}

// Exact 1D RK4 Lane-Emden n = 3/2 (gamma = 5/3) polytrope star profile in hydrostatic equilibrium.
RadialProfile solve_polytrope_profile(const BodySpec& body) {
    RadialProfile prof{};
    prof.core_radius_frac = 0.0;
    const double R = std::max(1e6, body.radius_m);
    const double M = std::max(1e24, body.mass_kg);

    // Integrate theta'' + (2/xi)*theta' + theta^(3/2) = 0 from xi = 0 to first zero xi_1 (~3.65375)
    std::vector<double> xi_v, th_v, dth_v;
    xi_v.reserve(1024); th_v.reserve(1024); dth_v.reserve(1024);
    double xi = 1e-4;
    double th = 1.0 - (xi * xi) / 6.0;
    double dth = -xi / 3.0;
    xi_v.push_back(0.0); th_v.push_back(1.0); dth_v.push_back(0.0);

    const double h = 0.005;
    auto rhs = [](double x, double t, double dt, double& out_dt, double& out_ddt) {
        out_dt = dt;
        const double t_pos = std::max(0.0, t);
        out_ddt = -t_pos * std::sqrt(t_pos) - (x > 1e-9 ? (2.0 / x) * dt : 0.0);
    };
    while (th > 0.0 && xi < 6.0) {
        xi_v.push_back(xi); th_v.push_back(th); dth_v.push_back(dth);
        double k1t, k1d, k2t, k2d, k3t, k3d, k4t, k4d;
        rhs(xi, th, dth, k1t, k1d);
        rhs(xi + 0.5 * h, th + 0.5 * h * k1t, dth + 0.5 * h * k1d, k2t, k2d);
        rhs(xi + 0.5 * h, th + 0.5 * h * k2t, dth + 0.5 * h * k2d, k3t, k3d);
        rhs(xi + h, th + h * k3t, dth + h * k3d, k4t, k4d);
        const double next_th = th + (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        const double next_dth = dth + (h / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        if (next_th <= 0.0) {
            const double frac = th / std::max(1e-12, th - next_th);
            xi_v.push_back(xi + frac * h);
            th_v.push_back(0.0);
            dth_v.push_back(dth + frac * (next_dth - dth));
            break;
        }
        xi += h;
        th = next_th;
        dth = next_dth;
    }

    const double xi1 = xi_v.back();
    const double neg_dth1 = std::max(1e-6, -dth_v.back());
    const double mean_rho = M / ((4.0 / 3.0) * kPi * R * R * R);
    const double rho_c = mean_rho * (xi1 / (3.0 * neg_dth1));
    const double u_coeff = (12.0 * kPi * kG_SI * R * R * rho_c) / (5.0 * xi1 * xi1);
    const double u_floor = std::max(5e4, body.surface_temp_K * 2.07e4);

    std::size_t cursor = 0;
    for (int i = 0; i <= RadialProfile::kBins; ++i) {
        const double x = static_cast<double>(i) / RadialProfile::kBins;
        const double xi_target = x * xi1;
        while (cursor + 2 < xi_v.size() && xi_v[cursor + 1] < xi_target) ++cursor;
        const double span = std::max(1e-12, xi_v[cursor + 1] - xi_v[cursor]);
        const double t = std::clamp((xi_target - xi_v[cursor]) / span, 0.0, 1.0);
        const double th_i = std::max(0.0, th_v[cursor] + t * (th_v[cursor + 1] - th_v[cursor]));
        const double dth_i = dth_v[cursor] + t * (dth_v[cursor + 1] - dth_v[cursor]);

        prof.rho_si[i] = std::max(1e-4 * mean_rho, rho_c * th_i * std::sqrt(th_i));
        prof.u_si[i] = std::max(u_floor, u_coeff * th_i);
        prof.enc_mass_frac[i] = std::clamp((-xi_target * xi_target * dth_i) / (xi1 * xi1 * neg_dth1), 0.0, 1.0);
    }
    prof.enc_mass_frac[0] = 0.0;
    prof.enc_mass_frac[RadialProfile::kBins] = 1.0;
    return prof;
}

} // namespace

UnitScale compute_scene_unit_scale(const SceneSetup& setup) {
    if (setup.bodies.empty()) {
        return UnitScale::from_length_mass(kEarthRadius_m, kEarthMass_kg);
    }
    if (setup.bodies[0].kind == BodyKind::Planet) {
        return UnitScale::from_length_mass(kEarthRadius_m, kEarthMass_kg);
    }
    if (setup.bodies[0].kind == BodyKind::Star) {
        double total_m = 0.0;
        for (const auto& b : setup.bodies) total_m += b.mass_kg;
        const double ref_L = std::max(kSolarRadius_m, setup.bodies[0].radius_m);
        const double ref_M = std::max(kSolarMass_kg, total_m);
        return UnitScale::from_length_mass(ref_L, ref_M);
    }
    if (setup.bodies[0].kind == BodyKind::AccretionDisk) {
        return UnitScale::from_length_mass(1.0e9, kSolarMass_kg);
    }
    return UnitScale::from_length_mass(3.08567758149e19, 1.0e10 * kSolarMass_kg);
}

ParticleCloud build_particle_cloud(const SceneSetup& setup, std::uint64_t seed,
                                   const UnitScale* override_units) {
    ParticleCloud cloud;
    cloud.sph_enabled = setup.enable_sph;
    cloud.suggested_camera_distance = setup.suggested_camera_dist;

    if (setup.bodies.empty()) {
        cloud.units = override_units ? *override_units : UnitScale::from_length_mass(kEarthRadius_m, kEarthMass_kg);
        return cloud;
    }

    cloud.units = override_units ? *override_units : compute_scene_unit_scale(setup);

    std::size_t total_est = 0;
    for (const auto& b : setup.bodies) total_est += b.target_particles;
    cloud.reserve(total_est);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> n01(0.0, 1.0);

    auto push = [&](Vec3 p_sim, Vec3 v_sim, double m_sim, double h_sim,
                    double rho_sim, double u_sim, double temp_K, double p_sim_pres,
                    MaterialId mat, std::uint32_t body_id, bool surface,
                    Vec3 unit_dir, PlanetTextureId tex, double radial_frac) {
        const auto pid = static_cast<std::uint32_t>(cloud.pos_mass.size());
        cloud.pos_mass.push_back({static_cast<float>(p_sim.x), static_cast<float>(p_sim.y),
                                  static_cast<float>(p_sim.z), static_cast<float>(m_sim)});
        cloud.vel_h.push_back({static_cast<float>(v_sim.x), static_cast<float>(v_sim.y),
                               static_cast<float>(v_sim.z), static_cast<float>(h_sim)});
        cloud.thermo.push_back({static_cast<float>(rho_sim), static_cast<float>(u_sim),
                                static_cast<float>(temp_K), static_cast<float>(p_sim_pres)});
        const std::uint32_t flags = (surface ? 1u : 0u) | (setup.enable_sph ? 2u : 0u);
        cloud.mat_flags.push_back({static_cast<std::uint32_t>(mat), body_id, flags, pid});
        const float packed_tex = static_cast<float>(static_cast<std::uint32_t>(tex)) +
                                 static_cast<float>(std::clamp(radial_frac, 0.0, 0.995));
        cloud.visual.push_back({static_cast<float>(unit_dir.x), static_cast<float>(unit_dir.y),
                                static_cast<float>(unit_dir.z), packed_tex});
    };

    const double golden_angle = kPi * (3.0 - std::sqrt(5.0));

    // Special coupled semi-detached Roche-lobe binary builder (Beta Lyrae / Sheliak):
    // Uses compact stellar gravity cores (flags & 8u) + equal-low-mass SPH gas particles across
    // (1) Donor's exact 3D corotating Roche-equipotential teardrop envelope,
    // (2) Coriolis-deflected ballistic L1 mass-transfer stream, and
    // (3) Mourard (2018) / Broz (2020) optically thick accretion disk (8.7..30.8 R_sun, H ~ 6.5 R_sun, 1e-3 M_sun).
    // This resolves the 1e-3 M_sun disk & L1 mass-transfer stream cleanly without 1000:1 SPH particle mass ratios!
    if (setup.bodies.size() == 2 &&
        setup.bodies[0].kind == BodyKind::Star && setup.bodies[0].texture == PlanetTextureId::RocheStar &&
        setup.bodies[1].kind == BodyKind::AccretionDisk && setup.bodies[1].texture == PlanetTextureId::RocheStar) {
        const auto& donor  = setup.bodies[0];
        const auto& gainer = setup.bodies[1];

        const Vec3 r1 = donor.position_m / cloud.units.length_m;
        const Vec3 v1 = donor.velocity_m_s / cloud.units.velocity_m_s;
        const Vec3 r2 = gainer.position_m / cloud.units.length_m;
        const Vec3 v2 = gainer.velocity_m_s / cloud.units.velocity_m_s;
        const double M1 = std::max(1e-3, donor.mass_kg / cloud.units.mass_kg);
        const double M2 = std::max(1e-3, gainer.mass_kg / cloud.units.mass_kg);
        const double M_tot = M1 + M2;

        const Vec3 r_com = (r1 * M1 + r2 * M2) / M_tot;
        const Vec3 v_com = (v1 * M1 + v2 * M2) / M_tot;

        const Vec3 a_vec = r1 - r2;
        const double a_sep = std::max(0.5, a_vec.length());
        const Vec3 ex = a_vec / a_sep;
        Vec3 h_vec = (r1 - r2).cross(v1 - v2);
        const Vec3 ez = (h_vec.length() > 1e-8) ? h_vec.normalized() : Vec3{0.0, 0.0, 1.0};
        const Vec3 ey = ez.cross(ex).normalized();

        const double x1 = (r1 - r_com).dot(ex); // > 0 (Donor on +x axis)
        const double x2 = (r2 - r_com).dot(ex); // < 0 (Gainer on -x axis)
        const double omega = (donor.spin_rad_s > 0.0)
            ? (donor.spin_rad_s * cloud.units.time_s)
            : std::sqrt(M_tot / (a_sep * a_sep * a_sep));

        const double h_core1 = 0.62;
        const double h_core2 = 0.36;
        const double eps1 = std::max(1e-4, setup.softening_scale * h_core1);
        const double eps2 = std::max(1e-4, setup.softening_scale * h_core2);
        const double eps1_2 = eps1 * eps1;
        const double eps2_2 = eps2 * eps2;

        auto to_world_pos = [&](Vec3 l) { return r_com + ex * l.x + ey * l.y + ez * l.z; };
        auto to_world_vec = [&](Vec3 l) { return ex * l.x + ey * l.y + ez * l.z; };

        auto roche_phi = [&](double lx, double ly, double lz) {
            const double d1 = std::sqrt((lx - x1) * (lx - x1) + ly * ly + lz * lz + eps1_2);
            const double d2 = std::sqrt((lx - x2) * (lx - x2) + ly * ly + lz * lz + eps2_2);
            return -M1 / d1 - M2 / d2 - 0.5 * omega * omega * (lx * lx + ly * ly);
        };
        auto roche_dphi_dx = [&](double lx) {
            const double dx1 = lx - x1;
            const double dx2 = lx - x2;
            const double r1_3 = std::pow(dx1 * dx1 + eps1_2, 1.5);
            const double r2_3 = std::pow(dx2 * dx2 + eps2_2, 1.5);
            return (M1 * dx1) / r1_3 + (M2 * dx2) / r2_3 - omega * omega * lx;
        };

        // Exact L1 Lagrange saddle point between Gainer (x2) and Donor (x1)
        double lo = x2 + 0.08 * a_sep;
        double hi = x1 - 0.08 * a_sep;
        for (int it = 0; it < 52; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (roche_dphi_dx(mid) > 0.0) lo = mid;
            else hi = mid;
        }
        const double x_L1 = 0.5 * (lo + hi);
        const double phi_L1 = roche_phi(x_L1, 0.0, 0.0);
        const double phi_c1 = roche_phi(x1, 0.0, 0.0);
        const double dphi_max = std::max(1e-4, phi_L1 - phi_c1);
        const double phi_surf = phi_L1 + 0.015 * dphi_max; // 1.5% Roche-lobe overfill drives live L1 overflow

        const std::uint32_t N0 = std::max(128u, donor.target_particles);
        const std::uint32_t N1 = std::max(128u, gainer.target_particles);
        const std::uint32_t N_stream = std::max(64u, N0 / 9u);
        const std::uint32_t N_env    = (N0 > N_stream + 1u) ? (N0 - 1u - N_stream) : 64u;
        const std::uint32_t N_disk   = (N1 > 1u) ? (N1 - 1u) : 64u;

        // Real Mourard (2018) / Broz (2020) disk mass (1.0e-3 M_sun) sets the shared equal SPH gas particle mass!
        const double M_disk_sim = (1.0e-3 * kSolarMass_kg) / cloud.units.mass_kg;
        const double mp_gas = M_disk_sim / static_cast<double>(N_disk);
        const double M_env_sim = mp_gas * static_cast<double>(N_env);
        const double M1_core = std::max(0.5 * M1, M1 - M_env_sim);

        // 1) Donor gravitating core (hidden non-hydro sink so luminous Roche envelope defines the teardrop photosphere)
        {
            const auto pid = static_cast<std::uint32_t>(cloud.pos_mass.size());
            cloud.pos_mass.push_back({static_cast<float>(r1.x), static_cast<float>(r1.y),
                                      static_cast<float>(r1.z), static_cast<float>(M1_core)});
            cloud.vel_h.push_back({static_cast<float>(v1.x), static_cast<float>(v1.y),
                                   static_cast<float>(v1.z), static_cast<float>(h_core1)});
            const double u_core = (donor.core_temp_K * 2.07e4) / cloud.units.energy_j_kg;
            cloud.thermo.push_back({1.0f, static_cast<float>(std::max(1e-4, u_core)),
                                    static_cast<float>(donor.core_temp_K), -1.0f});
            cloud.mat_flags.push_back({static_cast<std::uint32_t>(MaterialId::IdealGas), 0u, 4u | 8u, pid});
            cloud.visual.push_back({0.0f, 0.0f, 1.0f,
                static_cast<float>(static_cast<std::uint32_t>(PlanetTextureId::RocheStar)) + 0.01f});
        }

        // 2) Exact 3D corotating Roche-equipotential Donor envelope (gamma = 5/3 hydrostatic polytrope: u = 3/5 * dPhi)
        const double R_lobe_box = std::max(0.6, (x1 - x_L1) * 1.04);
        const double mean_rho_env = M_env_sim / ((4.0 / 3.0) * kPi * std::pow(donor.radius_m / cloud.units.length_m, 3.0));
        std::uint32_t placed_env = 0u;
        const std::uint32_t max_trials = N_env * 120u;
        for (std::uint32_t trial = 0u; trial < max_trials && placed_env < N_env; ++trial) {
            // Uniform point inside sphere of radius R_lobe_box around Donor center (x1, 0, 0)
            const double cos_t = 2.0 * u01(rng) - 1.0;
            const double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
            const double phi_a = 2.0 * kPi * u01(rng);
            const double rad   = R_lobe_box * std::cbrt(u01(rng));
            const double lx = x1 + rad * sin_t * std::cos(phi_a);
            if (lx < x_L1 - 0.025) continue;
            const double ly = rad * sin_t * std::sin(phi_a);
            const double lz = rad * cos_t;

            const double phi_val = roche_phi(lx, ly, lz);
            if (phi_val >= phi_surf) continue;
            const double eta = std::clamp((phi_surf - phi_val) / (phi_surf - phi_c1), 0.0, 1.0);
            if (u01(rng) > eta * std::sqrt(eta)) continue;

            // Exact 3D hydrostatic equilibrium u = (3/5) * (Phi_surf - Phi_eff), with von Zeipel gravity darkening floor
            const double polar_f = std::clamp(std::abs(lz) / 0.90, 0.0, 1.0);
            const double T_phot = 10800.0 + 3500.0 * polar_f; // ~10,800 K at L1 nose -> ~14,300 K at poles (avg ~13,300 K)
            const double u_phot = (T_phot * 2.07e4) / cloud.units.energy_j_kg;
            const double u_sim = std::max(u_phot, 0.6 * (phi_surf - phi_val));
            const double rho_sim = std::max(1e-7, mean_rho_env * (0.12 + 4.8 * eta * std::sqrt(eta)));
            const double p_sim = (2.0 / 3.0) * rho_sim * u_sim;
            const double temp_K = std::max(T_phot, (u_sim * cloud.units.energy_j_kg) / 2.07e4);
            const double h_sim = std::clamp(1.35 * std::cbrt(mp_gas / rho_sim), 0.055, 0.22);

            const Vec3 loc{lx, ly, lz};
            const Vec3 v_rot_loc{-omega * ly, omega * lx, 0.0};
            const Vec3 rel_d{lx - x1, ly, lz};
            const Vec3 dir_d = (rel_d.length() > 1e-8) ? rel_d.normalized() : Vec3{0.0, 0.0, 1.0};
            const double shell = std::clamp(1.0 - eta, 0.02, 0.99);
            push(to_world_pos(loc), v_com + to_world_vec(v_rot_loc), mp_gas, h_sim,
                 rho_sim, u_sim, temp_K, p_sim,
                 MaterialId::IdealGas, 0u, (shell > 0.72), to_world_vec(dir_d), PlanetTextureId::RocheStar, shell);
            ++placed_env;
        }

        // 3) Exact RK4 Coriolis-deflected ballistic L1 mass-transfer stream (Lubow & Shu 1975)
        const double r_in_sim  = (8.7 * kSolarRadius_m) / cloud.units.length_m;
        const double r_out_sim = (30.8 * kSolarRadius_m) / cloud.units.length_m;
        const double H_out_sim = (6.5 * kSolarRadius_m) / cloud.units.length_m;

        auto corot_accel = [&](Vec3 p, Vec3 v) -> Vec3 {
            const Vec3 d1{p.x - x1, p.y, p.z};
            const Vec3 d2{p.x - x2, p.y, p.z};
            const double i1 = 1.0 / std::pow(d1.length_sq() + eps1_2, 1.5);
            const double i2 = 1.0 / std::pow(d2.length_sq() + eps2_2, 1.5);
            Vec3 a = d1 * (-M1 * i1) + d2 * (-M2 * i2);
            a.x += omega * omega * p.x + 2.0 * omega * v.y;
            a.y += omega * omega * p.y - 2.0 * omega * v.x;
            return a;
        };

        struct StreamNode { Vec3 p, v; };
        std::vector<StreamNode> traj;
        traj.reserve(256);
        Vec3 sp{x_L1 - 0.02, 0.0, 0.0};
        Vec3 sv{-0.09, 0.0, 0.0};
        traj.push_back({sp, sv});
        const double dt_rk = 0.014;
        for (int step = 0; step < 300; ++step) {
            const Vec3 k1p = sv;
            const Vec3 k1v = corot_accel(sp, sv);
            const Vec3 k2p = sv + k1v * (0.5 * dt_rk);
            const Vec3 k2v = corot_accel(sp + k1p * (0.5 * dt_rk), k2p);
            const Vec3 k3p = sv + k2v * (0.5 * dt_rk);
            const Vec3 k3v = corot_accel(sp + k2p * (0.5 * dt_rk), k3p);
            const Vec3 k4p = sv + k3v * dt_rk;
            const Vec3 k4v = corot_accel(sp + k3p * dt_rk, k4p);
            sp += (k1p + k2p * 2.0 + k3p * 2.0 + k4p) * (dt_rk / 6.0);
            sv += (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt_rk / 6.0);
            traj.push_back({sp, sv});
            const double dist_gainer = std::hypot(sp.x - x2, sp.y);
            if (dist_gainer <= r_out_sim * 0.96) break;
        }
        const double phi_hotspot = std::atan2(traj.back().p.y, traj.back().p.x - x2);

        const double stream_rho = std::max(1e-7, (mp_gas * static_cast<double>(N_stream)) / 0.25);
        for (std::uint32_t i = 0; i < N_stream; ++i) {
            const double frac = (static_cast<double>(i) + u01(rng)) / static_cast<double>(N_stream);
            const double fidx = frac * static_cast<double>(traj.size() - 1);
            const std::size_t idx0 = std::min(traj.size() - 2, static_cast<std::size_t>(fidx));
            const double w = fidx - static_cast<double>(idx0);
            const Vec3 p_base = traj[idx0].p * (1.0 - w) + traj[idx0 + 1].p * w;
            const Vec3 v_base = traj[idx0].v * (1.0 - w) + traj[idx0 + 1].v * w;

            const double sigma_t = 0.065 * (1.0 + 0.55 * frac);
            const Vec3 loc{p_base.x + n01(rng) * sigma_t * 0.45,
                           p_base.y + n01(rng) * sigma_t,
                           p_base.z + n01(rng) * sigma_t};
            const Vec3 v_inert_loc{v_base.x - omega * loc.y, v_base.y + omega * loc.x, v_base.z};

            const double temp_K = 11500.0 + 13500.0 * (frac * frac); // Shocks up to ~25,000 K at disk Hot Spot
            const double u_sim = std::max(1e-5, (temp_K * 2.07e4) / cloud.units.energy_j_kg);
            const double p_sim = (2.0 / 3.0) * stream_rho * u_sim;
            const double h_sim = 0.085 + 0.03 * frac;
            const Vec3 s_dir = (v_base.length() > 1e-8) ? v_base.normalized() : Vec3{-1.0, 0.0, 0.0};
            push(to_world_pos(loc), v_com + to_world_vec(v_inert_loc), mp_gas, h_sim,
                 stream_rho, u_sim, temp_K, p_sim,
                 MaterialId::IdealGas, 0u, true, to_world_vec(s_dir), PlanetTextureId::RocheStar, 0.94);
        }

        // 4) Gainer visible hot B0.5 V companion core (flags = 8u: non-hydro gravitating star)
        {
            const auto pid = static_cast<std::uint32_t>(cloud.pos_mass.size());
            cloud.pos_mass.push_back({static_cast<float>(r2.x), static_cast<float>(r2.y),
                                      static_cast<float>(r2.z), static_cast<float>(M2)});
            cloud.vel_h.push_back({static_cast<float>(v2.x), static_cast<float>(v2.y),
                                   static_cast<float>(v2.z), static_cast<float>(h_core2)});
            const double u_g = (gainer.surface_temp_K * 2.07e4) / cloud.units.energy_j_kg;
            cloud.thermo.push_back({1.0f, static_cast<float>(std::max(1e-4, u_g)),
                                    static_cast<float>(gainer.surface_temp_K), -1.0f});
            cloud.mat_flags.push_back({static_cast<std::uint32_t>(MaterialId::IdealGas), 1u, 8u, pid});
            cloud.visual.push_back({0.0f, 0.0f, 1.0f,
                static_cast<float>(static_cast<std::uint32_t>(PlanetTextureId::RocheStar)) + 0.99f});
        }

        // 5) Thick optically-opaque accretion disk around Gainer (Mourard 2018 / Broz 2020):
        //    r_in = 8.7 R_sun (v_kep ~ 535 km/s, 30,000 K), r_out = 30.8 R_sun (v_kep ~ 284 km/s, 8,000 K),
        //    half-thickness H ~ 6.5 R_sun, total disk mass = 1.0e-3 M_sun (equal particle mass mp_gas!)
        struct DiskPart { Vec3 p, v; double h, rho, u, temp, pres, r_frac; };
        std::vector<DiskPart> dp;
        dp.reserve(N_disk);
        Vec3 disk_v_mean{};
        const double disk_vol = kPi * (r_out_sim * r_out_sim - r_in_sim * r_in_sim) * (1.6 * H_out_sim);
        const double h_disk_base = std::clamp(1.35 * std::cbrt(disk_vol / std::max(64.0, static_cast<double>(N_disk))), 0.06, 0.20);
        for (std::uint32_t i = 0; i < N_disk; ++i) {
            const double t_u = u01(rng);
            const double r = r_in_sim + (r_out_sim - r_in_sim) * std::pow(t_u, 0.88);
            const double r_frac = std::clamp((r - r_in_sim) / (r_out_sim - r_in_sim), 0.0, 0.98);
            const double phi_u = 2.0 * kPi * u01(rng);
            const double spiral = 2.2 * std::log(r / r_in_sim);
            const double phi = phi_u - 0.14 * std::sin(2.0 * (phi_u - spiral));

            const double H_r = H_out_sim * (0.34 + 0.66 * r_frac);
            const double z = std::clamp(n01(rng) * (0.56 * H_r), -1.15 * H_r, 1.15 * H_r);
            const Vec3 rel{r * std::cos(phi), r * std::sin(phi), z};

            // Exact softened Keplerian orbital speed around Gainer (inner ~515 km/s, outer ~283 km/s)
            const double v_kep = std::sqrt((M2 * r * r) / std::pow(r * r + eps2_2, 1.5));
            const Vec3 v_loc{-v_kep * std::sin(phi), v_kep * std::cos(phi), n01(rng) * 0.04 * v_kep};
            disk_v_mean += v_loc;

            // Mourard/Broz temperature gradient: 30,000 K inner rim -> 8,000 K outer rim + Hot Spot where L1 stream hits
            double dphi_hs = std::fmod(std::abs(phi - phi_hotspot), 2.0 * kPi);
            if (dphi_hs > kPi) dphi_hs = 2.0 * kPi - dphi_hs;
            const double hs_r = std::exp(-std::pow((r_frac - 0.92) / 0.18, 2.0));
            const double hs_a = std::exp(-std::pow(dphi_hs / 0.42, 2.0));
            const double temp_K = std::max(7200.0, 30000.0 * std::pow(r_in_sim / r, 1.05)) + 13000.0 * hs_r * hs_a;

            const double u_sim = std::max(1e-5, (temp_K * 2.07e4) / cloud.units.energy_j_kg);
            const double rho_sim = std::max(1e-7, M_disk_sim / (2.0 * kPi * r * (r_out_sim - r_in_sim) * (1.8 * H_r)));
            const double p_sim = (2.0 / 3.0) * rho_sim * u_sim;
            dp.push_back({rel, v_loc, h_disk_base * (0.85 + 0.45 * r_frac), rho_sim, u_sim, temp_K, p_sim, r_frac});
        }
        if (!dp.empty()) disk_v_mean = disk_v_mean / static_cast<double>(dp.size());
        for (const auto& d : dp) {
            const Vec3 loc{x2 + d.p.x, d.p.y, d.p.z};
            push(to_world_pos(loc), v2 + to_world_vec(d.v - disk_v_mean), mp_gas, d.h,
                 d.rho, d.u, d.temp, d.pres,
                 MaterialId::IdealGas, 1u, true, to_world_vec(d.p.normalized()), PlanetTextureId::RocheStar,
                 0.62 + 0.36 * d.r_frac);
        }
        return cloud;
    }

    for (std::uint32_t bi = 0; bi < static_cast<std::uint32_t>(setup.bodies.size()); ++bi) {
        const auto& body = setup.bodies[bi];
        const std::uint32_t N = std::max(64u, body.target_particles);
        const Vec3 pos0_sim = body.position_m / cloud.units.length_m;
        const Vec3 vel0_sim = body.velocity_m_s / cloud.units.velocity_m_s;

        if (body.kind == BodyKind::Planet && body.shape == BodyShape::GoldNugget) {
            // Irregular 3D FBM-sculpted planetary Gold Nugget (Tillotson Gold EOS, rho0 = 19,300 kg/m^3).
            // Uniform cubic lattice cropped to sculpted nugget surface with local equilibrium density:
            // zero spurious pressure blast at t=0 -> realistically slumps under self-gravity into a molten gold sphere!
            const double R_sim = std::max(0.05, body.radius_m / cloud.units.length_m);
            const auto prof = solve_planet_profile(body);
            const double spin_sim = body.spin_rad_s * cloud.units.time_s;

            auto nugget_scale = [](Vec3 d) {
                double f = 0.0;
                f += 0.16 * std::sin(2.0 * d.x + 1.1 * d.y - 0.7 * d.z);
                f += 0.14 * std::cos(1.7 * d.y - 2.3 * d.z + 0.5 * d.x);
                f += 0.11 * std::sin(3.4 * d.x * d.y + 2.9 * d.z);
                f += 0.09 * std::cos(4.1 * d.y * d.z - 3.6 * d.x);
                f += 0.06 * std::sin(5.5 * d.x - 4.8 * d.y + 5.2 * d.z);
                const double el = 1.0 + 0.15 * (d.x * d.x) - 0.10 * (d.z * d.z);
                return std::clamp(el * (1.0 + f), 0.66, 1.32);
            };
            auto nugget_sdf = [&](Vec3 p) {
                const double r = p.length();
                if (r < 1e-8) return -R_sim;
                return r - R_sim * nugget_scale(p / r);
            };

            const double vol_est = (4.0 / 3.0) * kPi * R_sim * R_sim * R_sim * 1.04;
            const double dx = std::cbrt(vol_est / static_cast<double>(N));
            const double dV = dx * dx * dx;
            const int half_n = std::clamp(static_cast<int>(std::ceil((1.34 * R_sim) / dx)), 4, 48);
            const double h_sim = 1.35 * dx;

            for (int iz = -half_n; iz <= half_n; ++iz) {
                for (int iy = -half_n; iy <= half_n; ++iy) {
                    for (int ix = -half_n; ix <= half_n; ++ix) {
                        const Vec3 loc{(ix + 0.5 * ((iz & 1) ? 0.5 : -0.5)) * dx,
                                       (iy + 0.5 * ((iz & 1) ? 0.5 : -0.5)) * dx,
                                       iz * dx};
                        const double r = loc.length();
                        const Vec3 dir = (r > 1e-8) ? (loc / r) : Vec3{0.0, 0.0, 1.0};
                        const double R_loc = R_sim * nugget_scale(dir);
                        if (r > R_loc) continue;

                        const double r_frac = std::clamp(r / std::max(1e-6, R_loc), 0.0, 0.995);
                        const int bin = std::clamp(static_cast<int>(r_frac * RadialProfile::kBins), 0, RadialProfile::kBins);
                        const MaterialId mat = body.mantle_material;
                        const double rho_si = prof.rho_si[bin];
                        const double u_si = prof.u_si[bin];
                        const auto eos = evaluate_eos_si(mat, rho_si, u_si);
                        const double rho_sim = rho_si / cloud.units.density_kg_m3;
                        const double mp_sim = rho_sim * dV;

                        // Outward sculpted facet normal via SDF finite differences
                        const double eps_n = 0.04 * R_sim;
                        Vec3 grad{
                            nugget_sdf({loc.x + eps_n, loc.y, loc.z}) - nugget_sdf({loc.x - eps_n, loc.y, loc.z}),
                            nugget_sdf({loc.x, loc.y + eps_n, loc.z}) - nugget_sdf({loc.x, loc.y - eps_n, loc.z}),
                            nugget_sdf({loc.x, loc.y, loc.z + eps_n}) - nugget_sdf({loc.x, loc.y, loc.z - eps_n})
                        };
                        const Vec3 n_out = (grad.length() > 1e-8) ? grad.normalized() : dir;
                        const Vec3 v_rot{-loc.y * spin_sim, loc.x * spin_sim, 0.0};
                        push(pos0_sim + loc, vel0_sim + v_rot, mp_sim, h_sim,
                             rho_sim, u_si / cloud.units.energy_j_kg, eos.temperature,
                             eos.pressure / cloud.units.pressure_pa,
                             mat, bi, (r_frac > 0.80), n_out, body.texture, r_frac);
                    }
                }
            }
        } else if (body.kind == BodyKind::Planet && body.shape == BodyShape::Cube) {
            // Cube Planet (e.g. Cube Earth): razor-sharp 6-faced cubic lattice with volume = 4/3*pi*R^3,
            // differentiated iron core + zero-overpressure silicate crust & 2K Earth texture ->
            // collapses dramatically under self-gravity from a cube into a sphere!
            const double R_sim = std::max(0.05, body.radius_m / cloud.units.length_m);
            const double L_sim = R_sim * std::cbrt(kPi / 6.0); // Half-edge so (2L)^3 = 4/3*pi*R^3
            const auto prof = solve_planet_profile(body);
            const double spin_sim = body.spin_rad_s * cloud.units.time_s;

            const int M = std::clamp(static_cast<int>(std::round(std::cbrt(static_cast<double>(N)))), 8, 64);
            const double dx = (2.0 * L_sim) / static_cast<double>(M);
            const double dV = dx * dx * dx;
            const double h_sim = 1.35 * dx;

            for (int iz = 0; iz < M; ++iz) {
                for (int iy = 0; iy < M; ++iy) {
                    for (int ix = 0; ix < M; ++ix) {
                        const Vec3 loc{
                            -L_sim + (ix + 0.5) * dx,
                            -L_sim + (iy + 0.5) * dx,
                            -L_sim + (iz + 0.5) * dx
                        };
                        const double r = loc.length();
                        const double r_linf = std::max({std::abs(loc.x), std::abs(loc.y), std::abs(loc.z)}) / L_sim;
                        const double r_frac = std::clamp(r_linf, 0.0, 0.995);
                        const int bin = std::clamp(static_cast<int>(r_frac * RadialProfile::kBins), 0, RadialProfile::kBins);
                        const bool in_core = body.differentiated && ((r / L_sim) < prof.core_radius_frac);
                        const MaterialId mat = in_core ? body.core_material : body.mantle_material;
                        const double rho_si = prof.rho_si[bin];
                        const double u_si = prof.u_si[bin];
                        const auto eos = evaluate_eos_si(mat, rho_si, u_si);
                        const double rho_sim = rho_si / cloud.units.density_kg_m3;
                        const double mp_sim = rho_sim * dV;

                        const Vec3 dir = (r > 1e-8) ? (loc / r) : Vec3{0.0, 0.0, 1.0};
                        const Vec3 v_rot{-loc.y * spin_sim, loc.x * spin_sim, 0.0};
                        push(pos0_sim + loc, vel0_sim + v_rot, mp_sim, h_sim,
                             rho_sim, u_si / cloud.units.energy_j_kg, eos.temperature,
                             eos.pressure / cloud.units.pressure_pa,
                             mat, bi, (r_frac > 0.80), dir, body.texture, r_frac);
                    }
                }
            }
        } else if (body.kind == BodyKind::Planet && body.shape == BodyShape::Torus) {
            // Centrifugally Balanced Toroidal ("Donut") Planet (Wong 1974 / Ansorg et al. 2003):
            //   - Tube cross-section solved in 1D cylindrical hydrostatic balance (Tillotson EOS)
            //   - Azimuthal spin Omega computed via exact 96-point ring quadrature of inward self-gravity
            //   - Smoothly wraps 2K Earth continents around the donut & develops natural Jeans bead instability!
            const double R_maj = std::max(0.25, body.radius_m / cloud.units.length_m);
            const double r_min = R_maj * std::clamp(body.torus_minor_ratio, 0.14, 0.44);
            const double R_maj_m = R_maj * cloud.units.length_m;
            const double r_min_m = r_min * cloud.units.length_m;

            // 1) Solve 1D cylindrical tube hydrostatic density profile from skin P(r_min)=0 inward to centerline
            constexpr int kTBins = 64;
            std::array<double, kTBins + 1> t_rho_si{};
            std::array<double, kTBins + 1> t_u_si{};
            const MaterialId mat = body.mantle_material;
            const double cv = (mat == MaterialId::IdealGas) ? 2.07e4 : tillotson_params_si(mat).cv;
            const double rho0 = (mat == MaterialId::IdealGas)
                ? (body.mass_kg / (2.0 * kPi * kPi * R_maj_m * r_min_m * r_min_m))
                : tillotson_params_si(mat).rho0;
            for (int i = 0; i <= kTBins; ++i) {
                const double x = static_cast<double>(i) / kTBins;
                const double temp = body.surface_temp_K + (body.core_temp_K - body.surface_temp_K) * (1.0 - x * x);
                t_u_si[i] = std::max(5e4, temp * cv);
                t_rho_si[i] = rho0 * (1.0 + 0.18 * (1.0 - x * x));
            }
            const double ds_m = r_min_m / kTBins;
            for (int iter = 0; iter < 5 && mat != MaterialId::IdealGas; ++iter) {
                std::array<double, kTBins + 1> m_lin{}; // mass per unit tube length [kg/m]
                for (int i = 1; i <= kTBins; ++i) {
                    const double s_mid = (i - 0.5) * ds_m;
                    const double rho_mid = 0.5 * (t_rho_si[i - 1] + t_rho_si[i]);
                    m_lin[i] = m_lin[i - 1] + 2.0 * kPi * s_mid * ds_m * rho_mid;
                }
                std::array<double, kTBins + 1> p_eq{};
                for (int i = kTBins - 1; i >= 0; --i) {
                    const double s_mid = std::max(0.5 * ds_m, (i + 0.5) * ds_m);
                    const double m_mid = 0.5 * (m_lin[i] + m_lin[i + 1]);
                    const double rho_mid = 0.5 * (t_rho_si[i] + t_rho_si[i + 1]);
                    const double g_cyl = (2.0 * kG_SI * m_mid) / s_mid;
                    p_eq[i] = p_eq[i + 1] + rho_mid * g_cyl * ds_m;
                }
                for (int i = 0; i <= kTBins; ++i) {
                    double lo = rho0 * 0.99, hi = rho0 * 2.8;
                    for (int b = 0; b < 16; ++b) {
                        const double mid = 0.5 * (lo + hi);
                        if (evaluate_eos_si(mat, mid, t_u_si[i]).pressure < p_eq[i]) lo = mid;
                        else hi = mid;
                    }
                    t_rho_si[i] = 0.5 * (lo + hi);
                }
            }

            // 2) Build regular azimuthal slices x concentric tube cross-section rings
            const double vol_torus = 2.0 * kPi * kPi * R_maj * r_min * r_min;
            const double dx = std::cbrt(vol_torus / static_cast<double>(N));
            const int n_phi = std::max(28, static_cast<int>(std::round((2.0 * kPi * R_maj) / dx)));
            const int n_rings = std::max(3, static_cast<int>(std::round(r_min / dx)));
            const double dr_t = r_min / static_cast<double>(n_rings);
            const double dphi = (2.0 * kPi) / static_cast<double>(n_phi);

            struct TorusCell { Vec3 loc; Vec3 n_out; double mp; double rho_sim; double u_sim; double temp; double p_sim; double shell; };
            std::vector<TorusCell> cells;
            cells.reserve(N + 512);
            double total_m_sim = 0.0;

            for (int ip = 0; ip < n_phi; ++ip) {
                const double phi = (static_cast<double>(ip) + 0.5) * dphi;
                const double cphi = std::cos(phi), sphi = std::sin(phi);

                for (int ir = 0; ir < n_rings; ++ir) {
                    const double s_in  = static_cast<double>(ir) * dr_t;
                    const double s_out = static_cast<double>(ir + 1) * dr_t;
                    const double s_mid = (ir == 0) ? (0.45 * dr_t) : (0.5 * (s_in + s_out));
                    const double s_frac = std::clamp(s_mid / r_min, 0.0, 0.995);
                    const int bin = std::clamp(static_cast<int>(s_frac * kTBins), 0, kTBins);
                    const double rho_si = t_rho_si[bin];
                    const double u_si = t_u_si[bin];
                    const auto eos = evaluate_eos_si(mat, rho_si, u_si);
                    const double rho_sim = rho_si / cloud.units.density_kg_m3;

                    const double ring_area = kPi * (s_out * s_out - s_in * s_in);
                    const int n_th = (ir == 0) ? 1 : std::max(6, static_cast<int>(std::round((2.0 * kPi * s_mid) / dx)));
                    const double area_per = ring_area / static_cast<double>(n_th);
                    const double th_off = ((ip & 1) ? 0.5 : 0.0) * (2.0 * kPi / static_cast<double>(n_th));

                    for (int it = 0; it < n_th; ++it) {
                        const double th = th_off + (2.0 * kPi * static_cast<double>(it)) / static_cast<double>(n_th);
                        const double cth = std::cos(th), sth = std::sin(th);
                        const double R_cyl = R_maj + ((ir == 0) ? 0.0 : (s_mid * cth));
                        const double z = (ir == 0) ? 0.0 : (s_mid * sth);
                        const Vec3 loc{R_cyl * cphi, R_cyl * sphi, z};
                        const Vec3 n_out = (ir == 0) ? Vec3{cphi, sphi, 0.0} : Vec3{cth * cphi, cth * sphi, sth};
                        const double dV_cell = area_per * (R_cyl * dphi);
                        const double mp_sim = rho_sim * dV_cell;
                        total_m_sim += mp_sim;
                        cells.push_back({loc, n_out, mp_sim, rho_sim,
                                         u_si / cloud.units.energy_j_kg, eos.temperature,
                                         eos.pressure / cloud.units.pressure_pa, s_frac});
                    }
                }
            }

            // 3) Compute exact inward radial self-gravity g_R(R_maj, 0) via 96-point ring quadrature
            //    over 5 cross-section filaments so centrifugal force balances inward gravity cleanly!
            const double soft_torus = 0.55 * r_min;
            const double eps_t2 = soft_torus * soft_torus;
            constexpr int kQuad = 96;
            double g_inward = 0.0;
            const double dm_seg = total_m_sim / static_cast<double>(kQuad * 5);
            const double fil_r[5] = {0.0, 0.55 * r_min, 0.55 * r_min, 0.55 * r_min, 0.55 * r_min};
            const double fil_a[5] = {0.0, 0.0, 0.5 * kPi, kPi, 1.5 * kPi};
            for (int f = 0; f < 5; ++f) {
                const double rf = R_maj + fil_r[f] * std::cos(fil_a[f]);
                const double zf = fil_r[f] * std::sin(fil_a[f]);
                for (int k = 0; k < kQuad; ++k) {
                    const double ang = (2.0 * kPi * (k + 0.5)) / static_cast<double>(kQuad);
                    const double dx_q = R_maj - rf * std::cos(ang);
                    const double dy_q = -rf * std::sin(ang);
                    const double r2 = dx_q * dx_q + dy_q * dy_q + zf * zf + eps_t2;
                    g_inward += dm_seg * dx_q / (r2 * std::sqrt(r2));
                }
            }
            const double omega_eq = (body.spin_rad_s > 0.0)
                ? (body.spin_rad_s * cloud.units.time_s)
                : std::sqrt(std::max(0.0, g_inward) / R_maj);

            const double h_sim = 1.35 * dx;
            for (const auto& c : cells) {
                const Vec3 v_rot{-omega_eq * c.loc.y, omega_eq * c.loc.x, 0.0};
                push(pos0_sim + c.loc, vel0_sim + v_rot, c.mp, h_sim,
                     c.rho_sim, c.u_sim, c.temp, c.p_sim,
                     mat, bi, (c.shell > 0.78), c.n_out, body.texture, c.shell);
            }
        } else if (body.kind == BodyKind::Planet || body.kind == BodyKind::Star) {
            const double R_sim = body.radius_m / cloud.units.length_m;
            const double M_sim = body.mass_kg / cloud.units.mass_kg;
            const double mp_sim = M_sim / static_cast<double>(N);
            const auto prof = (body.kind == BodyKind::Star)
                ? solve_polytrope_profile(body)
                : solve_planet_profile(body);

            // Distribute N equal-mass particles across concentric Fibonacci shells
            // Number of shells S ~ (3N / (4*pi))^(1/3)
            const int num_shells = std::max(4, static_cast<int>(std::round(std::cbrt(static_cast<double>(N) * 0.72))));
            std::vector<std::uint32_t> shell_counts(num_shells, 0);
            std::uint32_t assigned = 0;
            for (int s = 0; s < num_shells; ++s) {
                const double f0 = static_cast<double>(s) / num_shells;
                const double f1 = static_cast<double>(s + 1) / num_shells;
                const int b0 = std::clamp(static_cast<int>(f0 * RadialProfile::kBins), 0, RadialProfile::kBins);
                const int b1 = std::clamp(static_cast<int>(f1 * RadialProfile::kBins), 0, RadialProfile::kBins);
                const double dm = std::max(0.0, prof.enc_mass_frac[b1] - prof.enc_mass_frac[b0]);
                const auto cnt = (s == num_shells - 1)
                    ? (N > assigned ? N - assigned : 0u)
                    : std::max(1u, static_cast<std::uint32_t>(std::round(dm * N)));
                shell_counts[s] = std::min(cnt, N > assigned ? N - assigned : 0u);
                assigned += shell_counts[s];
            }
            if (assigned < N) shell_counts.back() += (N - assigned);

            // Mean particle spacing -> initial smoothing length h ~ 1.35 * spacing
            const double mean_spacing = R_sim * std::cbrt((4.0 * kPi / 3.0) / static_cast<double>(N));
            const double spin_sim = body.spin_rad_s * cloud.units.time_s;

            for (int s = 0; s < num_shells; ++s) {
                const std::uint32_t cnt = shell_counts[s];
                if (cnt == 0) continue;
                const double r_frac = (s + 0.65) / static_cast<double>(num_shells);
                const double r_sim = R_sim * std::min(0.995, r_frac);
                const int bin = std::clamp(static_cast<int>(r_frac * RadialProfile::kBins), 0, RadialProfile::kBins);
                const bool in_core = (r_frac < prof.core_radius_frac);
                const MaterialId mat = in_core ? body.core_material : body.mantle_material;
                const double rho_si = prof.rho_si[bin];
                const double u_si = prof.u_si[bin];
                const auto eos = evaluate_eos_si(mat, rho_si, u_si);

                const double rho_sim = rho_si / cloud.units.density_kg_m3;
                const double u_sim = u_si / cloud.units.energy_j_kg;
                const double p_sim = eos.pressure / cloud.units.pressure_pa;
                const double h_sim = std::clamp(1.35 * std::cbrt(mp_sim / std::max(1e-5, rho_sim)),
                                                0.45 * mean_spacing, 2.8 * mean_spacing);
                const bool is_surface = (s >= num_shells - 2);
                const double phase = 2.0 * kPi * u01(rng);

                for (std::uint32_t k = 0; k < cnt; ++k) {
                    const double z_u = (cnt == 1) ? 0.0 : (1.0 - 2.0 * (k + 0.5) / static_cast<double>(cnt));
                    const double rad_xy = std::sqrt(std::max(0.0, 1.0 - z_u * z_u));
                    const double theta = golden_angle * k + phase;
                    Vec3 dir{rad_xy * std::cos(theta), rad_xy * std::sin(theta), z_u};
                    Vec3 local = dir * r_sim;
                    Vec3 v_rot{-local.y * spin_sim, local.x * spin_sim, 0.0};
                    push(pos0_sim + local, vel0_sim + v_rot, mp_sim, h_sim,
                         rho_sim, u_sim, eos.temperature, p_sim,
                         mat, bi, is_surface, dir, body.texture, r_frac);
                }
            }
        } else if (body.kind == BodyKind::AccretionDisk && body.texture == PlanetTextureId::RocheStar) {
            // Stellar companion core (B0.5 V star, visible non-hydro sink) + optically thick CHARA-scale accretion torus
            const double R_star = std::max(0.12, body.radius_m / cloud.units.length_m);
            const double r_in  = 1.32 * R_star;
            const double r_out = 4.10 * R_star;
            const double central_m = std::max(0.05, body.mass_kg / cloud.units.mass_kg);
            const double disk_total_m = 0.018 * central_m;
            const double mp_sim = disk_total_m / static_cast<double>(N - 1);
            const double sink_h = R_star * 1.45;
            const double sink_eps = std::max(1e-4, setup.softening_scale * sink_h);

            // Particle 0: visible hot B0.5 V companion core (flags = 8u: non-hydro gravitating core, rendered as star!)
            {
                const auto pid = static_cast<std::uint32_t>(cloud.pos_mass.size());
                cloud.pos_mass.push_back({static_cast<float>(pos0_sim.x), static_cast<float>(pos0_sim.y),
                                          static_cast<float>(pos0_sim.z), static_cast<float>(central_m)});
                cloud.vel_h.push_back({static_cast<float>(vel0_sim.x), static_cast<float>(vel0_sim.y),
                                       static_cast<float>(vel0_sim.z), static_cast<float>(sink_h)});
                cloud.thermo.push_back({1.0f, static_cast<float>(body.surface_temp_K * 2.07e4 / cloud.units.energy_j_kg),
                                        static_cast<float>(body.surface_temp_K), -1.0f});
                cloud.mat_flags.push_back({static_cast<std::uint32_t>(MaterialId::IdealGas), bi, 8u, pid});
                cloud.visual.push_back({0.0f, 0.0f, 1.0f,
                    static_cast<float>(static_cast<std::uint32_t>(PlanetTextureId::RocheStar)) + 0.99f});
            }

            // Thick Keplerian accretion disk / torus around companion (H/R ~ 0.16, spiral shock density waves)
            struct DiskPart { Vec3 p, v; double h, rho, u, temp, pres, r_frac; };
            std::vector<DiskPart> dp;
            dp.reserve(N - 1);
            Vec3 com_v{};
            const double area_per_p = (kPi * (r_out * r_out - r_in * r_in)) / std::max(64.0, static_cast<double>(N - 1));
            const double h_base = std::clamp(std::sqrt(area_per_p) * 1.65, 0.04, 0.35);
            for (std::uint32_t i = 1; i < N; ++i) {
                const double t_u = u01(rng);
                const double r = r_in + (r_out - r_in) * std::pow(t_u, 0.85);
                const double phi_u = 2.0 * kPi * u01(rng);
                const double spiral = 2.4 * std::log(r / r_in);
                const double phi = phi_u - 0.18 * std::sin(2.0 * (phi_u - spiral));
                const double z_sigma = 0.15 * r * (0.75 + 0.35 * ((r - r_in) / (r_out - r_in)));
                const double z = std::clamp(n01(rng) * z_sigma, -2.6 * z_sigma, 2.6 * z_sigma);
                Vec3 local{r * std::cos(phi), r * std::sin(phi), z};
                const double v_kep = std::sqrt(central_m / std::hypot(r, sink_eps));
                Vec3 v_local{-v_kep * std::sin(phi), v_kep * std::cos(phi), n01(rng) * 0.025 * v_kep};
                com_v += v_local;

                const double r_frac = std::clamp((r - r_in) / (r_out - r_in), 0.0, 0.98);
                const double temp_K = std::max(8500.0, 26000.0 * std::pow(r_in / r, 0.65));
                const double u_si = temp_K * 2.07e4;
                const double u_sim = std::max(1e-4, u_si / cloud.units.energy_j_kg);
                const double rho_sim = std::max(1e-5, disk_total_m / (2.0 * kPi * r * (r_out - r_in) * (2.5 * z_sigma)));
                const double p_sim = (2.0 / 3.0) * rho_sim * u_sim;
                dp.push_back({local, v_local, h_base * (0.85 + 0.45 * r_frac), rho_sim, u_sim, temp_K, p_sim, r_frac});
            }
            if (!dp.empty()) com_v = com_v / static_cast<double>(dp.size());
            for (const auto& d : dp) {
                push(pos0_sim + d.p, vel0_sim + (d.v - com_v), mp_sim, d.h,
                     d.rho, d.u, d.temp, d.pres,
                     MaterialId::IdealGas, bi, true, d.p.normalized(), PlanetTextureId::RocheStar, d.r_frac);
            }
        } else if (body.kind == BodyKind::AccretionDisk) {
            // Central Kerr Black Hole sink (R_s = 0.55 sim units -> ISCO ~ 1.65 sim units)
            // + real-time relativistic-scale Keplerian SPH plasma disk
            const double r_in = 1.70;
            const double r_out = 8.40;
            const double central_m = std::max(0.1, body.mass_kg / cloud.units.mass_kg);
            const double disk_total_m = 0.045 * central_m;
            const double mp_sim = disk_total_m / static_cast<double>(N - 1);

            // Particle 0: central black hole sink (flags: bit 2 = hidden in particle pass, bit 3 = BH sink; P = -1 skips SPH)
            {
                const auto pid = static_cast<std::uint32_t>(cloud.pos_mass.size());
                cloud.pos_mass.push_back({static_cast<float>(pos0_sim.x), static_cast<float>(pos0_sim.y),
                                          static_cast<float>(pos0_sim.z), static_cast<float>(central_m)});
                cloud.vel_h.push_back({static_cast<float>(vel0_sim.x), static_cast<float>(vel0_sim.y),
                                       static_cast<float>(vel0_sim.z), 0.12f});
                cloud.thermo.push_back({1.0e5f, 1.0e-4f, 1.0f, -1.0f});
                cloud.mat_flags.push_back({static_cast<std::uint32_t>(MaterialId::IdealGas), bi, 4u | 8u, pid});
                cloud.visual.push_back({0.0f, 0.0f, 1.0f, static_cast<float>(static_cast<std::uint32_t>(PlanetTextureId::Star))});
            }

            // Build SPH plasma particles with realistic spiral shear density filaments & thermal gradient
            struct DiskPart { Vec3 p, v; double h, rho, u, temp, pres, r_frac; };
            std::vector<DiskPart> dp;
            dp.reserve(N - 1);
            Vec3 com_v{};
            for (std::uint32_t i = 1; i < N; ++i) {
                // Power-law biased toward hot inner accretion ring while populating outer disk richly
                const double t_u = u01(rng);
                const double r = r_in * std::pow(r_out / r_in, std::pow(t_u, 1.15));
                const double phi_u = 2.0 * kPi * u01(rng);
                // Multi-mode logarithmic spiral density waves (gives rich sheared plasma streaks!)
                const double spiral2 = 2.8 * std::log(r / r_in);
                const double spiral3 = 4.2 * std::log(r / r_in);
                const double phi = phi_u - 0.22 * std::sin(2.0 * (phi_u - spiral2))
                                         - 0.12 * std::sin(3.0 * (phi_u - spiral3));
                // Thin flared Shakura-Sunyaev disk profile: H(r) ~ 0.042 * r
                const double z_sigma = 0.042 * r * (0.75 + 0.35 * (r / r_out));
                const double z = std::clamp(n01(rng) * z_sigma, -3.0 * z_sigma, 3.0 * z_sigma);
                Vec3 local{r * std::cos(phi), r * std::sin(phi), z};
                const double v_kep = std::sqrt(central_m / std::hypot(r, 0.08));
                Vec3 v_local{-v_kep * std::sin(phi), v_kep * std::cos(phi), n01(rng) * 0.012 * v_kep};
                com_v += v_local;

                const double r_frac = std::clamp((r - r_in) / (r_out - r_in), 0.0, 1.0);
                // Shakura-Sunyaev T(r) ~ r^(-3/4) modulated by hot spiral shock ridges
                const double ridge = 0.5 + 0.5 * std::cos(2.0 * (phi - spiral2));
                const double temp_K = (13500.0 * std::pow(r_in / r, 0.72) + 1200.0) * (0.88 + 0.24 * ridge);
                const double u_sim = 0.018 * (r_in / r);
                const double rho_sim = 0.010 / (r * r);
                const double p_sim = (2.0 / 3.0) * rho_sim * u_sim;
                dp.push_back({local, v_local, 0.14 + 0.024 * r, rho_sim, u_sim, temp_K, p_sim, r_frac});
            }
            if (!dp.empty()) com_v = com_v / static_cast<double>(dp.size());
            for (const auto& d : dp) {
                push(pos0_sim + d.p, vel0_sim + (d.v - com_v), mp_sim, d.h,
                     d.rho, d.u, d.temp, d.pres,
                     MaterialId::IdealGas, bi, true, d.p.normalized(), PlanetTextureId::Star, d.r_frac);
            }
        } else {
            // Self-consistent 3-component Spiral Galaxy (Springel & White 1999 / Hernquist-Freeman model):
            //   1) Live Dark Matter Halo (70% mass, 30% particles, invisible flag bit 4u -> Ostriker-Peebles stability & dynamical friction)
            //   2) Hernquist Stellar Bulge (10% mass, 18% particles, exact 1D Jeans isotropic dispersion + gentle spin)
            //   3) Exponential Spiral Disk (20% mass, 52% particles, exact Freeman+Halo+Bulge v_c, Toomre Q=1.5, asymmetric drift)
            const double R_vis = std::max(0.5, body.radius_m / cloud.units.length_m);
            const double M_sim = std::max(0.05, body.mass_kg / cloud.units.mass_kg);

            const double R_d    = 0.25 * R_vis;     // Exponential disk scale length
            const double z_0    = 0.14 * R_d;       // Vertical sech^2 scale height
            const double rmax_d = 4.2 * R_d;        // Visual stellar disk outer radius (~1.05 * R_vis)

            const double a_b    = 0.30 * R_d;       // Hernquist bulge scale radius
            const double rmax_b = 5.0 * a_b;

            const double a_h    = 3.2 * R_d;        // Hernquist dark-matter halo scale radius
            const double rmax_h = 4.5 * a_h;

            const double M_h = 0.70 * M_sim;
            const double M_b = 0.10 * M_sim;
            const double M_d = 0.20 * M_sim;

            const double fmax_h = std::pow(rmax_h / (rmax_h + a_h), 2.0);
            const double fmax_b = std::pow(rmax_b / (rmax_b + a_b), 2.0);
            const double fmax_d = 1.0 - (1.0 + rmax_d / R_d) * std::exp(-rmax_d / R_d);

            const double h_star = 0.20 * R_d;
            const double h_dm   = 0.55 * R_d;
            const double eps_star = std::max(0.04, setup.softening_scale * h_star);
            const double eps_dm   = std::max(0.08, setup.softening_scale * h_dm);

            auto m_halo_enc = [&](double r) {
                const double rc = std::min(r, rmax_h);
                const double q = rc / (rc + a_h);
                return M_h * (q * q) / fmax_h;
            };
            auto m_bulge_enc = [&](double r) {
                const double rc = std::min(r, rmax_b);
                const double q = rc / (rc + a_b);
                return M_b * (q * q) / fmax_b;
            };
            auto m_disk_enc = [&](double r) {
                const double rc = std::min(r, rmax_d);
                const double x = rc / R_d;
                return M_d * (1.0 - (1.0 + x) * std::exp(-x)) / fmax_d;
            };
            auto m_tot_enc = [&](double r) {
                return m_halo_enc(r) + m_bulge_enc(r) + m_disk_enc(r);
            };
            auto rho_hernquist = [](double r, double M_c, double a, double fmax) {
                const double rr = std::max(1e-4 * a, r);
                return (M_c / (2.0 * kPi * fmax)) * a / (rr * std::pow(rr + a, 3.0));
            };

            // Solve exact 1D spherical Jeans equation & escape potential on radial tables
            constexpr int kGrid = 256;
            auto solve_jeans_table = [&](double rmax, double M_c, double a, double fmax, double eps_c,
                                         std::array<double, kGrid + 1>& out_sigma,
                                         std::array<double, kGrid + 1>& out_vesc) {
                const double dr = rmax / kGrid;
                double integral = 0.0;
                double phi = -M_sim / std::hypot(rmax, eps_c);
                out_sigma[kGrid] = 0.0;
                out_vesc[kGrid] = std::sqrt(std::max(0.0, -2.0 * phi));
                for (int k = kGrid - 1; k >= 0; --k) {
                    const double r_mid = (k + 0.5) * dr;
                    const double g_mid = m_tot_enc(r_mid) * r_mid / std::pow(r_mid * r_mid + eps_c * eps_c, 1.5);
                    const double rho_mid = rho_hernquist(r_mid, M_c, a, fmax);
                    integral += rho_mid * g_mid * dr;
                    phi -= g_mid * dr;
                    const double r_node = std::max(0.25 * dr, k * dr);
                    const double rho_node = rho_hernquist(r_node, M_c, a, fmax);
                    out_sigma[k] = std::sqrt(std::max(0.0, integral / std::max(1e-12, rho_node)));
                    out_vesc[k] = std::sqrt(std::max(0.0, -2.0 * phi));
                }
            };

            std::array<double, kGrid + 1> sig_h{}, vesc_h{};
            std::array<double, kGrid + 1> sig_b{}, vesc_b{};
            solve_jeans_table(rmax_h, M_h, a_h, fmax_h, eps_dm, sig_h, vesc_h);
            solve_jeans_table(rmax_b, M_b, a_b, fmax_b, eps_star, sig_b, vesc_b);

            auto sample_table = [](const std::array<double, kGrid + 1>& tbl, double r, double rmax) {
                const double t = std::clamp(r / rmax, 0.0, 1.0) * kGrid;
                const int idx = std::min(kGrid - 1, static_cast<int>(t));
                const double frac = t - idx;
                return tbl[idx] * (1.0 - frac) + tbl[idx + 1] * frac;
            };

            // Precompute exact disk rotation curve v_c(r) and epicyclic frequency kappa(r)
            std::array<double, kGrid + 1> disk_vc{};
            std::array<double, kGrid + 1> disk_kappa{};
            const double dr_d = rmax_d / kGrid;
            const double soft_disk = std::hypot(eps_star, 0.6 * z_0);
            for (int k = 0; k <= kGrid; ++k) {
                const double r = k * dr_d;
                const double vc2_h = m_halo_enc(r) * (r * r) / std::pow(r * r + eps_dm * eps_dm, 1.5);
                const double vc2_b = m_bulge_enc(r) * (r * r) / std::pow(r * r + eps_star * eps_star, 1.5);
                const double vc2_d = freeman_disk_vc2(r, M_d / fmax_d, R_d, soft_disk);
                disk_vc[k] = std::sqrt(std::max(0.0, vc2_h + vc2_b + vc2_d));
            }
            for (int k = 1; k < kGrid; ++k) {
                const double r = k * dr_d;
                const double r_lo = (k - 1) * dr_d;
                const double r_hi = (k + 1) * dr_d;
                const double j_lo = r_lo * disk_vc[k - 1];
                const double j_hi = r_hi * disk_vc[k + 1];
                const double d_r2om_dr = (j_hi - j_lo) / (2.0 * dr_d);
                const double omega = disk_vc[k] / std::max(1e-5, r);
                disk_kappa[k] = std::sqrt(std::max(omega * omega, (2.0 * omega / r) * d_r2om_dr));
            }
            disk_kappa[0] = disk_kappa[1];
            disk_kappa[kGrid] = disk_kappa[kGrid - 1];

            // Partition particle budget across Dark Matter Halo, Bulge, and Exponential Spiral Disk
            const std::uint32_t N_halo  = std::max(32u, (N * 30u) / 100u);
            const std::uint32_t N_bulge = std::max(32u, (N * 18u) / 100u);
            const std::uint32_t N_disk  = (N > N_halo + N_bulge) ? (N - N_halo - N_bulge) : 32u;

            const double mp_halo  = M_h / static_cast<double>(N_halo);
            const double mp_bulge = M_b / static_cast<double>(N_bulge);
            const double mp_disk  = M_d / static_cast<double>(N_disk);

            struct TempStar {
                Vec3 p;
                Vec3 v;
                double m;
                double h;
                double temp_K;
                MaterialId mat;
                bool dark_matter;
                double shell;
            };
            std::vector<TempStar> stars;
            stars.reserve(N_halo + N_bulge + N_disk);

            auto sample_sphere_dir = [&]() {
                const double cos_t = 2.0 * u01(rng) - 1.0;
                const double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
                const double phi = 2.0 * kPi * u01(rng);
                return Vec3{sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t};
            };

            // 1) Dark Matter Halo (invisible, pure gravitational potential & dynamical friction)
            for (std::uint32_t i = 0; i < N_halo; ++i) {
                const double q = std::sqrt(std::clamp(u01(rng), 1e-6, 0.999999) * fmax_h);
                const double r = a_h * q / std::max(1e-5, 1.0 - q);
                const Vec3 pos = sample_sphere_dir() * r;
                const double sig = sample_table(sig_h, r, rmax_h);
                const double vmax = 0.92 * sample_table(vesc_h, r, rmax_h);
                Vec3 vel{n01(rng) * sig, n01(rng) * sig, n01(rng) * sig};
                const double spd = vel.length();
                if (spd > vmax && spd > 1e-8) vel = vel * (vmax / spd);
                stars.push_back({pos, vel, mp_halo, h_dm, 1000.0, MaterialId::IdealGas, true, 0.1});
            }

            // 2) Central Hernquist Stellar Bulge (warm golden-white luminous core)
            for (std::uint32_t i = 0; i < N_bulge; ++i) {
                const double q = std::sqrt(std::clamp(u01(rng), 1e-6, 0.999999) * fmax_b);
                const double r = a_b * q / std::max(1e-5, 1.0 - q);
                const Vec3 dir = sample_sphere_dir();
                const Vec3 pos = dir * r;
                const double sig = sample_table(sig_b, r, rmax_b);
                const double vmax = 0.90 * sample_table(vesc_b, r, rmax_b);
                // Subtle prograde net rotation (25% of sigma) while preserving total kinetic support
                const double r_xy = std::hypot(pos.x, pos.y);
                Vec3 vel{n01(rng) * sig, n01(rng) * sig, n01(rng) * sig};
                if (r_xy > 1e-5) {
                    const double v_rot = 0.25 * sig;
                    vel = vel * 0.97 + Vec3{-pos.y / r_xy * v_rot, pos.x / r_xy * v_rot, 0.0};
                }
                const double spd = vel.length();
                if (spd > vmax && spd > 1e-8) vel = vel * (vmax / spd);
                const double temp_K = 3500.0 + 1900.0 * std::exp(-r / (1.4 * a_b));
                stars.push_back({pos, vel, mp_bulge, h_star, temp_K, MaterialId::Iron, false, 0.25});
            }

            // 3) Exponential Spiral Disk (Toomre Q=1.5 + asymmetric drift + gentle 2-arm spiral density wave)
            const double sigma0_disk = (M_d / fmax_d) / (2.0 * kPi * R_d * R_d);
            constexpr double kToomreQ = 1.55;
            for (std::uint32_t i = 0; i < N_disk; ++i) {
                const double x_r = invert_exp_disk_cdf(u01(rng) * fmax_d);
                const double r = std::clamp(x_r * R_d, 0.04 * R_d, rmax_d);

                // Gentle 2-arm logarithmic spiral density wave (preserves near-axisymmetric equilibrium!)
                const double phi_u = 2.0 * kPi * u01(rng);
                const double arm_phase = 2.1 * std::log(1.0 + r / (0.45 * R_d));
                const double phi = phi_u - 0.24 * std::sin(2.0 * (phi_u - arm_phase));

                // Vertical sech^2(z / (2*z0)) distribution
                const double uz = std::clamp(u01(rng), 0.015, 0.985);
                const double z = std::clamp(z_0 * std::log(uz / (1.0 - uz)), -3.5 * z_0, 3.5 * z_0);

                const double vc = sample_table(disk_vc, r, rmax_d);
                const double kappa = std::max(1e-4, sample_table(disk_kappa, r, rmax_d));
                const double omega = vc / std::max(1e-4, r);
                const double sigma_surf = sigma0_disk * std::exp(-r / R_d);

                const double sig_r = std::min(0.32 * vc, (3.36 * kToomreQ * sigma_surf) / kappa);
                const double sig_phi = sig_r * std::clamp(kappa / (2.0 * std::max(1e-4, omega)), 0.5, 1.0);
                const double sig_z = std::min(0.28 * vc, std::sqrt(kPi * sigma_surf * z_0 + std::pow(0.10 * vc, 2.0)));

                // Asymmetric drift correction (Binney & Tremaine eq. 4.227)
                const double drift = sig_r * sig_r * (1.0 - (sig_phi * sig_phi) / std::max(1e-8, sig_r * sig_r) - 2.0 * r / R_d);
                const double v_phi_mean = std::sqrt(std::max(0.25 * vc * vc, vc * vc + drift));

                const double vr = n01(rng) * sig_r;
                const double vphi = v_phi_mean + n01(rng) * sig_phi;
                const double vz = n01(rng) * sig_z;

                const double c = std::cos(phi), s = std::sin(phi);
                const Vec3 pos{r * c, r * s, z};
                Vec3 vel{vr * c - vphi * s, vr * s + vphi * c, vz};

                const double vmax = 0.92 * sample_table(vesc_h, std::min(r, rmax_h), rmax_h);
                const double spd = vel.length();
                if (spd > vmax && spd > 1e-8) vel = vel * (vmax / spd);

                // Highlight young blue-white OB stars along spiral arm ridges & warm stars in inter-arm
                const double arm_ridge = 0.5 + 0.5 * std::cos(2.0 * (phi - arm_phase));
                const double temp_K = 5400.0 + 4600.0 * (0.45 * arm_ridge + 0.55 * std::clamp(r / rmax_d, 0.0, 1.0));
                stars.push_back({pos, vel, mp_disk, h_star, temp_K, MaterialId::IdealGas, false, 0.75});
            }

            // Remove tiny Monte-Carlo COM position/momentum drift so each galaxy sits cleanly on its orbit
            Vec3 com_p{}, com_v{};
            double m_sum = 0.0;
            for (const auto& st : stars) {
                com_p += st.p * st.m;
                com_v += st.v * st.m;
                m_sum += st.m;
            }
            if (m_sum > 0.0) {
                com_p = com_p / m_sum;
                com_v = com_v / m_sum;
            }

            const Vec3 axis = (bi % 2 == 0) ? Vec3{1.0, 0.25, 0.0}.normalized() : Vec3{0.25, 1.0, 0.0}.normalized();
            for (const auto& st : stars) {
                const Vec3 lp = st.p - com_p;
                const Vec3 lv = st.v - com_v;
                const Vec3 p = pos0_sim + rotate(lp, axis, body.tilt_rad);
                const Vec3 v = vel0_sim + rotate(lv, axis, body.tilt_rad);
                const auto pid = static_cast<std::uint32_t>(cloud.pos_mass.size());
                cloud.pos_mass.push_back({static_cast<float>(p.x), static_cast<float>(p.y),
                                          static_cast<float>(p.z), static_cast<float>(st.m)});
                cloud.vel_h.push_back({static_cast<float>(v.x), static_cast<float>(v.y),
                                       static_cast<float>(v.z), static_cast<float>(st.h)});
                cloud.thermo.push_back({0.05f, 0.01f, static_cast<float>(st.temp_K), 0.0f});
                // Bit 0 = surface/visible, Bit 1 = SPH, Bit 2 (4u) = invisible Dark Matter halo particle
                const std::uint32_t flags = (st.dark_matter ? 4u : 1u) | (setup.enable_sph ? 2u : 0u);
                cloud.mat_flags.push_back({static_cast<std::uint32_t>(st.mat), bi, flags, pid});
                const Vec3 dir = lp.length() > 1e-6 ? lp.normalized() : Vec3{0, 0, 1};
                const float packed_tex = static_cast<float>(static_cast<std::uint32_t>(PlanetTextureId::Star)) +
                                         static_cast<float>(st.shell);
                cloud.visual.push_back({static_cast<float>(dir.x), static_cast<float>(dir.y),
                                        static_cast<float>(dir.z), packed_tex});
            }
        }
    }

    return cloud;
}

ParticleCloud generate_demo_preset(DemoPreset preset, std::size_t target_particles, std::uint64_t seed) {
    const auto setup = make_preset_setup(preset, static_cast<std::uint32_t>(std::clamp<std::size_t>(target_particles, 1024, 500000)));
    return build_particle_cloud(setup, seed);
}

} // namespace caelosph
