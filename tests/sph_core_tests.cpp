#include "caelosph/cpu_reference.hpp"
#include "caelosph/initial_conditions.hpp"
#include "caelosph/material.hpp"
#include "caelosph/math.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}
} // namespace

int main() {
    using namespace caelosph;

    // 1) Vec3 & Rodrigues rotation sanity
    const Vec3 a{1.0, 0.0, 0.0};
    const Vec3 z{0.0, 0.0, 1.0};
    const Vec3 r = rotate(a, z, kPi * 0.5);
    require(std::abs(r.x) < 1e-12 && std::abs(r.y - 1.0) < 1e-12 && std::abs(r.z) < 1e-12,
            "90-degree rotation around Z failed");

    // 2) Tillotson EOS monotonicity & sound speed checks
    {
        const auto p_low  = evaluate_eos_si(MaterialId::Silicate, 2800.0, 3.0e5);
        const auto p_high = evaluate_eos_si(MaterialId::Silicate, 4200.0, 3.0e5);
        require(p_high.pressure > p_low.pressure && p_high.pressure > 1.0e10,
                "Tillotson Silicate compression pressure must increase strongly");
        require(p_high.sound_speed > 2500.0 && p_high.sound_speed < 25000.0,
                "Tillotson Silicate sound speed out of physical range");

        const auto iron_core = evaluate_eos_si(MaterialId::Iron, 11000.0, 2.5e6);
        require(iron_core.pressure > 1.0e11, "Tillotson Iron core pressure too low");

        const auto gas = evaluate_eos_si(MaterialId::IdealGas, 1.0, 1.0e7);
        require(std::abs(gas.pressure - (2.0 / 3.0) * 1.0e7) < 1.0, "Ideal gas EOS mismatch");
    }

    // 3) All 5 presets generate finite, valid clouds with advected surface normals
    for (int p = 0; p < 5; ++p) {
        const auto preset = static_cast<DemoPreset>(p);
        const auto cloud = generate_demo_preset(preset, 4096, 12345);
        require(cloud.count() >= 4000, "Unexpected particle count");
        require(cloud.visual.size() == cloud.count(), "visual buffer size mismatch");

        double total_mass = 0.0;
        for (std::size_t i = 0; i < cloud.count(); ++i) {
            const auto& pm = cloud.pos_mass[i];
            const auto& vh = cloud.vel_h[i];
            const auto& th = cloud.thermo[i];
            const auto& vis = cloud.visual[i];
            require(std::isfinite(pm.x) && std::isfinite(pm.y) && std::isfinite(pm.z) && pm.mass > 0.0f,
                    "Non-finite position or mass");
            require(std::isfinite(vh.vx) && std::isfinite(vh.vy) && std::isfinite(vh.vz) && vh.h > 0.0f,
                    "Non-finite velocity or h");
            require(th.density > 0.0f && th.temperature > 0.0f && th.internal_energy > 0.0f,
                    "Invalid thermodynamic state");
            const float nlen = std::sqrt(vis.nx * vis.nx + vis.ny * vis.ny + vis.nz * vis.nz);
            require(nlen > 0.9f && nlen < 1.1f, "Non-unit advected surface direction");
            total_mass += pm.mass;
        }
        require(total_mass > 0.5, "Total mass sanity check failed");
    }

    // 4) Two-body Keplerian orbit conservation with KDK integrator
    {
        ParticleCloud bin;
        bin.pos_mass = {{-0.5f, 0.0f, 0.0f, 0.5f}, {0.5f, 0.0f, 0.0f, 0.5f}};
        // Circular orbit speed for m1=m2=0.5, separation d=1.0 -> v = sqrt(G*m / (2*d)) = 0.5
        bin.vel_h = {{0.0f, -0.5f, 0.0f, 0.001f}, {0.0f, 0.5f, 0.0f, 0.001f}};
        bin.thermo.resize(2);
        bin.mat_flags.resize(2);
        bin.visual.resize(2);

        CpuGravityStats s0{}, s1{};
        compute_exact_gravity_cpu(bin, 0.001, &s0);
        const double e0 = s0.kinetic_energy + s0.potential_energy;
        const double l0 = s0.total_angular_momentum.length();
        for (int step = 0; step < 200; ++step) {
            step_exact_nbody_cpu(bin, 0.01, 0.001);
        }
        compute_exact_gravity_cpu(bin, 0.001, &s1);
        const double e1 = s1.kinetic_energy + s1.potential_energy;
        const double l1 = s1.total_angular_momentum.length();
        require(std::abs(e1 - e0) / std::abs(e0) < 1e-4, "KDK energy conservation drift too large");
        require(std::abs(l1 - l0) / std::abs(l0) < 1e-4, "KDK angular momentum drift too large");
    }

    // 5) Exact Hull et al. (2024) 500b073S 2-body Keplerian inverse impact kinematics check
    {
        auto hull = make_theia_moon_forming_scene(60000);
        require(hull.bodies.size() == 2, "Hull 2024 preset must have 2 bodies");
        require(hull.bodies[0].target_particles == 52195 && hull.bodies[1].target_particles == 7805,
                "Hull 2024 60k equal-mass particle split mismatch");
        const Vec3 r_rel = (hull.bodies[1].position_m - hull.bodies[0].position_m) / kEarthRadius_m;
        const Vec3 v_rel = (hull.bodies[1].velocity_m_s - hull.bodies[0].velocity_m_s) * 1e-3;
        require(std::abs(r_rel.x - 2.96134) < 1e-3 && std::abs(r_rel.y) < 1e-6,
                "Hull 2024 initial separation mismatch");
        require(std::abs(v_rel.x - (-5.58050)) < 2e-3 && std::abs(v_rel.y - 3.45434) < 2e-3,
                "Hull 2024 initial relative velocity mismatch");
    }

    // 6) EmptySandbox preset returns valid 0-particle cloud with Earth-scale units
    {
        const auto empty_cloud = generate_demo_preset(DemoPreset::EmptySandbox, 0, 42);
        require(empty_cloud.count() == 0, "EmptySandbox must produce 0 particles");
        require(std::abs(empty_cloud.units.length_m - kEarthRadius_m) < 1.0 &&
                std::abs(empty_cloud.units.mass_kg - kEarthMass_kg) < 1.0,
                "EmptySandbox must use Earth reference units");
    }

    std::cout << "[sph_core_tests] All Phase 1 EOS, preset, and KDK conservation checks passed.\n";
    return 0;
}
