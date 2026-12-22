#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace caelosph {

// 16-byte aligned SoA GPU particle buffers (shared directly by Compute & Render passes).
struct alignas(16) GpuPosMass {
    float x{}, y{}, z{}, mass{};
};
struct alignas(16) GpuVelH {
    float vx{}, vy{}, vz{}, h{};
};
struct alignas(16) GpuThermo {
    float density{}, internal_energy{}, temperature{}, pressure{};
};
struct alignas(16) GpuMatFlags {
    std::uint32_t material_id{};
    std::uint32_t body_id{};
    std::uint32_t flags{};       // bit 0: is_surface_shell, bit 1: is_sph_active, bit 2: is_dark_matter (invisible)
    std::uint32_t particle_id{};
};
// Advected visual coordinates stored per particle so planet surface textures stretch & tear naturally.
struct alignas(16) GpuVisual {
    float nx{}, ny{}, nz{};      // Initial unit sphere direction in body frame
    float tex_and_shell{};       // floor = texture_id (0..5), frac = radial shell [0..0.999]
};
struct alignas(16) GpuAccelDuDt {
    float ax{}, ay{}, az{}, dudt{};
};

static_assert(sizeof(GpuPosMass) == 16);
static_assert(sizeof(GpuVelH) == 16);
static_assert(sizeof(GpuThermo) == 16);
static_assert(sizeof(GpuMatFlags) == 16);
static_assert(sizeof(GpuVisual) == 16);
static_assert(sizeof(GpuAccelDuDt) == 16);

// Unit conversion between SI and normalized GPU simulation units (where G_sim = 1.0).
struct UnitScale {
    double length_m{6.371e6};
    double mass_kg{5.9722e24};
    double time_s{806.10};        // sqrt(L^3 / (G * M))
    double velocity_m_s{7903.4};  // L / T
    double density_kg_m3{23098.0};// M / L^3
    double energy_j_kg{6.246e7};  // V^2
    double pressure_pa{1.443e12}; // rho * V^2

    static UnitScale from_length_mass(double L_m, double M_kg) {
        UnitScale u{};
        u.length_m = L_m;
        u.mass_kg = M_kg;
        u.time_s = std::sqrt((L_m * L_m * L_m) / (6.67430e-11 * M_kg));
        u.velocity_m_s = L_m / u.time_s;
        u.density_kg_m3 = M_kg / (L_m * L_m * L_m);
        u.energy_j_kg = u.velocity_m_s * u.velocity_m_s;
        u.pressure_pa = u.density_kg_m3 * u.energy_j_kg;
        return u;
    }
};

struct ParticleCloud {
    std::vector<GpuPosMass> pos_mass;
    std::vector<GpuVelH> vel_h;
    std::vector<GpuThermo> thermo;
    std::vector<GpuMatFlags> mat_flags;
    std::vector<GpuVisual> visual;
    UnitScale units{};
    double suggested_camera_distance{6.5};
    bool sph_enabled{true};

    std::size_t count() const { return pos_mass.size(); }
    void reserve(std::size_t n) {
        pos_mass.reserve(n);
        vel_h.reserve(n);
        thermo.reserve(n);
        mat_flags.reserve(n);
        visual.reserve(n);
    }
    void clear() {
        pos_mass.clear();
        vel_h.clear();
        thermo.clear();
        mat_flags.clear();
        visual.clear();
    }
};

} // namespace caelosph
