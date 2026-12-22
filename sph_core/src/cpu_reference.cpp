#include "caelosph/cpu_reference.hpp"
#include <algorithm>
#include <cmath>

namespace caelosph {

std::vector<Vec3> compute_exact_gravity_cpu(const ParticleCloud& cloud, double softening_scale,
                                            CpuGravityStats* out_stats) {
    const std::size_t n = cloud.count();
    std::vector<Vec3> acc(n, Vec3{});
    double ep = 0.0;
    double ek = 0.0;
    Vec3 mom{};
    Vec3 ang{};

    for (std::size_t i = 0; i < n; ++i) {
        const Vec3 pi{cloud.pos_mass[i].x, cloud.pos_mass[i].y, cloud.pos_mass[i].z};
        const Vec3 vi{cloud.vel_h[i].vx, cloud.vel_h[i].vy, cloud.vel_h[i].vz};
        const double mi = cloud.pos_mass[i].mass;
        const double hi = cloud.vel_h[i].h;

        ek += 0.5 * mi * vi.length_sq();
        mom += vi * mi;
        ang += pi.cross(vi) * mi;

        Vec3 ai{};
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const Vec3 pj{cloud.pos_mass[j].x, cloud.pos_mass[j].y, cloud.pos_mass[j].z};
            const double mj = cloud.pos_mass[j].mass;
            const double eps = std::max(1e-4, softening_scale * std::max<double>(hi, cloud.vel_h[j].h));
            const Vec3 d = pj - pi;
            const double r2 = d.length_sq() + eps * eps;
            const double inv_r = 1.0 / std::sqrt(r2);
            const double inv_r3 = inv_r * inv_r * inv_r;
            ai += d * (mj * inv_r3);
            ep -= 0.5 * mi * mj * inv_r;
        }
        acc[i] = ai;
    }

    if (out_stats) {
        out_stats->potential_energy = ep;
        out_stats->kinetic_energy = ek;
        out_stats->total_momentum = mom;
        out_stats->total_angular_momentum = ang;
    }
    return acc;
}

void step_exact_nbody_cpu(ParticleCloud& cloud, double dt, double softening_scale) {
    const std::size_t n = cloud.count();
    auto acc0 = compute_exact_gravity_cpu(cloud, softening_scale);
    for (std::size_t i = 0; i < n; ++i) {
        const double vx_half = cloud.vel_h[i].vx + 0.5 * dt * acc0[i].x;
        const double vy_half = cloud.vel_h[i].vy + 0.5 * dt * acc0[i].y;
        const double vz_half = cloud.vel_h[i].vz + 0.5 * dt * acc0[i].z;
        cloud.vel_h[i].vx = static_cast<float>(vx_half);
        cloud.vel_h[i].vy = static_cast<float>(vy_half);
        cloud.vel_h[i].vz = static_cast<float>(vz_half);
        cloud.pos_mass[i].x = static_cast<float>(cloud.pos_mass[i].x + dt * vx_half);
        cloud.pos_mass[i].y = static_cast<float>(cloud.pos_mass[i].y + dt * vy_half);
        cloud.pos_mass[i].z = static_cast<float>(cloud.pos_mass[i].z + dt * vz_half);
    }
    auto acc1 = compute_exact_gravity_cpu(cloud, softening_scale);
    for (std::size_t i = 0; i < n; ++i) {
        cloud.vel_h[i].vx = static_cast<float>(cloud.vel_h[i].vx + 0.5 * dt * acc1[i].x);
        cloud.vel_h[i].vy = static_cast<float>(cloud.vel_h[i].vy + 0.5 * dt * acc1[i].y);
        cloud.vel_h[i].vz = static_cast<float>(cloud.vel_h[i].vz + 0.5 * dt * acc1[i].z);
    }
}

} // namespace caelosph
