#pragma once
#include "caelosph/math.hpp"
#include "caelosph/particle_state.hpp"
#include <vector>

namespace caelosph {

struct CpuGravityStats {
    double potential_energy{};
    double kinetic_energy{};
    Vec3 total_momentum{};
    Vec3 total_angular_momentum{};
};

// Exact O(N^2) double-precision gravitational accelerations (G = 1 in simulation units)
// used by unit tests to verify GPU Barnes-Hut LBVH accuracy.
std::vector<Vec3> compute_exact_gravity_cpu(const ParticleCloud& cloud, double softening_scale,
                                            CpuGravityStats* out_stats = nullptr);

// Reference CPU Leapfrog KDK N-body step for conservation testing.
void step_exact_nbody_cpu(ParticleCloud& cloud, double dt, double softening_scale);

} // namespace caelosph
