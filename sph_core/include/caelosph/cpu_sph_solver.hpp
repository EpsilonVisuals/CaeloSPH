#pragma once
#include "caelosph/body_setup.hpp"
#include "caelosph/particle_state.hpp"
#include <cstddef>
#include <memory>
#include <vector>

namespace caelosph {

// All evolving physical quantities are double precision in G=1 simulation units.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324) // structure padded due to alignas(16) GpuMatFlags
#endif
struct CpuSphParticle {
    Vec3 position{}, velocity{}, acceleration{};
    double mass{}, h{}, density{}, internal_energy{}, pressure{}, temperature{};
    double sound_speed{}, balsara{}, dudt{}, potential{};
    unsigned neighbors{};
    GpuMatFlags metadata{};
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

struct CpuSphOptions {
    unsigned threads{};              // zero: hardware_concurrency
    double theta{0.55};               // zero: exact all-particle gravity
    double softening_scale{0.45};
    double cfl{0.25};
    double alpha_visc{1.0}, beta_visc{2.0};
    bool gravity{true};
    bool sph{true};
    bool adaptive_h{true};
    bool conduction{true};
    static CpuSphOptions from_scene(const SceneSetup& scene);
};

struct CpuSphStats {
    double time_s{}, next_dt_s{}, mass{}, kinetic{}, potential{}, thermal{};
    Vec3 momentum{}, angular_momentum{};
    double max_speed{}, mean_neighbors{};
    double total_energy() const { return kinetic + potential + thermal; }
};

// CPU-only solver. Exact gravity and frozen h are useful for numerical comparisons;
// spatial tree + adaptive h are intended for larger experiments.
class CpuSphSolver {
public:
    explicit CpuSphSolver(const ParticleCloud& initial, CpuSphOptions options = {});
    ~CpuSphSolver();
    CpuSphSolver(CpuSphSolver&&) noexcept;
    CpuSphSolver& operator=(CpuSphSolver&&) noexcept;
    CpuSphSolver(const CpuSphSolver&) = delete;
    CpuSphSolver& operator=(const CpuSphSolver&) = delete;

    void set_options(CpuSphOptions options); // apply live controls before stepping
    void step(double dt_sim = 0.0, double damping = 1.0); // dt=0 uses adaptive step
    const std::vector<CpuSphParticle>& particles() const { return particles_; }
    const UnitScale& units() const { return units_; }
    CpuSphStats stats() const;
    double suggested_dt() const { return next_dt_; }
    ParticleCloud snapshot() const; // rendering/interop only, conversion to FP32
private:
    struct Impl;
    void forces(bool adjust_h);
    void update_eos(CpuSphParticle& p);
    void update_dt();
    std::vector<CpuSphParticle> particles_;
    std::vector<GpuVisual> visual_;
    UnitScale units_;
    CpuSphOptions opts_;
    double h_min_{}, h_max_{}, time_{}, next_dt_{};
    double suggested_camera_distance_{};
    std::unique_ptr<Impl> impl_;
};

} // namespace caelosph
