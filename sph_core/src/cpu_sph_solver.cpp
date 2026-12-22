#include "caelosph/cpu_sph_solver.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#define CAELOSPH_HAS_AVX2 1
#include <immintrin.h>
#else
#define CAELOSPH_HAS_AVX2 0
#endif

namespace caelosph {
namespace {

// 8 particles per leaf: matches 1 full AVX2 FP32 register (8 lanes) and 2 AVX2 FP64 registers (4x2 lanes).
// Coarse cells (<= 64 particles) amortize tree walks and far-field M2L across 8 sibling leaves!
constexpr std::uint32_t kLeafSize = 8u;
constexpr std::uint32_t kCoarseCellSize = 64u;
constexpr int kParallelBuildDepth = 4; // 16 parallel deterministic subtrees
constexpr std::uint32_t kLeafBit = 0x80000000u;
constexpr std::uint32_t kEndMask = 0x7FFFFFFFu;

inline bool finite_vec3(Vec3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
inline bool is_hydro(const CpuSphParticle& p) {
    return (p.metadata.flags & 8u) == 0u;
}
inline double all_ones_double() {
    double d{};
    const std::uint64_t ones = ~std::uint64_t{0};
    std::memcpy(&d, &ones, sizeof(d));
    return d;
}

inline void cpu_relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// Persistent spin-hybrid worker thread pool with dynamic work-stealing chunks.
class ThreadPool {
public:
    explicit ThreadPool(unsigned n_threads) { resize(n_threads); }
    ~ThreadPool() { shutdown(); }

    void resize(unsigned requested) {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned target = requested ? requested : hw;
        if (target == num_threads_) return;
        shutdown();
        num_threads_ = target;
        if (num_threads_ <= 1u) return;

        stop_.store(false, std::memory_order_relaxed);
        generation_.store(0u, std::memory_order_relaxed);
        workers_.reserve(num_threads_ - 1u);
        for (unsigned t = 0; t + 1u < num_threads_; ++t) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    unsigned size() const { return num_threads_; }

    template <class Fn>
    void parallel_tasks(std::size_t total_tasks, std::size_t chunk_size, Fn&& fn) {
        if (total_tasks == 0) return;
        if (num_threads_ <= 1u || total_tasks <= chunk_size) {
            for (std::size_t i = 0; i < total_tasks; ++i) fn(i);
            return;
        }
        auto run_chunk = [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) fn(i);
        };
        dispatch_chunks(total_tasks, chunk_size, run_chunk);
    }

    template <class Fn>
    void parallel_ranges(std::size_t total_items, std::size_t chunk_size, Fn&& fn) {
        if (total_items == 0) return;
        if (num_threads_ <= 1u || total_items <= chunk_size) {
            fn(std::size_t{0}, total_items);
            return;
        }
        dispatch_chunks(total_items, chunk_size, fn);
    }

private:
    template <class Fn>
    void dispatch_chunks(std::size_t total, std::size_t chunk, Fn& fn) {
        struct DispatchCtx {
            Fn* fn;
            std::size_t total;
            std::size_t chunk;
            std::atomic<std::size_t> cursor{0};
        } ctx{&fn, total, std::max<std::size_t>(1, chunk)};

        auto thunk = [](void* raw) {
            auto* c = static_cast<DispatchCtx*>(raw);
            for (;;) {
                const std::size_t b = c->cursor.fetch_add(c->chunk, std::memory_order_relaxed);
                if (b >= c->total) break;
                const std::size_t e = std::min(c->total, b + c->chunk);
                (*c->fn)(b, e);
            }
        };

        {
            std::lock_guard<std::mutex> lk(mu_);
            active_fn_ = thunk;
            active_ctx_ = &ctx;
            active_workers_.store(static_cast<int>(workers_.size()), std::memory_order_release);
            generation_.fetch_add(1u, std::memory_order_release);
        }
        cv_start_.notify_all();
        thunk(&ctx);

        int spins = 0;
        while (active_workers_.load(std::memory_order_acquire) > 0) {
            if (++spins < 256) {
                cpu_relax();
            } else {
                std::unique_lock<std::mutex> lk(done_mu_);
                cv_done_.wait(lk, [&] { return active_workers_.load(std::memory_order_acquire) == 0; });
            }
        }
    }

    void worker_loop() {
        std::uint64_t seen_gen = 0u;
        for (;;) {
            int spins = 0;
            while (generation_.load(std::memory_order_acquire) == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 160) {
                    cpu_relax();
                } else {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_start_.wait(lk, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               generation_.load(std::memory_order_acquire) != seen_gen;
                    });
                    if (stop_.load(std::memory_order_acquire)) return;
                    break;
                }
            }

            seen_gen = generation_.load(std::memory_order_acquire);
            void (*fn)(void*) = active_fn_;
            void* ctx = active_ctx_;
            fn(ctx);

            if (active_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(done_mu_);
                cv_done_.notify_one();
            }
        }
    }

    void shutdown() {
        if (workers_.empty()) {
            num_threads_ = 1u;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        num_threads_ = 1u;
    }

    unsigned num_threads_{1u};
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::mutex done_mu_;
    std::condition_variable cv_done_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> generation_{0u};
    std::atomic<int> active_workers_{0};
    void (*active_fn_)(void*){nullptr};
    void* active_ctx_{nullptr};
};

// Compact 32-byte key (2 per cache line) for cache-resident parallel KD-tree construction.
struct BuildKey {
    double x{}, y{}, z{};
    std::uint32_t idx{};
    std::uint32_t pad{};
};

// Single-cache-line (EXACTLY 64 bytes!) DFS-preorder skip-tree node.
// Coordinates are stored relative to scene origin (grav_ox, grav_oy, grav_oz) with conservative AABB padding.
struct alignas(64) FlatNode {
    float lo_x{}, lo_y{}, lo_z{}, max_h{};
    float hi_x{}, hi_y{}, hi_z{}, mass{};
    float com_x{}, com_y{}, com_z{}, r_com{};
    std::uint32_t begin{}, end_leaf{}, skip{};
    float side2{};

    inline std::uint32_t end() const { return end_leaf & kEndMask; }
    inline bool is_leaf() const { return (end_leaf & kLeafBit) != 0u; }
};
static_assert(sizeof(FlatNode) == 64, "FlatNode must fit in exactly one 64-byte cache line");

struct SubtreeSpan {
    std::uint32_t begin{};
    std::uint32_t end{};
    std::uint32_t node_idx{};
};

// 3rd-order Cartesian Local Taylor expansion around a cell/leaf COM.
struct LocalExpansion {
    double phi0{};
    double a0x{}, a0y{}, a0z{};
    double Hxx{}, Hxy{}, Hxz{}, Hyy{}, Hyz{}, Hzz{};
    double Txxx{}, Txxy{}, Txxz{}, Txyy{}, Txyz{}, Txzz{}, Tyyy{}, Tyyz{}, Tyzz{}, Tzzz{};
};

inline float aabb_point_dist_sq_f(const FlatNode& n, float px, float py, float pz) {
    const float dx = (px < n.lo_x) ? (n.lo_x - px) : ((px > n.hi_x) ? (px - n.hi_x) : 0.0f);
    const float dy = (py < n.lo_y) ? (n.lo_y - py) : ((py > n.hi_y) ? (py - n.hi_y) : 0.0f);
    const float dz = (pz < n.lo_z) ? (n.lo_z - pz) : ((pz > n.hi_z) ? (pz - n.hi_z) : 0.0f);
    return dx * dx + dy * dy + dz * dz;
}

inline float aabb_aabb_dist_sq_f(const FlatNode& a, const FlatNode& b) {
    const float dx = std::max(0.0f, std::max(a.lo_x - b.hi_x, b.lo_x - a.hi_x));
    const float dy = std::max(0.0f, std::max(a.lo_y - b.hi_y, b.lo_y - a.hi_y));
    const float dz = std::max(0.0f, std::max(a.lo_z - b.hi_z, b.lo_z - a.hi_z));
    return dx * dx + dy * dy + dz * dz;
}

inline void precompute_kernel_coeffs(double h, double& inv_h, double& sigma_h, double& grad_c) {
    inv_h = 1.0 / h;
    const double inv_h2 = inv_h * inv_h;
    const double inv_h3 = inv_h2 * inv_h;
    sigma_h = (21.0 / (16.0 * kPi)) * inv_h3;
    grad_c  = -5.0 * sigma_h * inv_h2;
}

inline double wendland_w_fast(double r, double inv_h, double sigma_h) {
    const double q = r * inv_h;
    if (q >= 2.0) return 0.0;
    const double t = 1.0 - 0.5 * q;
    const double t2 = t * t;
    return sigma_h * (t2 * t2) * (2.0 * q + 1.0);
}

inline double wendland_grad_over_r_fast(double r, double inv_h, double grad_c) {
    const double q = r * inv_h;
    if (q >= 2.0) return 0.0;
    const double t = 1.0 - 0.5 * q;
    return grad_c * (t * t * t);
}

inline void eval_local_expansion_add(const LocalExpansion& L, double dx, double dy, double dz,
                                     double& ax, double& ay, double& az, double& phi) {
    const double dx2 = 0.5 * dx * dx, dy2 = 0.5 * dy * dy, dz2 = 0.5 * dz * dz;
    const double dxy = dx * dy, dxz = dx * dz, dyz = dy * dz;
    const double Hdx = L.Hxx * dx + L.Hxy * dy + L.Hxz * dz;
    const double Hdy = L.Hxy * dx + L.Hyy * dy + L.Hyz * dz;
    const double Hdz = L.Hxz * dx + L.Hyz * dy + L.Hzz * dz;
    const double Tdx = L.Txxx * dx2 + L.Txyy * dy2 + L.Txzz * dz2 + L.Txxy * dxy + L.Txxz * dxz + L.Txyz * dyz;
    const double Tdy = L.Txxy * dx2 + L.Tyyy * dy2 + L.Tyzz * dz2 + L.Txyy * dxy + L.Txyz * dxz + L.Tyyz * dyz;
    const double Tdz = L.Txxz * dx2 + L.Tyyz * dy2 + L.Tzzz * dz2 + L.Txyz * dxy + L.Txzz * dxz + L.Tyzz * dyz;
    ax  += L.a0x + Hdx + Tdx;
    ay  += L.a0y + Hdy + Tdy;
    az  += L.a0z + Hdz + Tdz;
    phi += L.phi0 - (L.a0x * dx + L.a0y * dy + L.a0z * dz)
                  - 0.5 * (Hdx * dx + Hdy * dy + Hdz * dz)
                  - (1.0 / 3.0) * (Tdx * dx + Tdy * dy + Tdz * dz);
}

#if CAELOSPH_HAS_AVX2
inline double hsum_pd(__m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
}

inline double hsum_ps_to_pd(__m256 v) {
    const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    return hsum_pd(_mm256_add_pd(lo, hi));
}

// ~50-bit FP64 reciprocal square root via hardware rsqrt_ps + 2 FMA Newton-Raphson steps (rel err < 6e-14).
inline __m256d rsqrt_pd_nr2(__m256d x) {
    const __m128 xf = _mm256_cvtpd_ps(x);
    __m256d y = _mm256_cvtps_pd(_mm_rsqrt_ps(xf));
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one_half = _mm256_set1_pd(1.5);
    const __m256d hx = _mm256_mul_pd(half, x);
    y = _mm256_mul_pd(y, _mm256_fnmadd_pd(hx, _mm256_mul_pd(y, y), one_half));
    y = _mm256_mul_pd(y, _mm256_fnmadd_pd(hx, _mm256_mul_pd(y, y), one_half));
    return y;
}

// Full 23-bit IEEE-754 FP32 reciprocal square root via hardware rsqrt_ps + 1 FMA Newton-Raphson step.
inline __m256 rsqrt_ps_nr1(__m256 x) {
    const __m256 y = _mm256_rsqrt_ps(x);
    const __m256 hx = _mm256_mul_ps(_mm256_set1_ps(0.5f), x);
    return _mm256_mul_ps(y, _mm256_fnmadd_ps(hx, _mm256_mul_ps(y, y), _mm256_set1_ps(1.5f)));
}
#endif

// 8-wide FP32 relative-coordinate M2L accumulation into FP64 LocalExpansion.
inline void flush_m2l_batch_f32(LocalExpansion& L,
                                const float* rx_a, const float* ry_a, const float* rz_a,
                                const float* sm_a, const float* se2_a, std::uint32_t count) {
    std::uint32_t i = 0u;
#if CAELOSPH_HAS_AVX2
    const __m256 vthree = _mm256_set1_ps(3.0f);
    const __m256 vfive  = _mm256_set1_ps(5.0f);

    __m256 vphi0 = _mm256_setzero_ps();
    __m256 va0x = _mm256_setzero_ps(), va0y = _mm256_setzero_ps(), va0z = _mm256_setzero_ps();
    __m256 vHxx = _mm256_setzero_ps(), vHxy = _mm256_setzero_ps(), vHxz = _mm256_setzero_ps();
    __m256 vHyy = _mm256_setzero_ps(), vHyz = _mm256_setzero_ps(), vHzz = _mm256_setzero_ps();
    __m256 vTxxx = _mm256_setzero_ps(), vTxxy = _mm256_setzero_ps(), vTxxz = _mm256_setzero_ps();
    __m256 vTxyy = _mm256_setzero_ps(), vTxyz = _mm256_setzero_ps(), vTxzz = _mm256_setzero_ps();
    __m256 vTyyy = _mm256_setzero_ps(), vTyyz = _mm256_setzero_ps(), vTyzz = _mm256_setzero_ps();
    __m256 vTzzz = _mm256_setzero_ps();

    for (; i + 8u <= count; i += 8u) {
        const __m256 rx = _mm256_load_ps(&rx_a[i]);
        const __m256 ry = _mm256_load_ps(&ry_a[i]);
        const __m256 rz = _mm256_load_ps(&rz_a[i]);
        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, _mm256_load_ps(&se2_a[i]))));
        const __m256 inv = rsqrt_ps_nr1(r2);
        const __m256 inv2 = _mm256_mul_ps(inv, inv);
        const __m256 m1 = _mm256_mul_ps(_mm256_load_ps(&sm_a[i]), inv);
        const __m256 m3 = _mm256_mul_ps(m1, inv2);
        const __m256 m5 = _mm256_mul_ps(_mm256_mul_ps(vthree, m3), inv2);
        const __m256 m7 = _mm256_mul_ps(_mm256_mul_ps(vfive, m5), inv2);

        vphi0 = _mm256_sub_ps(vphi0, m1);
        va0x = _mm256_fmadd_ps(m3, rx, va0x);
        va0y = _mm256_fmadd_ps(m3, ry, va0y);
        va0z = _mm256_fmadd_ps(m3, rz, va0z);

        const __m256 m5rx = _mm256_mul_ps(m5, rx);
        const __m256 m5ry = _mm256_mul_ps(m5, ry);
        const __m256 m5rz = _mm256_mul_ps(m5, rz);

        vHxx = _mm256_add_ps(vHxx, _mm256_fmsub_ps(m5rx, rx, m3));
        vHxy = _mm256_fmadd_ps(m5rx, ry, vHxy);
        vHxz = _mm256_fmadd_ps(m5rx, rz, vHxz);
        vHyy = _mm256_add_ps(vHyy, _mm256_fmsub_ps(m5ry, ry, m3));
        vHyz = _mm256_fmadd_ps(m5ry, rz, vHyz);
        vHzz = _mm256_add_ps(vHzz, _mm256_fmsub_ps(m5rz, rz, m3));

        const __m256 rx2 = _mm256_mul_ps(rx, rx);
        const __m256 ry2 = _mm256_mul_ps(ry, ry);
        const __m256 rz2 = _mm256_mul_ps(rz, rz);
        const __m256 m7rx = _mm256_mul_ps(m7, rx);
        const __m256 m7ry = _mm256_mul_ps(m7, ry);
        const __m256 m7rz = _mm256_mul_ps(m7, rz);

        vTxxx = _mm256_add_ps(vTxxx, _mm256_fmsub_ps(m7rx, rx2, _mm256_mul_ps(vthree, m5rx)));
        vTxxy = _mm256_add_ps(vTxxy, _mm256_fmsub_ps(m7ry, rx2, m5ry));
        vTxxz = _mm256_add_ps(vTxxz, _mm256_fmsub_ps(m7rz, rx2, m5rz));
        vTxyy = _mm256_add_ps(vTxyy, _mm256_fmsub_ps(m7rx, ry2, m5rx));
        vTxyz = _mm256_fmadd_ps(m7rx, _mm256_mul_ps(ry, rz), vTxyz);
        vTxzz = _mm256_add_ps(vTxzz, _mm256_fmsub_ps(m7rx, rz2, m5rx));
        vTyyy = _mm256_add_ps(vTyyy, _mm256_fmsub_ps(m7ry, ry2, _mm256_mul_ps(vthree, m5ry)));
        vTyyz = _mm256_add_ps(vTyyz, _mm256_fmsub_ps(m7rz, ry2, m5rz));
        vTyzz = _mm256_add_ps(vTyzz, _mm256_fmsub_ps(m7ry, rz2, m5ry));
        vTzzz = _mm256_add_ps(vTzzz, _mm256_fmsub_ps(m7rz, rz2, _mm256_mul_ps(vthree, m5rz)));
    }
    L.phi0 += hsum_ps_to_pd(vphi0);
    L.a0x  += hsum_ps_to_pd(va0x);  L.a0y  += hsum_ps_to_pd(va0y);  L.a0z  += hsum_ps_to_pd(va0z);
    L.Hxx  += hsum_ps_to_pd(vHxx);  L.Hxy  += hsum_ps_to_pd(vHxy);  L.Hxz  += hsum_ps_to_pd(vHxz);
    L.Hyy  += hsum_ps_to_pd(vHyy);  L.Hyz  += hsum_ps_to_pd(vHyz);  L.Hzz  += hsum_ps_to_pd(vHzz);
    L.Txxx += hsum_ps_to_pd(vTxxx); L.Txxy += hsum_ps_to_pd(vTxxy); L.Txxz += hsum_ps_to_pd(vTxxz);
    L.Txyy += hsum_ps_to_pd(vTxyy); L.Txyz += hsum_ps_to_pd(vTxyz); L.Txzz += hsum_ps_to_pd(vTxzz);
    L.Tyyy += hsum_ps_to_pd(vTyyy); L.Tyyz += hsum_ps_to_pd(vTyyz); L.Tyzz += hsum_ps_to_pd(vTyzz);
    L.Tzzz += hsum_ps_to_pd(vTzzz);
#endif
    for (; i < count; ++i) {
        const double rx = rx_a[i], ry = ry_a[i], rz = rz_a[i];
        const double inv = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz + static_cast<double>(se2_a[i]));
        const double inv2 = inv * inv;
        const double m1 = static_cast<double>(sm_a[i]) * inv;
        const double m3 = m1 * inv2;
        const double m5 = 3.0 * m3 * inv2;
        const double m7 = 5.0 * m5 * inv2;
        L.phi0 -= m1;
        L.a0x += m3 * rx; L.a0y += m3 * ry; L.a0z += m3 * rz;
        L.Hxx += m5 * rx * rx - m3; L.Hxy += m5 * rx * ry; L.Hxz += m5 * rx * rz;
        L.Hyy += m5 * ry * ry - m3; L.Hyz += m5 * ry * rz; L.Hzz += m5 * rz * rz - m3;
        const double rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
        L.Txxx += m7 * rx * rx2 - 3.0 * m5 * rx;
        L.Txxy += m7 * ry * rx2 - m5 * ry;
        L.Txxz += m7 * rz * rx2 - m5 * rz;
        L.Txyy += m7 * rx * ry2 - m5 * rx;
        L.Txyz += m7 * rx * ry * rz;
        L.Txzz += m7 * rx * rz2 - m5 * rx;
        L.Tyyy += m7 * ry * ry2 - 3.0 * m5 * ry;
        L.Tyyz += m7 * rz * ry2 - m5 * rz;
        L.Tyzz += m7 * ry * rz2 - m5 * ry;
        L.Tzzz += m7 * rz * rz2 - 3.0 * m5 * rz;
    }
}

} // namespace

struct CpuSphSolver::Impl {
    ThreadPool pool{1u};

    // Persistent tree buffers (zero per-step allocations)
    std::vector<BuildKey> keys;
    std::vector<std::uint32_t> order;
    std::vector<FlatNode> nodes;
    std::vector<std::uint32_t> coarse_cells; // maximal nodes with <= kCoarseCellSize particles
    std::vector<std::vector<FlatNode>> sub_nodes;
    std::vector<SubtreeSpan> sub_roots;

    // Tree-ordered contiguous SoA arrays (cache-line contiguous per leaf, AVX2-friendly)
    std::vector<double> px, py, pz;
    std::vector<double> vx, vy, vz;
    std::vector<double> mass, h, inv_h, sigma_h, grad_c;
    std::vector<double> rho, pressure, pr_over_rho2, cs, balsara, internal_u;
    std::vector<double> hydro_mask;
    std::vector<std::uint8_t> hydro;

    // Relative-origin FP32 SoA mirror (centered at scene origin grav_o each step!)
    double grav_ox{}, grav_oy{}, grav_oz{};
    std::vector<float> g_px, g_py, g_pz, g_mass, g_eps2;

    void ensure_capacity(std::size_t n) {
        if (order.size() == n) return;
        keys.resize(n);
        order.resize(n);
        px.resize(n); py.resize(n); pz.resize(n);
        vx.resize(n); vy.resize(n); vz.resize(n);
        mass.resize(n); h.resize(n); inv_h.resize(n); sigma_h.resize(n); grad_c.resize(n);
        rho.resize(n); pressure.resize(n); pr_over_rho2.resize(n);
        cs.resize(n); balsara.resize(n); internal_u.resize(n);
        hydro_mask.resize(n);
        hydro.resize(n);
        g_px.resize(n); g_py.resize(n); g_pz.resize(n); g_mass.resize(n); g_eps2.resize(n);
        nodes.reserve(std::max<std::size_t>(64, (n / 2) + 64));
        coarse_cells.reserve(std::max<std::size_t>(32, (n / kCoarseCellSize) + 32));
    }

    static FlatNode make_flat_node(double lox, double loy, double loz, double hix, double hiy, double hiz,
                                   double cx, double cy, double cz, double msum, double mh, double r_com,
                                   double ox, double oy, double oz,
                                   std::uint32_t begin, std::uint32_t end, bool leaf) {
        // Conservative FP32 AABB padding guarantees zero missed neighbors due to FP64->FP32 rounding
        const double span = std::max({1.0, hix - lox, hiy - loy, hiz - loz,
                                      std::abs(lox - ox), std::abs(hix - ox),
                                      std::abs(loy - oy), std::abs(hiy - oy),
                                      std::abs(loz - oz), std::abs(hiz - oz)});
        const double pad = 1e-6 * span;
        FlatNode n{};
        n.lo_x = static_cast<float>((lox - ox) - pad);
        n.lo_y = static_cast<float>((loy - oy) - pad);
        n.lo_z = static_cast<float>((loz - oz) - pad);
        n.hi_x = static_cast<float>((hix - ox) + pad);
        n.hi_y = static_cast<float>((hiy - oy) + pad);
        n.hi_z = static_cast<float>((hiz - oz) + pad);
        n.max_h = static_cast<float>(mh * (1.0 + 1e-6));
        n.mass  = static_cast<float>(msum);
        n.com_x = static_cast<float>(cx - ox);
        n.com_y = static_cast<float>(cy - oy);
        n.com_z = static_cast<float>(cz - oz);
        n.r_com = static_cast<float>(r_com);
        const double side = std::max({hix - lox, hiy - loy, hiz - loz});
        n.side2 = static_cast<float>(side * side);
        n.begin = begin;
        n.end_leaf = end | (leaf ? kLeafBit : 0u);
        return n;
    }

    static std::uint32_t build_subtree(const std::vector<CpuSphParticle>& pts,
                                       std::vector<BuildKey>& ks,
                                       std::vector<FlatNode>& out,
                                       double ox, double oy, double oz,
                                       std::uint32_t begin, std::uint32_t end) {
        const std::uint32_t idx = static_cast<std::uint32_t>(out.size());
        out.emplace_back();

        const auto& k0 = ks[begin];
        double lox = k0.x, loy = k0.y, loz = k0.z;
        double hix = lox, hiy = loy, hiz = loz;
        double msum = 0.0, cx = 0.0, cy = 0.0, cz = 0.0, mh = 0.0;

        for (std::uint32_t k = begin; k < end; ++k) {
            const auto& bk = ks[k];
            const auto& p = pts[bk.idx];
            if (bk.x < lox) lox = bk.x;
            if (bk.x > hix) hix = bk.x;
            if (bk.y < loy) loy = bk.y;
            if (bk.y > hiy) hiy = bk.y;
            if (bk.z < loz) loz = bk.z;
            if (bk.z > hiz) hiz = bk.z;
            msum += p.mass;
            cx += bk.x * p.mass;
            cy += bk.y * p.mass;
            cz += bk.z * p.mass;
            if (p.h > mh) mh = p.h;
        }
        if (msum > 0.0) {
            const double inv_m = 1.0 / msum;
            cx *= inv_m; cy *= inv_m; cz *= inv_m;
        }

        if (end - begin > kLeafSize) {
            const double rx_c = std::max(cx - lox, hix - cx);
            const double ry_c = std::max(cy - loy, hiy - cy);
            const double rz_c = std::max(cz - loz, hiz - cz);
            const double r_com = std::sqrt(rx_c * rx_c + ry_c * ry_c + rz_c * rz_c);

            const double sx = hix - lox, sy = hiy - loy, sz = hiz - loz;
            const int axis = (sx >= sy && sx >= sz) ? 0 : ((sy >= sz) ? 1 : 2);
            const std::uint32_t mid = begin + (end - begin) / 2u;
            if (axis == 0) {
                std::nth_element(ks.begin() + begin, ks.begin() + mid, ks.begin() + end,
                    [](const BuildKey& a, const BuildKey& b) { return (a.x < b.x) || (a.x == b.x && a.idx < b.idx); });
            } else if (axis == 1) {
                std::nth_element(ks.begin() + begin, ks.begin() + mid, ks.begin() + end,
                    [](const BuildKey& a, const BuildKey& b) { return (a.y < b.y) || (a.y == b.y && a.idx < b.idx); });
            } else {
                std::nth_element(ks.begin() + begin, ks.begin() + mid, ks.begin() + end,
                    [](const BuildKey& a, const BuildKey& b) { return (a.z < b.z) || (a.z == b.z && a.idx < b.idx); });
            }
            out[idx] = make_flat_node(lox, loy, loz, hix, hiy, hiz, cx, cy, cz, msum, mh, r_com, ox, oy, oz, begin, end, false);
            build_subtree(pts, ks, out, ox, oy, oz, begin, mid);
            build_subtree(pts, ks, out, ox, oy, oz, mid, end);
            out[idx].skip = static_cast<std::uint32_t>(out.size());
        } else {
            double r2max = 0.0;
            for (std::uint32_t k = begin; k < end; ++k) {
                const double dx = ks[k].x - cx, dy = ks[k].y - cy, dz = ks[k].z - cz;
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > r2max) r2max = r2;
            }
            FlatNode n = make_flat_node(lox, loy, loz, hix, hiy, hiz, cx, cy, cz, msum, mh, std::sqrt(r2max), ox, oy, oz, begin, end, true);
            n.skip = idx + 1u;
            out[idx] = n;
        }
        return idx;
    }

    void build_tree_parallel(const std::vector<CpuSphParticle>& pts) {
        const std::uint32_t n = static_cast<std::uint32_t>(pts.size());
        ensure_capacity(n);
        nodes.clear();
        coarse_cells.clear();
        if (n == 0u) return;

        // Pack keys and compute deterministic global scene center (grav_ox, grav_oy, grav_oz)
        constexpr std::size_t kChunk = 1024u;
        const std::size_t n_chunks = (n + kChunk - 1u) / kChunk;
        struct ChunkBounds { double lox, loy, loz, hix, hiy, hiz; };
        std::vector<ChunkBounds> cbs(n_chunks);
        pool.parallel_tasks(n_chunks, 1, [&](std::size_t c) {
            const std::size_t b = c * kChunk;
            const std::size_t e = std::min<std::size_t>(n, b + kChunk);
            double lox = pts[b].position.x, loy = pts[b].position.y, loz = pts[b].position.z;
            double hix = lox, hiy = loy, hiz = loz;
            for (std::size_t i = b; i < e; ++i) {
                const auto& p = pts[i];
                const double x = p.position.x, y = p.position.y, z = p.position.z;
                keys[i] = {x, y, z, static_cast<std::uint32_t>(i), 0u};
                if (x < lox) lox = x; if (x > hix) hix = x;
                if (y < loy) loy = y; if (y > hiy) hiy = y;
                if (z < loz) loz = z; if (z > hiz) hiz = z;
            }
            cbs[c] = {lox, loy, loz, hix, hiy, hiz};
        });
        double glox = cbs[0].lox, gloy = cbs[0].loy, gloz = cbs[0].loz;
        double ghix = cbs[0].hix, ghiy = cbs[0].hiy, ghiz = cbs[0].hiz;
        for (std::size_t c = 1; c < n_chunks; ++c) {
            glox = std::min(glox, cbs[c].lox); ghix = std::max(ghix, cbs[c].hix);
            gloy = std::min(gloy, cbs[c].loy); ghiy = std::max(ghiy, cbs[c].hiy);
            gloz = std::min(gloz, cbs[c].loz); ghiz = std::max(ghiz, cbs[c].hiz);
        }
        grav_ox = 0.5 * (glox + ghix);
        grav_oy = 0.5 * (gloy + ghiy);
        grav_oz = 0.5 * (gloz + ghiz);

        if (pool.size() <= 1u || n < 1024u) {
            build_subtree(pts, keys, nodes, grav_ox, grav_oy, grav_oz, 0u, n);
        } else {
            struct TopNode {
                std::uint32_t begin{}, end{};
                int left{-1}, right{-1};
                int sub_slot{-1};
            };
            std::vector<TopNode> top;
            top.reserve(64);
            top.push_back({0u, n, -1, -1, -1});

            std::vector<int> level_nodes{0};
            std::vector<int> next_level;
            sub_roots.clear();

            for (int depth = 0; depth < kParallelBuildDepth && !level_nodes.empty(); ++depth) {
                next_level.clear();
                std::vector<std::pair<int, std::uint32_t>> splits(level_nodes.size(), {-1, 0u});

                pool.parallel_tasks(level_nodes.size(), 1, [&](std::size_t li) {
                    const int tidx = level_nodes[li];
                    const std::uint32_t begin = top[tidx].begin;
                    const std::uint32_t end = top[tidx].end;
                    if (end - begin <= kLeafSize) return;

                    const auto& k0 = keys[begin];
                    double lox = k0.x, loy = k0.y, loz = k0.z;
                    double hix = lox, hiy = loy, hiz = loz;
                    for (std::uint32_t k = begin; k < end; ++k) {
                        const auto& p = keys[k];
                        if (p.x < lox) lox = p.x; if (p.x > hix) hix = p.x;
                        if (p.y < loy) loy = p.y; if (p.y > hiy) hiy = p.y;
                        if (p.z < loz) loz = p.z; if (p.z > hiz) hiz = p.z;
                    }
                    const double sx = hix - lox, sy = hiy - loy, sz = hiz - loz;
                    const int axis = (sx >= sy && sx >= sz) ? 0 : ((sy >= sz) ? 1 : 2);
                    const std::uint32_t mid = begin + (end - begin) / 2u;
                    if (axis == 0) {
                        std::nth_element(keys.begin() + begin, keys.begin() + mid, keys.begin() + end,
                            [](const BuildKey& a, const BuildKey& b) { return (a.x < b.x) || (a.x == b.x && a.idx < b.idx); });
                    } else if (axis == 1) {
                        std::nth_element(keys.begin() + begin, keys.begin() + mid, keys.begin() + end,
                            [](const BuildKey& a, const BuildKey& b) { return (a.y < b.y) || (a.y == b.y && a.idx < b.idx); });
                    } else {
                        std::nth_element(keys.begin() + begin, keys.begin() + mid, keys.begin() + end,
                            [](const BuildKey& a, const BuildKey& b) { return (a.z < b.z) || (a.z == b.z && a.idx < b.idx); });
                    }
                    splits[li] = {tidx, mid};
                });

                for (std::size_t li = 0; li < level_nodes.size(); ++li) {
                    const int tidx = level_nodes[li];
                    if (splits[li].first < 0) {
                        top[tidx].sub_slot = static_cast<int>(sub_roots.size());
                        sub_roots.push_back({top[tidx].begin, top[tidx].end, 0u});
                    } else {
                        const std::uint32_t mid = splits[li].second;
                        const int l = static_cast<int>(top.size());
                        top.push_back({top[tidx].begin, mid, -1, -1, -1});
                        const int r = static_cast<int>(top.size());
                        top.push_back({mid, top[tidx].end, -1, -1, -1});
                        top[tidx].left = l;
                        top[tidx].right = r;
                        next_level.push_back(l);
                        next_level.push_back(r);
                    }
                }
                level_nodes.swap(next_level);
            }
            for (int tidx : level_nodes) {
                top[tidx].sub_slot = static_cast<int>(sub_roots.size());
                sub_roots.push_back({top[tidx].begin, top[tidx].end, 0u});
            }

            const std::size_t n_subs = sub_roots.size();
            if (sub_nodes.size() < n_subs) sub_nodes.resize(n_subs);
            pool.parallel_tasks(n_subs, 1, [&](std::size_t s) {
                auto& dst = sub_nodes[s];
                dst.clear();
                const auto span = sub_roots[s];
                dst.reserve(std::max<std::size_t>(8, (span.end - span.begin) / 2 + 4));
                build_subtree(pts, keys, dst, grav_ox, grav_oy, grav_oz, span.begin, span.end);
            });

            auto emit_dfs = [&](auto& self, int tidx) -> FlatNode {
                const auto& tn = top[tidx];
                if (tn.sub_slot >= 0) {
                    const auto& src = sub_nodes[tn.sub_slot];
                    const std::uint32_t offset = static_cast<std::uint32_t>(nodes.size());
                    nodes.reserve(nodes.size() + src.size());
                    for (auto fn : src) {
                        fn.skip += offset;
                        nodes.push_back(fn);
                    }
                    return nodes[offset];
                }
                const std::uint32_t my_idx = static_cast<std::uint32_t>(nodes.size());
                nodes.emplace_back();
                const FlatNode ln = self(self, tn.left);
                const FlatNode rn = self(self, tn.right);

                FlatNode merged{};
                merged.lo_x = std::min(ln.lo_x, rn.lo_x);
                merged.lo_y = std::min(ln.lo_y, rn.lo_y);
                merged.lo_z = std::min(ln.lo_z, rn.lo_z);
                merged.hi_x = std::max(ln.hi_x, rn.hi_x);
                merged.hi_y = std::max(ln.hi_y, rn.hi_y);
                merged.hi_z = std::max(ln.hi_z, rn.hi_z);
                merged.max_h = std::max(ln.max_h, rn.max_h);
                const double lm = ln.mass, rm = rn.mass;
                const double tm = lm + rm;
                merged.mass = static_cast<float>(tm);
                if (tm > 0.0) {
                    const double inv_m = 1.0 / tm;
                    merged.com_x = static_cast<float>((ln.com_x * lm + rn.com_x * rm) * inv_m);
                    merged.com_y = static_cast<float>((ln.com_y * lm + rn.com_y * rm) * inv_m);
                    merged.com_z = static_cast<float>((ln.com_z * lm + rn.com_z * rm) * inv_m);
                }
                const float side = std::max({merged.hi_x - merged.lo_x, merged.hi_y - merged.lo_y, merged.hi_z - merged.lo_z});
                merged.side2 = side * side;
                const float rx_m = std::max(merged.com_x - merged.lo_x, merged.hi_x - merged.com_x);
                const float ry_m = std::max(merged.com_y - merged.lo_y, merged.hi_y - merged.com_y);
                const float rz_m = std::max(merged.com_z - merged.lo_z, merged.hi_z - merged.com_z);
                merged.r_com = std::sqrt(rx_m * rx_m + ry_m * ry_m + rz_m * rz_m);
                merged.begin = tn.begin;
                merged.end_leaf = tn.end;
                merged.skip = static_cast<std::uint32_t>(nodes.size());
                nodes[my_idx] = merged;
                return merged;
            };
            emit_dfs(emit_dfs, 0);
        }

        // Collect maximal coarse cells (<= kCoarseCellSize particles each) in deterministic DFS order!
        std::uint32_t idx = 0u;
        const std::uint32_t num_nodes = static_cast<std::uint32_t>(nodes.size());
        while (idx < num_nodes) {
            const FlatNode& N = nodes[idx];
            if (N.is_leaf() || (N.end() - N.begin) <= kCoarseCellSize) {
                coarse_cells.push_back(idx);
                idx = N.skip;
            } else {
                ++idx;
            }
        }
    }

    void refresh_max_h() {
        if (nodes.empty()) return;
        for (int idx = static_cast<int>(nodes.size()) - 1; idx >= 0; --idx) {
            auto& n = nodes[idx];
            if (n.is_leaf()) {
                double mh = 0.0;
                const std::uint32_t e = n.end();
                for (std::uint32_t k = n.begin; k < e; ++k) {
                    if (h[k] > mh) mh = h[k];
                }
                n.max_h = static_cast<float>(mh * (1.0 + 1e-6));
            } else {
                const std::uint32_t left_idx = static_cast<std::uint32_t>(idx) + 1u;
                const std::uint32_t right_idx = nodes[left_idx].skip;
                n.max_h = std::max(nodes[left_idx].max_h, nodes[right_idx].max_h);
            }
        }
    }

    // Exact FP64 all-particle gravity for a coarse cell (used ONLY when theta == 0.0)
    void eval_gravity_exact_range(std::uint32_t b, std::uint32_t e, double soft,
                                  double* out_ax, double* out_ay, double* out_az, double* out_phi) const {
        const std::uint32_t tcnt = e - b;
        const std::uint32_t n = static_cast<std::uint32_t>(px.size());
        std::uint32_t ti = 0u;
#if CAELOSPH_HAS_AVX2
        const __m256d vsoft = _mm256_set1_pd(soft);
        const __m256d vmin_eps = _mm256_set1_pd(1e-4);
        const __m256d vzero = _mm256_setzero_pd();
        for (; ti + 4u <= tcnt; ti += 4u) {
            const std::uint32_t k0 = b + ti;
            const __m256d tpx = _mm256_loadu_pd(&px[k0]);
            const __m256d tpy = _mm256_loadu_pd(&py[k0]);
            const __m256d tpz = _mm256_loadu_pd(&pz[k0]);
            const __m256d thi = _mm256_loadu_pd(&h[k0]);
            __m256d vax = vzero, vay = vzero, vaz = vzero, vphi = vzero;
            const __m256d vlane_id = _mm256_setr_pd(
                static_cast<double>(k0), static_cast<double>(k0 + 1u),
                static_cast<double>(k0 + 2u), static_cast<double>(k0 + 3u));
            for (std::uint32_t j = 0u; j < n; ++j) {
                const __m256d not_self = _mm256_cmp_pd(vlane_id, _mm256_set1_pd(static_cast<double>(j)), _CMP_NEQ_OQ);
                const __m256d rx = _mm256_sub_pd(_mm256_set1_pd(px[j]), tpx);
                const __m256d ry = _mm256_sub_pd(_mm256_set1_pd(py[j]), tpy);
                const __m256d rz = _mm256_sub_pd(_mm256_set1_pd(pz[j]), tpz);
                const __m256d r2 = _mm256_fmadd_pd(rx, rx, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rz, rz)));
                const __m256d eps = _mm256_max_pd(vmin_eps, _mm256_mul_pd(vsoft, _mm256_max_pd(thi, _mm256_set1_pd(h[j]))));
                const __m256d inv = rsqrt_pd_nr2(_mm256_fmadd_pd(eps, eps, r2));
                const __m256d sm_masked = _mm256_and_pd(not_self, _mm256_set1_pd(mass[j]));
                const __m256d minv = _mm256_mul_pd(sm_masked, inv);
                const __m256d minv3 = _mm256_mul_pd(minv, _mm256_mul_pd(inv, inv));
                vax  = _mm256_fmadd_pd(rx, minv3, vax);
                vay  = _mm256_fmadd_pd(ry, minv3, vay);
                vaz  = _mm256_fmadd_pd(rz, minv3, vaz);
                vphi = _mm256_sub_pd(vphi, _mm256_blendv_pd(vzero, minv, not_self));
            }
            _mm256_storeu_pd(&out_ax[ti], vax);
            _mm256_storeu_pd(&out_ay[ti], vay);
            _mm256_storeu_pd(&out_az[ti], vaz);
            _mm256_storeu_pd(&out_phi[ti], vphi);
        }
#endif
        for (; ti < tcnt; ++ti) {
            const std::uint32_t ki = b + ti;
            const double pix = px[ki], piy = py[ki], piz = pz[ki], hi = h[ki];
            double ax = 0.0, ay = 0.0, az = 0.0, phi = 0.0;
            for (std::uint32_t j = 0u; j < n; ++j) {
                if (j == ki) continue;
                const double rx = px[j] - pix, ry = py[j] - piy, rz = pz[j] - piz;
                const double eps = std::max(1e-4, soft * std::max(hi, h[j]));
                const double inv = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz + eps * eps);
                const double minv = mass[j] * inv;
                const double minv3 = minv * inv * inv;
                ax += rx * minv3; ay += ry * minv3; az += rz * minv3; phi -= minv;
            }
            out_ax[ti] = ax; out_ay[ti] = ay; out_az[ti] = az; out_phi[ti] = phi;
        }
    }

    // Per-particle 8-wide FP32 BH over a deferred dense subtree (sparse outer halo leaves only)
    void eval_gravity_subtree_single(std::uint32_t ki, std::uint32_t root_idx, float theta2_f, float soft_f,
                                     double& io_ax, double& io_ay, double& io_az, double& io_phi) const {
        const float fpix = g_px[ki], fpiy = g_py[ki], fpiz = g_pz[ki], feps2_i = g_eps2[ki];
        const std::uint32_t end_idx = nodes[root_idx].skip;

        alignas(32) float sx[128], sy[128], sz[128], sm[128], se2[128];
        std::uint32_t n_src = 0u;

        auto flush_src = [&]() {
            if (n_src == 0u) return;
            std::uint32_t i = 0u;
#if CAELOSPH_HAS_AVX2
            const __m256 vpix = _mm256_set1_ps(fpix), vpiy = _mm256_set1_ps(fpiy), vpiz = _mm256_set1_ps(fpiz);
            const __m256 veps2_i = _mm256_set1_ps(feps2_i);
            __m256 vax = _mm256_setzero_ps(), vay = _mm256_setzero_ps();
            __m256 vaz = _mm256_setzero_ps(), vphi = _mm256_setzero_ps();
            for (; i + 8u <= n_src; i += 8u) {
                const __m256 rx = _mm256_sub_ps(_mm256_load_ps(&sx[i]), vpix);
                const __m256 ry = _mm256_sub_ps(_mm256_load_ps(&sy[i]), vpiy);
                const __m256 rz = _mm256_sub_ps(_mm256_load_ps(&sz[i]), vpiz);
                const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_mul_ps(rz, rz)));
                const __m256 eps2 = _mm256_max_ps(veps2_i, _mm256_load_ps(&se2[i]));
                const __m256 inv = rsqrt_ps_nr1(_mm256_add_ps(r2, eps2));
                const __m256 minv = _mm256_mul_ps(_mm256_load_ps(&sm[i]), inv);
                const __m256 minv3 = _mm256_mul_ps(minv, _mm256_mul_ps(inv, inv));
                vax = _mm256_fmadd_ps(rx, minv3, vax);
                vay = _mm256_fmadd_ps(ry, minv3, vay);
                vaz = _mm256_fmadd_ps(rz, minv3, vaz);
                vphi = _mm256_sub_ps(vphi, minv);
            }
            io_ax += hsum_ps_to_pd(vax); io_ay += hsum_ps_to_pd(vay);
            io_az += hsum_ps_to_pd(vaz); io_phi += hsum_ps_to_pd(vphi);
#endif
            for (; i < n_src; ++i) {
                const double rx = sx[i] - fpix, ry = sy[i] - fpiy, rz = sz[i] - fpiz;
                const double eps2 = std::max(static_cast<double>(feps2_i), static_cast<double>(se2[i]));
                const double inv = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz + eps2);
                const double minv = static_cast<double>(sm[i]) * inv;
                const double minv3 = minv * inv * inv;
                io_ax += rx * minv3; io_ay += ry * minv3; io_az += rz * minv3; io_phi -= minv;
            }
            n_src = 0u;
        };

        std::uint32_t idx = root_idx;
        while (idx < end_idx) {
            const FlatNode& S = nodes[idx];
            if (S.mass <= 0.0f) { idx = S.skip; continue; }
            const float rx = S.com_x - fpix, ry = S.com_y - fpiy, rz = S.com_z - fpiz;
            const float r2 = rx * rx + ry * ry + rz * rz;
            const std::uint32_t se = S.end();
            if (!(ki >= S.begin && ki < se) && r2 > 1e-10f && S.side2 < theta2_f * r2) {
                const float eps = std::max(1e-4f, soft_f * S.max_h);
                sx[n_src] = S.com_x; sy[n_src] = S.com_y; sz[n_src] = S.com_z;
                sm[n_src] = S.mass;  se2[n_src] = eps * eps;
                if (++n_src == 128u) flush_src();
                idx = S.skip;
                continue;
            }
            if (S.is_leaf()) {
                for (std::uint32_t j = S.begin; j < se; ++j) {
                    if (j == ki) continue;
                    sx[n_src] = g_px[j]; sy[n_src] = g_py[j]; sz[n_src] = g_pz[j];
                    sm[n_src] = g_mass[j]; se2[n_src] = g_eps2[j];
                    if (++n_src == 128u) flush_src();
                }
            }
            ++idx;
        }
        flush_src();
    }

    // 2-Level Hierarchical Dual-Tree FMM Gravity for a 64-particle coarse cell C:
    //   Level 1 (Coarse cell C): walks full 64B-node tree ONCE -> accumulates far-field M2L shared by all 64 particles,
    //                            and records ONLY ~40 nearby subtrees!
    //   Level 2 (Child leaves T): each 8-particle leaf walks ONLY those ~40 nearby subtrees (8x fewer full tree walks!)
    //                            and runs 8-target-in-one-YMM-register AVX2 FP32 M2P + P2P!
    void eval_gravity_for_coarse_cell(std::uint32_t cell_idx, double theta2, double soft,
                                      double* out_ax, double* out_ay, double* out_az, double* out_phi) const {
        const FlatNode& C = nodes[cell_idx];
        const std::uint32_t cb = C.begin;
        const std::uint32_t ce = C.end();
        if (theta2 <= 0.0) {
            eval_gravity_exact_range(cb, ce, soft, out_ax, out_ay, out_az, out_phi);
            return;
        }

        const float theta2_f = static_cast<float>(theta2);
        const float m2l_theta2_f = 0.90f * theta2_f;
        const float soft_f = static_cast<float>(soft);
        const std::uint32_t num_nodes = static_cast<std::uint32_t>(nodes.size());

        // --- LEVEL 1: Single tree walk for entire 64-particle coarse cell C ---
        LocalExpansion L_C{};
        alignas(32) float cm2l_rx[256], cm2l_ry[256], cm2l_rz[256], cm2l_m[256], cm2l_e2[256];
        std::uint32_t n_cm2l = 0u, total_cm2l = 0u;

        std::uint32_t near_stk[256];
        std::uint32_t n_near = 0u;
        std::vector<std::uint32_t> near_ov;

        const float ccx = C.com_x, ccy = C.com_y, ccz = C.com_z;
        const float r_C = C.r_com, r_C2 = r_C * r_C;
        const float stop_r = 1.5f * r_C;

        if (C.is_leaf()) {
            near_stk[n_near++] = 0u; // tiny dataset: single leaf walks root directly
        } else {
            std::uint32_t idx = 0u;
            while (idx < num_nodes) {
                const FlatNode& S = nodes[idx];
                if (S.mass <= 0.0f) { idx = S.skip; continue; }
                const float dx = S.com_x - ccx, dy = S.com_y - ccy, dz = S.com_z - ccz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                const float rsum = S.r_com + r_C;
                if (d2 > 1e-8f && rsum * rsum < m2l_theta2_f * d2 && r_C2 < 0.14f * d2) {
                    const float eps = std::max(1e-4f, soft_f * std::max(C.max_h, S.max_h));
                    if (d2 > 4.0f * eps * eps) {
                        cm2l_rx[n_cm2l] = dx; cm2l_ry[n_cm2l] = dy; cm2l_rz[n_cm2l] = dz;
                        cm2l_m[n_cm2l]  = S.mass; cm2l_e2[n_cm2l] = eps * eps;
                        ++total_cm2l;
                        if (++n_cm2l == 256u) {
                            flush_m2l_batch_f32(L_C, cm2l_rx, cm2l_ry, cm2l_rz, cm2l_m, cm2l_e2, n_cm2l);
                            n_cm2l = 0u;
                        }
                        idx = S.skip;
                        continue;
                    }
                }
                // Stop descending once S is a leaf or comparable in size to C -> child leaves finish it!
                if (S.is_leaf() || S.r_com <= stop_r || (S.end() - S.begin) <= kCoarseCellSize) {
                    if (n_near < 256u) near_stk[n_near++] = idx;
                    else near_ov.push_back(idx);
                    idx = S.skip;
                    continue;
                }
                ++idx;
            }
            if (n_cm2l > 0u) {
                flush_m2l_batch_f32(L_C, cm2l_rx, cm2l_ry, cm2l_rz, cm2l_m, cm2l_e2, n_cm2l);
            }
        }
        const bool has_cm2l = (total_cm2l > 0u);

        // --- LEVEL 2: Evaluate each 8-particle leaf T inside coarse cell C against ONLY `near` subtrees ---
        const std::uint32_t cell_end_idx = C.skip;
        for (std::uint32_t lnode = cell_idx; lnode < cell_end_idx; ++lnode) {
            const FlatNode& T = nodes[lnode];
            if (!T.is_leaf()) continue;

            const std::uint32_t tb = T.begin;
            const std::uint32_t te = T.end();
            const std::uint32_t tcnt = te - tb;
            const std::uint32_t out_off = tb - cb;

            const float tcx = T.com_x, tcy = T.com_y, tcz = T.com_z;
            const float r_T = T.r_com, r_T2 = r_T * r_T;

            LocalExpansion L_T{};
            alignas(32) float m2l_rx[256], m2l_ry[256], m2l_rz[256], m2l_m[256], m2l_e2[256];
            std::uint32_t n_m2l = 0u, total_m2l = 0u;

            alignas(32) float m2p_x[256], m2p_y[256], m2p_z[256], m2p_m[256], m2p_e2[256];
            std::uint32_t n_m2p = 0u;
            std::vector<std::uint32_t> m2p_ov;

            std::uint32_t leaf_stk[256];
            std::uint32_t n_leaf = 0u;
            std::vector<std::uint32_t> leaf_ov;

            std::uint32_t ref_stk[64];
            std::uint32_t n_ref = 0u;
            std::vector<std::uint32_t> ref_ov;

            auto walk_near_subtree = [&](std::uint32_t root_s) {
                std::uint32_t idx = root_s;
                const std::uint32_t end_s = nodes[root_s].skip;
                while (idx < end_s) {
                    const FlatNode& S = nodes[idx];
                    if (S.mass <= 0.0f) { idx = S.skip; continue; }
                    const float dx = S.com_x - tcx, dy = S.com_y - tcy, dz = S.com_z - tcz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    const float rsum = S.r_com + r_T;
                    // Tier 1: Leaf-level M2L
                    if (d2 > 1e-8f && rsum * rsum < m2l_theta2_f * d2 && r_T2 < 0.14f * d2) {
                        const float eps = std::max(1e-4f, soft_f * std::max(T.max_h, S.max_h));
                        if (d2 > 4.0f * eps * eps) {
                            m2l_rx[n_m2l] = dx; m2l_ry[n_m2l] = dy; m2l_rz[n_m2l] = dz;
                            m2l_m[n_m2l]  = S.mass; m2l_e2[n_m2l] = eps * eps;
                            ++total_m2l;
                            if (++n_m2l == 256u) {
                                flush_m2l_batch_f32(L_T, m2l_rx, m2l_ry, m2l_rz, m2l_m, m2l_e2, n_m2l);
                                n_m2l = 0u;
                            }
                            idx = S.skip;
                            continue;
                        }
                    }
                    // Tier 2: M2P medium-range monopole
                    if (aabb_aabb_dist_sq_f(T, S) > 0.0f) {
                        const float d_com2 = aabb_point_dist_sq_f(T, S.com_x, S.com_y, S.com_z);
                        if (d_com2 > 1e-10f && S.side2 < theta2_f * d_com2) {
                            if (n_m2p < 256u) {
                                const float eps = std::max(1e-4f, soft_f * S.max_h);
                                m2p_x[n_m2p] = S.com_x; m2p_y[n_m2p] = S.com_y; m2p_z[n_m2p] = S.com_z;
                                m2p_m[n_m2p] = S.mass;  m2p_e2[n_m2p] = eps * eps;
                                ++n_m2p;
                            } else {
                                m2p_ov.push_back(idx);
                            }
                            idx = S.skip;
                            continue;
                        }
                    }
                    // Bloated sparse leaf guard
                    if (!S.is_leaf() && T.side2 > 9.0f * S.side2) {
                        if (n_ref < 64u) ref_stk[n_ref++] = idx;
                        else ref_ov.push_back(idx);
                        idx = S.skip;
                        continue;
                    }
                    if (S.is_leaf()) {
                        if (n_leaf < 256u) leaf_stk[n_leaf++] = idx;
                        else leaf_ov.push_back(idx);
                    }
                    ++idx;
                }
            };

            for (std::uint32_t ns = 0u; ns < n_near; ++ns) walk_near_subtree(near_stk[ns]);
            for (std::uint32_t ridx : near_ov) walk_near_subtree(ridx);
            if (n_m2l > 0u) {
                flush_m2l_batch_f32(L_T, m2l_rx, m2l_ry, m2l_rz, m2l_m, m2l_e2, n_m2l);
            }
            const bool has_m2l = (total_m2l > 0u);

            // L2P (Coarse L_C + Leaf L_T)
            for (std::uint32_t ti = 0u; ti < tcnt; ++ti) {
                const std::uint32_t ki = tb + ti;
                double ax = 0.0, ay = 0.0, az = 0.0, phi = 0.0;
                if (has_cm2l) {
                    eval_local_expansion_add(L_C,
                        static_cast<double>(g_px[ki]) - static_cast<double>(ccx),
                        static_cast<double>(g_py[ki]) - static_cast<double>(ccy),
                        static_cast<double>(g_pz[ki]) - static_cast<double>(ccz),
                        ax, ay, az, phi);
                }
                if (has_m2l) {
                    eval_local_expansion_add(L_T,
                        static_cast<double>(g_px[ki]) - static_cast<double>(tcx),
                        static_cast<double>(g_py[ki]) - static_cast<double>(tcy),
                        static_cast<double>(g_pz[ki]) - static_cast<double>(tcz),
                        ax, ay, az, phi);
                }
                out_ax[out_off + ti] = ax;
                out_ay[out_off + ti] = ay;
                out_az[out_off + ti] = az;
                out_phi[out_off + ti] = phi;
            }

            // M2P + P2P: ALL 8 targets in ONE __m256 register with precomputed eps^2 + 2-source unroll!
#if CAELOSPH_HAS_AVX2
            alignas(32) float tx_buf[8]{}, ty_buf[8]{}, tz_buf[8]{}, te2_buf[8]{};
            for (std::uint32_t ti = 0u; ti < tcnt; ++ti) {
                tx_buf[ti]  = g_px[tb + ti];
                ty_buf[ti]  = g_py[tb + ti];
                tz_buf[ti]  = g_pz[tb + ti];
                te2_buf[ti] = g_eps2[tb + ti];
            }
            const __m256 tpx  = _mm256_load_ps(tx_buf);
            const __m256 tpy  = _mm256_load_ps(ty_buf);
            const __m256 tpz  = _mm256_load_ps(tz_buf);
            const __m256 te2  = _mm256_load_ps(te2_buf);
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            const __m256 v1p5  = _mm256_set1_ps(1.5f);

            __m256 vax = _mm256_setzero_ps(), vay = _mm256_setzero_ps();
            __m256 vaz = _mm256_setzero_ps(), vphi = _mm256_setzero_ps();

            auto add_source_8t = [&](float sx, float sy, float sz, float sm, float se2) {
                const __m256 rx = _mm256_sub_ps(_mm256_set1_ps(sx), tpx);
                const __m256 ry = _mm256_sub_ps(_mm256_set1_ps(sy), tpy);
                const __m256 rz = _mm256_sub_ps(_mm256_set1_ps(sz), tpz);
                const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_mul_ps(rz, rz)));
                const __m256 r2e = _mm256_add_ps(r2, _mm256_max_ps(te2, _mm256_set1_ps(se2)));
                const __m256 y = _mm256_rsqrt_ps(r2e);
                const __m256 inv = _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(vhalf, r2e), _mm256_mul_ps(y, y), v1p5));
                const __m256 minv = _mm256_mul_ps(_mm256_set1_ps(sm), inv);
                const __m256 minv3 = _mm256_mul_ps(minv, _mm256_mul_ps(inv, inv));
                vax  = _mm256_fmadd_ps(rx, minv3, vax);
                vay  = _mm256_fmadd_ps(ry, minv3, vay);
                vaz  = _mm256_fmadd_ps(rz, minv3, vaz);
                vphi = _mm256_sub_ps(vphi, minv);
            };

            for (std::uint32_t m = 0u; m < n_m2p; ++m) add_source_8t(m2p_x[m], m2p_y[m], m2p_z[m], m2p_m[m], m2p_e2[m]);
            for (std::uint32_t midx : m2p_ov) {
                const FlatNode& S = nodes[midx];
                const float eps = std::max(1e-4f, soft_f * S.max_h);
                add_source_8t(S.com_x, S.com_y, S.com_z, S.mass, eps * eps);
            }

            const __m256 vlane_id = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
            auto process_direct_leaf = [&](std::uint32_t lidx) {
                const FlatNode& S = nodes[lidx];
                const std::uint32_t sb = S.begin, se = S.end();
                if (sb != tb) {
                    for (std::uint32_t j = sb; j < se; ++j) {
                        add_source_8t(g_px[j], g_py[j], g_pz[j], g_mass[j], g_eps2[j]);
                    }
                } else {
                    for (std::uint32_t j = sb; j < se; ++j) {
                        const __m256 not_self = _mm256_cmp_ps(vlane_id, _mm256_set1_ps(static_cast<float>(j - sb)), _CMP_NEQ_OQ);
                        const __m256 rx = _mm256_sub_ps(_mm256_set1_ps(g_px[j]), tpx);
                        const __m256 ry = _mm256_sub_ps(_mm256_set1_ps(g_py[j]), tpy);
                        const __m256 rz = _mm256_sub_ps(_mm256_set1_ps(g_pz[j]), tpz);
                        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_mul_ps(rz, rz)));
                        const __m256 r2e = _mm256_add_ps(r2, _mm256_max_ps(te2, _mm256_set1_ps(g_eps2[j])));
                        const __m256 y = _mm256_rsqrt_ps(r2e);
                        const __m256 inv = _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(vhalf, r2e), _mm256_mul_ps(y, y), v1p5));
                        const __m256 sm_masked = _mm256_and_ps(not_self, _mm256_set1_ps(g_mass[j]));
                        const __m256 minv = _mm256_mul_ps(sm_masked, inv);
                        const __m256 minv3 = _mm256_mul_ps(minv, _mm256_mul_ps(inv, inv));
                        vax  = _mm256_fmadd_ps(rx, minv3, vax);
                        vay  = _mm256_fmadd_ps(ry, minv3, vay);
                        vaz  = _mm256_fmadd_ps(rz, minv3, vaz);
                        vphi = _mm256_sub_ps(vphi, minv);
                    }
                }
            };
            for (std::uint32_t l = 0u; l < n_leaf; ++l) process_direct_leaf(leaf_stk[l]);
            for (std::uint32_t lidx : leaf_ov) process_direct_leaf(lidx);

            alignas(32) float ax_f[8], ay_f[8], az_f[8], phi_f[8];
            _mm256_store_ps(ax_f, vax); _mm256_store_ps(ay_f, vay);
            _mm256_store_ps(az_f, vaz); _mm256_store_ps(phi_f, vphi);
            for (std::uint32_t ti = 0u; ti < tcnt; ++ti) {
                out_ax[out_off + ti]  += static_cast<double>(ax_f[ti]);
                out_ay[out_off + ti]  += static_cast<double>(ay_f[ti]);
                out_az[out_off + ti]  += static_cast<double>(az_f[ti]);
                out_phi[out_off + ti] += static_cast<double>(phi_f[ti]);
            }
#else
            for (std::uint32_t ti = 0u; ti < tcnt; ++ti) {
                const std::uint32_t ki = tb + ti;
                const double pix = px[ki], piy = py[ki], piz = pz[ki], eps2_i = g_eps2[ki];
                auto add_s = [&](double sx, double sy, double sz, double sm, double se2) {
                    const double rx = sx - pix, ry = sy - piy, rz = sz - piz;
                    const double inv = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz + std::max(eps2_i, se2));
                    const double minv = sm * inv;
                    const double minv3 = minv * inv * inv;
                    out_ax[out_off + ti] += rx * minv3; out_ay[out_off + ti] += ry * minv3;
                    out_az[out_off + ti] += rz * minv3; out_phi[out_off + ti] -= minv;
                };
                for (std::uint32_t m = 0u; m < n_m2p; ++m) add_s(m2p_x[m] + grav_ox, m2p_y[m] + grav_oy, m2p_z[m] + grav_oz, m2p_m[m], m2p_e2[m]);
                for (std::uint32_t midx : m2p_ov) {
                    const FlatNode& S = nodes[midx];
                    const double eps = std::max(1e-4, soft * S.max_h);
                    add_s(S.com_x + grav_ox, S.com_y + grav_oy, S.com_z + grav_oz, S.mass, eps * eps);
                }
                auto do_leaf = [&](std::uint32_t lidx) {
                    const FlatNode& S = nodes[lidx];
                    for (std::uint32_t j = S.begin; j < S.end(); ++j) {
                        if (j != ki) add_s(px[j], py[j], pz[j], mass[j], g_eps2[j]);
                    }
                };
                for (std::uint32_t l = 0u; l < n_leaf; ++l) do_leaf(leaf_stk[l]);
                for (std::uint32_t lidx : leaf_ov) do_leaf(lidx);
            }
#endif
            if (n_ref > 0u || !ref_ov.empty()) {
                for (std::uint32_t ti = 0u; ti < tcnt; ++ti) {
                    const std::uint32_t ki = tb + ti;
                    for (std::uint32_t r = 0u; r < n_ref; ++r) {
                        eval_gravity_subtree_single(ki, ref_stk[r], theta2_f, soft_f,
                            out_ax[out_off + ti], out_ay[out_off + ti], out_az[out_off + ti], out_phi[out_off + ti]);
                    }
                    for (std::uint32_t ridx : ref_ov) {
                        eval_gravity_subtree_single(ki, ridx, theta2_f, soft_f,
                            out_ax[out_off + ti], out_ay[out_off + ti], out_az[out_off + ti], out_phi[out_off + ti]);
                    }
                }
            }
        }
    }

    // Collect overlapping 16-particle SPH neighbor blocks ONCE for an entire 64-particle coarse cell C!
    // Stopping at <= 16-particle nodes halves candidate block count & AABB checks while staying 100% contiguous!
    void collect_neighbor_leaves(const FlatNode& C, bool symmetric, float r_cell,
                                 std::uint32_t* out_stack, std::uint32_t cap,
                                 std::uint32_t& out_cnt, std::vector<std::uint32_t>& overflow) const {
        const std::uint32_t num_nodes = static_cast<std::uint32_t>(nodes.size());
        const float r_cell2 = r_cell * r_cell;
        out_cnt = 0u;
        overflow.clear();

        std::uint32_t idx = 0u;
        while (idx < num_nodes) {
            const FlatNode& S = nodes[idx];
            const float cut2 = symmetric
                ? (4.0f * std::max(C.max_h, S.max_h) * std::max(C.max_h, S.max_h))
                : r_cell2;
            if (aabb_aabb_dist_sq_f(C, S) > cut2) {
                idx = S.skip;
                continue;
            }
            if (S.is_leaf() || (S.end() - S.begin) <= 16u) {
                if (out_cnt < cap) out_stack[out_cnt++] = idx;
                else overflow.push_back(idx);
                idx = S.skip;
                continue;
            }
            ++idx;
        }
    }

    // Direct in-place 4-wide AVX2 FP64 SPH density/div/curl with native hardware vsqrtpd!
    void eval_density_from_leaves(std::uint32_t ki, double hi,
                                  const std::uint32_t* ngb_stack, std::uint32_t n_ngb,
                                  const std::vector<std::uint32_t>& ngb_overflow,
                                  double& out_rho, double& out_div, Vec3& out_curl, unsigned& out_count) const {
        const double pix = px[ki], piy = py[ki], piz = pz[ki];
        const float fpix = g_px[ki], fpiy = g_py[ki], fpiz = g_pz[ki];
        const double vix = vx[ki], viy = vy[ki], viz = vz[ki];
        double inv_hi, sig_hi, grad_ci;
        precompute_kernel_coeffs(hi, inv_hi, sig_hi, grad_ci);
        const double cut2 = 4.0 * hi * hi;
        const float cut2_f = static_cast<float>(cut2 * 1.0004);

        double rho_sum = mass[ki] * sig_hi;
        double div_sum = 0.0;
        double cx = 0.0, cy = 0.0, cz = 0.0;
        unsigned cnt = 1u;

#if CAELOSPH_HAS_AVX2
        const __m256d vpix = _mm256_set1_pd(pix), vpiy = _mm256_set1_pd(piy), vpiz = _mm256_set1_pd(piz);
        const __m256d vvix = _mm256_set1_pd(vix), vviy = _mm256_set1_pd(viy), vviz = _mm256_set1_pd(viz);
        const __m256d vcut2 = _mm256_set1_pd(cut2);
        const __m256d vinv_h = _mm256_set1_pd(inv_hi);
        const __m256d vsig_h = _mm256_set1_pd(sig_hi);
        const __m256d vgrad_c = _mm256_set1_pd(grad_ci);
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vone = _mm256_set1_pd(1.0);
        const __m256d vhalf = _mm256_set1_pd(0.5);
        const __m256d vtwo = _mm256_set1_pd(2.0);
        const __m256d vki = _mm256_set1_pd(static_cast<double>(ki));
        const __m256d vstep0123 = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);

        __m256d vrho = _mm256_setzero_pd(), vdiv = _mm256_setzero_pd();
        __m256d vcx = _mm256_setzero_pd(), vcy = _mm256_setzero_pd(), vcz = _mm256_setzero_pd();
#endif

        auto scan_leaf = [&](std::uint32_t lidx) {
            const FlatNode& S = nodes[lidx];
            if (aabb_point_dist_sq_f(S, fpix, fpiy, fpiz) > cut2_f) return;
            std::uint32_t k = S.begin;
            const std::uint32_t e = S.end();
#if CAELOSPH_HAS_AVX2
            for (; k + 4u <= e; k += 4u) {
                const __m256d rx = _mm256_sub_pd(vpix, _mm256_loadu_pd(&px[k]));
                const __m256d ry = _mm256_sub_pd(vpiy, _mm256_loadu_pd(&py[k]));
                const __m256d rz = _mm256_sub_pd(vpiz, _mm256_loadu_pd(&pz[k]));
                const __m256d r2 = _mm256_fmadd_pd(rx, rx, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rz, rz)));
                const __m256d in_r = _mm256_cmp_pd(r2, vcut2, _CMP_LT_OQ);
                if (_mm256_movemask_pd(in_r) == 0) continue;

                const __m256d vk = _mm256_add_pd(_mm256_set1_pd(static_cast<double>(k)), vstep0123);
                const __m256d valid = _mm256_and_pd(
                    _mm256_and_pd(in_r, _mm256_cmp_pd(vk, vki, _CMP_NEQ_OQ)),
                    _mm256_loadu_pd(&hydro_mask[k]));
                const int mask = _mm256_movemask_pd(valid);
                if (mask == 0) continue;
                cnt += static_cast<unsigned>(std::popcount(static_cast<unsigned>(mask)));

                const __m256d r = _mm256_sqrt_pd(r2);
                const __m256d q = _mm256_mul_pd(r, vinv_h);
                const __m256d t = _mm256_max_pd(vzero, _mm256_fnmadd_pd(vhalf, q, vone));
                const __m256d t2 = _mm256_mul_pd(t, t);
                const __m256d t3 = _mm256_mul_pd(t2, t);
                const __m256d t4 = _mm256_mul_pd(t2, t2);
                const __m256d mj = _mm256_and_pd(valid, _mm256_loadu_pd(&mass[k]));

                const __m256d w = _mm256_mul_pd(_mm256_mul_pd(vsig_h, t4), _mm256_fmadd_pd(vtwo, q, vone));
                vrho = _mm256_fmadd_pd(mj, w, vrho);

                const __m256d mgw = _mm256_mul_pd(mj, _mm256_mul_pd(vgrad_c, t3));
                const __m256d dvx = _mm256_sub_pd(_mm256_loadu_pd(&vx[k]), vvix);
                const __m256d dvy = _mm256_sub_pd(_mm256_loadu_pd(&vy[k]), vviy);
                const __m256d dvz = _mm256_sub_pd(_mm256_loadu_pd(&vz[k]), vviz);

                const __m256d dot = _mm256_fmadd_pd(dvx, rx, _mm256_fmadd_pd(dvy, ry, _mm256_mul_pd(dvz, rz)));
                vdiv = _mm256_fmadd_pd(mgw, dot, vdiv);
                vcx = _mm256_fmadd_pd(mgw, _mm256_fmsub_pd(dvy, rz, _mm256_mul_pd(dvz, ry)), vcx);
                vcy = _mm256_fmadd_pd(mgw, _mm256_fmsub_pd(dvz, rx, _mm256_mul_pd(dvx, rz)), vcy);
                vcz = _mm256_fmadd_pd(mgw, _mm256_fmsub_pd(dvx, ry, _mm256_mul_pd(dvy, rx)), vcz);
            }
#endif
            for (; k < e; ++k) {
                if (k == ki || !hydro[k]) continue;
                const double rx = pix - px[k], ry = piy - py[k], rz = piz - pz[k];
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < cut2) {
                    const double r = std::sqrt(r2);
                    const double mj = mass[k];
                    rho_sum += mj * wendland_w_fast(r, inv_hi, sig_hi);
                    ++cnt;
                    const double mgw = mj * wendland_grad_over_r_fast(r, inv_hi, grad_ci);
                    const double dvx = vx[k] - vix, dvy = vy[k] - viy, dvz = vz[k] - viz;
                    div_sum += mgw * (dvx * rx + dvy * ry + dvz * rz);
                    cx += mgw * (dvy * rz - dvz * ry);
                    cy += mgw * (dvz * rx - dvx * rz);
                    cz += mgw * (dvx * ry - dvy * rx);
                }
            }
        };

        for (std::uint32_t l = 0u; l < n_ngb; ++l) scan_leaf(ngb_stack[l]);
        for (std::uint32_t lidx : ngb_overflow) scan_leaf(lidx);

#if CAELOSPH_HAS_AVX2
        rho_sum += hsum_pd(vrho);
        div_sum += hsum_pd(vdiv);
        cx += hsum_pd(vcx); cy += hsum_pd(vcy); cz += hsum_pd(vcz);
#endif
        out_rho = rho_sum;
        out_div = div_sum;
        out_curl = {cx, cy, cz};
        out_count = cnt;
    }

    void eval_density_tree_fallback(std::uint32_t ki, double hi,
                                    double& out_rho, double& out_div, Vec3& out_curl, unsigned& out_count) const {
        const std::uint32_t num_nodes = static_cast<std::uint32_t>(nodes.size());
        const float fpix = g_px[ki], fpiy = g_py[ki], fpiz = g_pz[ki];
        const float cut2_f = static_cast<float>(4.0 * hi * hi * 1.0004);
        std::uint32_t stk[128];
        std::vector<std::uint32_t> ov;
        std::uint32_t cnt = 0u;
        std::uint32_t idx = 0u;
        while (idx < num_nodes) {
            const FlatNode& S = nodes[idx];
            if (aabb_point_dist_sq_f(S, fpix, fpiy, fpiz) > cut2_f) { idx = S.skip; continue; }
            if (S.is_leaf() || (S.end() - S.begin) <= 16u) {
                if (cnt < 128u) stk[cnt++] = idx;
                else ov.push_back(idx);
                idx = S.skip;
                continue;
            }
            ++idx;
        }
        eval_density_from_leaves(ki, hi, stk, cnt, ov, out_rho, out_div, out_curl, out_count);
    }

    // Direct in-place 4-wide AVX2 FP64 symmetric SPH forces with native hardware vsqrtpd/vdivpd!
    template <bool kConduction>
    void eval_sph_forces_impl(std::uint32_t ki, const CpuSphOptions& opts,
                              const std::uint32_t* ngb_stack, std::uint32_t n_ngb,
                              const std::vector<std::uint32_t>& ngb_overflow,
                              Vec3& io_a, double& out_dudt) const {
        const double pix = px[ki], piy = py[ki], piz = pz[ki];
        const float fpix = g_px[ki], fpiy = g_py[ki], fpiz = g_pz[ki];
        const float fhi = static_cast<float>(h[ki]);
        const double vix = vx[ki], viy = vy[ki], viz = vz[ki];
        const double hi = h[ki], inv_hi = inv_h[ki], grad_ci = grad_c[ki];
        const double rho_i = rho[ki], pr_i = pr_over_rho2[ki];
        const double pres_i = pressure[ki], cs_i = cs[ki], bal_i = balsara[ki], u_i = internal_u[ki];

        double ax = io_a.x, ay = io_a.y, az = io_a.z, dudt = 0.0;

#if CAELOSPH_HAS_AVX2
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vone = _mm256_set1_pd(1.0);
        const __m256d vhalf = _mm256_set1_pd(0.5);
        const __m256d vtwo = _mm256_set1_pd(2.0);
        const __m256d v001 = _mm256_set1_pd(0.01);
        const __m256d vmin_r2 = _mm256_set1_pd(1e-12);
        const __m256d vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));

        const __m256d vpix = _mm256_set1_pd(pix), vpiy = _mm256_set1_pd(piy), vpiz = _mm256_set1_pd(piz);
        const __m256d vvix = _mm256_set1_pd(vix), vviy = _mm256_set1_pd(viy), vviz = _mm256_set1_pd(viz);
        const __m256d vhi = _mm256_set1_pd(hi), vinv_hi = _mm256_set1_pd(inv_hi), vgrad_ci = _mm256_set1_pd(grad_ci);
        const __m256d vrho_i = _mm256_set1_pd(rho_i), vpr_i = _mm256_set1_pd(pr_i);
        const __m256d vpres_i = _mm256_set1_pd(pres_i), vcs_i = _mm256_set1_pd(cs_i);
        const __m256d vbal_i = _mm256_set1_pd(bal_i), vu_i = _mm256_set1_pd(u_i);
        const __m256d vneg_alpha = _mm256_set1_pd(-opts.alpha_visc);
        const __m256d vbeta = _mm256_set1_pd(opts.beta_visc);

        __m256d vax = _mm256_setzero_pd(), vay = _mm256_setzero_pd(), vaz = _mm256_setzero_pd();
        __m256d vdudt = _mm256_setzero_pd();
#endif

        auto scan_leaf = [&](std::uint32_t lidx) {
            const FlatNode& S = nodes[lidx];
            const float cut_f = 2.0005f * std::max(fhi, S.max_h);
            if (aabb_point_dist_sq_f(S, fpix, fpiy, fpiz) > cut_f * cut_f) return;
            std::uint32_t k = S.begin;
            const std::uint32_t e = S.end();
#if CAELOSPH_HAS_AVX2
            for (; k + 4u <= e; k += 4u) {
                const __m256d rx = _mm256_sub_pd(vpix, _mm256_loadu_pd(&px[k]));
                const __m256d ry = _mm256_sub_pd(vpiy, _mm256_loadu_pd(&py[k]));
                const __m256d rz = _mm256_sub_pd(vpiz, _mm256_loadu_pd(&pz[k]));
                const __m256d r2 = _mm256_fmadd_pd(rx, rx, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rz, rz)));
                const __m256d hj = _mm256_loadu_pd(&h[k]);
                const __m256d vcut = _mm256_mul_pd(vtwo, _mm256_max_pd(vhi, hj));
                const __m256d vcut2 = _mm256_mul_pd(vcut, vcut);
                const __m256d valid = _mm256_and_pd(
                    _mm256_and_pd(_mm256_cmp_pd(r2, vmin_r2, _CMP_GT_OQ), _mm256_cmp_pd(r2, vcut2, _CMP_LT_OQ)),
                    _mm256_loadu_pd(&hydro_mask[k]));
                if (_mm256_movemask_pd(valid) == 0) continue;

                const __m256d dist = _mm256_sqrt_pd(r2);
                const __m256d half_d = _mm256_mul_pd(vhalf, dist);
                const __m256d ti = _mm256_max_pd(vzero, _mm256_fnmadd_pd(half_d, vinv_hi, vone));
                const __m256d tj = _mm256_max_pd(vzero, _mm256_fnmadd_pd(half_d, _mm256_loadu_pd(&inv_h[k]), vone));
                const __m256d gwi = _mm256_mul_pd(vgrad_ci, _mm256_mul_pd(_mm256_mul_pd(ti, ti), ti));
                const __m256d gwj = _mm256_mul_pd(_mm256_loadu_pd(&grad_c[k]), _mm256_mul_pd(_mm256_mul_pd(tj, tj), tj));
                const __m256d gw = _mm256_mul_pd(vhalf, _mm256_add_pd(gwi, gwj));

                const __m256d gx = _mm256_mul_pd(rx, gw);
                const __m256d gy = _mm256_mul_pd(ry, gw);
                const __m256d gz = _mm256_mul_pd(rz, gw);

                const __m256d dvx = _mm256_sub_pd(vvix, _mm256_loadu_pd(&vx[k]));
                const __m256d dvy = _mm256_sub_pd(vviy, _mm256_loadu_pd(&vy[k]));
                const __m256d dvz = _mm256_sub_pd(vviz, _mm256_loadu_pd(&vz[k]));
                const __m256d vr = _mm256_fmadd_pd(dvx, rx, _mm256_fmadd_pd(dvy, ry, _mm256_mul_pd(dvz, rz)));

                const __m256d neg_vr = _mm256_and_pd(valid, _mm256_cmp_pd(vr, vzero, _CMP_LT_OQ));
                const bool need_visc = (_mm256_movemask_pd(neg_vr) != 0);

                __m256d inv_rho_bar = vzero;
                if (need_visc || kConduction) {
                    const __m256d rho_bar = _mm256_mul_pd(vhalf, _mm256_add_pd(vrho_i, _mm256_loadu_pd(&rho[k])));
                    inv_rho_bar = _mm256_div_pd(vone, rho_bar);
                }

                __m256d visc = vzero;
                if (need_visc) {
                    const __m256d hbar = _mm256_mul_pd(vhalf, _mm256_add_pd(vhi, hj));
                    const __m256d csbar = _mm256_mul_pd(vhalf, _mm256_add_pd(vcs_i, _mm256_loadu_pd(&cs[k])));
                    const __m256d mu = _mm256_div_pd(_mm256_mul_pd(hbar, vr), _mm256_fmadd_pd(v001, _mm256_mul_pd(hbar, hbar), r2));
                    const __m256d bal_bar = _mm256_mul_pd(vhalf, _mm256_add_pd(vbal_i, _mm256_loadu_pd(&balsara[k])));
                    const __m256d visc_raw = _mm256_mul_pd(_mm256_mul_pd(bal_bar,
                        _mm256_fmadd_pd(_mm256_mul_pd(vneg_alpha, csbar), mu, _mm256_mul_pd(vbeta, _mm256_mul_pd(mu, mu)))), inv_rho_bar);
                    visc = _mm256_and_pd(neg_vr, visc_raw);
                }

                const __m256d mj = _mm256_and_pd(valid, _mm256_loadu_pd(&mass[k]));
                const __m256d factor = _mm256_add_pd(_mm256_add_pd(vpr_i, _mm256_loadu_pd(&pr_over_rho2[k])), visc);
                const __m256d mf = _mm256_mul_pd(mj, factor);

                vax = _mm256_fnmadd_pd(gx, mf, vax);
                vay = _mm256_fnmadd_pd(gy, mf, vay);
                vaz = _mm256_fnmadd_pd(gz, mf, vaz);
                const __m256d dvg = _mm256_fmadd_pd(dvx, gx, _mm256_fmadd_pd(dvy, gy, _mm256_mul_pd(dvz, gz)));
                vdudt = _mm256_fmadd_pd(_mm256_mul_pd(vhalf, mf), dvg, vdudt);

                if constexpr (kConduction) {
                    const __m256d dp = _mm256_and_pd(vabs_mask, _mm256_sub_pd(vpres_i, _mm256_loadu_pd(&pressure[k])));
                    const __m256d signal = _mm256_sqrt_pd(_mm256_mul_pd(dp, inv_rho_bar));
                    const __m256d du = _mm256_sub_pd(vu_i, _mm256_loadu_pd(&internal_u[k]));
                    const __m256d cond = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(mj, v001), _mm256_mul_pd(signal, du)),
                                                       _mm256_mul_pd(inv_rho_bar, _mm256_mul_pd(gw, dist)));
                    vdudt = _mm256_add_pd(vdudt, cond);
                }
            }
#endif
            for (; k < e; ++k) {
                if (k == ki || !hydro[k]) continue;
                const double rx = pix - px[k], ry = piy - py[k], rz = piz - pz[k];
                const double r2 = rx * rx + ry * ry + rz * rz;
                const double cut_ij = 2.0 * std::max(hi, h[k]);
                if (r2 > 1e-12 && r2 < cut_ij * cut_ij) {
                    const double dist = std::sqrt(r2);
                    const double gw = 0.5 * (wendland_grad_over_r_fast(dist, inv_hi, grad_ci) +
                                             wendland_grad_over_r_fast(dist, inv_h[k], grad_c[k]));
                    const double gx = rx * gw, gy = ry * gw, gz = rz * gw;
                    const double dvx = vix - vx[k], dvy = viy - vy[k], dvz = viz - vz[k];
                    const double rho_bar = 0.5 * (rho_i + rho[k]);
                    double visc = 0.0;
                    const double vr = dvx * rx + dvy * ry + dvz * rz;
                    if (vr < 0.0) {
                        const double hbar = 0.5 * (hi + h[k]);
                        const double csbar = 0.5 * (cs_i + cs[k]);
                        const double mu = hbar * vr / (r2 + 0.01 * hbar * hbar);
                        visc = 0.5 * (bal_i + balsara[k]) * (-opts.alpha_visc * csbar * mu + opts.beta_visc * mu * mu) / rho_bar;
                    }
                    const double mf = mass[k] * (pr_i + pr_over_rho2[k] + visc);
                    ax -= gx * mf; ay -= gy * mf; az -= gz * mf;
                    dudt += 0.5 * mf * (dvx * gx + dvy * gy + dvz * gz);
                    if constexpr (kConduction) {
                        const double signal = std::sqrt(std::abs(pres_i - pressure[k]) / rho_bar);
                        dudt += mass[k] * 0.01 * signal * (u_i - internal_u[k]) / rho_bar * gw * dist;
                    }
                }
            }
        };

        for (std::uint32_t l = 0u; l < n_ngb; ++l) scan_leaf(ngb_stack[l]);
        for (std::uint32_t lidx : ngb_overflow) scan_leaf(lidx);

#if CAELOSPH_HAS_AVX2
        ax += hsum_pd(vax); ay += hsum_pd(vay); az += hsum_pd(vaz);
        dudt += hsum_pd(vdudt);
#endif
        io_a = {ax, ay, az};
        out_dudt = dudt;
    }

    void eval_sph_forces_from_leaves(std::uint32_t ki, const CpuSphOptions& opts,
                                     const std::uint32_t* ngb_stack, std::uint32_t n_ngb,
                                     const std::vector<std::uint32_t>& ngb_overflow,
                                     Vec3& io_a, double& out_dudt) const {
        if (opts.conduction) eval_sph_forces_impl<true>(ki, opts, ngb_stack, n_ngb, ngb_overflow, io_a, out_dudt);
        else                 eval_sph_forces_impl<false>(ki, opts, ngb_stack, n_ngb, ngb_overflow, io_a, out_dudt);
    }
};

CpuSphOptions CpuSphOptions::from_scene(const SceneSetup& scene) {
    CpuSphOptions o;
    o.theta = scene.bh_theta;
    o.softening_scale = scene.softening_scale;
    o.cfl = scene.cfl_factor;
    o.alpha_visc = scene.alpha_visc;
    o.beta_visc = scene.beta_visc;
    o.sph = scene.enable_sph;
    return o;
}

CpuSphSolver::~CpuSphSolver() = default;
CpuSphSolver::CpuSphSolver(CpuSphSolver&&) noexcept = default;
CpuSphSolver& CpuSphSolver::operator=(CpuSphSolver&&) noexcept = default;

CpuSphSolver::CpuSphSolver(const ParticleCloud& c, CpuSphOptions o)
    : visual_(c.visual), units_(c.units), opts_(o),
      suggested_camera_distance_(c.suggested_camera_distance),
      impl_(std::make_unique<Impl>()) {
    if (!c.count() || c.vel_h.size() != c.count() || c.thermo.size() != c.count() ||
        c.mat_flags.size() != c.count() || c.visual.size() != c.count()) {
        throw std::invalid_argument("Invalid CPU particle cloud");
    }
    if (!std::isfinite(o.theta) || o.theta < 0 || !std::isfinite(o.cfl) || o.cfl <= 0 ||
        !std::isfinite(o.softening_scale) || o.softening_scale < 0 ||
        !std::isfinite(o.alpha_visc) || o.alpha_visc < 0 || !std::isfinite(o.beta_visc) || o.beta_visc < 0) {
        throw std::invalid_argument("Invalid CPU options");
    }
    if (!(units_.length_m > 0 && units_.mass_kg > 0 && units_.time_s > 0 && units_.velocity_m_s > 0 &&
          units_.density_kg_m3 > 0 && units_.energy_j_kg > 0 && units_.pressure_pa > 0)) {
        throw std::invalid_argument("Invalid unit scale");
    }
    impl_->pool.resize(opts_.threads);

    double min_h = std::numeric_limits<double>::infinity(), max_h = 0.0;
    particles_.reserve(c.count());
    for (std::size_t i = 0; i < c.count(); ++i) {
        const auto a = c.pos_mass[i];
        const auto b = c.vel_h[i];
        const auto t = c.thermo[i];
        CpuSphParticle p{};
        p.position = {a.x, a.y, a.z};
        p.velocity = {b.vx, b.vy, b.vz};
        p.mass = a.mass;
        p.h = b.h;
        p.density = t.density;
        p.internal_energy = t.internal_energy;
        p.temperature = t.temperature;
        p.pressure = t.pressure;
        p.metadata = c.mat_flags[i];
        if (!finite_vec3(p.position) || !finite_vec3(p.velocity) || !(p.mass > 0) || !std::isfinite(p.mass) ||
            !(p.h > 0) || !std::isfinite(p.h) || !std::isfinite(p.internal_energy) || p.internal_energy < 0) {
            throw std::invalid_argument("Invalid CPU particle state");
        }
        min_h = std::min(min_h, p.h);
        max_h = std::max(max_h, p.h);
        particles_.push_back(p);
    }
    h_min_ = std::max(1e-3, min_h * 0.35);
    h_max_ = std::max(h_min_ * 4.0, max_h * 4.0);
    forces(true);
    update_dt();
}

void CpuSphSolver::update_eos(CpuSphParticle& p) {
    const auto mat = static_cast<MaterialId>(p.metadata.material_id);
    const double rho_floor = (mat == MaterialId::IdealGas) ? 1e-10 : 1e-4;
    const auto eos = evaluate_eos_si(mat,
        std::max(rho_floor, p.density * units_.density_kg_m3), p.internal_energy * units_.energy_j_kg);
    p.pressure = eos.pressure / units_.pressure_pa;
    p.temperature = std::max(50.0, eos.temperature);
    p.sound_speed = eos.sound_speed / units_.velocity_m_s;
}

void CpuSphSolver::forces(bool adjust_h) {
    const std::size_t n = particles_.size();
    impl_->pool.resize(opts_.threads);

    // 1) Compact-key parallel deterministic 64B-node skip-tree build
    impl_->build_tree_parallel(particles_);

    // 2) Parallel scatter-pack into contiguous tree-ordered SoA + centered FP32 mirror
    const double ox = impl_->grav_ox, oy = impl_->grav_oy, oz = impl_->grav_oz;
    const float soft_f = static_cast<float>(opts_.softening_scale);
    const double kHydroOnes = all_ones_double();
    impl_->pool.parallel_ranges(n, 512, [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) {
            const std::uint32_t orig = impl_->keys[k].idx;
            impl_->order[k] = orig;
            const auto& p = particles_[orig];
            const double x = impl_->keys[k].x, y = impl_->keys[k].y, z = impl_->keys[k].z;
            impl_->px[k] = x;
            impl_->py[k] = y;
            impl_->pz[k] = z;
            impl_->vx[k] = p.velocity.x;
            impl_->vy[k] = p.velocity.y;
            impl_->vz[k] = p.velocity.z;
            impl_->mass[k] = p.mass;
            const bool hy = is_hydro(p);
            const double hk = (opts_.sph && opts_.adaptive_h && hy)
                ? std::clamp(p.h, h_min_, h_max_) : p.h;
            impl_->h[k] = hk;
            impl_->hydro[k] = hy ? 1u : 0u;
            impl_->hydro_mask[k] = hy ? kHydroOnes : 0.0;
            impl_->g_px[k] = static_cast<float>(x - ox);
            impl_->g_py[k] = static_cast<float>(y - oy);
            impl_->g_pz[k] = static_cast<float>(z - oz);
            impl_->g_mass[k] = static_cast<float>(p.mass);
            const float eps = std::max(1e-4f, soft_f * static_cast<float>(hk));
            impl_->g_eps2[k] = eps * eps;
        }
    });

    const std::size_t n_cells = impl_->coarse_cells.size();

    // 3) 2-Level Coarse-Cell SPH density, adaptive h, EOS, and Balsara switch (8x fewer tree walks!)
    if (opts_.sph) {
        impl_->pool.parallel_tasks(n_cells, 1, [&](std::size_t ci) {
            const std::uint32_t cidx = impl_->coarse_cells[ci];
            const FlatNode& C = impl_->nodes[cidx];
            std::uint32_t c_ngb[256];
            std::vector<std::uint32_t> c_ov;
            std::uint32_t n_cngb = 0u;
            impl_->collect_neighbor_leaves(C, false, 2.0f * C.max_h, c_ngb, 256u, n_cngb, c_ov);

            const std::uint32_t c_end_idx = C.skip;
            for (std::uint32_t lnode = cidx; lnode < c_end_idx; ++lnode) {
                const FlatNode& T = impl_->nodes[lnode];
                if (!T.is_leaf()) continue;

                // Filter coarse cell's neighbor list down to leaves overlapping child leaf T
                std::uint32_t t_ngb[192];
                std::vector<std::uint32_t> t_ov;
                std::uint32_t n_tngb = 0u;
                const float r_t2 = 4.0f * T.max_h * T.max_h;
                auto filter_leaf = [&](std::uint32_t sidx) {
                    if (aabb_aabb_dist_sq_f(T, impl_->nodes[sidx]) <= r_t2) {
                        if (n_tngb < 192u) t_ngb[n_tngb++] = sidx;
                        else t_ov.push_back(sidx);
                    }
                };
                for (std::uint32_t l = 0u; l < n_cngb; ++l) filter_leaf(c_ngb[l]);
                for (std::uint32_t sidx : c_ov) filter_leaf(sidx);

                const std::uint32_t te = T.end();
                for (std::uint32_t k = T.begin; k < te; ++k) {
                    auto& p = particles_[impl_->order[k]];
                    if (!impl_->hydro[k]) {
                        p.sound_speed = 0.05;
                        p.balsara = 0.0;
                        p.neighbors = 0u;
                        p.pressure = -1.0;
                        impl_->rho[k] = 1.0;
                        impl_->pressure[k] = -1.0;
                        impl_->pr_over_rho2[k] = 0.0;
                        impl_->cs[k] = 0.05;
                        impl_->balsara[k] = 0.0;
                        impl_->internal_u[k] = p.internal_energy;
                        precompute_kernel_coeffs(impl_->h[k], impl_->inv_h[k], impl_->sigma_h[k], impl_->grad_c[k]);
                        continue;
                    }

                    double hi = impl_->h[k];
                    double rho_val = 0.0, div_val = 0.0;
                    Vec3 curl_val{};
                    unsigned count = 0u;
                    impl_->eval_density_from_leaves(k, hi, t_ngb, n_tngb, t_ov, rho_val, div_val, curl_val, count);

                    if (adjust_h && opts_.adaptive_h) {
                        const double h_new = std::clamp(
                            hi * std::clamp(std::cbrt(40.0 / std::max(4u, count)), 0.80, 1.14),
                            h_min_, h_max_);
                        const bool need_second = (std::abs(h_new - hi) > 0.02 * hi) || (count < 26u) || (count > 58u);
                        hi = h_new;
                        if (need_second) {
                            if (static_cast<float>(hi) <= T.max_h) {
                                impl_->eval_density_from_leaves(k, hi, t_ngb, n_tngb, t_ov, rho_val, div_val, curl_val, count);
                            } else {
                                impl_->eval_density_tree_fallback(k, hi, rho_val, div_val, curl_val, count);
                            }
                        }
                    }

                    p.h = hi;
                    p.density = std::max(rho_val, 1e-9);
                    p.neighbors = count;
                    update_eos(p);
                    const double abs_div = std::abs(div_val) / p.density;
                    const double abs_curl = curl_val.length() / p.density;
                    p.balsara = abs_div / std::max(abs_div + abs_curl + 1e-4 * p.sound_speed / std::max(p.h, 1e-5), 1e-7);

                    impl_->h[k] = hi;
                    const float eps_new = std::max(1e-4f, soft_f * static_cast<float>(hi));
                    impl_->g_eps2[k] = eps_new * eps_new;
                    precompute_kernel_coeffs(hi, impl_->inv_h[k], impl_->sigma_h[k], impl_->grad_c[k]);
                    impl_->rho[k] = p.density;
                    impl_->pressure[k] = p.pressure;
                    impl_->pr_over_rho2[k] = p.pressure / (p.density * p.density);
                    impl_->cs[k] = p.sound_speed;
                    impl_->balsara[k] = p.balsara;
                    impl_->internal_u[k] = p.internal_energy;
                }
            }
        });
        impl_->refresh_max_h();
    }

    // 4) 2-Level Hierarchical Dual-Tree FMM Gravity + 2-Level Coarse-Cell Symmetric SPH Forces
    const double theta2 = opts_.theta * opts_.theta;
    impl_->pool.parallel_tasks(n_cells, 1, [&](std::size_t ci) {
        const std::uint32_t cidx = impl_->coarse_cells[ci];
        const FlatNode& C = impl_->nodes[cidx];
        const std::uint32_t cb = C.begin;

        double ax_buf[kCoarseCellSize]{};
        double ay_buf[kCoarseCellSize]{};
        double az_buf[kCoarseCellSize]{};
        double phi_buf[kCoarseCellSize]{};

        if (opts_.gravity) {
            impl_->eval_gravity_for_coarse_cell(cidx, theta2, opts_.softening_scale, ax_buf, ay_buf, az_buf, phi_buf);
        }

        if (opts_.sph) {
            std::uint32_t c_ngb[384];
            std::vector<std::uint32_t> c_ov;
            std::uint32_t n_cngb = 0u;
            impl_->collect_neighbor_leaves(C, true, 2.0f * C.max_h, c_ngb, 384u, n_cngb, c_ov);

            const std::uint32_t c_end_idx = C.skip;
            for (std::uint32_t lnode = cidx; lnode < c_end_idx; ++lnode) {
                const FlatNode& T = impl_->nodes[lnode];
                if (!T.is_leaf()) continue;

                std::uint32_t t_ngb[256];
                std::vector<std::uint32_t> t_ov;
                std::uint32_t n_tngb = 0u;
                auto filter_leaf = [&](std::uint32_t sidx) {
                    const FlatNode& S = impl_->nodes[sidx];
                    const float r = 2.0f * std::max(T.max_h, S.max_h);
                    if (aabb_aabb_dist_sq_f(T, S) <= r * r) {
                        if (n_tngb < 256u) t_ngb[n_tngb++] = sidx;
                        else t_ov.push_back(sidx);
                    }
                };
                for (std::uint32_t l = 0u; l < n_cngb; ++l) filter_leaf(c_ngb[l]);
                for (std::uint32_t sidx : c_ov) filter_leaf(sidx);

                const std::uint32_t te = T.end();
                for (std::uint32_t k = T.begin; k < te; ++k) {
                    const std::uint32_t off = k - cb;
                    Vec3 a{ax_buf[off], ay_buf[off], az_buf[off]};
                    double dudt = 0.0;
                    if (impl_->hydro[k]) {
                        impl_->eval_sph_forces_from_leaves(k, opts_, t_ngb, n_tngb, t_ov, a, dudt);
                    }
                    auto& p = particles_[impl_->order[k]];
                    p.acceleration = a;
                    p.potential = phi_buf[off];
                    p.dudt = dudt;
                }
            }
        } else {
            const std::uint32_t ce = C.end();
            for (std::uint32_t k = cb; k < ce; ++k) {
                const std::uint32_t off = k - cb;
                auto& p = particles_[impl_->order[k]];
                p.acceleration = {ax_buf[off], ay_buf[off], az_buf[off]};
                p.potential = phi_buf[off];
                p.dudt = 0.0;
            }
        }
    });
}

void CpuSphSolver::update_dt() {
    const std::size_t n = particles_.size();
    constexpr std::size_t kChunk = 1024u;
    const std::size_t n_chunks = (n + kChunk - 1u) / kChunk;
    std::vector<double> mins(n_chunks, 0.08);
    impl_->pool.parallel_tasks(n_chunks, 1, [&](std::size_t c) {
        const std::size_t b = c * kChunk;
        const std::size_t e = std::min(n, b + kChunk);
        double local_dt = 0.08;
        for (std::size_t i = b; i < e; ++i) {
            const auto& p = particles_[i];
            const double cs = std::max(p.sound_speed, 0.05);
            if (opts_.sph && is_hydro(p)) {
                local_dt = std::min(local_dt, opts_.cfl * p.h / (cs + 0.6 * opts_.alpha_visc * cs + 0.25 * p.velocity.length()));
            }
            local_dt = std::min(local_dt, opts_.cfl * std::sqrt(std::max(p.h, 0.001) / std::max(p.acceleration.length(), 0.0001)));
        }
        mins[c] = local_dt;
    });
    double dt = 0.08;
    for (double m : mins) dt = std::min(dt, m);
    if (!(dt > 0) || !std::isfinite(dt)) throw std::runtime_error("Invalid CPU adaptive timestep");
    next_dt_ = (next_dt_ > 0.0) ? std::min(dt, 1.15 * next_dt_) : dt;
}

void CpuSphSolver::set_options(CpuSphOptions o) {
    if (!std::isfinite(o.theta) || o.theta < 0 || !std::isfinite(o.cfl) || o.cfl <= 0 ||
        !std::isfinite(o.softening_scale) || o.softening_scale < 0 ||
        !std::isfinite(o.alpha_visc) || o.alpha_visc < 0 ||
        !std::isfinite(o.beta_visc) || o.beta_visc < 0) {
        throw std::invalid_argument("Invalid CPU options");
    }
    const bool reevaluate = o.theta != opts_.theta || o.softening_scale != opts_.softening_scale ||
        o.alpha_visc != opts_.alpha_visc || o.beta_visc != opts_.beta_visc ||
        o.gravity != opts_.gravity || o.sph != opts_.sph || o.conduction != opts_.conduction ||
        o.adaptive_h != opts_.adaptive_h;
    const bool cfl_changed = o.cfl != opts_.cfl;
    opts_ = o;
    impl_->pool.resize(opts_.threads);
    if (reevaluate) forces(false);
    if (reevaluate || cfl_changed) update_dt();
}

void CpuSphSolver::step(double dt, double damping) {
    if (dt == 0.0) dt = next_dt_;
    if (!(dt > 0.0) || !std::isfinite(dt) || !(damping > 0.0 && damping <= 1.0)) {
        throw std::invalid_argument("Invalid CPU step");
    }
    const bool hold = damping < 1.0;
    const std::size_t n = particles_.size();
    impl_->pool.resize(opts_.threads);

    std::atomic<bool> nonfinite{false};
    impl_->pool.parallel_ranges(n, 512, [&](std::size_t b, std::size_t e) {
        bool bad = false;
        for (std::size_t i = b; i < e; ++i) {
            auto& p = particles_[i];
            p.velocity += p.acceleration * (0.5 * dt);
            p.position += p.velocity * dt;
            if (!hold && opts_.sph && is_hydro(p)) {
                p.internal_energy = std::max(1e-5, p.internal_energy + 0.5 * dt * p.dudt);
            }
            if (!finite_vec3(p.position) || !finite_vec3(p.velocity) || !std::isfinite(p.internal_energy)) bad = true;
        }
        if (bad) nonfinite.store(true, std::memory_order_relaxed);
    });
    if (nonfinite.load(std::memory_order_relaxed)) throw std::runtime_error("Nonfinite CPU drift");

    forces(true);

    impl_->pool.parallel_ranges(n, 512, [&](std::size_t b, std::size_t e) {
        bool bad = false;
        for (std::size_t i = b; i < e; ++i) {
            auto& p = particles_[i];
            p.velocity = (p.velocity + p.acceleration * (0.5 * dt)) * damping;
            if (!hold && opts_.sph && is_hydro(p)) {
                p.internal_energy = std::max(1e-5, p.internal_energy + 0.5 * dt * p.dudt);
            }
            if (opts_.sph && is_hydro(p)) update_eos(p);
            if (!finite_vec3(p.velocity) || !finite_vec3(p.acceleration) ||
                !std::isfinite(p.internal_energy) || !std::isfinite(p.pressure)) {
                bad = true;
            }
        }
        if (bad) nonfinite.store(true, std::memory_order_relaxed);
    });
    if (nonfinite.load(std::memory_order_relaxed)) throw std::runtime_error("Nonfinite CPU kick");

    time_ += dt;
    update_dt();
}

CpuSphStats CpuSphSolver::stats() const {
    CpuSphStats s{};
    s.time_s = time_ * units_.time_s;
    s.next_dt_s = next_dt_ * units_.time_s;
    std::size_t hydro_n = 0;
    for (const auto& p : particles_) {
        s.mass += p.mass;
        s.kinetic += 0.5 * p.mass * p.velocity.length_sq();
        s.potential += 0.5 * p.mass * p.potential;
        s.thermal += p.mass * p.internal_energy;
        s.momentum += p.velocity * p.mass;
        s.angular_momentum += p.position.cross(p.velocity) * p.mass;
        s.max_speed = std::max(s.max_speed, p.velocity.length());
        if (opts_.sph && is_hydro(p)) {
            s.mean_neighbors += p.neighbors;
            ++hydro_n;
        }
    }
    if (hydro_n) s.mean_neighbors /= static_cast<double>(hydro_n);
    return s;
}

ParticleCloud CpuSphSolver::snapshot() const {
    ParticleCloud c;
    c.units = units_;
    c.suggested_camera_distance = suggested_camera_distance_;
    c.sph_enabled = opts_.sph;
    c.visual = visual_;
    const std::size_t n = particles_.size();
    c.pos_mass.resize(n);
    c.vel_h.resize(n);
    c.thermo.resize(n);
    c.mat_flags.resize(n);
    impl_->pool.parallel_ranges(n, 1024, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            const auto& p = particles_[i];
            c.pos_mass[i]  = {static_cast<float>(p.position.x), static_cast<float>(p.position.y),
                              static_cast<float>(p.position.z), static_cast<float>(p.mass)};
            c.vel_h[i]     = {static_cast<float>(p.velocity.x), static_cast<float>(p.velocity.y),
                              static_cast<float>(p.velocity.z), static_cast<float>(p.h)};
            c.thermo[i]    = {static_cast<float>(p.density), static_cast<float>(p.internal_energy),
                              static_cast<float>(p.temperature), static_cast<float>(p.pressure)};
            c.mat_flags[i] = p.metadata;
        }
    });
    return c;
}

} // namespace caelosph
