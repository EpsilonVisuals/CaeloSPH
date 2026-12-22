#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace caelosph {

enum class MaterialId : std::uint32_t {
    Silicate = 0,  // Tillotson Granite/Basalt (planetary mantle & rocky bodies)
    Iron     = 1,  // Tillotson Iron (planetary metallic core)
    Ice      = 2,  // Tillotson Water Ice (icy moons / oceans)
    IdealGas = 3,  // Ideal / Polytropic Gas (gamma = 5/3: stars, disks, nebulae)
    Gold     = 4,  // Tillotson Gold (Au, rho0 = 19,300 kg/m^3 ultra-dense metal)
};

inline const char* material_name(MaterialId id) {
    switch (id) {
    case MaterialId::Silicate: return "Silicate (Granite)";
    case MaterialId::Iron:     return "Iron (Core)";
    case MaterialId::Ice:      return "Water Ice";
    case MaterialId::IdealGas: return "Ideal Gas (gamma=5/3)";
    case MaterialId::Gold:     return "Gold (Au, Tillotson)";
    default: return "Unknown";
    }
}

// Tillotson EOS parameters in SI units (Melosh 1989 / Benz et al. 1986).
struct TillotsonParamsSI {
    double rho0;   // Reference solid density [kg/m^3]
    double A;      // Bulk modulus [Pa]
    double B;      // Nonlinear compression [Pa]
    double u0;     // Reference specific energy [J/kg]
    double a;      // Asymptotic Gruneisen parameter
    double b;      // Cold Gruneisen parameter
    double alpha;  // Vapor expansion damping
    double beta;   // Vapor expansion damping
    double u_iv;   // Incipient vaporization energy [J/kg]
    double u_cv;   // Complete vaporization energy [J/kg]
    double cv;     // Specific heat capacity [J/(kg*K)] for T = u / cv
};

inline TillotsonParamsSI tillotson_params_si(MaterialId id) {
    switch (id) {
    case MaterialId::Iron:
        // Iron (Tillotson 1962 / Benz 1987)
        return {7800.0, 1.28e11, 1.05e11, 9.5e6, 0.5, 1.5, 5.0, 5.0, 2.4e6, 8.67e6, 450.0};
    case MaterialId::Ice:
        // Water Ice (Benz & Asphaug 1999)
        return {917.0, 9.47e9, 9.47e9, 1.0e7, 0.3, 0.1, 10.0, 5.0, 7.73e5, 3.04e6, 2100.0};
    case MaterialId::Gold:
        // Pure Gold Au (Tillotson 1962 / Melosh: rho0=19300 kg/m^3, K0=167 GPa, cv=129 J/kg/K)
        return {19300.0, 1.67e11, 3.10e11, 1.95e6, 0.5, 2.47, 5.0, 5.0, 1.6e6, 5.5e6, 129.0};
    case MaterialId::Silicate:
    default:
        // Granite / Basalt Silicate (Benz et al. 1986)
        return {2700.0, 1.80e10, 1.80e10, 1.6e7, 0.5, 1.3, 5.0, 5.0, 3.5e6, 1.8e7, 1000.0};
    }
}

// Evaluate Tillotson pressure [Pa] and sound speed [m/s] in SI units.
struct EosResult {
    double pressure{};
    double sound_speed{};
    double temperature{};
};

inline EosResult evaluate_eos_si(MaterialId id, double rho_si, double u_si) {
    u_si = std::max(u_si, 1e2);

    if (id == MaterialId::IdealGas) {
        rho_si = std::max(rho_si, 1e-10);
        constexpr double gamma = 5.0 / 3.0;
        const double p = (gamma - 1.0) * rho_si * u_si;
        const double cs = std::sqrt(std::max(1.0, gamma * p / rho_si));
        // Mean molecular weight ~ 0.6 * m_p -> cv ~ 2.07e4 J/(kg*K)
        const double temp = u_si / 2.07e4;
        return {p, cs, temp};
    }

    rho_si = std::max(rho_si, 1e-6);

    const auto mp = tillotson_params_si(id);
    const double eta = rho_si / mp.rho0;
    const double mu = eta - 1.0;

    auto p_condensed = [&]() -> double {
        const double denom = u_si / (mp.u0 * eta * eta) + 1.0;
        return (mp.a + mp.b / denom) * rho_si * u_si + mp.A * mu + mp.B * mu * mu;
    };

    auto p_expanded = [&]() -> double {
        const double inv_eta_m1 = (mp.rho0 / rho_si) - 1.0;
        const double exp_a = std::exp(-std::min(50.0, mp.alpha * inv_eta_m1 * inv_eta_m1));
        const double exp_b = std::exp(-std::min(50.0, mp.beta * inv_eta_m1));
        const double denom = u_si / (mp.u0 * eta * eta) + 1.0;
        return mp.a * rho_si * u_si + (mp.b * rho_si * u_si / denom + mp.A * mu * exp_b) * exp_a;
    };

    double p = 0.0;
    if (eta >= 1.0 || u_si <= mp.u_iv) {
        p = p_condensed();
    } else if (u_si >= mp.u_cv) {
        p = p_expanded();
    } else {
        const double w = (u_si - mp.u_iv) / (mp.u_cv - mp.u_iv);
        p = (1.0 - w) * p_condensed() + w * p_expanded();
    }

    // Clamp tensile pressure for fluid hydrodynamic stability (prevents clumping/explosion at free surfaces)
    p = std::max(0.0, p);

    // Effective adiabatic sound speed (condensed bulk modulus + thermal acoustic contribution)
    const double c0_sq = mp.A / mp.rho0;
    const double c_sq = (eta >= 1.0)
        ? (c0_sq * (1.0 + 2.0 * (mp.B / mp.A) * mu) + (mp.a + 1.0) * p / rho_si)
        : std::max(0.04 * c0_sq, (mp.a + 1.0) * p / rho_si + 0.5 * mp.a * u_si);

    const double temp = std::max(50.0, u_si / mp.cv);
    return {p, std::sqrt(std::max(100.0, c_sq)), temp};
}

} // namespace caelosph
