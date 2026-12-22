#pragma once
#include <array>
#include <cmath>
#include <stdexcept>

namespace caelosph {

struct Vec3 {
    double x{}, y{}, z{};

    Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(Vec3 b) { x += b.x; y += b.y; z += b.z; return *this; }
    Vec3& operator-=(Vec3 b) { x -= b.x; y -= b.y; z -= b.z; return *this; }

    double dot(Vec3 b) const { return x * b.x + y * b.y + z * b.z; }
    Vec3 cross(Vec3 b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
    double length_sq() const { return x * x + y * y + z * z; }
    double length() const { return std::hypot(x, y, z); }
    Vec3 normalized() const {
        const double n = length();
        if (!(n > 0.0) || !std::isfinite(n)) throw std::runtime_error("Invalid vector normalization");
        return *this / n;
    }
    std::array<float, 3> to_float3() const {
        return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
    }
};

inline Vec3 operator*(double s, Vec3 v) { return v * s; }

inline Vec3 rotate(Vec3 v, Vec3 axis, double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c));
}

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kG_SI = 6.67430e-11;          // m^3 kg^-1 s^-2
inline constexpr double kEarthRadius_m = 6.371e6;     // m
inline constexpr double kEarthMass_kg = 5.9722e24;    // kg
inline constexpr double kSolarRadius_m = 6.957e8;     // m (IAU nominal solar radius)
inline constexpr double kSolarMass_kg = 1.98847e30;   // kg
inline constexpr double kAU_m = 149597870700.0;       // m

} // namespace caelosph
