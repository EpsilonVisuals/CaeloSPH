#pragma once
#include "caelosph/math.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace caelosph {

// Double-precision split-anchor camera (aligned with Caelovista camera semantics).
// GPU coordinates are always formed relative to (anchor + offset) in double precision
// before casting to float.
class Camera {
public:
    Vec3 anchor{0.0, 0.0, 0.0};
    Vec3 offset{0.0, -12.0, 4.5};
    Vec3 forward{0.0, 1.0, 0.0};
    Vec3 right{1.0, 0.0, 0.0};
    Vec3 up{0.0, 0.0, 1.0};
    double vertical_fov_deg{50.0};
    double move_speed{6.0};
    double near_plane{0.02};
    double far_plane{4000.0};

    Camera() { look_at(anchor); }

    Vec3 world_position() const { return anchor + offset; }
    double distance_to_anchor() const { return offset.length(); }

    void reset(double dist) {
        anchor = {0.0, 0.0, 0.0};
        offset = {0.0, -dist, dist * 0.36};
        up = {0.0, 0.0, 1.0};
        move_speed = std::max(0.5, dist * 0.45);
        look_at(anchor);
    }

    void look_at(Vec3 target) {
        const Vec3 dir = target - world_position();
        if (dir.length() <= 1e-12) return;
        forward = dir.normalized();
        Vec3 hint = up;
        if (std::abs(forward.dot(hint)) > 0.999) hint = std::abs(forward.z) < 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
        right = forward.cross(hint).normalized();
        up = right.cross(forward).normalized();
    }

    // Free look around camera position (left mouse drag).
    void rotate_view(double yaw_rad, double pitch_rad) {
        const Vec3 world_up{0.0, 0.0, 1.0};
        forward = rotate(forward, world_up, yaw_rad).normalized();
        right = rotate(right, world_up, yaw_rad).normalized();
        up = right.cross(forward).normalized();

        const Vec3 next_fwd = rotate(forward, right, pitch_rad).normalized();
        if (std::abs(next_fwd.dot(world_up)) < 0.995) {
            forward = next_fwd;
            up = right.cross(forward).normalized();
        }
    }

    // Orbit around anchor (right mouse drag).
    void orbit(double yaw_rad, double pitch_rad) {
        const Vec3 world_up{0.0, 0.0, 1.0};
        offset = rotate(offset, world_up, yaw_rad);
        forward = rotate(forward, world_up, yaw_rad).normalized();
        right = rotate(right, world_up, yaw_rad).normalized();
        up = right.cross(forward).normalized();

        const Vec3 candidate_off = rotate(offset, right, pitch_rad);
        const Vec3 dir = candidate_off.normalized();
        if (std::abs(dir.dot(world_up)) < 0.992) {
            offset = candidate_off;
            look_at(anchor);
        }
    }

    void zoom(double factor) {
        const double d = std::clamp(offset.length() * factor, 0.25, 1500.0);
        if (offset.length() > 1e-9) {
            offset = offset.normalized() * d;
        } else {
            offset = -forward * d;
        }
    }

    void adjust_speed(double steps) {
        move_speed = std::clamp(move_speed * std::pow(1.25, steps), 0.05, 500.0);
    }

    // Column-major 4x4 View-Projection matrix for camera-relative coordinates (origin at camera).
    // Uses Vulkan NDC: X right [-1,1], Y down [-1,1], Z forward [0,1].
    std::array<float, 16> view_proj_relative(double aspect) const {
        const double f = 1.0 / std::tan(0.5 * vertical_fov_deg * (kPi / 180.0));
        const double sx = f / std::max(0.05, aspect);
        const double sy = -f; // Vulkan Y-down clip space
        const double zn = near_plane;
        const double zf = far_plane;
        const double a = zf / (zf - zn);
        const double b = -(zf * zn) / (zf - zn);

        // View coordinates for relative point p_rel:
        // vx = dot(right, p_rel), vy = dot(up, p_rel), vz = dot(forward, p_rel)
        // Clip: cx = sx*vx, cy = sy*vy, cz = a*vz + b, cw = vz
        const float r0 = static_cast<float>(sx * right.x);
        const float r1 = static_cast<float>(sx * right.y);
        const float r2 = static_cast<float>(sx * right.z);

        const float u0 = static_cast<float>(sy * up.x);
        const float u1 = static_cast<float>(sy * up.y);
        const float u2 = static_cast<float>(sy * up.z);

        const float f0 = static_cast<float>(a * forward.x);
        const float f1 = static_cast<float>(a * forward.y);
        const float f2 = static_cast<float>(a * forward.z);

        const float w0 = static_cast<float>(forward.x);
        const float w1 = static_cast<float>(forward.y);
        const float w2 = static_cast<float>(forward.z);

        // Column-major order for GLSL mat4
        return {
            r0, u0, f0, w0,
            r1, u1, f1, w1,
            r2, u2, f2, w2,
            0.0f, 0.0f, static_cast<float>(b), 0.0f
        };
    }
};

} // namespace caelosph
