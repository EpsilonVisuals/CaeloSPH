// Shared simulation constants, Wendland C2 SPH kernel, and Tillotson / IdealGas EOS.

struct SimParams {
    uint count;
    uint enable_sph;
    uint num_groups;
    uint radix_shift;

    float dt;
    float bh_theta;
    float softening_scale;
    float alpha_visc;

    float beta_visc;
    float cfl_factor;
    float density_scale_si;
    float energy_scale_si;

    float pressure_scale_si;
    float velocity_scale_si;
    float h_min;
    float h_max;
};

struct LbvhNode {
    vec4 aabb_min_h;     // xyz = min bounds, w = max_h in subtree
    vec4 aabb_max_pad;   // xyz = max bounds, w = unused
    vec4 com_mass;       // xyz = center of mass, w = total mass
    uvec4 children_meta; // x = left, y = right, z = parent, w = visit_count
};

const uint LEAF_BIT = 0x80000000u;
const uint INVALID_NODE = 0xFFFFFFFFu;
const uint CLUSTER_SIZE = 8u;
const uint CLUSTER_SHIFT = 3u;
const float PI = 3.14159265359;

// 3D Wendland C2 kernel with support radius H = 2*h (q = r / h in [0, 2)).
float wendland_c2_w(float r, float h) {
    float q = r / h;
    if (q >= 2.0) return 0.0;
    float t = 1.0 - 0.5 * q;
    float t2 = t * t;
    float sigma = 21.0 / (16.0 * PI * h * h * h);
    return sigma * (t2 * t2) * (2.0 * q + 1.0);
}

// Returns (1 / r) * dW/dr so gradW(r_vec) = r_vec * wendland_c2_grad_over_r(r, h).
// Remains strictly finite as r -> 0.
float wendland_c2_grad_over_r(float r, float h) {
    float q = r / h;
    if (q >= 2.0) return 0.0;
    float t = 1.0 - 0.5 * q;
    float sigma = 21.0 / (16.0 * PI * h * h * h);
    // d/dq [ (1 - q/2)^4 * (2q + 1) ] = -5 * q * (1 - q/2)^3
    // (1/r) dW/dr = (1/(h*r)) dW/dq = -5 * sigma * (1 - q/2)^3 / h^2
    return -5.0 * sigma * (t * t * t) / (h * h);
}

// Evaluate EOS from normalized GPU rho, u -> returns vec3(P_norm, cs_norm, temp_K)
vec3 evaluate_eos_gpu(uint mat_id, float rho_norm, float u_norm,
                      float rho_scale_si, float u_scale_si,
                      float p_scale_si, float v_scale_si) {
    float rho_si = max(rho_norm * rho_scale_si, 1e-4);
    float u_si = max(u_norm * u_scale_si, 1e2);

    if (mat_id == 3u) {
        // Ideal gas gamma = 5/3 (supports low-density circumstellar disks & L1 streams down to 1e-10 kg/m^3)
        float rho_gas = max(rho_norm * rho_scale_si, 1e-10);
        float p_si = (2.0 / 3.0) * rho_gas * u_si;
        float cs_si = sqrt(max(1.0, (5.0 / 3.0) * p_si / rho_gas));
        float temp_K = max(50.0, u_si / 2.07e4);
        return vec3(p_si / p_scale_si, cs_si / v_scale_si, temp_K);
    }

    // Tillotson parameters in SI (Granite/Silicate=0, Iron=1, WaterIce=2)
    float rho0 = 2700.0;
    float A = 1.80e10;
    float B = 1.80e10;
    float u0 = 1.6e7;
    float a = 0.5;
    float b = 1.3;
    float alpha = 5.0;
    float beta = 5.0;
    float u_iv = 3.5e6;
    float u_cv = 1.8e7;
    float cv = 1000.0;

    if (mat_id == 1u) {
        rho0 = 7800.0; A = 1.28e11; B = 1.05e11; u0 = 9.5e6;
        a = 0.5; b = 1.5; alpha = 5.0; beta = 5.0;
        u_iv = 2.4e6; u_cv = 8.67e6; cv = 450.0;
    } else if (mat_id == 2u) {
        rho0 = 917.0; A = 9.47e9; B = 9.47e9; u0 = 1.0e7;
        a = 0.3; b = 0.1; alpha = 10.0; beta = 5.0;
        u_iv = 7.73e5; u_cv = 3.04e6; cv = 2100.0;
    } else if (mat_id == 4u) {
        // Pure Gold (Au): rho0 = 19,300 kg/m^3, K0 = 167 GPa, cv = 129 J/(kg*K)
        rho0 = 19300.0; A = 1.67e11; B = 3.10e11; u0 = 1.95e6;
        a = 0.5; b = 2.47; alpha = 5.0; beta = 5.0;
        u_iv = 1.6e6; u_cv = 5.5e6; cv = 129.0;
    }

    float eta = rho_si / rho0;
    float mu = eta - 1.0;
    float denom = u_si / max(u0 * eta * eta, 1e-6) + 1.0;
    float p_c = (a + b / denom) * rho_si * u_si + A * mu + B * mu * mu;

    float p_si = p_c;
    if (eta < 1.0 && u_si > u_iv) {
        float inv_eta_m1 = (rho0 / rho_si) - 1.0;
        float exp_a = exp(-min(40.0, alpha * inv_eta_m1 * inv_eta_m1));
        float exp_b = exp(-min(40.0, beta * inv_eta_m1));
        float p_e = a * rho_si * u_si + (b * rho_si * u_si / denom + A * mu * exp_b) * exp_a;
        if (u_si >= u_cv) {
            p_si = p_e;
        } else {
            float w = (u_si - u_iv) / (u_cv - u_iv);
            p_si = mix(p_c, p_e, w);
        }
    }

    p_si = max(0.0, p_si);
    float c0_sq = A / rho0;
    float c_sq = (eta >= 1.0)
        ? (c0_sq * (1.0 + 2.0 * (B / A) * mu) + (a + 1.0) * p_si / rho_si)
        : max(0.04 * c0_sq, (a + 1.0) * p_si / rho_si + 0.5 * a * u_si);

    float cs_si = sqrt(max(100.0, c_sq));
    float temp_K = max(50.0, u_si / cv);
    return vec3(p_si / p_scale_si, cs_si / v_scale_si, temp_K);
}

float aabb_dist_sq(vec3 p, vec3 bmin, vec3 bmax) {
    vec3 clamped = clamp(p, bmin, bmax);
    vec3 d = p - clamped;
    return dot(d, d);
}
