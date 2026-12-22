#version 460
// =============================================================================
// CaeloSPH Kerr Black Hole Relativistic Raytracer (RK4 in Kerr-Schild Coordinates)
//
// Core Cartesian Kerr-Schild metric, analytic Hamiltonian geodesic derivatives,
// Hamiltonian null-constraint correction, curved-spacetime tetrad GetInitialMomentum,
// StepGeodesicRK4_Optimized, Kerr spiral accretion-disk turbulence & midplane
// radiative styling, Kerr circular frequency shift, and KelvinToRgb are adapted
// under GNU GPLv3 from baopinshui/NPGS:
//   https://github.com/baopinshui/NPGS (NPGS/Sources/Engine/Shaders/BlackHole_common.glsl)
//
// Coupled in CaeloSPH to the real-time GPU SPH particle 3D density/temperature volume
// and NASA SVS Deep Star Maps 2020 2K equirectangular skybox.
// =============================================================================

layout(set = 0, binding = 0) uniform sampler2D u_starmap;
layout(set = 0, binding = 1) uniform sampler3D u_sph_volume;

layout(push_constant) uniform Push {
    vec4 cam_pos_rs;      // xyz = camera world pos, w = Schwarzschild radius R_s in sim units
    vec4 bh_pos_spin;     // xyz = black hole world pos, w = dimensionless Kerr spin a* in [-0.98, 0.98]
    vec4 cam_fwd_tan;     // xyz = camera forward, w = tan(fov/2)
    vec4 cam_right_asp;   // xyz = camera right, w = aspect
    vec4 cam_up_exp;      // xyz = camera up, w = exposure
    vec4 render_params;   // x = sky_intensity (<0 disables starmap), y = quality, z = beaming_strength, w = time_s
    vec4 vol_extents;     // x = half_extent_xz (Rs), y = half_extent_y (Rs), z = color_mode, w = show_skybox
} pc;

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

const float kPi      = 3.14159265358979323846;
const float CONST_M  = 0.5;   // Normalized so Schwarzschild radius R_s = 2*M = 1.0
const float EPSILON  = 1e-6;

// =============================================================================
// SECTION 1: NPGS Noise & Utility Functions (GPLv3, baopinshui/NPGS)
// =============================================================================

float CubicInterpolate(float x) {
    return 3.0 * x * x - 2.0 * x * x * x;
}

float SoftSaturate(float x) {
    return 1.0 - 1.0 / (max(x, 0.0) + 1.0);
}

float Hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float PerlinNoise(vec3 Position) {
    vec3 PosInt   = floor(Position);
    vec3 PosFloat = fract(Position);

    float Sx = CubicInterpolate(PosFloat.x);
    float Sy = CubicInterpolate(PosFloat.y);
    float Sz = CubicInterpolate(PosFloat.z);

    float v000 = 2.0 * fract(sin(dot(PosInt + vec3(0.0, 0.0, 0.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v100 = 2.0 * fract(sin(dot(PosInt + vec3(1.0, 0.0, 0.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v010 = 2.0 * fract(sin(dot(PosInt + vec3(0.0, 1.0, 0.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v110 = 2.0 * fract(sin(dot(PosInt + vec3(1.0, 1.0, 0.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v001 = 2.0 * fract(sin(dot(PosInt + vec3(0.0, 0.0, 1.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v101 = 2.0 * fract(sin(dot(PosInt + vec3(1.0, 0.0, 1.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v011 = 2.0 * fract(sin(dot(PosInt + vec3(0.0, 1.0, 1.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;
    float v111 = 2.0 * fract(sin(dot(PosInt + vec3(1.0, 1.0, 1.0), vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0;

    return mix(
        mix(mix(v000, v100, Sx), mix(v010, v110, Sx), Sy),
        mix(mix(v001, v101, Sx), mix(v011, v111, Sx), Sy),
        Sz
    );
}

// NPGS signature high-contrast multiplicative filament turbulence
float GenerateAccretionDiskNoise(vec3 Position, float NoiseStartLevel, float NoiseEndLevel, float ContrastLevel) {
    float NoiseAccumulator = 10.0;
    int iStart = int(floor(NoiseStartLevel));
    int iEnd   = int(ceil(NoiseEndLevel));
    int maxIterations = min(4, iEnd - iStart);
    for (int delta = 0; delta < maxIterations; ++delta) {
        int i = iStart + delta;
        float iFloat = float(i);
        float w = max(0.0, min(NoiseEndLevel, iFloat + 1.0) - max(NoiseStartLevel, iFloat));
        if (w <= 0.0) continue;
        float NoiseFrequency = pow(3.0, iFloat);
        float noise = PerlinNoise(NoiseFrequency * Position);
        NoiseAccumulator *= (1.0 + 0.1 * noise * w);
    }
    return log(1.0 + pow(max(0.0, 0.1 * NoiseAccumulator), ContrastLevel));
}

float Vec2ToTheta(vec2 v1, vec2 v2) {
    float len = max(1e-7, length(v1) * length(v2));
    float VecDot   = dot(v1, v2);
    float VecCross = v1.x * v2.y - v1.y * v2.x;
    float Angle    = asin(clamp(0.999999 * VecCross / len, -1.0, 1.0));
    float Dx = step(0.0, VecDot);
    float Cx = step(0.0, VecCross);
    return mix(mix(-kPi - Angle, kPi - Angle, Cx), Angle, Dx);
}

float Shape(float x, float Alpha, float Beta) {
    x = clamp(x, 1e-4, 0.9999);
    float k = pow(Alpha + Beta, Alpha + Beta) / (pow(Alpha, Alpha) * pow(Beta, Beta));
    return k * pow(x, Alpha) * pow(1.0 - x, Beta);
}

// =============================================================================
// SECTION 2: NPGS Kerr-Schild Geometry & RK4 Integrator (GPLv3, baopinshui/NPGS)
// Spin axis is +Y in Kerr-Schild local frame; disk lies in XZ plane.
// =============================================================================

struct KerrGeometry {
    float r;
    float r2;
    float a2;
    float f;
    vec3  grad_r;
    vec3  grad_f;
    vec4  l_up;    // l^mu = (lx, ly, lz, -1)
    vec4  l_down;  // l_mu = (lx, ly, lz, +1)
    float inv_r2_a2;
    float inv_den_f;
    float num_f;
};

struct State {
    vec4 X; // x^mu
    vec4 P; // p_mu
};

float KerrSchildRadius(vec3 p, float PhysicalSpinA) {
    if (abs(PhysicalSpinA) < 1e-6) return length(p);
    float a2 = PhysicalSpinA * PhysicalSpinA;
    float rho2 = dot(p.xz, p.xz);
    float y2 = p.y * p.y;
    float b = rho2 + y2 - a2;
    float det = sqrt(b * b + 4.0 * a2 * y2);
    float r2 = (b >= 0.0) ? (0.5 * (b + det)) : ((2.0 * a2 * y2) / max(1e-20, det - b));
    return sqrt(max(1e-12, r2));
}

float GetKeplerianAngularVelocity(float Radius, float PhysicalSpinA) {
    float Mr = CONST_M * Radius;
    if (Mr <= 0.0) return 0.0;
    float sqrt_Term = sqrt(Mr);
    float denominator = Radius * Radius + PhysicalSpinA * sqrt_Term;
    return sqrt_Term / max(EPSILON, denominator);
}

void ComputeGeometryScalars(vec3 X, float PhysicalSpinA, float fade, out KerrGeometry geo) {
    geo.a2 = PhysicalSpinA * PhysicalSpinA;
    if (abs(PhysicalSpinA) < 1e-6) {
        geo.r = max(1e-5, length(X));
        geo.r2 = geo.r * geo.r;
        float inv_r = 1.0 / geo.r;
        float inv_r2 = inv_r * inv_r;
        geo.l_up   = vec4(X * inv_r, -1.0);
        geo.l_down = vec4(X * inv_r,  1.0);
        geo.num_f = 2.0 * CONST_M * geo.r;
        geo.f = (2.0 * CONST_M * inv_r) * fade;
        geo.inv_r2_a2 = inv_r2;
        geo.inv_den_f = inv_r2 * inv_r2;
        return;
    }

    geo.r = max(1e-5, KerrSchildRadius(X, PhysicalSpinA));
    geo.r2 = geo.r * geo.r;
    float r3 = geo.r2 * geo.r;
    float z2 = X.y * X.y;

    geo.inv_r2_a2 = 1.0 / (geo.r2 + geo.a2);
    float lx = (geo.r * X.x - PhysicalSpinA * X.z) * geo.inv_r2_a2;
    float ly = X.y / geo.r;
    float lz = (geo.r * X.z + PhysicalSpinA * X.x) * geo.inv_r2_a2;

    geo.l_up   = vec4(lx, ly, lz, -1.0);
    geo.l_down = vec4(lx, ly, lz,  1.0);

    geo.num_f = 2.0 * CONST_M * r3;
    float den_f = geo.r2 * geo.r2 + geo.a2 * z2;
    geo.inv_den_f = 1.0 / max(1e-20, den_f);
    geo.f = (geo.num_f * geo.inv_den_f) * fade;
}

void ComputeGeometryGradients(vec3 X, float PhysicalSpinA, float fade, inout KerrGeometry geo) {
    float inv_r = 1.0 / max(1e-5, geo.r);
    if (abs(PhysicalSpinA) < 1e-6) {
        float inv_r2 = inv_r * inv_r;
        geo.grad_r = X * inv_r;
        float df_dr = (-2.0 * CONST_M) * inv_r2 * fade;
        geo.grad_f = df_dr * geo.grad_r;
        return;
    }

    float inv_denom_grad = geo.r * geo.inv_den_f;
    geo.grad_r = vec3(
        X.x * geo.r2,
        X.y * (geo.r2 + geo.a2),
        X.z * geo.r2
    ) * inv_denom_grad;

    float y_coord = X.y;
    float y2 = y_coord * y_coord;
    float term_M  = -2.0 * CONST_M * geo.r2 * geo.r2 * geo.r;
    float term_Ma =  6.0 * CONST_M * geo.a2 * geo.r * y2;
    float df_dr = (geo.r * (term_M + term_Ma)) * (geo.inv_den_f * geo.inv_den_f);
    float df_dy = -(geo.num_f * 2.0 * geo.a2 * y_coord) * (geo.inv_den_f * geo.inv_den_f);

    geo.grad_f = df_dr * geo.grad_r;
    geo.grad_f.y += df_dy;
    geo.grad_f *= fade;
}

vec4 RaiseIndex(vec4 P_cov, KerrGeometry geo) {
    vec4 P_flat = vec4(P_cov.xyz, -P_cov.w);
    float L_dot_P = dot(geo.l_up, P_cov);
    return P_flat - geo.f * L_dot_P * geo.l_up;
}

vec4 LowerIndex(vec4 P_contra, KerrGeometry geo) {
    vec4 P_flat = vec4(P_contra.xyz, -P_contra.w);
    float L_dot_P = dot(geo.l_down, P_contra);
    return P_flat + geo.f * L_dot_P * geo.l_down;
}

vec4 GetInitialMomentum(vec3 RayDir, vec4 X, float PhysicalSpinA, float GravityFade) {
    KerrGeometry geo;
    ComputeGeometryScalars(X.xyz, PhysicalSpinA, GravityFade, geo);

    float g_tt = -1.0 + geo.f;
    float time_comp = 1.0 / sqrt(max(1e-6, -g_tt));
    vec4 U_up = vec4(0.0, 0.0, 0.0, time_comp);
    vec4 U_down = LowerIndex(U_up, geo);

    vec3 m_r = -normalize(X.xyz);
    vec3 WorldUp = (abs(m_r.y) > 0.999) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 m_phi = normalize(cross(WorldUp, m_r));
    vec3 m_theta = cross(m_phi, m_r);

    float k_r     = dot(RayDir, m_r);
    float k_theta = dot(RayDir, m_theta);
    float k_phi   = dot(RayDir, m_phi);

    vec4 e1 = vec4(m_r, 0.0);
    e1 += dot(e1, U_down) * U_up;
    vec4 e1_d = LowerIndex(e1, geo);
    float n1 = sqrt(max(1e-9, dot(e1, e1_d)));
    e1 /= n1; e1_d /= n1;

    vec4 e2 = vec4(m_theta, 0.0);
    e2 += dot(e2, U_down) * U_up;
    e2 -= dot(e2, e1_d) * e1;
    vec4 e2_d = LowerIndex(e2, geo);
    float n2 = sqrt(max(1e-9, dot(e2, e2_d)));
    e2 /= n2; e2_d /= n2;

    vec4 e3 = vec4(m_phi, 0.0);
    e3 += dot(e3, U_down) * U_up;
    e3 -= dot(e3, e1_d) * e1;
    e3 -= dot(e3, e2_d) * e2;
    vec4 e3_d = LowerIndex(e3, geo);
    float n3 = sqrt(max(1e-9, dot(e3, e3_d)));
    e3 /= n3;

    vec4 P_up = U_up - (k_r * e1 + k_theta * e2 + k_phi * e3);
    return LowerIndex(P_up, geo);
}

void ApplyHamiltonianCorrection(inout vec4 P, vec4 X, float E, float PhysicalSpinA, float fade) {
    P.w = -E;
    vec3 p = P.xyz;
    KerrGeometry geo;
    ComputeGeometryScalars(X.xyz, PhysicalSpinA, fade, geo);

    float L_dot_p_s = dot(geo.l_up.xyz, p);
    float Pt = P.w;
    float p2 = dot(p, p);
    float Coeff_A = p2 - geo.f * L_dot_p_s * L_dot_p_s;
    float Coeff_B = 2.0 * geo.f * L_dot_p_s * Pt;
    float Coeff_C = -Pt * Pt * (1.0 + geo.f);

    float disc = Coeff_B * Coeff_B - 4.0 * Coeff_A * Coeff_C;
    if (disc >= 0.0) {
        float sqrtDisc = sqrt(disc);
        float denom = 2.0 * Coeff_A;
        if (abs(denom) > 1e-9) {
            float k1 = (-Coeff_B + sqrtDisc) / denom;
            float k2 = (-Coeff_B - sqrtDisc) / denom;
            float k = (abs(k1 - 1.0) < abs(k2 - 1.0)) ? k1 : k2;
            P.xyz *= mix(k, 1.0, clamp(abs(k - 1.0) / 0.1 - 1.0, 0.0, 1.0));
        }
    }
}

State GetDerivativesAnalytic(State S, float PhysicalSpinA, float fade, inout KerrGeometry geo) {
    State deriv;
    ComputeGeometryGradients(S.X.xyz, PhysicalSpinA, fade, geo);

    float l_dot_P = dot(geo.l_up.xyz, S.P.xyz) + geo.l_up.w * S.P.w;
    vec4 P_flat = vec4(S.P.xyz, -S.P.w);
    deriv.X = P_flat - geo.f * l_dot_P * geo.l_up;

    vec3 grad_A = (-2.0 * geo.r * geo.inv_r2_a2) * geo.inv_r2_a2 * geo.grad_r;
    float rx_az = geo.r * S.X.x - PhysicalSpinA * S.X.z;
    float rz_ax = geo.r * S.X.z + PhysicalSpinA * S.X.x;

    vec3 d_num_lx = S.X.x * geo.grad_r;
    d_num_lx.x += geo.r;
    d_num_lx.z -= PhysicalSpinA;
    vec3 grad_lx = geo.inv_r2_a2 * d_num_lx + rx_az * grad_A;

    vec3 grad_ly = (geo.r * geo.inv_den_f) * vec3(-S.X.x * S.X.y, geo.r2 - S.X.y * S.X.y, -S.X.z * S.X.y);

    vec3 d_num_lz = S.X.z * geo.grad_r;
    d_num_lz.z += geo.r;
    d_num_lz.x += PhysicalSpinA;
    vec3 grad_lz = geo.inv_r2_a2 * d_num_lz + rz_ax * grad_A;

    vec3 P_dot_grad_l = S.P.x * grad_lx + S.P.y * grad_ly + S.P.z * grad_lz;
    vec3 Force = 0.5 * ((l_dot_P * l_dot_P) * geo.grad_f + (2.0 * geo.f * l_dot_P) * P_dot_grad_l);
    deriv.P = vec4(Force, 0.0);
    return deriv;
}

void StepGeodesicRK4_Optimized(
    inout vec4 X, inout vec4 P,
    float E, float dt,
    float PhysicalSpinA, float fade,
    State k1
) {
    State s0; s0.X = X; s0.P = P;

    State s1;
    s1.X = s0.X + 0.5 * dt * k1.X;
    s1.P = s0.P + 0.5 * dt * k1.P;
    KerrGeometry geo1;
    ComputeGeometryScalars(s1.X.xyz, PhysicalSpinA, fade, geo1);
    State k2 = GetDerivativesAnalytic(s1, PhysicalSpinA, fade, geo1);

    State s2;
    s2.X = s0.X + 0.5 * dt * k2.X;
    s2.P = s0.P + 0.5 * dt * k2.P;
    KerrGeometry geo2;
    ComputeGeometryScalars(s2.X.xyz, PhysicalSpinA, fade, geo2);
    State k3 = GetDerivativesAnalytic(s2, PhysicalSpinA, fade, geo2);

    State s3;
    s3.X = s0.X + dt * k3.X;
    s3.P = s0.P + dt * k3.P;
    KerrGeometry geo3;
    ComputeGeometryScalars(s3.X.xyz, PhysicalSpinA, fade, geo3);
    State k4 = GetDerivativesAnalytic(s3, PhysicalSpinA, fade, geo3);

    vec4 finalX = s0.X + (dt / 6.0) * (k1.X + 2.0 * k2.X + 2.0 * k3.X + k4.X);
    vec4 finalP = s0.P + (dt / 6.0) * (k1.P + 2.0 * k2.P + 2.0 * k3.P + k4.P);

    ApplyHamiltonianCorrection(finalP, finalX, E, PhysicalSpinA, fade);
    X = finalX;
    P = finalP;
}

// =============================================================================
// SECTION 3: Physical Blackbody Spectrum (NPGS KelvinToRgb) & Skybox Sampling
// =============================================================================

vec3 KelvinToRgb(float Kelvin) {
    if (Kelvin < 400.01) return vec3(0.0);
    float Teff = (Kelvin - 6500.0) / (6500.0 * Kelvin * 2.2);
    vec3 RgbColor = vec3(
        exp(2.05539304e4 * Teff),
        exp(2.63463675e4 * Teff),
        exp(3.30145739e4 * Teff)
    );
    float BrightnessScale = 1.0 / max(max(1.5 * RgbColor.r, RgbColor.g), RgbColor.b);
    if (Kelvin < 1000.0) BrightnessScale *= (Kelvin - 400.0) / 600.0;
    return RgbColor * BrightnessScale;
}

vec3 viridis(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 a = vec3(0.11, 0.14, 0.44);
    vec3 b = vec3(0.18, 0.72, 0.85);
    vec3 c = vec3(0.96, 0.91, 0.42);
    return (t < 0.5) ? mix(a, b, t * 2.0) : mix(b, c, (t - 0.5) * 2.0);
}

vec3 linear_to_srgb(vec3 c) {
    c = max(c, vec3(0.0));
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

// Transform between CaeloSPH world (+Z spin axis) and NPGS Kerr-Schild (+Y spin axis)
vec3 world_to_ks(vec3 w) { return vec3(w.x, w.z, -w.y); }
vec3 ks_to_world(vec3 k) { return vec3(k.x, -k.z, k.y); }

vec3 sample_sky_world(vec3 dir_world, float freq_shift) {
    if (pc.vol_extents.w < 0.5) return vec3(0.0);
    float intensity = abs(pc.render_params.x);
    if (pc.render_params.x < 0.0) return vec3(0.010, 0.014, 0.032) * intensity;

    vec3 d = normalize(dir_world);
    float u = atan(d.y, d.x) * (0.5 / kPi) + 0.5;
    float v = acos(clamp(d.z, -1.0, 1.0)) / kPi;
    vec3 lin = textureLod(u_starmap, vec2(u, v), 0.0).rgb * (intensity * 2.2);
    float g = clamp(freq_shift, 0.5, 1.8);
    return lin * pow(g, 2.0);
}

// =============================================================================
// SECTION 4: NPGS-Style Kerr Spiral Filament Accretion Disk Coupled to Live SPH
// =============================================================================

void sample_npgs_sph_disk_segment(
    vec4 X0, vec4 X1,
    vec4 P_cov0, vec4 P_cov1,
    float E_conserved,
    float PhysicalSpinA,
    float r_isco,
    float r_horizon,
    float theta_in_shell,
    float jitter,
    float beaming_strength,
    float bh_time,
    uint color_mode,
    inout vec4 accum
) {
    float ext_xz = pc.vol_extents.x;
    float ext_y  = pc.vol_extents.y;
    vec3 p0 = X0.xyz;
    vec3 p1 = X1.xyz;

    // Fast slab/box reject outside the accretion-disk region
    float max_y = min(ext_y, 2.8);
    if (min(p0.y, p1.y) > max_y || max(p0.y, p1.y) < -max_y) return;
    if (min(abs(p0.x), abs(p1.x)) > ext_xz && sign(p0.x) == sign(p1.x)) return;
    if (min(abs(p0.z), abs(p1.z)) > ext_xz && sign(p0.z) == sign(p1.z)) return;

    float seg_len = length(p1 - p0);
    if (seg_len < 1e-5) return;

    // Disk bounds in Rs units matching CaeloSPH's live SPH accretion disk (r_in ~ 2.7..3.1 Rs, r_out ~ 16 Rs)
    float InterRadius = max(r_isco, r_horizon * 1.18);
    float OuterRadius = ext_xz * 0.94;
    float Thin   = 0.42;
    float Hopper = 0.045;

    int sub_steps = clamp(int(ceil(seg_len / 0.16)), 1, 6);
    float ds = seg_len / float(sub_steps);

    for (int s = 0; s < sub_steps; ++s) {
        if (accum.a > 0.992) break;
        float t = (float(s) + jitter) / float(sub_steps);
        vec4 SampleX = mix(X0, X1, t);
        vec3 SamplePos = SampleX.xyz;
        float PosR = KerrSchildRadius(SamplePos, PhysicalSpinA);
        float PosY = SamplePos.y;

        if (PosR <= InterRadius || PosR >= OuterRadius) continue;

        // NPGS flared funnel + Shape(x, 0.9, 1.5) vertical envelope
        float rho_xz = length(SamplePos.xz);
        float GeometricThin = Thin + max(0.0, (rho_xz - 3.0) * Hopper);
        float x = clamp((PosR - InterRadius) / max(1e-5, OuterRadius - InterRadius), 0.0, 1.0);
        float DenAndThiFactor = Shape(x, 0.9, 1.5);
        float ThicknessCap = max(0.05, GeometricThin * DenAndThiFactor * 1.45);
        if (abs(PosY) >= ThicknessCap) continue;

        // Sample live GPU SPH 3D particle volume (density + temperature)
        vec3 uvw = vec3(
            (SamplePos.x / ext_xz) * 0.5 + 0.5,
            (SamplePos.y / ext_y)  * 0.5 + 0.5,
            (SamplePos.z / ext_xz) * 0.5 + 0.5
        );
        vec4 vox = textureLod(u_sph_volume, clamp(uvw, vec3(0.0), vec3(1.0)), 0.0);
        float sph_dens = vox.r;
        // Require real SPH plasma presence (smooth floor inside dense inner ISCO shear layer so
        // tidal/orbital evolution of SPH particles directly carves & modulates the NPGS filaments!)
        float sph_envelope = smoothstep(0.008, 0.28, sph_dens);
        if (sph_envelope <= 1e-4) continue;

        float EmissionTime = bh_time + SampleX.w * 0.15;

        // NPGS perturbed disk thickness (ridges & valleys across the plasma surface)
        float NoiseLevel = max(0.0, 1.8 - 0.5 * GeometricThin);
        float RotPosR_Thick = PosR + 0.14 * EmissionTime;
        float PosLogTheta = Vec2ToTheta(SamplePos.zx, vec2(cos(-2.0 * log(max(1e-4, PosR))), sin(-2.0 * log(max(1e-4, PosR)))));
        float ThickNoise = GenerateAccretionDiskNoise(vec3(1.5 * PosLogTheta, RotPosR_Thick * 0.65, 0.0), -0.5 + NoiseLevel, 1.2 + NoiseLevel, 42.0);
        float PerturbedThickness = max(0.04, GeometricThin * DenAndThiFactor * (0.45 + 0.55 * SoftSaturate(ThickNoise)));
        if (abs(PosY) >= PerturbedThickness) continue;

        // NPGS Kerr inflow spiral angle (exact differential shear without winding breakup)
        float u = sqrt(max(1e-4, PosR));
        float k_cubed = PhysicalSpinA * 0.70710678;
        float SpiralTheta;
        if (abs(k_cubed) < 0.001 * u * u * u) {
            float inv_u = 1.0 / u;
            float eps3 = k_cubed * inv_u * inv_u * inv_u;
            SpiralTheta = -16.9705627 * inv_u * (1.0 - 0.25 * eps3 + 0.142857 * eps3 * eps3);
        } else {
            float k = sign(k_cubed) * pow(abs(k_cubed), 0.33333333);
            float logTerm = (PosR - k * u + k * k) / max(1e-6, (u + k) * (u + k));
            SpiralTheta = (5.6568542 / k) * (0.5 * log(max(1e-6, logTerm)) + 1.7320508 * (atan(2.0 * u - k, 1.7320508 * k) - 1.5707963));
        }

        float PosTheta = Vec2ToTheta(SamplePos.zx, vec2(cos(-SpiralTheta), sin(-SpiralTheta)));
        float RotPosR = PosR + 0.22 * EmissionTime;

        // NPGS sheared spiral plasma filaments + azimuthal seam stitching at -pi..+pi
        float theta_scale = 0.024 * pow(OuterRadius, 0.75);
        float filament = GenerateAccretionDiskNoise(
            vec3(0.18 * RotPosR, 0.25 * PosY, theta_scale * PosTheta),
            NoiseLevel + 0.8, NoiseLevel + 2.8, 52.0);
        if (PosTheta + kPi < 0.1 * kPi) {
            float bf = (PosTheta + kPi) / (0.1 * kPi);
            float f_wrap = GenerateAccretionDiskNoise(
                vec3(0.18 * RotPosR, 0.25 * PosY, theta_scale * (PosTheta + 2.0 * kPi)),
                NoiseLevel + 0.8, NoiseLevel + 2.8, 52.0);
            filament = mix(f_wrap, filament, bf);
        }

        // Secondary rotating spiral density wave modulation (NPGS outer spiral arms)
        float spir_wave = GenerateAccretionDiskNoise(
            vec3(0.14 * (PosR - 0.35 * EmissionTime - 0.14 * OuterRadius * PosLogTheta), 0.22 * PosY, 0.032 * OuterRadius * PosLogTheta),
            NoiseLevel + 0.6, NoiseLevel + 2.2, 40.0);
        if (PosLogTheta + kPi < 0.1 * kPi) {
            float bf2 = (PosLogTheta + kPi) / (0.1 * kPi);
            float s_wrap = GenerateAccretionDiskNoise(
                vec3(0.14 * (PosR - 0.35 * EmissionTime - 0.14 * OuterRadius * (PosLogTheta + 2.0 * kPi)), 0.22 * PosY, 0.032 * OuterRadius * (PosLogTheta + 2.0 * kPi)),
                NoiseLevel + 0.6, NoiseLevel + 2.2, 40.0);
            spir_wave = mix(s_wrap, spir_wave, bf2);
        }
        filament *= mix(0.65, clamp(0.65 + 0.85 * spir_wave, 0.35, 2.4), smoothstep(0.15, 0.65, x));

        // Exact Kerr-Schild relativistic Doppler + gravitational frequency shift (NPGS DiskColor)
        vec4 SampleP_cov = mix(P_cov0, P_cov1, t);
        float Omega = GetKeplerianAngularVelocity(max(InterRadius, PosR), PhysicalSpinA);
        float inv_r = 1.0 / max(1e-4, PosR);
        float g_tt     = -(1.0 - inv_r);
        float g_tphi   = -PhysicalSpinA * inv_r;
        float g_phiphi = PosR * PosR + PhysicalSpinA * PhysicalSpinA * (1.0 + inv_r);
        float norm_metric = g_tt + 2.0 * Omega * g_tphi + Omega * Omega * g_phiphi;
        float u_t = inversesqrt(max(0.015, -norm_metric));

        float P_phi = -SamplePos.x * SampleP_cov.z + SamplePos.z * SampleP_cov.x;
        float E_emit = u_t * (E_conserved - Omega * P_phi);
        if (E_emit <= 1e-4) continue;
        float FreqRatio = clamp(1.0 / E_emit, 0.22, 2.6);
        float eff_g = mix(1.0, FreqRatio, beaming_strength);

        // Blend NPGS Shakura-Sunyaev temperature curve with live GPU SPH particle temperature!
        float ss_factor = pow(InterRadius / PosR, 0.75) * pow(max(0.02, 1.0 - sqrt(InterRadius / PosR) * 0.82), 0.25);
        float ss_temp = 13500.0 * ss_factor + 1400.0;
        float sph_temp = (vox.g > 500.0) ? vox.g : ss_temp;
        float disk_temp = mix(ss_temp, sph_temp, 0.55);

        // NPGS Photon-ring brightness & color-temperature blueshift
        float ring_factor = clamp(0.32 * theta_in_shell - 0.08, 0.0, 1.0);
        float vision_temp = disk_temp * pow(eff_g, 0.88) * (1.0 + 1.15 * ring_factor);

        vec3 spectrum_col;
        if (color_mode == 2u) {
            spectrum_col = viridis(clamp(Omega * PosR * 1.9, 0.0, 1.0));
        } else if (color_mode == 3u) {
            spectrum_col = viridis(clamp(log(sph_dens * 3.5 + 1.0) * 0.65, 0.0, 1.0));
        } else {
            spectrum_col = KelvinToRgb(clamp(vision_temp, 550.0, 42000.0));
        }

        // NPGS vertical radiative profile: dark absorbing dust midplane + blazing luminous corona surface!
        float RelHeight = clamp(abs(PosY) / PerturbedThickness, 0.0, 1.0);
        float VerticalMix = 1.0 - RelHeight;
        float midplane_to_surface = 0.22 + 1.95 * sqrt(RelHeight * RelHeight + 0.002);

        // NPGS inner-edge brightening + outer taper
        float inner_ratio = 1.0 - clamp(5.0 * x, 0.0, 1.0);
        float inner_boost = 1.0 + 2.4 * inner_ratio * inner_ratio;
        float outer_fade = min(1.0, 1.35 * (1.0 - x));

        // Combine NPGS volumetric density with live SPH density modulation
        float sph_mod = mix(0.45, 1.65, clamp(sph_dens * 0.85, 0.0, 1.0)) * sph_envelope;
        float local_dens = DenAndThiFactor * VerticalMix * sph_mod;

        float lum_curve = pow(clamp(disk_temp / 6800.0, 0.14, 3.2), 1.35);
        float beam_gain = pow(eff_g, 3.1) * (1.0 + 2.2 * ring_factor);

        vec3 step_emit = spectrum_col * (filament * local_dens * midplane_to_surface * lum_curve * beam_gain * inner_boost * outer_fade * 2.1 * ds);
        float step_alpha = 1.0 - exp(-filament * local_dens * local_dens * inner_boost * 1.35 * ds);

        float trans = 1.0 - accum.a;
        accum.rgb += trans * step_emit;
        accum.a   += trans * step_alpha;
    }
}

void main() {
    vec3 dir_world = normalize(
        pc.cam_fwd_tan.xyz +
        pc.cam_right_asp.xyz * (v_ndc.x * pc.cam_right_asp.w * pc.cam_fwd_tan.w) -
        pc.cam_up_exp.xyz * (v_ndc.y * pc.cam_fwd_tan.w)
    );

    float R_s = max(pc.cam_pos_rs.w, 1e-4);
    float spin_star = clamp(pc.bh_pos_spin.w, -0.985, 0.985);
    float PhysicalSpinA = spin_star * CONST_M;
    float HorizonDiscrim = max(0.0, 0.25 - PhysicalSpinA * PhysicalSpinA);
    float EventHorizonR = 0.5 + sqrt(HorizonDiscrim);

    // Bardeen-Press-Teukolsky prograde ISCO radius (M = 0.5 -> R_s = 1.0)
    float a2 = spin_star * spin_star;
    float abs_a = abs(spin_star);
    float cbrt1 = pow(max(1e-6, 1.0 - a2), 1.0 / 3.0);
    float Z1 = 1.0 + cbrt1 * (pow(1.0 + abs_a, 1.0 / 3.0) + pow(max(0.0, 1.0 - abs_a), 1.0 / 3.0));
    float Z2 = sqrt(3.0 * a2 + Z1 * Z1);
    float root_isco = sqrt(max(0.0, (3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2)));
    float r_isco = 0.5 * (3.0 + Z2 - sign(spin_star) * root_isco);

    vec3 RayPosLocal = world_to_ks((pc.cam_pos_rs.xyz - pc.bh_pos_spin.xyz) / R_s);
    vec3 RayDirLocal = normalize(world_to_ks(dir_world));

    float RaymarchingBoundary = 48.0;
    float dist_cam = length(RayPosLocal);
    vec4 X = vec4(RayPosLocal, 0.0);

    bool should_march = true;
    bool hit_sky = false;

    if (dist_cam > RaymarchingBoundary) {
        vec3 O = RayPosLocal;
        vec3 D = RayDirLocal;
        float R = RaymarchingBoundary - 0.5;
        float b = dot(O, D);
        float c = dot(O, O) - R * R;
        float delta = b * b - c;
        if (delta < 0.0) {
            should_march = false;
            hit_sky = true;
        } else {
            float sq = sqrt(delta);
            float tEnter = -b - sq;
            float tExit  = -b + sq;
            if (tExit <= 0.0) {
                should_march = false;
                hit_sky = true;
            } else if (tEnter > 0.0) {
                X.xyz = O + D * tEnter;
                X.w -= tEnter;
            }
        }
    }

    vec4 Result = vec4(0.0);
    float quality = clamp(pc.render_params.y, 0.5, 2.0);
    float beaming = clamp(pc.render_params.z, 0.0, 1.5);
    float bh_time = pc.render_params.w;
    uint color_mode = uint(pc.vol_extents.z + 0.5);
    float jitter = Hash12(gl_FragCoord.xy + fract(bh_time * 3.17) * 17.0);

    vec3 EscapeDirWorld = dir_world;
    float EscapeShift = 1.0;

    if (should_march) {
        float fade_dist = max(12.0, RaymarchingBoundary - 14.0);
        float GravityFade = CubicInterpolate(clamp(1.0 - (length(X.xyz) - fade_dist) / (RaymarchingBoundary - fade_dist), 0.0, 1.0));

        vec4 P_cov = GetInitialMomentum(RayDirLocal, X, PhysicalSpinA, GravityFade);
        float E_conserved = -P_cov.w;

        KerrGeometry geo;
        ComputeGeometryScalars(X.xyz, PhysicalSpinA, GravityFade, geo);

        int max_steps = int((170.0 + 180.0 * a2) * quality);
        float lastR = geo.r;
        float lastDr = 0.0;
        int turning_counts = 0;
        float theta_in_shell = 0.0;

        for (int step_i = 0; step_i < max_steps; ++step_i) {
            float d_bh = length(X.xyz);
            if (d_bh > RaymarchingBoundary) {
                hit_sky = true;
                break;
            }

            if (geo.r < EventHorizonR * 1.015) {
                hit_sky = false;
                break;
            }

            State s0; s0.X = X; s0.P = P_cov;
            State k1 = GetDerivativesAnalytic(s0, PhysicalSpinA, GravityFade, geo);

            float curDr = dot(geo.grad_r, k1.X.xyz);
            if (step_i > 0 && curDr * lastDr < 0.0) turning_counts++;
            lastDr = curDr;

            if (turning_counts > 2) {
                hit_sky = false;
                break;
            }

            vec4 P_contra = RaiseIndex(P_cov, geo);
            if (P_contra.w > 12000.0 * quality) {
                hit_sky = false;
                break;
            }

            float rho = length(X.xz);
            float dist_ring = sqrt(X.y * X.y + pow(rho - abs(PhysicalSpinA), 2.0));
            float vel_mag = length(k1.X);
            float force_mag = length(k1.P);
            float mom_mag = length(P_cov);

            float step_geo = dist_ring / (vel_mag + 1e-9);
            float step_force = mom_mag / (force_mag + 1e-15);
            float dLambda = clamp(0.45 * min(step_geo, step_force) / quality, 1e-5, 2.5);

            GravityFade = CubicInterpolate(clamp(1.0 - (d_bh - fade_dist) / (RaymarchingBoundary - fade_dist), 0.0, 1.0));

            vec4 LastX = X;
            vec4 LastP_cov = P_cov;

            StepGeodesicRK4_Optimized(X, P_cov, E_conserved, -dLambda, PhysicalSpinA, GravityFade, k1);
            ComputeGeometryScalars(X.xyz, PhysicalSpinA, GravityFade, geo);

            vec3 step_vec = X.xyz - LastX.xyz;
            float step_len = length(step_vec);
            float drdl = (geo.r - lastR) / max(step_len, 1e-6);

            // NPGS spin-asymmetric photon shell winding accumulator
            float rotfact = clamp(1.0 + 0.6 * dot(-step_vec, vec3(X.z, 0.0, -X.x)) / max(step_len * max(length(X.xz), 1e-4), 1e-6) * spin_star, 0.0, 2.0);
            if (geo.r < 1.65 + pow(abs_a, 0.6667)) {
                theta_in_shell += step_len / max(0.25, 0.5 * (lastR + geo.r)) / (1.0 + 800.0 * drdl * drdl) * rotfact;
            }

            if (lastR >= EventHorizonR && geo.r < EventHorizonR) {
                hit_sky = false;
                break;
            }

            sample_npgs_sph_disk_segment(
                LastX, X,
                LastP_cov, P_cov,
                E_conserved,
                PhysicalSpinA,
                r_isco,
                EventHorizonR,
                theta_in_shell,
                jitter,
                beaming,
                bh_time,
                color_mode,
                Result
            );

            lastR = geo.r;
            if (Result.a > 0.992) {
                hit_sky = false;
                break;
            }
        }

        if (hit_sky) {
            KerrGeometry geo_sky;
            ComputeGeometryScalars(X.xyz, PhysicalSpinA, GravityFade, geo_sky);
            vec4 P_up_sky = RaiseIndex(P_cov, geo_sky);
            vec3 esc_ks = normalize(-P_up_sky.xyz);
            if (!any(isnan(esc_ks)) && !any(isinf(esc_ks))) {
                EscapeDirWorld = normalize(ks_to_world(esc_ks));
            }
            EscapeShift = clamp(1.0 / max(1e-6, abs(E_conserved)), 0.4, 2.2);
        }
    }

    vec3 hdr = Result.rgb * pc.cam_up_exp.w;
    if (hit_sky) {
        vec3 bg = sample_sky_world(EscapeDirWorld, EscapeShift);
        // NPGS wavelength-dependent dust reddening through semi-transparent outer disk
        vec3 dust_trans = vec3(
            pow(max(0.0, 1.0 - Result.a), 1.0),
            pow(max(0.0, 1.0 - Result.a), 1.6),
            pow(max(0.0, 1.0 - Result.a), 2.5)
        );
        hdr += dust_trans * bg;
    }

    // ACES Filmic tone mapping preserves rich NPGS fiery amber/gold/blue-white contrast
    vec3 x_tm = hdr;
    vec3 mapped = clamp((x_tm * (2.51 * x_tm + 0.03)) / (x_tm * (2.43 * x_tm + 0.59) + 0.14), 0.0, 1.0);
    out_color = vec4(linear_to_srgb(mapped), 1.0);
}
