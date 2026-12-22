#version 460

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_init_dir;
layout(location = 2) in vec4 v_phys;
layout(location = 3) in flat uvec4 v_meta;
layout(location = 4) in vec3 v_cam_right;
layout(location = 5) in vec3 v_cam_up;
layout(location = 6) in vec3 v_cam_fwd;
layout(location = 7) in vec3 v_sun_dir;
layout(location = 8) in vec2 v_exp_fade;

layout(location = 0) out vec4 out_color;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0,0,0));
    float n100 = hash31(i + vec3(1,0,0));
    float n010 = hash31(i + vec3(0,1,0));
    float n110 = hash31(i + vec3(1,1,0));
    float n001 = hash31(i + vec3(0,0,1));
    float n101 = hash31(i + vec3(1,0,1));
    float n011 = hash31(i + vec3(0,1,1));
    float n111 = hash31(i + vec3(1,1,1));
    return mix(
        mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
        mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
        f.z);
}

float fbm(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * noise3(p);
        p = p * 2.08 + vec3(5.2, 1.3, 9.7);
        a *= 0.5;
    }
    return v;
}

vec3 blackbody(float kelvin) {
    float t = clamp((kelvin - 900.0) / 8500.0, 0.0, 1.0);
    vec3 c0 = vec3(0.85, 0.14, 0.02);
    vec3 c1 = vec3(1.00, 0.48, 0.08);
    vec3 c2 = vec3(1.00, 0.88, 0.55);
    vec3 c3 = vec3(0.82, 0.92, 1.00);
    if (t < 0.30) return mix(c0, c1, t / 0.30);
    if (t < 0.65) return mix(c1, c2, (t - 0.30) / 0.35);
    return mix(c2, c3, (t - 0.65) / 0.35);
}

vec3 viridis(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 a = vec3(0.11, 0.14, 0.44);
    vec3 b = vec3(0.18, 0.72, 0.85);
    vec3 c = vec3(0.96, 0.91, 0.42);
    return (t < 0.5) ? mix(a, b, t * 2.0) : mix(b, c, (t - 0.5) * 2.0);
}

vec3 sample_planet_albedo(uint tex_id, vec3 udir, float shell_frac, uint mat_id) {
    if (shell_frac < 0.80) {
        if (mat_id == 1u) return vec3(0.50, 0.46, 0.44);
        return vec3(0.34, 0.27, 0.23);
    }

    vec3 p = normalize(udir + vec3(1e-5));
    if (tex_id == 0u) {
        float cont = fbm(p * 2.4 + vec3(1.7, 0.4, 2.9));
        float detail = fbm(p * 7.5 + vec3(4.1, 2.3, 1.1));
        float lat = abs(p.z);
        vec3 ocean = mix(vec3(0.03, 0.14, 0.36), vec3(0.06, 0.28, 0.52), smoothstep(0.35, 0.52, cont));
        vec3 land  = mix(vec3(0.16, 0.35, 0.15), vec3(0.56, 0.48, 0.31), smoothstep(0.42, 0.72, detail));
        vec3 surf  = (cont > 0.50) ? land : ocean;
        float ice  = smoothstep(0.76, 0.88, lat + (detail - 0.5) * 0.15);
        surf = mix(surf, vec3(0.88, 0.93, 0.98), ice);
        float clouds = smoothstep(0.54, 0.76, fbm(p * 3.6 + vec3(9.2, 1.5, 4.4)));
        return mix(surf, vec3(0.96, 0.98, 1.00), clouds * 0.76);
    } else if (tex_id == 1u || tex_id == 3u) {
        float base = fbm(p * 3.5 + vec3(3.1, 7.4, 1.2));
        float craters = fbm(p * 12.0 + vec3(0.5, 5.2, 8.1));
        float shade = 0.28 + 0.36 * base - 0.16 * smoothstep(0.58, 0.75, craters);
        vec3 tint = (tex_id == 1u) ? vec3(0.96, 0.92, 0.88) : vec3(0.92, 0.93, 0.95);
        return tint * clamp(shade, 0.14, 0.78);
    } else if (tex_id == 2u) {
        float n = fbm(p * 3.2 + vec3(2.2, 1.1, 6.3));
        vec3 col = mix(vec3(0.42, 0.19, 0.11), vec3(0.78, 0.40, 0.22), n);
        float polar = smoothstep(0.84, 0.93, abs(p.z));
        return mix(col, vec3(0.92, 0.90, 0.88), polar);
    } else if (tex_id == 4u) {
        float swirl = fbm(p * 4.0) * 0.35;
        float band = 0.5 + 0.5 * sin(p.z * 18.0 + swirl * 6.0);
        return mix(vec3(0.68, 0.50, 0.36), vec3(0.88, 0.82, 0.72), band);
    }
    return blackbody(v_phys.x);
}

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;

    float temp_K    = v_phys.x;
    float speed     = v_phys.y;
    float density   = v_phys.z;
    uint  tex_id    = uint(floor(v_phys.w));
    float shell     = fract(v_phys.w);
    uint  mat_id    = v_meta.x;
    uint  pass_mode = v_meta.z;
    uint  mode      = v_meta.w;
    float exposure  = v_exp_fade.x;
    float fade      = v_exp_fade.y;

    // Pass 1: Soft Additive Luminous Plumes / Gas / Stars (depthWrite = OFF)
    if (pass_mode == 1u) {
        float gaussian = exp(-r2 * 4.8) * pow(1.0 - r2, 1.5);
        vec3 col;
        if (tex_id >= 5u) {
            col = (mode == 2u) ? viridis(speed / 1.8)
                : (mode == 3u) ? viridis((log(max(density, 1e-4)) + 5.0) / 6.0)
                : blackbody(temp_K);
            // Keep dense galactic nuclei smooth without clipping while tidal arms remain luminous
            float star_gain = (shell < 0.35) ? 0.34 : 0.52;
            vec3 hdr = col * gaussian * exposure * star_gain;
            out_color = vec4(hdr / (vec3(1.0) + hdr * 0.40), gaussian * 0.80);
        } else {
            // Soft fiery impact vapor / plasma cloud around shock-heated planetary particles
            col = blackbody(temp_K);
            float intensity = gaussian * fade * 0.55 * exposure;
            out_color = vec4(col * intensity, intensity);
        }
        return;
    }

    // Pass 0: Opaque Solid/Molten Planetary Particles (blend = OFF, depthWrite = ON -> ZERO black outlines!)
    float nz = sqrt(max(0.0, 1.0 - r2));
    vec3 surf_normal = normalize(v_cam_right * v_uv.x + v_cam_up * v_uv.y + v_cam_fwd * nz);

    // Strongly favor macro spherical normal so intact planets shade smoothly instead of marble-like scales
    vec3 macro_n = normalize(v_init_dir + vec3(1e-5));
    vec3 lit_normal = normalize(mix(surf_normal, macro_n, 0.84));

    float ndotl = dot(lit_normal, normalize(v_sun_dir));
    float diffuse = smoothstep(-0.10, 0.88, ndotl);
    float ambient = 0.045;

    vec3 albedo = vec3(0.6);
    if (mode == 0u) {
        albedo = sample_planet_albedo(tex_id, v_init_dir, shell, mat_id);
    } else if (mode == 1u) {
        albedo = blackbody(temp_K);
    } else if (mode == 2u) {
        albedo = viridis(speed / 1.8);
    } else if (mode == 3u) {
        albedo = viridis((log(max(density, 1e-4)) + 3.0) / 4.0);
    } else {
        if (mat_id == 0u)      albedo = vec3(0.38, 0.82, 0.92);
        else if (mat_id == 1u) albedo = vec3(0.95, 0.65, 0.30);
        else if (mat_id == 2u) albedo = vec3(0.78, 0.92, 1.00);
        else                   albedo = vec3(0.88, 0.68, 0.98);
    }

    vec3 lit = albedo * (ambient + diffuse * 1.15);

    // Subtle atmospheric limb glow on sunlit Earth outer shell
    if (mode == 0u && tex_id == 0u && shell > 0.85) {
        float limb = pow(1.0 - clamp(dot(macro_n, v_cam_fwd), 0.0, 1.0), 2.8) * smoothstep(-0.08, 0.45, ndotl);
        lit += vec3(0.22, 0.56, 0.98) * limb * 0.65;
    }

    // Incandescent lava glow directly on hot molten rock fragments
    float hot_start = (shell > 0.80) ? 1050.0 : 5200.0;
    float glow_t = smoothstep(hot_start, hot_start + 3500.0, temp_K);
    vec3 emission = blackbody(temp_K) * glow_t * (0.9 + 1.8 * glow_t);

    vec3 hdr = (lit + emission) * exposure;
    vec3 mapped = hdr / (vec3(1.0) + hdr * 0.38);
    out_color = vec4(mapped, 1.0);
}
