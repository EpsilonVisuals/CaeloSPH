#version 460
#include "../common/eos.glsl"

layout(set = 0, binding = 0) uniform sampler2D      u_depth_smooth;
layout(set = 0, binding = 1) uniform usampler2D     u_meta;
layout(set = 0, binding = 2) uniform sampler2D      u_attr_uv;
layout(set = 0, binding = 3) uniform sampler2D      u_attr_phys;
layout(set = 0, binding = 4) uniform sampler2DArray u_planet_maps;
layout(set = 0, binding = 5) readonly buffer PosMassBuf { vec4 pos_mass[]; };
layout(set = 0, binding = 6) readonly buffer NodeBuf    { LbvhNode nodes[]; };

layout(push_constant) uniform Push {
    vec4 cam_pos_tan;    // xyz = camera world pos, w = tan(fov/2)
    vec4 cam_right_asp;  // xyz = camera right, w = aspect
    vec4 cam_up_exp;     // xyz = camera up, w = exposure
    vec4 cam_fwd_near;   // xyz = camera forward, w = znear
    vec4 sun_dir_far;    // xyz = sun dir (unit), w = zfar
    vec4 flags_mode;     // x = color_mode, y = particle_count, z = has_planet_maps, w = shadow_enabled
} pc;

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

vec3 linear_to_srgb(vec3 c) {
    c = max(c, vec3(0.0));
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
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

vec3 reconstruct_rel_pos(ivec2 px, ivec2 dims, float z) {
    vec2 ndc = ((vec2(px) + 0.5) / vec2(dims)) * 2.0 - 1.0;
    vec3 ray = pc.cam_fwd_near.xyz
             + pc.cam_right_asp.xyz * (ndc.x * pc.cam_right_asp.w * pc.cam_pos_tan.w)
             - pc.cam_up_exp.xyz    * (ndc.y * pc.cam_pos_tan.w);
    return ray * z;
}

bool ray_aabb_hit(vec3 ro, vec3 inv_rd, vec3 bmin, vec3 bmax, float t_min, float t_max) {
    vec3 t0 = (bmin - ro) * inv_rd;
    vec3 t1 = (bmax - ro) * inv_rd;
    vec3 lo = min(t0, t1);
    vec3 hi = max(t0, t1);
    float tn = max(t_min, max(lo.x, max(lo.y, lo.z)));
    float tf = min(t_max, min(hi.x, min(hi.y, hi.z)));
    return tf >= tn;
}

// Fast LBVH eclipse shadow ray (Mercury casting shadow onto Earth & impact plumes casting shadows!)
float trace_sun_shadow(vec3 world_pos, vec3 sun_dir) {
    uint n_count = uint(pc.flags_mode.y + 0.5);
    if (pc.flags_mode.w < 0.5 || n_count < 2u) return 1.0;

    vec3 inv_rd = 1.0 / mix(sun_dir, vec3(1e-6), lessThan(abs(sun_dir), vec3(1e-6)));
    float t_min = 0.22; // skip local self-surface neighborhood
    float t_max = 60.0;
    float occ = 0.0;

    uint num_clusters = (n_count + CLUSTER_SIZE - 1u) >> CLUSTER_SHIFT;
    uint leaf_base = (num_clusters > 1u) ? (num_clusters - 1u) : 0u;

    uint stack[48];
    int sp = 0;
    stack[sp++] = (num_clusters > 1u) ? 0u : LEAF_BIT;
    int steps = 0;

    while (sp > 0 && steps < 96) {
        ++steps;
        uint ref = stack[--sp];
        if ((ref & LEAF_BIT) != 0u) {
            uint c = ref & ~LEAF_BIT;
            uint lidx = leaf_base + c;
            vec3 lbmin = nodes[lidx].aabb_min_h.xyz - vec3(0.08);
            vec3 lbmax = nodes[lidx].aabb_max_pad.xyz + vec3(0.08);
            if (!ray_aabb_hit(world_pos, inv_rd, lbmin, lbmax, t_min, t_max)) continue;
            uint start = c << CLUSTER_SHIFT;
            uint end = min(n_count, start + CLUSTER_SIZE);
            for (uint j = start; j < end; ++j) {
                vec3 pj = pos_mass[j].xyz;
                vec3 d = pj - world_pos;
                float proj = dot(d, sun_dir);
                if (proj > t_min && proj < t_max) {
                    vec3 perp = d - sun_dir * proj;
                    float dist2 = dot(perp, perp);
                    float r_occ = 0.075;
                    if (dist2 < r_occ * r_occ) {
                        occ += 0.45 * (1.0 - dist2 / (r_occ * r_occ));
                        if (occ >= 0.96) return 0.04;
                    }
                }
            }
        } else {
            vec3 bmin = nodes[ref].aabb_min_h.xyz - vec3(0.08);
            vec3 bmax = nodes[ref].aabb_max_pad.xyz + vec3(0.08);
            if (ray_aabb_hit(world_pos, inv_rd, bmin, bmax, t_min, t_max)) {
                uvec2 ch = nodes[ref].children_meta.xy;
                if (sp < 46) {
                    stack[sp++] = ch.x;
                    stack[sp++] = ch.y;
                }
            }
        }
    }
    return clamp(1.0 - occ, 0.04, 1.0);
}

void main() {
    ivec2 dims = textureSize(u_depth_smooth, 0);
    ivec2 px = ivec2(gl_FragCoord.xy);

    float z = texelFetch(u_depth_smooth, px, 0).r;
    if (z <= 0.0) discard;

    // Write exact smoothed depth to swapchain depth buffer so Grid & Thermal Plumes occlude cleanly!
    float zn = pc.cam_fwd_near.w;
    float zf = pc.sun_dir_far.w;
    float a = zf / (zf - zn);
    float b = -(zf * zn) / (zf - zn);
    gl_FragDepth = clamp(a + b / z, 0.0, 1.0);

    uint meta   = texelFetch(u_meta, px, 0).r;
    uint tex_id = meta & 0xFFu;
    uint body_id = (meta >> 8u) & 0xFFu;
    uint mat_id = (meta >> 16u) & 0xFFu;

    vec4 uv_w = texelFetch(u_attr_uv, px, 0);
    vec4 ph_w = texelFetch(u_attr_phys, px, 0);
    float inv_w = 1.0 / max(uv_w.w, 1e-5);
    vec3 init_dir = normalize(uv_w.xyz * inv_w + vec3(1e-6));
    vec4 phys = ph_w * inv_w;

    float temp_K  = phys.x;
    float speed   = phys.y;
    float density = phys.z;
    float shell   = phys.w;

    // Reconstruct the normal without crossing body boundaries or invalid depth.
    // At a silhouette, one-sided samples are essential: using an arbitrary
    // camera-axis tangent when a sample jumps can create bright vertical bands.
    vec3 P = reconstruct_rel_pos(px, dims, z);
    vec3 V = normalize(-P);
    ivec2 px_r = min(px + ivec2(1, 0), dims - 1);
    ivec2 px_l = max(px - ivec2(1, 0), ivec2(0));
    ivec2 px_d = min(px + ivec2(0, 1), dims - 1);
    ivec2 px_u = max(px - ivec2(0, 1), ivec2(0));

    float zr = texelFetch(u_depth_smooth, px_r, 0).r;
    float zl = texelFetch(u_depth_smooth, px_l, 0).r;
    float zd = texelFetch(u_depth_smooth, px_d, 0).r;
    float zu = texelFetch(u_depth_smooth, px_u, 0).r;

    // A view-space pixel grows with distance. The cap rejects jumps between
    // disconnected front/back surfaces, without rejecting ordinary limb slopes.
    float footprint = 2.0 * z * pc.cam_pos_tan.w / float(dims.y);
    float max_jump = max(0.035, min(0.25, footprint * 24.0));
    bool ok_r = (px_r != px) && zr > 0.0 && abs(zr - z) < max_jump &&
                (((texelFetch(u_meta, px_r, 0).r >> 8u) & 0xFFu) == body_id);
    bool ok_l = (px_l != px) && zl > 0.0 && abs(zl - z) < max_jump &&
                (((texelFetch(u_meta, px_l, 0).r >> 8u) & 0xFFu) == body_id);
    bool ok_d = (px_d != px) && zd > 0.0 && abs(zd - z) < max_jump &&
                (((texelFetch(u_meta, px_d, 0).r >> 8u) & 0xFFu) == body_id);
    bool ok_u = (px_u != px) && zu > 0.0 && abs(zu - z) < max_jump &&
                (((texelFetch(u_meta, px_u, 0).r >> 8u) & 0xFFu) == body_id);

    vec3 dpdx = vec3(0.0);
    if (ok_r && ok_l) {
        dpdx = (reconstruct_rel_pos(px_r, dims, zr) - reconstruct_rel_pos(px_l, dims, zl)) * 0.5;
    } else if (ok_r) {
        dpdx = reconstruct_rel_pos(px_r, dims, zr) - P;
    } else if (ok_l) {
        dpdx = P - reconstruct_rel_pos(px_l, dims, zl);
    }

    vec3 dpdy = vec3(0.0);
    if (ok_d && ok_u) {
        dpdy = (reconstruct_rel_pos(px_d, dims, zd) - reconstruct_rel_pos(px_u, dims, zu)) * 0.5;
    } else if (ok_d) {
        dpdy = reconstruct_rel_pos(px_d, dims, zd) - P;
    } else if (ok_u) {
        dpdy = P - reconstruct_rel_pos(px_u, dims, zu);
    }

    vec3 normal_raw = cross(dpdy, dpdx);
    bool normal_valid = dot(normal_raw, normal_raw) > 1e-20;
    vec3 N_geom = normal_valid ? normalize(normal_raw) : init_dir;
    if (dot(N_geom, V) < 0.0) N_geom = -N_geom;

    // Screen-space silhouette coverage. The bilateral depth pass preserves
    // the original binary particle mask, so filtering depth alone cannot AA
    // the outline. Use a small tent filter only on exposed silhouettes; do not
    // bleed another body's color across a contact boundary, or delete debris.
    float coverage = 1.0;
    if (min(min(zr, zl), min(zd, zu)) <= 0.0) {
        float mr = float(zr > 0.0);
        float ml = float(zl > 0.0);
        float md = float(zd > 0.0);
        float mu = float(zu > 0.0);
        float mtl = float(texelFetch(u_depth_smooth, ivec2(px_l.x, px_u.y), 0).r > 0.0);
        float mtr = float(texelFetch(u_depth_smooth, ivec2(px_r.x, px_u.y), 0).r > 0.0);
        float mbl = float(texelFetch(u_depth_smooth, ivec2(px_l.x, px_d.y), 0).r > 0.0);
        float mbr = float(texelFetch(u_depth_smooth, ivec2(px_r.x, px_d.y), 0).r > 0.0);
        coverage = (4.0 + 2.0 * (mr + ml + md + mu) + mtl + mtr + mbl + mbr) / 16.0;

    }

    // At the exposed contour the separable depth filter can leave
    // column/row-wise derivatives. Fit a weighted local depth plane in 2D
    // instead of differentiating a single pair of pixels. The regression is
    // centered on the weighted mean so one-sided samples do not bias the fit
    // toward zero depth. Reconstruct a world-space tangent at the actual pixel.
    const int fit_radius = 10;
    ivec2 l = max(px - ivec2(fit_radius, 0), ivec2(0));
    ivec2 r = min(px + ivec2(fit_radius, 0), dims - 1);
    ivec2 u = max(px - ivec2(0, fit_radius), ivec2(0));
    ivec2 d = min(px + ivec2(0, fit_radius), dims - 1);
    float ml = float(texelFetch(u_depth_smooth, l, 0).r > 0.0);
    float mr = float(texelFetch(u_depth_smooth, r, 0).r > 0.0);
    float mu = float(texelFetch(u_depth_smooth, u, 0).r > 0.0);
    float md = float(texelFetch(u_depth_smooth, d, 0).r > 0.0);
    if (ml + mr + mu + md < 4.0 || !normal_valid) {
        float wsum = 0.0;
        vec2 first = vec2(0.0);
        vec3 second = vec3(0.0); // xx, xy, yy
        float zsum = 0.0;
        vec2 xzsum = vec2(0.0);
        vec2 outward = vec2(0.0);
        float support = 0.0;
        float total = 0.0;
        for (int j = -5; j <= 5; ++j) {
            for (int i = -5; i <= 5; ++i) {
                ivec2 q = clamp(px + ivec2(i, j) * 2, ivec2(0), dims - 1);
                vec2 off = vec2(q - px);
                float w = float((6 - abs(i)) * (6 - abs(j)));
                float zq = texelFetch(u_depth_smooth, q, 0).r;
                total += w;
                if (zq <= 0.0) continue;
                support += w;
                outward -= vec2(i, j) * w;
                uint bq = (texelFetch(u_meta, q, 0).r >> 8u) & 0xFFu;
                if (bq != body_id) continue;
                float dz = zq - z;
                float limit = max(0.05, footprint * 100.0);
                if (abs(dz) > limit) continue;
                w *= exp(-2.0 * dz * dz / (limit * limit));
                wsum += w;
                first += off * w;
                second += vec3(off.x * off.x, off.x * off.y, off.y * off.y) * w;
                zsum += dz * w;
                xzsum += off * dz * w;
            }
        }
        support /= total;
        outward /= total;
        if (wsum > 1e-4) {
            vec2 mean = first / wsum;
            vec3 cov = second / wsum - vec3(mean.x * mean.x, mean.x * mean.y, mean.y * mean.y);
            vec2 rhs = xzsum / wsum - mean * (zsum / wsum);
            float det = cov.x * cov.z - cov.y * cov.y;
            if (det > 1e-3) {
                vec2 slope = vec2(cov.z * rhs.x - cov.y * rhs.y,
                                  cov.x * rhs.y - cov.y * rhs.x) / det;
                vec3 ray = P / z;
                vec3 tx = pc.cam_right_asp.xyz * footprint + ray * slope.x;
                vec3 ty = -pc.cam_up_exp.xyz * footprint + ray * slope.y;
                vec3 fit_n = cross(ty, tx);
                if (dot(fit_n, fit_n) > 1e-20) {
                    fit_n = normalize(fit_n);
                    if (dot(fit_n, V) < 0.0) fit_n = -fit_n;
                    float weight = normal_valid ? smoothstep(0.0, 0.17, 1.0 - support) : 1.0;
                    vec3 fitted = mix(N_geom, fit_n, weight);
                    if (dot(fitted, fitted) > 1e-10) N_geom = normalize(fitted);
                }
            }
        }
        // The exact outermost contour approaches a viewing-ray tangent.
        // The broad coverage gradient supplies its azimuth when depths become
        // underconstrained, but the regression dominates inside the silhouette.
        vec3 limb = pc.cam_right_asp.xyz * outward.x - pc.cam_up_exp.xyz * outward.y;
        limb -= V * dot(limb, V);
        if (dot(limb, limb) > 1e-8) {
            vec3 N_limb = normalize(limb);
            float strength = smoothstep(0.12, 0.42, length(outward));
            float amount = strength * 0.60 * smoothstep(0.15, 0.40, 1.0 - support);
            vec3 blended = mix(N_geom, N_limb, amount);
            if (dot(blended, blended) > 1e-10) N_geom = normalize(blended);
        }
    }

    vec3 normal_mix = mix(N_geom, init_dir, 0.12);
    vec3 N = dot(normal_mix, normal_mix) > 1e-10 ? normalize(normal_mix) : N_geom;

    uint mode = uint(pc.flags_mode.x + 0.5);
    vec3 albedo = vec3(0.5);

    if (mode == 0u) {
        if (mat_id == 4u) {
            // Solid 24K metallic Gold (Au) with subtle hammered-ore micro-roughness grain
            float grain = 0.85;
            if (pc.flags_mode.z > 0.5) {
                float u_tex = fract(atan(init_dir.y, init_dir.x) * (0.5 / PI) + 0.5);
                float v_tex = acos(clamp(init_dir.z, -1.0, 1.0)) / PI;
                grain = dot(textureLod(u_planet_maps, vec3(u_tex, v_tex, 3.0), 0.0).rgb, vec3(0.333));
            }
            albedo = mix(vec3(0.76, 0.52, 0.11), vec3(1.00, 0.82, 0.28), clamp(0.45 + 0.9 * grain, 0.0, 1.0));
        } else if (shell < 0.78) {
            // Exposed deep mantle / iron core revealed after crust is ripped open
            albedo = (mat_id == 1u) ? vec3(0.28, 0.24, 0.22) : vec3(0.18, 0.13, 0.10);
        } else if (pc.flags_mode.z > 0.5 && tex_id < 5u) {
            // Sample REAL 2K equirectangular planet texture (linear via R8G8B8A8_SRGB!)
            float u_tex = fract(atan(init_dir.y, init_dir.x) * (0.5 / PI) + 0.5);
            float v_tex = acos(clamp(init_dir.z, -1.0, 1.0)) / PI;
            albedo = textureLod(u_planet_maps, vec3(u_tex, v_tex, float(tex_id)), 0.0).rgb;
        } else {
            albedo = vec3(0.35, 0.52, 0.72);
        }
    } else if (mode == 1u) {
        albedo = blackbody(temp_K);
    } else if (mode == 2u) {
        albedo = viridis(speed / 1.8);
    } else if (mode == 3u) {
        albedo = viridis((log(max(density, 1e-4)) + 3.0) / 4.0);
    } else {
        if (mat_id == 0u)      albedo = vec3(0.22, 0.65, 0.85);
        else if (mat_id == 1u) albedo = vec3(0.85, 0.45, 0.16);
        else if (mat_id == 2u) albedo = vec3(0.60, 0.85, 0.98);
        else if (mat_id == 4u) albedo = vec3(0.98, 0.80, 0.22);
        else                   albedo = vec3(0.75, 0.45, 0.92);
    }

    vec3 L = normalize(pc.sun_dir_far.xyz);
    float ndotl = dot(N, L);
    float shadow = (ndotl > -0.05) ? trace_sun_shadow(pc.cam_pos_tan.xyz + P + N * 0.03, L) : 1.0;

    // Soft planetary terminator + ambient space fill
    float diffuse = smoothstep(-0.08, 0.92, ndotl) * shadow;
    vec3 lit = albedo * (0.018 + diffuse * 1.25);

    // Metallic 24K Gold PBR reflection (sharp solar specular + broad sheen + golden Fresnel rim)
    if (mode == 0u && mat_id == 4u) {
        vec3 H = normalize(L + V);
        float ndoth = max(dot(N, H), 0.0);
        float spec_tight = pow(ndoth, 56.0) * 1.85;
        float spec_broad = pow(ndoth, 10.0) * 0.55;
        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);
        lit = albedo * (0.045 + diffuse * 0.72)
            + vec3(1.00, 0.86, 0.42) * (spec_tight + spec_broad) * smoothstep(-0.05, 0.25, ndotl) * shadow
            + vec3(0.88, 0.64, 0.18) * fresnel * (0.28 + 0.55 * diffuse);
    } else if (mode == 0u && tex_id == 0u && shell > 0.80) {
        // Subtle ocean specular & Rayleigh blue atmospheric rim on Earth
        vec3 H = normalize(L + V);
        float blue_ocean = clamp((albedo.b - max(albedo.r, albedo.g)) * 4.5, 0.0, 1.0);
        float spec = pow(max(dot(N, H), 0.0), 42.0) * blue_ocean * diffuse * 0.45;
        float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.2) * smoothstep(-0.15, 0.45, ndotl) * shadow;
        lit += vec3(0.95, 0.97, 1.0) * spec + vec3(0.18, 0.48, 0.95) * rim * 0.65;
    }

    // Shock-heated molten crust & magma incandescent glow (silicate > 1250 K, molten gold > 1337 K)
    float hot_start = (mat_id == 4u) ? 1337.0 : ((shell > 0.78) ? 1250.0 : 4800.0);
    float glow_t = smoothstep(hot_start, hot_start + 3400.0, temp_K);
    vec3 emission = blackbody(temp_K) * glow_t * (1.2 + 2.8 * glow_t);

    vec3 hdr = (lit + emission) * pc.cam_up_exp.w;
    // Filmic AgX-inspired shoulder roll-off + linear -> sRGB display encoding
    vec3 mapped = hdr / (vec3(1.0) + hdr * 0.30);
    out_color = vec4(linear_to_srgb(mapped), coverage);
}
