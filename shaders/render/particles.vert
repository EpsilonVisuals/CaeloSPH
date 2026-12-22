#version 460

layout(std430, set = 0, binding = 0) readonly buffer PosMassBuf { vec4 pos_mass[]; };
layout(std430, set = 0, binding = 1) readonly buffer VelHBuf    { vec4 vel_h[]; };
layout(std430, set = 0, binding = 2) readonly buffer ThermoBuf  { vec4 thermo[]; };
layout(std430, set = 0, binding = 3) readonly buffer MatFlagsBuf{ uvec4 mat_flags[]; };
layout(std430, set = 0, binding = 4) readonly buffer VisualBuf  { vec4 visual[]; };

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 cam_pos_size;   // xyz = camera world pos, w = particle size scale
    vec4 cam_right_mode; // xyz = camera right, w = color mode (0=realistic, 1=temp, 2=vel, 3=density, 4=material)
    vec4 cam_up_exp;     // xyz = camera up, w = exposure
    vec4 sun_dir_flags;  // xyz = sun dir (unit), w = pass_mode (0 = opaque solid/molten, 1 = soft additive vapor/gas/stars)
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec3 v_init_dir;
layout(location = 2) out vec4 v_phys;       // x=temp_K, y=speed, z=density, w=packed_tex_shell
layout(location = 3) out flat uvec4 v_meta; // x=mat_id, y=body_id, z=pass_mode, w=color_mode
layout(location = 4) out vec3 v_cam_right;
layout(location = 5) out vec3 v_cam_up;
layout(location = 6) out vec3 v_cam_fwd;
layout(location = 7) out vec3 v_sun_dir;
layout(location = 8) out vec2 v_exp_fade;   // x=exposure, y=plume area-conserving fade

const vec2 kQuad[6] = vec2[](
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
);

// Reference solid density in Earth-normalized units (rho_ref = 23098 kg/m^3)
float ref_solid_rho_norm(uint mat_id) {
    if (mat_id == 1u) return  7800.0 / 23098.0; // Iron
    if (mat_id == 2u) return   917.0 / 23098.0; // Ice
    if (mat_id == 4u) return 19300.0 / 23098.0; // Gold (Au)
    return 2700.0 / 23098.0;                    // Silicate
}

void main() {
    uint idx = uint(gl_InstanceIndex);
    vec2 corner = kQuad[gl_VertexIndex];
    v_uv = corner;

    vec4 pm  = pos_mass[idx];
    vec4 vh  = vel_h[idx];
    vec4 th  = thermo[idx];
    uvec4 mf = mat_flags[idx];
    vec4 vis = visual[idx];

    uint tex_id = uint(floor(vis.w));
    float shell = fract(vis.w);
    uint pass_mode = uint(pc.sun_dir_flags.w + 0.5); // 0=solid opaque, 1=soft additive plume/gas
    float temp_K = th.z;

    // Cull invisible collisionless dark-matter halo particles (bit 2 = 4u in mat_flags.z)
    if ((mf.z & 4u) != 0u) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    // Cull particles that do not belong to the active pass (zero fragment work!)
    if (pass_mode == 0u) {
        // Opaque pass: skip gas/star presets (tex_id >= 5)
        if (tex_id >= 5u) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
    } else {
        // Soft additive pass: draw gas/star presets OR shock-heated planetary plumes only
        if (tex_id < 5u) {
            float hot_thresh = (shell > 0.80) ? 1250.0 : 5200.0;
            if (temp_K <= hot_thresh) {
                gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                return;
            }
        }
    }

    vec3 rel_pos = pm.xyz - pc.cam_pos_size.xyz;
    float h = max(0.010, vh.w);

    float radius = 0.04;
    float plume_fade = 1.0;

    if (tex_id == 6u) {
        // Roche-lobe interacting star & luminous plasma stream:
        // Visible B0.5 V companion core (flags & 8u) renders at physical stellar radius (~5.99 R_sun = 0.395 sim);
        // SPH plasma particles (donor teardrop, L1 stream, thick disk) scale smoothly with h.
        if ((mf.z & 8u) != 0u) {
            radius = h * 1.95 * pc.cam_pos_size.w;
            plume_fade = 2.0; // Sentinel > 1.5 tells fragment shader to render limb-darkened B0.5 V star!
        } else {
            radius = clamp(h * 0.78, 0.035, 0.24) * pc.cam_pos_size.w;
            plume_fade = clamp(0.12 / max(radius, 0.045), 0.28, 1.0);
        }
    } else if (tex_id >= 5u) {
        // Accretion disk / galaxy luminous particles: clamp max size so sparse outer stars stay crisp
        radius = min(h * 0.55, 0.22) * pc.cam_pos_size.w;
    } else {
        // Physical constant solid/molten radius from mass & reference solid density:
        // prevents ejected rock fragments from inflating when SPH smoothing length h grows!
        float rho0 = ref_solid_rho_norm(mf.x);
        float r_solid = pow(max(pm.w / (4.18879 * rho0), 1e-9), 1.0 / 3.0);

        if (pass_mode == 0u) {
            // Solid/molten fragment: constant physical size (never balloons with adaptive h!)
            radius = r_solid * 1.42 * pc.cam_pos_size.w;
        } else {
            // Soft incandescent vapor/fireball halo around shock-heated particles:
            // allowed mild expansion with h (capped at 3.2x r_solid), with area-conserving fade
            float hot_thresh = (shell > 0.80) ? 1250.0 : 5200.0;
            float heat = clamp((temp_K - hot_thresh) / 3800.0, 0.0, 1.0);
            float r_plume = clamp(h * 0.95, r_solid * 1.3, r_solid * (1.8 + 1.8 * heat));
            radius = r_plume * pc.cam_pos_size.w;
            // Energy conservation: wider vapor cloud becomes softer & more translucent
            plume_fade = heat * pow(r_solid / max(r_plume, 1e-4), 1.15);
        }
    }

    vec3 cam_right = pc.cam_right_mode.xyz;
    vec3 cam_up    = pc.cam_up_exp.xyz;
    vec3 cam_fwd   = normalize(-rel_pos);

    vec3 world_pos = rel_pos + (cam_right * corner.x + cam_up * corner.y) * radius;
    gl_Position = pc.view_proj * vec4(world_pos, 1.0);

    v_init_dir  = vis.xyz;
    v_phys      = vec4(temp_K, length(vh.xyz), th.x, vis.w);
    v_meta      = uvec4(mf.x, mf.y, pass_mode, uint(pc.cam_right_mode.w + 0.5));
    v_cam_right = cam_right;
    v_cam_up    = cam_up;
    v_cam_fwd   = cam_fwd;
    v_sun_dir   = pc.sun_dir_flags.xyz;
    v_exp_fade  = vec2(pc.cam_up_exp.w, plume_fade);
}
