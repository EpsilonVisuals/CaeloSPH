#version 460

layout(std430, set = 0, binding = 0) readonly buffer PosMassBuf  { vec4 pos_mass[]; };
layout(std430, set = 0, binding = 1) readonly buffer VelHBuf     { vec4 vel_h[]; };
layout(std430, set = 0, binding = 2) readonly buffer ThermoBuf   { vec4 thermo[]; };
layout(std430, set = 0, binding = 3) readonly buffer MatFlagsBuf { uvec4 mat_flags[]; };
layout(std430, set = 0, binding = 4) readonly buffer VisualBuf   { vec4 visual[]; };

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 cam_pos_size;    // xyz = camera pos, w = particle size scale
    vec4 cam_right_znear; // xyz = camera right, w = near plane
    vec4 cam_up_zfar;     // xyz = camera up, w = far plane
    vec4 cam_fwd_pad;     // xyz = camera forward, w = radius_multiplier
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_sphere;   // x = center view z, y = sphere radius, z = znear, w = zfar
layout(location = 2) out flat uint v_meta;

const vec2 kQuad[6] = vec2[](
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
);

float ref_solid_rho_norm(uint mat_id) {
    if (mat_id == 1u) return  7800.0 / 23098.0;
    if (mat_id == 2u) return   917.0 / 23098.0;
    if (mat_id == 4u) return 19300.0 / 23098.0;
    return 2700.0 / 23098.0;
}

void main() {
    uint idx = uint(gl_InstanceIndex);
    vec4 vis = visual[idx];
    uint tex_id = uint(floor(vis.w));
    if (tex_id >= 5u) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    vec4 pm = pos_mass[idx];
    uvec4 mf = mat_flags[idx];
    vec3 rel_pos = pm.xyz - pc.cam_pos_size.xyz;
    float center_z = dot(rel_pos, pc.cam_fwd_pad.xyz);

    float rho0 = ref_solid_rho_norm(mf.x);
    float r_solid = pow(max(pm.w / (4.18879 * rho0), 1e-9), 1.0 / 3.0);
    float radius = r_solid * pc.cam_fwd_pad.w * pc.cam_pos_size.w;

    if (center_z <= pc.cam_right_znear.w + radius * 0.25) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    vec2 corner = kQuad[gl_VertexIndex];
    v_uv = corner;

    // Inflate billboard slightly to cover perspective silhouette of sphere
    vec3 world_pos = rel_pos + (pc.cam_right_znear.xyz * corner.x + pc.cam_up_zfar.xyz * corner.y) * radius;
    gl_Position = pc.view_proj * vec4(world_pos, 1.0);

    v_sphere = vec4(center_z, radius, pc.cam_right_znear.w, pc.cam_up_zfar.w);
    v_meta   = (tex_id & 0xFFu) | ((mf.y & 0xFFu) << 8u) | ((mf.x & 0xFFu) << 16u);
}
