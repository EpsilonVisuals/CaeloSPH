#version 460

layout(set = 0, binding = 5) uniform sampler2D  u_lin_depth;
layout(set = 0, binding = 6) uniform usampler2D u_meta;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_init_dir;
layout(location = 2) in vec4 v_phys;
layout(location = 3) in vec2 v_z_rad;
layout(location = 4) in flat uint v_body_id;

layout(location = 0) out vec4 out_uv_weight;   // rgb = weighted init_dir, a = weight
layout(location = 1) out vec4 out_phys_weight; // rgba = weighted (temp, speed, density, shell)

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;

    ivec2 px = ivec2(gl_FragCoord.xy);
    float z_front = texelFetch(u_lin_depth, px, 0).r;
    if (z_front <= 0.0) discard;

    uint meta = texelFetch(u_meta, px, 0).r;
    uint front_body = (meta >> 8u) & 0xFFu;
    if (front_body != v_body_id) discard;

    float nz = sqrt(max(0.0, 1.0 - r2));
    float z_hit = v_z_rad.x - nz * v_z_rad.y * 0.68;
    float dz = z_hit - z_front;
    // Keep depth band tight enough so hot deep-mantle shells never bleed heat through the cold crust
    float shell_thick = v_z_rad.y * 0.85;
    if (abs(dz) > shell_thick) discard;

    // Smooth Wendland-like EWA splat weight in screen & depth space
    float w_xy = (1.0 - r2);
    w_xy = w_xy * w_xy;
    float w_z  = exp(-(dz * dz) / max(1e-7, 2.0 * (0.38 * shell_thick) * (0.38 * shell_thick)));
    float w    = w_xy * w_z + 1e-5;

    out_uv_weight   = vec4(v_init_dir * w, w);
    out_phys_weight = v_phys * w;
}
