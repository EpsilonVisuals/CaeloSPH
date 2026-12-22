#version 460

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_sphere;
layout(location = 2) in flat uint v_meta;

layout(location = 0) out float out_lin_depth;
layout(location = 1) out uint  out_meta;

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;

    float nz = sqrt(max(0.0, 1.0 - r2));
    float z_hit = max(v_sphere.z + 1e-4, v_sphere.x - nz * v_sphere.y);

    // Exact Vulkan [0, 1] perspective depth matching Camera::view_proj_relative
    float zn = v_sphere.z;
    float zf = v_sphere.w;
    float a = zf / (zf - zn);
    float b = -(zf * zn) / (zf - zn);
    gl_FragDepth = clamp(a + b / z_hit, 0.0, 1.0);

    out_lin_depth = z_hit;
    out_meta      = v_meta;
}
