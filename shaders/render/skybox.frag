#version 460

layout(set = 0, binding = 0) uniform sampler2D u_starmap;

layout(push_constant) uniform Push {
    vec4 cam_fwd_tan;    // xyz = forward, w = tan(fov/2)
    vec4 cam_right_asp;  // xyz = right, w = aspect
    vec4 cam_up_exp;     // xyz = up, w = sky intensity (negative => procedural fallback)
} pc;

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

vec3 linear_to_srgb(vec3 c) {
    c = max(c, vec3(0.0));
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

void main() {
    // Reconstruct world ray direction (Vulkan NDC Y is down -> negate v_ndc.y)
    vec3 dir = normalize(
        pc.cam_fwd_tan.xyz +
        pc.cam_right_asp.xyz * (v_ndc.x * pc.cam_right_asp.w * pc.cam_fwd_tan.w) -
        pc.cam_up_exp.xyz * (v_ndc.y * pc.cam_fwd_tan.w)
    );

    float intensity = abs(pc.cam_up_exp.w);
    if (pc.cam_up_exp.w >= 0.0) {
        // Sample NASA SVS Deep Star Maps 2020 (equirectangular, linear via R8G8B8A8_SRGB)
        // Use textureLod(..., 0.0) to avoid the 1-pixel wrap derivative seam at atan(y, x) = +-pi.
        float u = atan(dir.y, dir.x) * (0.5 / PI) + 0.5;
        float v = acos(clamp(dir.z, -1.0, 1.0)) / PI;
        vec3 lin = textureLod(u_starmap, vec2(u, v), 0.0).rgb;
        // Gentle linear exposure boost so Milky Way dust lanes shine crisply like SpaceSim
        lin *= intensity * 2.2;
        vec3 mapped = lin / (vec3(1.0) + lin * 0.25);
        out_color = vec4(linear_to_srgb(mapped), 1.0);
    } else {
        // Minimal clean fallback if starmap asset is absent
        out_color = vec4(vec3(0.010, 0.014, 0.032) * intensity, 1.0);
    }
}
