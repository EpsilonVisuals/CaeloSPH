#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec4 in_color;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 cam_pos;
} pc;

layout(location = 0) out vec4 v_color;

void main() {
    vec3 rel = in_pos - pc.cam_pos.xyz;
    gl_Position = pc.view_proj * vec4(rel, 1.0);
    v_color = in_color;
}
