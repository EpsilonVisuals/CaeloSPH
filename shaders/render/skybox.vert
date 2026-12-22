#version 460

layout(location = 0) out vec2 v_ndc;

void main() {
    // Full-screen triangle at far plane (z = 1.0)
    vec2 pos = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0,
                    (gl_VertexIndex == 2) ? 3.0 : -1.0);
    v_ndc = pos;
    gl_Position = vec4(pos, 1.0, 1.0);
}
