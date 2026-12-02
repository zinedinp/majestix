#version 450
// A texture through set 0, tinted by a uniform buffer of the same set.

layout(set = 0, binding = 0) uniform sampler2D _s0_b0;
layout(set = 0, binding = 1) uniform _s0_b1 {
    vec4 tint;
} u;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;

void main() {
    o = texture(_s0_b0, uv) * u.tint;
}
