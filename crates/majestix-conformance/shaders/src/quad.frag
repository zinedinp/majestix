#version 450

layout(push_constant) uniform _push {
    vec4 rect;
    vec4 color;
    vec4 depth;
} pc;

layout(location = 0) out vec4 o;

void main() {
    o = pc.color;
}
