#version 450
// A rectangle (NDC, y down) at a depth, in a colour, all from push constants.

layout(push_constant) uniform _push {
    vec4 rect;
    vec4 color;
    vec4 depth;
} pc;

const vec2 corners[6] = vec2[](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
    vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
);

void main() {
    vec2 c = corners[gl_VertexIndex];
    gl_Position = vec4(mix(pc.rect.xy, pc.rect.zw, c), pc.depth.x, 1.0);
}
