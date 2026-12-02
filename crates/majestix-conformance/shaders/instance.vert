#version 450
// Unit-square corners per vertex, a left edge, width and colour per
// instance; blue tells the instance index (first instance included).

layout(location = 0) in vec2 corner;
layout(location = 1) in vec2 span;
layout(location = 2) in vec4 color;

layout(location = 0) out vec4 c;

void main() {
    c = vec4(color.rg, float(gl_InstanceIndex) * 0.2, 1.0);
    gl_Position = vec4(span.x + corner.x * span.y, corner.y * 2.0 - 1.0, 0.0, 1.0);
}
