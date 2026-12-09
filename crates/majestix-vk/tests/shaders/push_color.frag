#version 450
// The push constant's colour.
layout(push_constant) uniform Push { vec4 color; } p;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = p.color;
}
