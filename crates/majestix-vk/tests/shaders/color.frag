#version 450
// The uniform's colour times the push constant's.
layout(set = 0, binding = 0) uniform Color { vec4 color; } u;
layout(push_constant) uniform Push { vec4 scale; } p;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = u.color * p.scale;
}
