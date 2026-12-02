#version 450
// The corners' colour, tinted by a uniform (a descriptor set) and
// scaled by a push constant.
layout(set = 0, binding = 0) uniform Tint { vec4 tint; } u;
layout(push_constant) uniform Push { float brightness; } p;
layout(location = 0) in vec3 color;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = vec4(color * u.tint.rgb * p.brightness, 1.0);
}
