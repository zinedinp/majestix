#version 450
// The vertex colour times the texture, both premultiplied.
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 0) out vec4 out_color;
void main() {
    out_color = v_color * texture(tex, v_uv);
}
