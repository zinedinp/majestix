#version 450
// One triangle, a colour per corner, from the vertex index alone.
const vec2 corners[3] = vec2[](vec2(0.0, -0.8), vec2(0.8, 0.8), vec2(-0.8, 0.8));
const vec3 colors[3] = vec3[](vec3(1.0, 0.2, 0.2), vec3(0.2, 1.0, 0.2), vec3(0.2, 0.2, 1.0));
layout(location = 0) out vec3 color;
void main() {
    color = colors[gl_VertexIndex];
    gl_Position = vec4(corners[gl_VertexIndex], 0.5, 1.0);
}
