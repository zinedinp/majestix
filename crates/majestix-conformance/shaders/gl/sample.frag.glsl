#version 330

layout(std140) uniform _s0_b1
{
    vec4 tint;
} u;

uniform sampler2D _s0_b0;

layout(location = 0) out vec4 o;
in vec2 uv;

void main()
{
    o = texture(_s0_b0, uv) * u.tint;
}

