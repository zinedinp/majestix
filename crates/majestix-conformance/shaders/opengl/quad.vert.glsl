#version 330

const vec2 _19[6] = vec2[](vec2(0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0));

layout(std140) uniform _push
{
    vec4 rect;
    vec4 color;
    vec4 depth;
} pc;

void main()
{
    vec2 c = _19[gl_VertexID];
    gl_Position = vec4(mix(pc.rect.xy, pc.rect.zw, c), pc.depth.x, 1.0);
}

