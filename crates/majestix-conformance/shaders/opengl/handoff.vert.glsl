#version 330

out vec2 place;
flat out ivec4 unread;
out vec2 tint;
flat out ivec2 whole;
flat out uvec4 bits;
out mat3 unread_turn;
flat out ivec3 unread_list[2];
out mat3x2 turn;
flat out uint list[2];

void main()
{
    vec2 c = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    place = c;
    unread = ivec4(1);
    tint = vec2(0.0, 1.0);
    whole = ivec2(-2, 3);
    bits = uvec4(1u, 2139095041u, 4294967295u, 2147483648u);
    unread_turn = mat3(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0));
    unread_list = ivec3[](ivec3(1), ivec3(2));
    turn = mat3x2(vec2(1.0, 2.0), vec2(3.0, 4.0), vec2(5.0, 6.0));
    list = uint[](7u, 8u);
    gl_Position = vec4((c * 2.0) - vec2(1.0), 0.0, 1.0);
}

