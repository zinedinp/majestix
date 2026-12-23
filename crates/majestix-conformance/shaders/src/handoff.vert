#version 450
// A triangle over the target, handing on more than the fragments read, and
// integers whose bits are no ordinary floats.

layout(location = 0) out vec2 place;
layout(location = 1) flat out ivec4 unread;
layout(location = 2) out vec2 tint;
layout(location = 3) flat out ivec2 whole;
layout(location = 4) flat out uvec4 bits;
layout(location = 5) out mat3 unread_turn;
layout(location = 8) flat out ivec3 unread_list[2];
layout(location = 10) out mat3x2 turn;
layout(location = 13) flat out uint list[2];

void main() {
    vec2 c = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    place = c;
    unread = ivec4(1);
    tint = vec2(0.0, 1.0);
    whole = ivec2(-2, 3);
    bits = uvec4(1u, 0x7F800001u, 0xFFFFFFFFu, 0x80000000u);
    unread_turn = mat3(1.0);
    unread_list = ivec3[2](ivec3(1), ivec3(2));
    turn = mat3x2(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
    list = uint[2](7u, 8u);
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}
