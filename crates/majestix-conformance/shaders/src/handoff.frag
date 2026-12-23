#version 450
// Reads some of what the vertices hand on, and the position; blue on the
// right half only if all of it came through, integers bit by bit.

layout(location = 2) in vec2 tint;
layout(location = 3) flat in ivec2 whole;
layout(location = 4) flat in uvec4 bits;
layout(location = 10) in mat3x2 turn;
layout(location = 13) flat in uint list[2];
layout(location = 0) out vec4 o;

bool near(vec2 a, vec2 b) {
    return all(lessThan(abs(a - b), vec2(0.01)));
}

void main() {
    bool kept = whole == ivec2(-2, 3)
        && bits == uvec4(1u, 0x7F800001u, 0xFFFFFFFFu, 0x80000000u)
        && near(turn[0], vec2(1.0, 2.0)) && near(turn[1], vec2(3.0, 4.0))
        && near(turn[2], vec2(5.0, 6.0))
        && list[0] == 7u && list[1] == 8u;
    o = vec4(tint, kept ? step(4.0, gl_FragCoord.x) : 0.5, 1.0);
}
