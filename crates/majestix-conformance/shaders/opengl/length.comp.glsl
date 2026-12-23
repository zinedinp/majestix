#version 430
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(binding = 1, std430) readonly buffer _s0_b1
{
    uint more[];
} r;

layout(binding = 0, std430) buffer _s0_b0
{
    uint data[];
} b;

layout(std140) uniform _push
{
    uvec4 k;
} pc;

void main()
{
    uint i = gl_GlobalInvocationID.x;
    uint n = uint(int(uint(r.more.length())));
    b.data[i] = ((i * pc.k.x) + n) + r.more[i % n];
}

