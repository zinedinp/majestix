#version 430
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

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
    b.data[i] = i * pc.k.x;
}

