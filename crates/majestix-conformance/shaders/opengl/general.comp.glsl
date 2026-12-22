#version 430
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout(binding = 0, rgba8) uniform writeonly image3D _s0_b0;
layout(binding = 1) uniform sampler3D _s0_b1;

void main()
{
    ivec3 p = ivec3(gl_GlobalInvocationID);
    imageStore(_s0_b0, p, texelFetch(_s0_b1, p, 0) + vec4(0.25));
}

