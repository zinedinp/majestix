// A box of one mip and layer drawn over a viewport, scaled: what Direct3D 12
// has no command for. Built by regen.py.

cbuffer Blit : register(b0) {
    // Where the source box starts, in texels.
    float2 from;
    // Source texels per target texel.
    float2 scale;
    // Where the viewport starts in the target.
    float2 origin;
    // One over the source's size.
    float2 texel;
};

float4 vs(uint i : SV_VertexID) : SV_Position {
    float2 c = float2((i << 1) & 2, i & 2);
    return float4(c * float2(2, -2) + float2(-1, 1), 0, 1);
}

#ifndef TYPE
#define TYPE float4
#endif

Texture2DArray<TYPE> source : register(t0);
SamplerState smooth : register(s0);

float2 where(float4 at) {
    return from + (at.xy - origin) * scale;
}

TYPE nearest(float4 at : SV_Position) : SV_Target {
    return source.Load(int4(int2(floor(where(at))), 0, 0));
}

#ifdef LINEAR
float4 filtered(float4 at : SV_Position) : SV_Target {
    return source.SampleLevel(smooth, float3(where(at) * texel, 0), 0);
}
#endif
