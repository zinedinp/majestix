//! Functions HLSL has, but with other results than SPIR-V's on GPUs.

/// `atan2` as C has it at the origin: DXC makes it of `atan(y / x)`, which
/// there is a quarter turn, while Vulkan's drivers give 0 or half a turn,
/// by the signs. Skies are looked up straight above with it.
const ATAN2: &str = "\
float majestix_atan2(float y, float x)
{
    uint turn = (asuint(x) >> 31) * 0x40490FDBu;
    float origin = asfloat((asuint(y) & 0x80000000u) | turn);
    return (x == 0.0f && y == 0.0f) ? origin : atan2(y, x);
}
float2 majestix_atan2(float2 y, float2 x)
{
    return float2(majestix_atan2(y.x, x.x), majestix_atan2(y.y, x.y));
}
float3 majestix_atan2(float3 y, float3 x)
{
    return float3(majestix_atan2(y.xy, x.xy), majestix_atan2(y.z, x.z));
}
float4 majestix_atan2(float4 y, float4 x)
{
    return float4(majestix_atan2(y.xy, x.xy), majestix_atan2(y.zw, x.zw));
}

";

/// `hlsl` with SPIR-V's results, where it calls such a function.
pub fn as_spirv(hlsl: String) -> String {
    const CALL: &str = "atan2(";
    let mut out = String::new();
    let mut rest = 0;
    for (at, _) in hlsl.match_indices(CALL) {
        let named = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if !hlsl[..at].ends_with(named) {
            out.push_str(&hlsl[rest..at]);
            out.push_str("majestix_");
            rest = at;
        }
    }
    if rest == 0 && out.is_empty() {
        return hlsl;
    }
    [ATAN2, &out, &hlsl[rest..]].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_go_to_the_own_function() {
        let hlsl = "float a = atan2(y, atan2(z, 1.0f)) + my_atan2(x);".to_owned();
        let own = as_spirv(hlsl);
        assert!(own.starts_with(ATAN2));
        assert!(
            own.ends_with("float a = majestix_atan2(y, majestix_atan2(z, 1.0f)) + my_atan2(x);")
        );
        let none = "float a = atan(x);".to_owned();
        assert_eq!(as_spirv(none.clone()), none);
    }
}
