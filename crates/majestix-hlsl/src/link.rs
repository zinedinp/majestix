//! What a vertex shader hands a fragment shader, laid out so that any two
//! link.
//!
//! Vulkan matches the two by location; Direct3D also by the register HLSL's
//! packing gives each, which moves when one side leaves something out. So
//! both sides follow one rule instead: the position is register 0 and
//! location `k` register `k + 1`, whole ([`vertex`], [`fragment`] rewrite
//! SPIRV-Cross's interface structs). What a shader skips below its last
//! location is named all the same; the driver, seeing both stages, drops
//! what isn't read. A register's type has to match as well, which who skips
//! it can't know: arrays and matrices cross register by register, integers
//! as the floats of their bits, uninterpolated.

use std::fmt::Write as _;

/// A name SPIRV-Cross gives nothing.
const FILLER: &str = "majestix_unused";

/// A member of an interface struct: `nointerpolation uint2 name[3] :
/// TEXCOORD4`.
struct Member<'a> {
    line: &'a str,
    qualifiers: &'a str,
    ty: &'a str,
    name: &'a str,
    /// The location of `TEXCOORDn`; none for a system value.
    location: Option<u32>,
    /// How many an array has.
    elements: Option<usize>,
    position: bool,
}

impl<'a> Member<'a> {
    fn parse(line: &'a str) -> Option<Self> {
        let line = line.trim();
        let (left, semantic) = line.strip_suffix(';')?.rsplit_once(" : ")?;
        let (left, declared) = left.trim().rsplit_once(' ')?;
        let (qualifiers, ty) = left.rsplit_once(' ').unwrap_or(("", left));
        let (name, elements) = match declared.split_once('[') {
            Some((name, count)) => (name, Some(count.strip_suffix(']')?.parse().ok()?)),
            None => (declared, None),
        };
        Some(Self {
            line,
            qualifiers,
            ty,
            name,
            elements,
            location: semantic
                .strip_prefix("TEXCOORD")
                .and_then(|n| n.parse().ok()),
            position: semantic == "SV_Position",
        })
    }

    /// What it hands on, if it goes by location; none for a type that isn't
    /// numbers, which stays as it is.
    fn shape(&self) -> Option<Shape<'a>> {
        self.location?;
        let digits = self.ty.trim_start_matches(|c: char| !c.is_ascii_digit());
        // `min16float3` has digits of its own.
        let digits = digits.strip_prefix("16").map_or(digits, |rest| {
            rest.trim_start_matches(|c: char| !c.is_ascii_digit())
        });
        let scalar = &self.ty[..self.ty.len() - digits.len()];
        let count = |n: &str| n.parse().ok().filter(|n| (1..=4).contains(n));
        let (columns, width) = match digits.split_once('x') {
            Some((columns, width)) => (Some(count(columns)?), count(width)?),
            None if digits.is_empty() => (None, 1),
            None => (None, count(digits)?),
        };
        matches!(
            scalar,
            "float" | "int" | "uint" | "half" | "min16float" | "min16int" | "min16uint"
        )
        .then_some(Shape {
            scalar,
            columns,
            width,
        })
    }

    /// Its registers: the name of each and what of the member lies there
    /// (`tbn[1]`).
    fn registers(&self, shape: &Shape<'_>) -> Vec<(String, String)> {
        let elements = match self.elements {
            Some(n) => (0..n).map(|i| format!("{}[{i}]", self.name)).collect(),
            None => vec![self.name.to_owned()],
        };
        let parts: Vec<String> = match shape.columns {
            Some(n) => (elements.iter())
                .flat_map(|e| (0..n).map(move |i| format!("{e}[{i}]")))
                .collect(),
            None => elements,
        };
        if self.elements.is_none() && shape.columns.is_none() {
            return vec![(self.name.to_owned(), self.name.to_owned())];
        }
        (parts.into_iter().enumerate())
            .map(|(i, part)| (format!("{}_register{i}", self.name), part))
            .collect()
    }
}

/// A member's numbers: `uint2` or `float3x4`, whose rows are the columns of
/// GLSL's `mat3x4`.
struct Shape<'a> {
    scalar: &'a str,
    columns: Option<usize>,
    width: usize,
}

impl Shape<'_> {
    fn is_integer(&self) -> bool {
        matches!(self.scalar, "int" | "uint")
    }

    /// The type of a register of it.
    fn register(&self) -> String {
        let scalar = if self.is_integer() {
            "float"
        } else {
            self.scalar
        };
        format!("{scalar}4")
    }

    /// `part` widened to a register.
    fn widened(&self, part: &str) -> String {
        let zeros = ", 0".repeat(4 - self.width);
        let whole = format!("{}4({part}{zeros})", self.scalar);
        if self.is_integer() {
            format!("asfloat({whole})")
        } else {
            whole
        }
    }

    /// What of `register` is the member's.
    fn narrowed(&self, register: &str) -> String {
        let part = format!("{register}.{}", &"xyzw"[..self.width]);
        if self.is_integer() {
            format!("as{}({part})", self.scalar)
        } else {
            part
        }
    }
}

/// `hlsl`'s struct `name`: where its members lie, and they.
fn members<'a>(hlsl: &'a str, name: &str) -> Option<(std::ops::Range<usize>, Vec<Member<'a>>)> {
    let head = format!("struct {name}\n{{\n");
    let start = hlsl.find(&head)? + head.len();
    let end = start + hlsl[start..].find("};")?;
    let members = hlsl[start..end]
        .lines()
        .map(Member::parse)
        .collect::<Option<Vec<_>>>()?;
    Some((start..end, members))
}

/// The struct's members by the rule, and the locations filled.
fn laid_out(members: &[Member<'_>]) -> (String, Vec<u32>) {
    let mut out = String::new();
    match members.iter().find(|m| m.position) {
        Some(m) => writeln!(out, "    {}", m.line),
        None => writeln!(out, "    float4 {FILLER}_position : SV_Position;"),
    }
    .expect("a string takes it");
    let mut located: Vec<_> = members
        .iter()
        .filter_map(|m| m.location.map(|l| (l, m)))
        .collect();
    located.sort_by_key(|(location, _)| *location);
    let mut next = 0;
    let mut filled = Vec::new();
    for (location, m) in located {
        for gap in next..location {
            writeln!(out, "    float4 {FILLER}_{gap} : TEXCOORD{gap};").expect("a string takes it");
            filled.push(gap);
        }
        let Some(shape) = m.shape() else {
            writeln!(out, "    {}", m.line).expect("a string takes it");
            next = location + 1;
            continue;
        };
        let space = if m.qualifiers.is_empty() { "" } else { " " };
        next = location;
        for (register, _) in m.registers(&shape) {
            let ty = shape.register();
            writeln!(
                out,
                "    {}{space}{ty} {register} : TEXCOORD{next};",
                m.qualifiers
            )
            .expect("a string takes it");
            next += 1;
        }
    }
    for m in members {
        if m.location.is_none() && !m.position {
            writeln!(out, "    {}", m.line).expect("a string takes it");
        }
    }
    (out, filled)
}

/// A vertex shader's outputs by the rule.
pub fn vertex(hlsl: &str) -> String {
    let Some((range, members)) = members(hlsl, "SPIRV_Cross_Output") else {
        return hlsl.to_owned();
    };
    let (laid_out, filled) = laid_out(&members);
    let mut out = [&hlsl[..range.start], &laid_out, &hlsl[range.end..]].concat();
    for m in &members {
        let Some(shape) = m.shape() else {
            continue;
        };
        let copies: Vec<_> = (m.registers(&shape).iter())
            .map(|(register, part)| format!("stage_output.{register} = {};", shape.widened(part)))
            .collect();
        let from = format!("stage_output.{0} = {0};", m.name);
        out = out.replacen(&from, &copies.join("\n    "), 1);
    }
    let end = "    return stage_output;";
    let mut zeros = String::new();
    for gap in filled {
        writeln!(
            zeros,
            "    stage_output.{FILLER}_{gap} = float4(0, 0, 0, 0);"
        )
        .expect("a string takes it");
    }
    out.replacen(end, &(zeros + end), 1)
}

/// A fragment shader's inputs by the rule.
pub fn fragment(hlsl: &str) -> String {
    let Some((range, members)) = members(hlsl, "SPIRV_Cross_Input") else {
        return hlsl.to_owned();
    };
    let (laid_out, _) = laid_out(&members);
    let mut out = [&hlsl[..range.start], &laid_out, &hlsl[range.end..]].concat();
    for m in &members {
        let Some(shape) = m.shape() else {
            continue;
        };
        let copies: Vec<_> = (m.registers(&shape).iter())
            .map(|(register, part)| {
                let from = shape.narrowed(&format!("stage_input.{register}"));
                format!("{part} = {from};")
            })
            .collect();
        let from = format!("{0} = stage_input.{0};", m.name);
        out = out.replacen(&from, &copies.join("\n    "), 1);
    }
    out
}

/// [`vertex`]'s HLSL with the integers it hands on out of FXC's sight: that
/// makes any it knows to be small 0, constant or not (`id & 255`), as a
/// float of their bits is denormal. Vertex indices end below 2^31, which it
/// doesn't know: their sign, spread over all bits, is a 0 it can't see.
pub fn unfolded(hlsl: &str) -> String {
    const HEAD: &str = "SPIRV_Cross_Output main(";
    const TO: &str = "    stage_output.";
    const BITS: &str = " = asfloat(";
    let is_bits = |line: &str| line.starts_with(TO) && line.contains(BITS);
    if !hlsl.contains(HEAD) || !hlsl.lines().any(is_bits) {
        return hlsl.to_owned();
    }
    let input = members(hlsl, "SPIRV_Cross_Input").map_or_else(Vec::new, |(_, members)| members);
    let named = input.iter().find(|m| m.line.contains(" : SV_VertexID"));
    let name = format!("{FILLER}_vertex");
    let (index, parameter) = named.map_or_else(
        || {
            let comma = if hlsl.contains("SPIRV_Cross_Output main()") {
                ""
            } else {
                ", "
            };
            let parameter = format!("uint {name} : SV_VertexID{comma}");
            (name.clone(), parameter)
        },
        |m| (format!("stage_input.{}", m.name), String::new()),
    );
    let mut out = String::with_capacity(hlsl.len() + 256);
    for line in hlsl.split_inclusive('\n') {
        match (line.split_once(BITS), line.split_once(");")) {
            (Some((to, _)), Some((all, end))) if is_bits(line) => {
                let value = &all[to.len() + BITS.len()..];
                write!(
                    out,
                    "{to}{BITS}asuint({value}) | asuint(asint({index}) >> 31));{end}"
                )
                .expect("a string takes it");
            }
            _ => out.push_str(line),
        }
    }
    out.replacen(HEAD, &format!("{HEAD}{parameter}"), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_are_not_folded() {
        let hlsl = "SPIRV_Cross_Output main()
{
    stage_output.id = asfloat(uint4(id, 0, 0, 0));
    stage_output.uv = float4(uv, 0, 0);
}
";
        let expected = "SPIRV_Cross_Output main(uint majestix_unused_vertex : SV_VertexID)
{
    stage_output.id = asfloat(asuint(uint4(id, 0, 0, 0)) | asuint(asint(majestix_unused_vertex) >> 31));
    stage_output.uv = float4(uv, 0, 0);
}
";
        assert_eq!(unfolded(hlsl), expected);
        let input = "struct SPIRV_Cross_Input
{
    uint gl_VertexIndex : SV_VertexID;
};
SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
    stage_output.id = asfloat(int4(id));
";
        let expected = "    stage_output.id = \
            asfloat(asuint(int4(id)) | asuint(asint(stage_input.gl_VertexIndex) >> 31));";
        assert!(unfolded(input).contains(expected));
        let other = "SPIRV_Cross_Output main()\n    stage_output.uv = float4(uv, 0, 0);\n";
        assert_eq!(unfolded(other), other);
    }

    #[test]
    fn outputs_fill_a_register_each() {
        let hlsl = "struct SPIRV_Cross_Output
{
    float2 uv : TEXCOORD0;
    nointerpolation uint id : TEXCOORD2;
    float3x3 tbn : TEXCOORD3;
    precise float4 gl_Position : SV_Position;
};

SPIRV_Cross_Output main()
{
    stage_output.gl_Position = gl_Position;
    stage_output.uv = uv;
    stage_output.id = id;
    stage_output.tbn = tbn;
    return stage_output;
}
";
        let expected = "struct SPIRV_Cross_Output
{
    precise float4 gl_Position : SV_Position;
    float4 uv : TEXCOORD0;
    float4 majestix_unused_1 : TEXCOORD1;
    nointerpolation float4 id : TEXCOORD2;
    float4 tbn_register0 : TEXCOORD3;
    float4 tbn_register1 : TEXCOORD4;
    float4 tbn_register2 : TEXCOORD5;
};

SPIRV_Cross_Output main()
{
    stage_output.gl_Position = gl_Position;
    stage_output.uv = float4(uv, 0, 0);
    stage_output.id = asfloat(uint4(id, 0, 0, 0));
    stage_output.tbn_register0 = float4(tbn[0], 0);
    stage_output.tbn_register1 = float4(tbn[1], 0);
    stage_output.tbn_register2 = float4(tbn[2], 0);
    stage_output.majestix_unused_1 = float4(0, 0, 0, 0);
    return stage_output;
}
";
        assert_eq!(vertex(hlsl), expected);
    }

    #[test]
    fn inputs_name_what_they_skip() {
        let hlsl = "struct SPIRV_Cross_Input
{
    float3 colors[2] : TEXCOORD1;
    float2 fog : TEXCOORD3;
    nointerpolation int4 block : TEXCOORD4;
    bool front : SV_IsFrontFace;
};

    colors = stage_input.colors;
    fog = stage_input.fog;
    block = stage_input.block;
";
        let expected = "struct SPIRV_Cross_Input
{
    float4 majestix_unused_position : SV_Position;
    float4 majestix_unused_0 : TEXCOORD0;
    float4 colors_register0 : TEXCOORD1;
    float4 colors_register1 : TEXCOORD2;
    float4 fog : TEXCOORD3;
    nointerpolation float4 block : TEXCOORD4;
    bool front : SV_IsFrontFace;
};

    colors[0] = stage_input.colors_register0.xyz;
    colors[1] = stage_input.colors_register1.xyz;
    fog = stage_input.fog.xy;
    block = asint(stage_input.block.xyzw);
";
        assert_eq!(fragment(hlsl), expected);
        let nothing = "void main()\n{\n}\n";
        assert_eq!(fragment(nothing), nothing);
    }
}
