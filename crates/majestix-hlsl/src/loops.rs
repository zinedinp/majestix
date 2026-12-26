//! Texture reads in loops, for FXC: it unrolls every loop that needs a
//! derivative and gives up on long ones. SPIR-V defines those derivatives
//! only while neighbouring pixels stay in step.

use std::ops::Range;

/// The reads that pick a mip by derivatives, and those that are told.
const READS: [(&str, &str, Option<&str>); 3] = [
    (".Sample(", ".SampleLevel(", Some(", 0.0f")),
    // The bias is the level then: from the first mip on.
    (".SampleBias(", ".SampleLevel(", None),
    (".SampleCmp(", ".SampleCmpLevelZero(", None),
];

/// `hlsl` with the textures its loops read, also in functions called there,
/// read at their first mip; `None` where no loop picks a mip.
pub fn first_mips(hlsl: &str) -> Option<String> {
    let looped = looped(hlsl);
    let mut edits = Vec::new();
    for (from, to, level) in READS {
        for (at, _) in hlsl.match_indices(from) {
            if !looped.iter().any(|r| r.contains(&at)) {
                continue;
            }
            edits.push((at..at + from.len(), to));
            if let Some(level) = level {
                let end = second_argument(hlsl, at + from.len())?;
                edits.push((end..end, level));
            }
        }
    }
    if edits.is_empty() {
        return None;
    }
    edits.sort_unstable_by_key(|(range, _)| range.start);
    let mut out = String::with_capacity(hlsl.len() + 8 * edits.len());
    let mut rest = 0;
    for (range, new) in edits {
        out.push_str(&hlsl[rest..range.start]);
        out.push_str(new);
        rest = range.end;
    }
    out.push_str(&hlsl[rest..]);
    Some(out)
}

/// Where the second argument ends of a call whose first starts at `from`.
fn second_argument(hlsl: &str, from: usize) -> Option<usize> {
    let (mut depth, mut commas) = (0, 0);
    for (i, b) in hlsl.bytes().enumerate().skip(from) {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' if depth == 0 => return Some(i),
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 && commas == 1 => return Some(i),
            b',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    None
}

/// The parts of `hlsl` a loop runs: its loops and the functions they call.
fn looped(hlsl: &str) -> Vec<Range<usize>> {
    let (mut parts, mut functions) = (Vec::new(), Vec::new());
    let mut at = 0;
    for line in hlsl.split_inclusive('\n') {
        let (start, text) = (at, line.trim());
        at += line.len();
        let is_loop = text == "do" || text.starts_with("for (") || text.starts_with("while (");
        if is_loop && !text.ends_with(';') {
            parts.extend(block(hlsl, at).map(|end| start..end));
        } else if !line.starts_with([' ', '\t', '}', '{', '#'])
            && text.ends_with(')')
            && hlsl[at..].starts_with('{')
            && let Some((head, _)) = text.split_once('(')
            && let Some(name) = head.split_whitespace().last()
        {
            functions.extend(block(hlsl, at).map(|end| (name, start..end)));
        }
    }
    let mut next = 0;
    while let Some(part) = parts.get(next).cloned() {
        next += 1;
        functions.retain(|(name, body)| {
            let called = calls(&hlsl[part.clone()], name);
            if called {
                parts.push(body.clone());
            }
            !called
        });
    }
    parts
}

/// Past the block that opens the text after `from`.
fn block(hlsl: &str, from: usize) -> Option<usize> {
    let mut depth = 0;
    for (i, b) in hlsl.bytes().enumerate().skip(from) {
        match b {
            b'{' => depth += 1,
            b'}' if depth <= 1 => return Some(i + 1),
            b'}' => depth -= 1,
            b if depth == 0 && !b.is_ascii_whitespace() => return None,
            _ => {}
        }
    }
    None
}

fn calls(text: &str, name: &str) -> bool {
    let named = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.');
    text.match_indices(name)
        .any(|(at, _)| text[at + name.len()..].starts_with('(') && !text[..at].ends_with(named))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HLSL: &str = "\
float far(float2 uv)
{
    return a.Sample(s, uv).x;
}

float near(float2 uv)
{
    return far(uv) + b.SampleBias(s, uv, 1.0f, int2(1, 0)).x;
}

float once(float2 uv)
{
    return a.Sample(s, uv).x;
}

void frag_main()
{
    float sum = once(uv);
    for (int i = 0; i < 400; i++)
    {
        sum += near(uv * float(i));
        sum += a.Sample(s, b.Sample(t, f(uv, 1)).xy, int2(0, 1)).x;
        sum += d.SampleCmp(c, uv, 0.5f);
    }
    sum += a.Sample(s, uv).y;
}
";

    #[test]
    fn only_loops_read_the_first_mip() {
        let out = first_mips(HLSL).expect("a loop reads");
        for part in [
            "float far(float2 uv)\n{\n    return a.SampleLevel(s, uv, 0.0f).x;",
            "b.SampleLevel(s, uv, 1.0f, int2(1, 0)).x;",
            "float once(float2 uv)\n{\n    return a.Sample(s, uv).x;",
            "a.SampleLevel(s, b.SampleLevel(t, f(uv, 1), 0.0f).xy, 0.0f, int2(0, 1)).x;",
            "d.SampleCmpLevelZero(c, uv, 0.5f);",
            "    sum += a.Sample(s, uv).y;",
        ] {
            assert!(out.contains(part), "{part} in {out}");
        }
        assert_eq!(first_mips(&out), None);
    }
}
