#version 330

flat in ivec2 whole;
flat in uvec4 bits;
in mat3x2 turn;
flat in uint list[2];
layout(location = 0) out vec4 o;
in vec2 tint;

bool near(vec2 a, vec2 b)
{
    return all(lessThan(abs(a - b), vec2(0.00999999977648258209228515625)));
}

void main()
{
    bool _37 = all(equal(whole, ivec2(-2, 3)));
    bool _53;
    if (_37)
    {
        _53 = all(equal(bits, uvec4(1u, 2139095041u, 4294967295u, 2147483648u)));
    }
    else
    {
        _53 = _37;
    }
    bool _69;
    if (_53)
    {
        vec2 param = turn[0];
        vec2 param_1 = vec2(1.0, 2.0);
        _69 = near(param, param_1);
    }
    else
    {
        _69 = _53;
    }
    bool _81;
    if (_69)
    {
        vec2 param_2 = turn[1];
        vec2 param_3 = vec2(3.0, 4.0);
        _81 = near(param_2, param_3);
    }
    else
    {
        _81 = _69;
    }
    bool _93;
    if (_81)
    {
        vec2 param_4 = turn[2];
        vec2 param_5 = vec2(5.0, 6.0);
        _93 = near(param_4, param_5);
    }
    else
    {
        _93 = _81;
    }
    bool _105;
    if (_93)
    {
        _105 = list[0] == 7u;
    }
    else
    {
        _105 = _93;
    }
    bool _112;
    if (_105)
    {
        _112 = list[1] == 8u;
    }
    else
    {
        _112 = _105;
    }
    bool kept = _112;
    float _120;
    if (kept)
    {
        _120 = step(4.0, gl_FragCoord.x);
    }
    else
    {
        _120 = 0.5;
    }
    o = vec4(tint, _120, 1.0);
}

