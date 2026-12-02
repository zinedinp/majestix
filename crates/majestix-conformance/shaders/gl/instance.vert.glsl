#version 330
#ifdef GL_ARB_shader_draw_parameters
#extension GL_ARB_shader_draw_parameters : enable
#endif

out vec4 c;
layout(location = 2) in vec4 color;
#ifdef GL_ARB_shader_draw_parameters
#define SPIRV_Cross_BaseInstance gl_BaseInstanceARB
#else
uniform int SPIRV_Cross_BaseInstance;
#endif
layout(location = 1) in vec2 span;
layout(location = 0) in vec2 corner;

void main()
{
    c = vec4(color.xy, float((gl_InstanceID + SPIRV_Cross_BaseInstance)) * 0.20000000298023223876953125, 1.0);
    gl_Position = vec4(span.x + (corner.x * span.y), (corner.y * 2.0) - 1.0, 0.0, 1.0);
}

