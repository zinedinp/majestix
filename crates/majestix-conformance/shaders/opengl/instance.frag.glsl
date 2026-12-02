#version 330

layout(location = 0) out vec4 o;
in vec4 c;

void main()
{
    o = c;
}

