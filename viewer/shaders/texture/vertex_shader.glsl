#version 330 core
in vec3 position;
in vec2 texcoord;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec2 v_texcoord;

void main() {
    gl_Position = u_proj * u_view * u_model * vec4(position, 1.0);
    v_texcoord = texcoord;
}