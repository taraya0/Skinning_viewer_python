#version 330 core
in vec3 position;
in vec3 color;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_color;

void main() {
    gl_Position = u_proj * u_view * u_model * vec4(position, 1.0);
    v_color = color;
}