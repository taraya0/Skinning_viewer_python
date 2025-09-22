import pyglet
from pyglet import image
from OpenGL import GL
import numpy as np
from pathlib import Path
import click
import utils.aux_fun as au
from utils.aux_fun import look_at, perspective_matrix, scale_matrix

# Rutas de shaders
script_dir = Path(__file__).resolve().parent
SHADER_PATHS = {
    "simple": {
        "vertex": script_dir / "shaders" / "simple" / "vertex_shader.glsl",
        "fragment": script_dir / "shaders" / "simple" / "fragment_shader.glsl"
    },
    "texture": {
        "vertex": script_dir / "shaders" / "texture" / "vertex_shader.glsl",
        "fragment": script_dir / "shaders" / "texture" / "fragment_shader.glsl"
    }
}

# Mapeo de loaders
LOADERS = {
    "simple": "loaders.simple.pygltf_loader", 
    "texture": "loaders.texture.pygltf_loader"
}

@click.command()
@click.argument('model_path')
@click.option('--texture/--simple', default=False, help='Modo simple (sin texturas) o con texturas')

def main(model_path, texture):

    mode = "texture" if texture else "simple"
    shader_paths = SHADER_PATHS[mode]
    loader_path = LOADERS[mode]
    
    # Configuración de la ventana
    config = pyglet.gl.Config(depth_size=24)
    window = pyglet.window.Window(config=config, width=800, height=600, 
                                caption=f'GLTF Viewer ({mode} mode)', 
                                resizable=True)
    GL.glEnable(GL.GL_DEPTH_TEST)

    # Cargar shaders
    with open(shader_paths["vertex"]) as f:
        vertex_source_code = f.read()
    with open(shader_paths["fragment"]) as f:
        fragment_source_code = f.read()

    vert_shader = pyglet.graphics.shader.Shader(vertex_source_code, "vertex")
    frag_shader = pyglet.graphics.shader.Shader(fragment_source_code, "fragment")
    pipeline = pyglet.graphics.shader.ShaderProgram(vert_shader, frag_shader)

    # Cargar el loader adecuado
    loader_module = __import__(loader_path, fromlist=['load_mesh']) 

    # Cargar modelo según el modo seleccionado
    if not texture:
        # Modo simple - solo vértices e índices
        vertices, indices = loader_module.load_mesh(model_path)
        
        # Crear un color gris para cada vértice (r, g, b)
        num_vertices = len(vertices) // 3
        colors = np.tile([1.0, 0.25, 0.0], num_vertices).astype(np.float32)
        
        gpu_data = pipeline.vertex_list_indexed(
            len(vertices) // 3,
            GL.GL_TRIANGLES,
            indices,
            position=('f', vertices),
            color=('f', colors)
        )
        gpu_data.position[:] = vertices
    else:
        # Modo con texturas
        gltf_model = loader_module.load_mesh(model_path)
        
        class SubMeshGPU:
            def __init__(self, submesh):
                self.tex = None
                if submesh.texture_path:
                    tex_img = image.load(str(submesh.texture_path))
                    self.tex = tex_img.get_texture()
                    GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex.id)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)

                self.gpu_data = pipeline.vertex_list_indexed(
                    len(submesh.vertices) // 3,
                    GL.GL_TRIANGLES,
                    submesh.indices,
                    position=('f', submesh.vertices),
                    texcoord=('f', submesh.uvs)
                )
                self.gpu_data.position[:] = submesh.vertices
        
        submeshes_gpu = [SubMeshGPU(m) for m in gltf_model.submeshes]


    # Configuración de la cámara
    camera_pos = np.array([0.0, 0.0, 3.0], dtype=np.float32)
    camera_target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    camera_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    key_state = pyglet.window.key.KeyStateHandler()
    window.push_handlers(key_state)

    def update(dt):
        nonlocal camera_pos
        speed = 10.0 * dt
        forward = camera_target - camera_pos
        forward[1] = 0  # solo mover en plano XZ
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, camera_up)

        if key_state[pyglet.window.key.W]:
            camera_pos += forward * speed
        if key_state[pyglet.window.key.S]:
            camera_pos -= forward * speed
        if key_state[pyglet.window.key.A]:
            camera_pos -= right * speed
        if key_state[pyglet.window.key.D]:
            camera_pos += right * speed
        if key_state[pyglet.window.key.Q]:  # Subir
            camera_pos[1] += speed
        if key_state[pyglet.window.key.E]:  # Bajar
            camera_pos[1] -= speed

    pyglet.clock.schedule(update)

    @window.event
    def on_draw():
        GL.glClearColor(0.5, 0.5, 0.5, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        pipeline.use()

        model = scale_matrix(1)
        view = look_at(camera_pos, camera_target, camera_up)
        proj = perspective_matrix(60.0, window.width / window.height, 0.1, 100.0)

        pipeline["u_model"] = model.T.flatten()
        pipeline["u_view"] = view.T.flatten()
        pipeline["u_proj"] = proj.T.flatten()

        if not texture:
            gpu_data.draw(GL.GL_TRIANGLES)
        else:
            for sub in submeshes_gpu:
                if sub.tex:
                    GL.glBindTexture(GL.GL_TEXTURE_2D, sub.tex.id)
                sub.gpu_data.draw(GL.GL_TRIANGLES)

    pyglet.app.run()

if __name__ == "__main__":
    main()