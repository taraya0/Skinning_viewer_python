from pygltflib import GLTF2
import numpy as np
import struct
from pathlib import Path
from PIL import Image
from classes.GLTF_MODEL import GLTF_MODEL, GLTF_MESH
from pyrr import Matrix44, Quaternion, Vector3
from typing import Optional

def load_mesh(filepath: Path) -> GLTF_MODEL:
    model = GLTF2().load(str(filepath))

    # Se lee buffer binario
    if model.buffers[0].uri and not model.buffers[0].uri.startswith('data:'):
        buffer_path = Path(filepath).parent / model.buffers[0].uri
        with open(buffer_path, 'rb') as f:
            buffer_data = f.read()
    else:
        buffer_data = model.get_data_from_buffer_uri(model.buffers[0].uri)

    gltf_model = GLTF_MODEL(filepath.stem)
    vertex_offset = 0

    def process_node(node_index, parent_matrix):
        nonlocal vertex_offset

        node = model.nodes[node_index]

        # Matriz de transformacion local 
        if node.matrix:
            local_matrix = np.array(node.matrix, dtype=np.float32).reshape((4, 4))
        else:
            translation = Vector3(node.translation or [0, 0, 0])
            scale = Vector3(node.scale or [1, 1, 1])
            rotation = Quaternion(node.rotation or [0, 0, 0, 1])
            local_matrix = (
                Matrix44.from_scale(scale) @
                Matrix44.from_quaternion(rotation) @
                Matrix44.from_translation(translation)
            )

        matrix = parent_matrix @ local_matrix

        if node.mesh is not None:
            mesh = model.meshes[node.mesh]

            for i, primitive in enumerate(mesh.primitives):
                attrs = primitive.attributes

                # === VERTICES ===
                acc_pos = model.accessors[attrs.POSITION]
                view_pos = model.bufferViews[acc_pos.bufferView]
                offset_pos = (view_pos.byteOffset or 0) + (acc_pos.byteOffset or 0)
                stride = view_pos.byteStride or 12  # 3 * float32

                vertices = []
                for j in range(acc_pos.count):
                    idx = offset_pos + j * stride
                    v = struct.unpack("<fff", buffer_data[idx:idx+12])
                    vertices.append(v)
                vertices_np = np.array(vertices, dtype=np.float32).reshape((-1, 3))

                # === UVS ===
                if hasattr(attrs, 'TEXCOORD_0'):
                    acc_uv = model.accessors[attrs.TEXCOORD_0]
                    view_uv = model.bufferViews[acc_uv.bufferView]
                    offset_uv = (view_uv.byteOffset or 0) + (acc_uv.byteOffset or 0)
                    stride_uv = view_uv.byteStride or 8  # 2 * float32

                    uvs = []
                    for j in range(acc_uv.count):
                        idx = offset_uv + j * stride_uv
                        uv = struct.unpack("<ff", buffer_data[idx:idx+8])
                        uvs.append([uv[0], 1.0 - uv[1]])  # invertir eje Y
                    uvs_np = np.array(uvs, dtype=np.float32)
                else:
                    uvs_np = np.zeros((acc_pos.count, 2), dtype=np.float32)

                # === INDICES ===
                indices_np = np.array([], dtype=np.uint32)
                if primitive.indices is not None:
                    acc_idx = model.accessors[primitive.indices]
                    view_idx = model.bufferViews[acc_idx.bufferView]
                    offset_idx = (view_idx.byteOffset or 0) + (acc_idx.byteOffset or 0)

                    if acc_idx.componentType == 5123:
                        fmt = "<H"; size = 2
                    elif acc_idx.componentType == 5125:
                        fmt = "<I"; size = 4
                    else:
                        raise ValueError(f"Índices con tipo {acc_idx.componentType} no soportados")

                    indices = []
                    for j in range(acc_idx.count):
                        idx = offset_idx + j * size
                        val = struct.unpack(fmt, buffer_data[idx:idx + size])[0]
                        indices.append(val)
                    indices_np = np.array(indices, dtype=np.uint32)

                vertex_offset += acc_pos.count

                # === TEXTURA ===
                texture_image = None
                texture_path: Optional[Path] = None
                if primitive.material is not None:
                    material = model.materials[primitive.material]
                    if material.pbrMetallicRoughness:
                        base_color = material.pbrMetallicRoughness.baseColorTexture
                        if base_color and base_color.index is not None:
                            tex_index = base_color.index
                            image_index = model.textures[tex_index].source
                            image_data = model.images[image_index]

                            if image_data.uri:
                                texture_path = Path(filepath).parent / image_data.uri
                                texture_image = Image.open(texture_path).convert("RGBA")
                            else:
                                # Embedded texture
                                img_bytes = model.get_data_from_buffer_uri(image_data.uri)
                                texture_image = Image.open(BytesIO(img_bytes)).convert("RGBA")

                mesh_name = f"{node.name or 'mesh'}_{i}"
                gltf_mesh = GLTF_MESH(
                    name=mesh_name,
                    vertices=vertices_np.flatten(),
                    indices=indices_np,
                    uvs=uvs_np.flatten(),
                    texture_image=texture_image,
                    texture_path=texture_path
                )
                gltf_model.add_submesh(gltf_mesh)

        if node.children:
            for child_index in node.children:
                process_node(child_index, matrix)

    for root_index in model.scenes[model.scene].nodes:
        process_node(root_index, Matrix44.identity())

    return gltf_model
