from pygltflib import GLTF2
import numpy as np
import struct
from pathlib import Path
from typing import Tuple

def load_mesh(filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
    try:
        model = GLTF2().load(str(filepath))
        
        # Leer buffer binario
        if model.buffers[0].uri and not model.buffers[0].uri.startswith('data:'):
            buffer_path = Path(filepath).parent / model.buffers[0].uri
            with open(buffer_path, 'rb') as f:
                buffer_data = f.read()
        else:
            buffer_data = model.get_data_from_buffer_uri(model.buffers[0].uri)

        all_vertices = []
        all_indices = []
        vertex_offset = 0 # Como se itera por uno o mas mallas, se lleva una referencia del offset

        # Se realiza una recursion por cada nodo del grafo de escena (cada uno debiera ser una malla)
        def process_node(node_index):
            nonlocal vertex_offset
            node = model.nodes[node_index]
            
            if node.mesh is not None:
                mesh = model.meshes[node.mesh]
                
                for primitive in mesh.primitives:
                    attrs = primitive.attributes
                    
                    # Procesar vértices
                    acc_pos = model.accessors[attrs.POSITION]
                    view_pos = model.bufferViews[acc_pos.bufferView]
                    offset_pos = (view_pos.byteOffset or 0) + (acc_pos.byteOffset or 0)
                    stride = view_pos.byteStride or 12  # 3 * float32
                    
                    vertices = []
                    for j in range(acc_pos.count):
                        idx = offset_pos + j * stride
                        v = struct.unpack("<fff", buffer_data[idx:idx+12])
                        vertices.append(v)
                    vertices_np = np.array(vertices, dtype=np.float32)
                    all_vertices.extend(vertices_np)
                    
                    # Procesar índices
                    if primitive.indices is not None:
                        acc_idx = model.accessors[primitive.indices]
                        view_idx = model.bufferViews[acc_idx.bufferView]
                        offset_idx = (view_idx.byteOffset or 0) + (acc_idx.byteOffset or 0)
                        
                        if acc_idx.componentType == 5123:  # UNSIGNED_SHORT
                            fmt = "<H"; size = 2
                        elif acc_idx.componentType == 5125:  # UNSIGNED_INT
                            fmt = "<I"; size = 4
                        else:
                            continue
                            
                        indices = []
                        for j in range(acc_idx.count):
                            idx = offset_idx + j * size
                            val = struct.unpack(fmt, buffer_data[idx:idx + size])[0] + vertex_offset
                            indices.append(val)
                        indices_np = np.array(indices, dtype=np.uint32)
                        all_indices.extend(indices_np)
                    
                    vertex_offset += acc_pos.count
            
            if node.children:
                for child_index in node.children:
                    process_node(child_index)

        for root_index in model.scenes[model.scene].nodes:
            process_node(root_index)
            

        if not all_vertices:
            return np.array([]), np.array([])
            
        # Convertir a arrays numpy y aplanar
        vertices_array = np.array(all_vertices, dtype=np.float32).flatten()
        indices_array = np.array(all_indices, dtype=np.uint32) if all_indices else np.array([], dtype=np.uint32)
        
        return vertices_array, indices_array

    except Exception as e:
        print(f"Error al cargar {filepath}: {e}")
        return np.array([]), np.array([])