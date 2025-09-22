from typing import List
from pathlib import Path
import numpy as np
from PIL import Image
from typing import Optional #en caso que no se encuentre textura

#Representa una malla perteneciente a un modelo GLTF.
class GLTF_MESH:
    def __init__(self, name: str, vertices: np.ndarray, indices: np.ndarray, uvs: np.ndarray,
                 texture_image: Optional[Image.Image] = None, texture_path: Optional[Path] = None):
        self.name = name
        self.vertices = vertices  
        self.indices = indices    
        self.uvs = uvs
        self.texture_image = texture_image
        self.texture_path = texture_path

#Representa un modelo GLTF, el cual puede tener 1 o mas mallas.
class GLTF_MODEL:
    def __init__(self, name: str):
        self.name = name
        self.submeshes: List[GLTF_MESH] = []

    def add_submesh(self, submesh: GLTF_MESH):
        self.submeshes.append(submesh)

    def is_empty(self):
        return len(self.submeshes) == 0