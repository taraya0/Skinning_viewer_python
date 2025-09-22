import math
import numpy as np

def perspective_matrix(fov_deg, aspect, near, far):
    f = 1 / np.tan(np.radians(fov_deg) / 2)
    nf = 1 / (near - far)
    return np.array([
        [f / aspect, 0, 0,                         0],
        [0,          f, 0,                         0],
        [0,          0, (far + near) * nf, 2 * far * near * nf],
        [0,          0, -1,                        0]
    ], dtype=np.float32)


def look_at(eye, target, up):
    f = (target - eye)
    f = f / np.linalg.norm(f)
    u = up / np.linalg.norm(up)
    s = np.cross(f, u)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.identity(4, dtype=np.float32)
    M[0, :3] = s
    M[1, :3] = u
    M[2, :3] = -f
    T = np.identity(4, dtype=np.float32)
    T[:3, 3] = -eye
    return M @ T