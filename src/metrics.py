import numpy as np

def _angle(v1, v2):
    v1 = np.array(v1, dtype=float); v2 = np.array(v2, dtype=float)
    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cosang = np.clip(np.dot(v1, v2)/(n1*n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def angle_ABC(A, B, C):
    """Ângulo no vértice B entre segmentos BA e BC (graus)."""
    BA = np.array(A) - np.array(B)
    BC = np.array(C) - np.array(B)
    return _angle(BA, BC)

def slope(p1, p2):
    """Declive (graus) da linha p1->p2 relativamente ao horizontal."""
    dx = p2[0]-p1[0]; dy = p2[1]-p1[1]
    if dx == 0:
        return 90.0
    return float(np.degrees(np.arctan2(dy, dx)))

def dist(p1, p2):
    return float(np.linalg.norm(np.array(p1, float)-np.array(p2, float)))
