from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridTransform:
    origin: np.ndarray
    scale: float
    shape: tuple[int, int, int]

    @classmethod
    def from_bounds(cls, lower, upper, resolution):
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)
        limits = np.broadcast_to(np.asarray(resolution, dtype=np.int64), (3,))
        extent = upper - lower
        if np.any(limits < 1) or not np.all(np.isfinite([lower, upper])):
            raise ValueError("Bounds must be finite and resolution must be positive")
        if np.any(extent < 0) or not np.any(extent > 0):
            raise ValueError("Mesh has no spatial extent")
        scale = float(np.min(limits[extent > 0] / extent[extent > 0]))
        shape = np.maximum(1, np.ceil(extent * scale - 1e-9).astype(np.int64))
        return cls(lower, scale, tuple(int(v) for v in shape))

    def apply(self, points):
        return (np.asarray(points, dtype=np.float64) - self.origin) * self.scale


def resize_model(triangles, voxel_size):
    triangles = np.asarray(triangles, dtype=np.float64)
    points = triangles.reshape(-1, 3)
    transform = GridTransform.from_bounds(points.min(0), points.max(0), voxel_size)
    return transform.apply(triangles)
