import struct
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .assign import BlockPalette, linear_to_srgb
from .color import exposure_masks


@dataclass
class Conversion:
    grid: object
    transform: object
    stats: dict
    preview: dict
    palette: object = None
    assignment: object = None

    def close(self):
        if self.assignment:
            self.assignment.close()
            self.assignment = None
        self.grid.close()


def exposed_cells(grid, z):
    occupied = grid.values[z, ..., 3] > 0
    surrounded = np.zeros_like(occupied)
    if 0 < z < grid.shape[2]-1 and min(occupied.shape) > 2:
        surrounded[1:-1, 1:-1] = (
            occupied[1:-1, :-2] & occupied[1:-1, 2:]
            & occupied[:-2, 1:-1] & occupied[2:, 1:-1]
            & (grid.values[z-1, 1:-1, 1:-1, 3] > 0)
            & (grid.values[z+1, 1:-1, 1:-1, 3] > 0)
        )
    return occupied & ~surrounded


def create_preview(grid, filename, limit=200000, cancelled=None, palette=None, assign_blocks=True, assigned_indices=None):
    if limit < 1:
        raise ValueError('Preview limit must be positive')
    surface = 0
    for z in range(grid.shape[2]):
        if cancelled and cancelled():
            raise CancelledError()
        surface += int(np.count_nonzero(exposed_cells(grid, z)))
    if not surface:
        raise ValueError('No voxels were generated')
    step = max(1, (surface + limit-1) // limit)
    count = (surface + step-1) // step
    positions = np.empty((count, 3), dtype='<f4')
    colors = np.empty((count, 3), dtype=np.uint8)
    minecraft = np.empty((count, 3), dtype=np.uint8)
    block_ids = np.empty(count, dtype='<u2')
    palette = (palette or BlockPalette()) if assign_blocks else None
    seen = offset = 0
    for z in range(grid.shape[2]):
        if cancelled and cancelled():
            raise CancelledError()
        y, x = np.nonzero(exposed_cells(grid, z))
        selected = np.arange((-seen) % step, len(x), step)
        seen += len(x)
        x, y = x[selected], y[selected]
        size = len(x)
        if not size:
            continue
        values = grid.values[z, y, x]
        rgb = values[:, :3] / values[:, 3, None]
        if palette:
            ids = assigned_indices[z, y, x] if assigned_indices is not None else palette.match(rgb, exposure_masks(grid, z, y, x))
        else:
            ids = np.zeros(size, dtype=np.uint16)
        positions[offset:offset+size] = np.column_stack((x, y, np.full(size, z)))
        colors[offset:offset+size] = np.rint(linear_to_srgb(rgb) * 255).astype(np.uint8)
        minecraft[offset:offset+size] = np.rint(palette.rgb[ids-1] * 255).astype(np.uint8) if palette else colors[offset:offset+size]
        block_ids[offset:offset+size] = ids
        offset += size
    filename = Path(filename)
    with filename.open('wb') as stream:
        stream.write(struct.pack('<4sI', b'VXP1', count))
        for array in (positions, colors, minecraft, block_ids):
            stream.write(array.tobytes())
    return {'count': count, 'surface': surface, 'sampled': count < surface,
            'shape': grid.shape, 'palette': palette.names if palette else [], 'assigned': palette is not None}
