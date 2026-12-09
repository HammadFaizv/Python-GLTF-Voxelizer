import tempfile
import shutil
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np


class BlockAssignment:
    def __init__(self, grid, palette):
        self.grid = grid
        self.palette = palette
        self.directory = None
        dtype = np.uint16 if len(palette.names) <= 65536 else np.uint32
        shape = grid.values.shape[:3]
        size = int(np.prod(shape))*np.dtype(dtype).itemsize
        if grid.storage == 'disk' or size > 64*1024**2:
            self.directory = tempfile.TemporaryDirectory(prefix='voxelizer-blocks-')
            if shutil.disk_usage(self.directory.name).free < size:
                self.directory.cleanup()
                raise ValueError('Not enough disk space for assigned block indices')
            try:
                self.values = np.memmap(Path(self.directory.name)/'blocks.dat', mode='w+', dtype=dtype, shape=shape)
            except Exception:
                self.directory.cleanup()
                raise
        else:
            self.values = np.zeros(shape, dtype=dtype)

    def __getattr__(self, name):
        return getattr(self.palette, name)

    def grid_row(self, grid, z, y, start, stop):
        if grid is not self.grid:
            raise ValueError('Block assignment belongs to a different voxel grid')
        return self.values[z, y, start:stop]

    def close(self):
        if isinstance(self.values, np.memmap):
            self.values._mmap.close()
        self.values = None
        if self.directory:
            self.directory.cleanup()
            self.directory = None


def assign_grid(grid, palette, progress=None, cancelled=None):
    assignment = BlockAssignment(grid, palette)
    try:
        width, height, depth = grid.shape
        for z in range(depth):
            for y in range(height):
                if cancelled and cancelled():
                    raise CancelledError()
                if np.any(grid.values[z, y, :, 3]):
                    assignment.values[z, y] = palette.grid_row(grid, z, y, 0, width)
            if progress:
                progress(z+1, depth)
        assignment.values.flags.writeable = False
        return assignment
    except Exception:
        assignment.close()
        raise
