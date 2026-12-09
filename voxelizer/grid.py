import math
import shutil
import tempfile
from pathlib import Path

import numpy as np


class VoxelGrid:
    def __init__(self, shape, memory_mb=512, storage='auto', work_dir=None):
        self.shape = tuple(int(v) for v in shape)
        if len(self.shape) != 3 or min(self.shape) < 1 or memory_mb <= 0:
            raise ValueError('Grid dimensions and memory budget must be positive')
        if storage not in ('auto', 'memory', 'disk'):
            raise ValueError('Storage must be auto, memory, or disk')
        self.required_bytes = math.prod(self.shape) * 16
        self.storage = storage
        if storage == 'auto':
            self.storage = 'disk' if self.required_bytes > memory_mb * 1024**2 else 'memory'
        self.directory = None
        array_shape = (*reversed(self.shape), 4)
        if self.storage == 'disk':
            if work_dir:
                Path(work_dir).mkdir(parents=True, exist_ok=True)
            self.directory = Path(tempfile.mkdtemp(prefix='.voxelizer-', dir=work_dir))
            if shutil.disk_usage(self.directory).free < self.required_bytes:
                self.close()
                raise ValueError(f'Grid needs {self.required_bytes / 1024**3:.2f} GiB of free disk space')
            try:
                self.values = np.memmap(self.directory / 'grid.dat', mode='w+', dtype=np.float32, shape=array_shape)
            except Exception:
                self.close()
                raise
        else:
            self.values = np.zeros(array_shape, dtype=np.float32)

    def count(self):
        return sum(int(np.count_nonzero(layer[..., 3])) for layer in self.values)

    def bounds(self):
        lower = np.array(self.shape, dtype=np.int64)
        upper = np.full(3, -1, dtype=np.int64)
        for z, layer in enumerate(self.values):
            y, x = np.nonzero(layer[..., 3])
            if len(x):
                lower = np.minimum(lower, [x.min(), y.min(), z])
                upper = np.maximum(upper, [x.max(), y.max(), z])
        if upper[0] < 0:
            raise ValueError('No voxels were generated; check geometry and alpha settings')
        return lower, upper

    def rows(self, lower=None, upper=None):
        lower = np.zeros(3, dtype=int) if lower is None else lower
        upper = np.asarray(self.shape)-1 if upper is None else upper
        for z in range(int(lower[2]), int(upper[2])+1):
            for y in range(int(lower[1]), int(upper[1])+1):
                yield z, y, self.values[z, y, lower[0]:upper[0]+1]

    def close(self):
        values = getattr(self, 'values', None)
        if isinstance(values, np.memmap):
            values.flush()
            values._mmap.close()
        self.values = None
        if self.directory:
            shutil.rmtree(self.directory)
            self.directory = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
