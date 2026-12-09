import logging
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor

import numpy as np

from .grid import VoxelGrid
from .kernel import rasterize
from .loader import GLBReader
from .preprocess import GridTransform


logger = logging.getLogger(__name__)


def voxelize(reader, grid, transform, batch_size=8192, workers=1, blend_cutoff=0.5, progress=None, cancelled=None):
    if workers < 1 or not 0 <= blend_cutoff <= 1:
        raise ValueError('Workers must be positive and alpha cutoff must be between zero and one')
    workers = min(workers, grid.shape[2])
    boundaries = np.linspace(0, grid.shape[2], workers+1, dtype=int)
    triangles = contributions = skipped = 0
    started = last_update = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in reader.batches(batch_size):
            if cancelled and cancelled():
                raise CancelledError()
            positions = np.ascontiguousarray(transform.apply(batch.positions))
            material = batch.material
            arguments = (positions, batch.uv, batch.colors, material.image, material.textured,
                         material.factor, material.wrap_s, material.wrap_t, material.alpha_mode,
                         material.alpha_cutoff, blend_cutoff, grid.values)
            if triangles == 0:
                rasterize(*arguments, 0, 0)
            futures = [pool.submit(rasterize, *arguments, int(boundaries[i]), int(boundaries[i+1]))
                       for i in range(workers)]
            results = [future.result() for future in futures]
            contributions += sum(result[0] for result in results)
            skipped += results[0][1]
            triangles += len(positions)
            if cancelled and cancelled():
                raise CancelledError()
            if progress:
                progress(triangles)
            now = time.perf_counter()
            if now - last_update >= 2:
                logger.info('%s triangles processed, %.0f triangles/s', f'{triangles:,}', triangles / (now-started))
                last_update = now
    return {'triangles': triangles, 'contributions': contributions, 'degenerate_triangles': skipped,
            'voxelization_seconds': time.perf_counter()-started}
