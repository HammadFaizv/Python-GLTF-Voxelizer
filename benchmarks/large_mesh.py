import argparse
import json
import resource
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from voxelizer.grid import VoxelGrid
from voxelizer.kernel import rasterize
from voxelizer.loader import GLBReader
from voxelizer.pipeline import voxelize
from voxelizer.preprocess import GridTransform


def generate(path, count):
    vertices = count * 3
    binary_size = vertices * 12
    model = {
        'asset': {'version': '2.0'},
        'buffers': [{'byteLength': binary_size}],
        'bufferViews': [{'buffer': 0, 'byteLength': binary_size}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': vertices, 'type': 'VEC3'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
    }
    document = json.dumps(model).encode()
    document += b' ' * (-len(document) % 4)
    with path.open('wb') as stream:
        stream.write(struct.pack('<4sII', b'glTF', 2, 28+len(document)+binary_size))
        stream.write(struct.pack('<II', len(document), 0x4e4f534a) + document)
        stream.write(struct.pack('<II', binary_size, 0x004e4942))
        random = np.random.default_rng(42)
        for start in range(0, count, 8192):
            size = min(8192, count-start)
            origins = random.uniform(0, 100, (size, 1, 3))
            triangles = origins + random.uniform(0, 0.1, (size, 3, 3))
            stream.write(triangles.astype('<f4').tobytes())


def main():
    parser = argparse.ArgumentParser(description='Bounded-memory synthetic GLB benchmark; Linux peak RSS includes JIT runtime.')
    parser.add_argument('--triangles', type=int, default=1000000)
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--storage', choices=['disk', 'memory'], default='disk')
    args = parser.parse_args()
    if min(args.triangles, args.resolution, args.workers) < 1:
        parser.error('Counts must be positive')
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'large.glb'
        generate(path, args.triangles)
        with GLBReader(path) as reader:
            transform = GridTransform.from_bounds(*reader.bounds(), [args.resolution])
            with VoxelGrid(transform.shape, storage=args.storage, work_dir=directory) as grid:
                batch = next(reader.batches(1))
                material = batch.material
                rasterize(transform.apply(batch.positions), batch.uv, batch.colors, material.image,
                          material.textured, material.factor, material.wrap_s, material.wrap_t,
                          material.alpha_mode, material.alpha_cutoff, 0.5, grid.values, 0, 0)
                started = time.perf_counter()
                result = voxelize(reader, grid, transform, workers=args.workers)
                result.update({'elapsed_seconds': time.perf_counter()-started,
                               'voxels': grid.count(), 'input_bytes': path.stat().st_size,
                               'grid_bytes': grid.required_bytes,
                               'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                               'workers': args.workers, 'resolution': args.resolution,
                               'storage': args.storage, 'batch_size': 8192})
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
