import json
import struct
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np
import pytest

from voxelizer.grid import VoxelGrid
from voxelizer.loader import GLBReader
from voxelizer.pipeline import voxelize
from voxelizer.preview import create_preview, exposed_cells
from voxelizer.preprocess import GridTransform
from voxelizer.viewer_server import ViewerServer


def test_preview_removes_interior_and_bounds_payload(tmp_path):
    path = tmp_path / 'preview.bin'
    with VoxelGrid((5, 5, 5)) as grid:
        grid.values[:] = [1, 0, 0, 1]
        assert not exposed_cells(grid, 2)[2, 2]
        result = create_preview(grid, path, limit=20)
        assert result['surface'] == 98
        assert result['count'] <= 20
        assert result['sampled']
    payload = path.read_bytes()
    magic, count = struct.unpack_from('<4sI', payload)
    assert magic == b'VXP1'
    assert len(payload) == 8 + count * 20
    positions = np.frombuffer(payload, dtype='<f4', count=count*3, offset=8).reshape(-1, 3)
    assert np.all(np.any((positions == 0) | (positions == 4), axis=1))
    rgb = np.frombuffer(payload, dtype='u1', count=count*3, offset=8+count*12).reshape(-1, 3)
    np.testing.assert_array_equal(rgb, np.tile([255, 0, 0], (count, 1)))
    ids = np.frombuffer(payload, dtype='<u2', count=count, offset=8+count*18)
    assert np.all(ids > 0) and np.all(ids < len(result['palette']))


def test_gltf_with_external_buffer(triangle_glb):
    data = triangle_glb.read_bytes()
    length, _ = struct.unpack_from('<II', data, 12)
    model = json.loads(data[20:20+length])
    model['buffers'][0]['uri'] = 'mesh%20data.bin'
    (triangle_glb.parent / 'mesh data.bin').write_bytes(data[28+length:])
    path = triangle_glb.with_suffix('.gltf')
    path.write_text(json.dumps(model))
    with GLBReader(path) as reader:
        assert reader.triangle_count() == 1
        assert len(list(reader.batches())) == 1
        np.testing.assert_allclose(reader.bounds(), [[0, 0, 0], [2, 2, 0]])


def test_pipeline_progress_and_cancellation(triangle_glb):
    with GLBReader(triangle_glb) as reader:
        transform = GridTransform.from_bounds(*reader.bounds(), [8])
        with VoxelGrid(transform.shape) as grid:
            updates = []
            stats = voxelize(reader, grid, transform, progress=updates.append)
            assert updates == [1] and stats['triangles'] == 1
            with pytest.raises(CancelledError):
                voxelize(reader, grid, transform, cancelled=lambda: True)
        with VoxelGrid(transform.shape) as grid, pytest.raises(CancelledError):
            create_preview(grid, '/tmp/unused-preview.bin', cancelled=lambda: True)


def test_viewer_paths_are_limited_to_registered_roots(tmp_path):
    server = object.__new__(ViewerServer)
    server.work_dir = tmp_path
    server.assets = Path(__file__).resolve().parents[1] / 'voxelizer' / 'viewer'
    server.token = 'secret'
    server.models = {'model-key': tmp_path}
    assert server.resolve('/secret/app/index.html') == server.assets / 'index.html'
    assert server.resolve('/secret/model/model-key/mesh.bin') == tmp_path / 'mesh.bin'
    assert server.resolve('/wrong/app/index.html') is None
    assert server.resolve('/secret/preview/../../etc/passwd') is None
    assert server.resolve('/secret/model/model-key/%2e%2e/outside.bin') is None
    assert server.resolve('/secret/model/other/mesh.bin') is None
