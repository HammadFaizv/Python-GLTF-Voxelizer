from concurrent.futures import CancelledError

import nbtlib
import numpy as np
import pytest
from litemapy import Schematic

from voxelizer.assign import BlockPalette
from voxelizer.assignment import assign_grid
from voxelizer.export import export_litematic, export_schematic
from voxelizer.grid import VoxelGrid
from voxelizer.preprocess import transform_for_size
from voxelizer.preview import create_preview
from voxelizer.textures import palette_atlas


def test_aspect_locked_and_independent_dimensions():
    lower, upper = [10, -5, 2], [14, -3, 3]
    locked = transform_for_size(lower, upper, [12, 6, 3], True, 0)
    assert locked.shape == (12, 6, 3)
    np.testing.assert_allclose(locked.apply(upper), [12, 6, 3])
    height = transform_for_size(lower, upper, [12, 20, 3], True, 1)
    assert height.shape == (40, 20, 10)
    stretched = transform_for_size(lower, upper, [7, 9, 11], False)
    assert stretched.shape == (7, 9, 11)
    np.testing.assert_allclose(stretched.apply(upper), [7, 9, 11])
    np.testing.assert_allclose(stretched.apply(lower), [0, 0, 0])


def test_flat_size_and_invalid_dimensions():
    assert transform_for_size([0, 0, 0], [4, 2, 0], [12, 6, 1], False).shape == (12, 6, 1)
    with pytest.raises(ValueError, match='Flat'):
        transform_for_size([0, 0, 0], [4, 2, 0], [12, 6, 3], False)
    with pytest.raises(ValueError):
        transform_for_size([0, 0, 0], [4, 2, 1], [0, 6, 3])


def test_voxel_preview_does_not_assign_blocks(tmp_path, monkeypatch):
    def forbidden():
        raise AssertionError('Voxelization must not create a Minecraft palette')
    monkeypatch.setattr('voxelizer.preview.BlockPalette', forbidden)
    with VoxelGrid((2, 2, 2)) as grid:
        grid.values[:] = [1, 0, 0, 1]
        metadata = create_preview(grid, tmp_path/'voxels.bin', assign_blocks=False)
        assert not metadata['assigned'] and metadata['palette'] == []
        data = (tmp_path/'voxels.bin').read_bytes()
        ids = np.frombuffer(data, dtype='<u2', offset=8+metadata['count']*18)
        assert not ids.any()


def test_assignment_caches_all_cells_and_both_exports(tmp_path, monkeypatch):
    palette = BlockPalette(selected=['minecraft:white_wool'])
    with VoxelGrid((4, 3, 2), storage='disk', work_dir=tmp_path) as grid:
        grid.values[:] = [0.2, 0.3, 0.4, 1]
        updates = []
        assignment = assign_grid(grid, palette, progress=lambda value, total: updates.append((value, total)))
        directory = assignment.directory.name
        try:
            np.testing.assert_array_equal(assignment.values, np.ones((2, 3, 4), dtype=np.uint16))
            assert updates[-1] == (2, 2)
            def forbidden(*args, **kwargs):
                raise AssertionError('Export must reuse assigned blocks')
            monkeypatch.setattr(palette, 'match', forbidden)
            preview = create_preview(grid, tmp_path/'assigned.bin', palette=palette, assigned_indices=assignment.values)
            assert preview['assigned']
            export_schematic(grid, assignment, tmp_path/'assigned.schem')
            export_litematic(grid, assignment, tmp_path/'assigned.litematic')
            assert int(nbtlib.load(tmp_path/'assigned.schem')['DataVersion']) == 4903
            region = Schematic.load(str(tmp_path/'assigned.litematic')).regions['main']
            assert region[3, 2, 1].id == 'minecraft:white_wool'
        finally:
            assignment.close()
        from pathlib import Path
        assert not Path(directory).exists()


def test_assignment_cancellation():
    with VoxelGrid((2, 2, 2)) as grid, pytest.raises(CancelledError):
        assign_grid(grid, BlockPalette('wool'), cancelled=lambda: True)


def test_atlas_uses_selected_block_faces():
    palette = BlockPalette(selected=['minecraft:oak_log', 'minecraft:white_wool'])
    atlas = palette_atlas(palette)
    assert atlas['indices'][0] == 0
    assert len(atlas['indices']) == 3
    assert all(index > 0 for index in atlas['indices'][1:])
    from PIL import Image
    from voxelizer.catalog import DATA_DIR
    with Image.open(DATA_DIR/'block_atlas_26_2.png') as image:
        assert image.size == (atlas['columns']*atlas['tile_size'], atlas['rows']*atlas['tile_size'])
