import json

import nbtlib
import numpy as np
import pytest

from voxelizer.assign import BlockPalette, linear_to_lab, srgb_to_linear
from voxelizer.cli import main
from voxelizer.export import atomic_output, export_obj, export_schematic
from voxelizer.grid import VoxelGrid
from voxelizer.kernel import encode_varints


def decode_varints(values):
    result = []
    current = shift = 0
    for byte in np.asarray(values, dtype=np.uint8):
        byte = int(byte)
        current |= (byte & 127) << shift
        if byte & 128:
            shift += 7
        else:
            result.append(current)
            current = shift = 0
    assert shift == 0
    return np.asarray(result)


def test_varint_boundaries():
    values = np.array([0, 1, 127, 128, 255, 16383, 16384, 2**31-1], dtype=np.int32)
    np.testing.assert_array_equal(decode_varints(encode_varints(values)), values)


def test_schematic_axis_order_and_crop(tmp_path):
    palette = BlockPalette(preset='wool', legacy=True)
    with VoxelGrid((6, 5, 7)) as grid:
        expected = np.zeros((4, 5, 3), dtype=np.int32)
        for point, index in [((1, 1, 1), 1), ((3, 4, 5), 2), ((2, 2, 4), 3)]:
            x, y, z = point
            grid.values[z, y, x, :3] = srgb_to_linear(palette.rgb[index-1])
            grid.values[z, y, x, 3] = 1
            expected[y-1, z-1, x-1] = index
        modern = tmp_path / 'modern.schem'
        legacy = tmp_path / 'legacy.schematic'
        export_schematic(grid, palette, modern)
        export_schematic(grid, palette, legacy, legacy=True)
    modern_nbt, legacy_nbt = nbtlib.load(modern), nbtlib.load(legacy)
    assert tuple(int(modern_nbt[k]) for k in ('Width', 'Height', 'Length')) == (3, 4, 5)
    assert int(modern_nbt['Version']) == 2
    np.testing.assert_array_equal(np.asarray(modern_nbt['Offset']), [1, 1, 1])
    decoded = decode_varints(modern_nbt['BlockData']).reshape(4, 5, 3)
    np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(np.asarray(legacy_nbt['Blocks'], dtype=np.uint8).reshape(4, 5, 3), palette.ids[expected])
    np.testing.assert_array_equal(np.asarray(legacy_nbt['Data'], dtype=np.uint8).reshape(4, 5, 3), palette.metadata[expected])


def test_obj_hides_internal_faces_and_winds_outward(tmp_path):
    filename = tmp_path / 'two.obj'
    with VoxelGrid((2, 1, 1)) as grid:
        grid.values[:] = 1
        assert export_obj(grid, filename) == 10
    lines = filename.read_text().splitlines()
    vertices = np.array([[float(v) for v in line.split()[1:4]] for line in lines if line.startswith('v ')])
    assert len(vertices) == 40
    for face in vertices.reshape(-1, 4, 3):
        normal = np.cross(face[1]-face[0], face[2]-face[0])
        assert np.dot(normal, face.mean(0)-[1, 0.5, 0.5]) > 0


def test_atomic_failure_does_not_replace_output(tmp_path):
    path = tmp_path / 'old.obj'
    path.write_text('original')
    with pytest.raises(RuntimeError):
        with atomic_output(path, overwrite=True) as stream:
            stream.write('replacement')
            raise RuntimeError('interrupted export')
    assert path.read_text() == 'original'
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match='exists'):
        with atomic_output(path):
            pass


def test_palette_metrics_and_presets():
    palette = BlockPalette('concrete')
    assert len(palette.names) == 17
    np.testing.assert_array_equal(palette.match(srgb_to_linear(palette.rgb)), np.arange(1, 17))
    np.testing.assert_allclose(linear_to_lab([[1, 1, 1]]), [[100, 0, 0]], atol=1e-3)
    opaque = BlockPalette('opaque')
    assert all(not name.endswith('_stained_glass') for name in opaque.names)
    assert all(not name.endswith('_concrete_powder') for name in opaque.names)


def test_cli_end_to_end_and_errors(triangle_glb, tmp_path):
    output, stats = tmp_path / 'nested' / 'out.schem', tmp_path / 'stats.json'
    assert main([str(triangle_glb), '-o', str(output), '-r', '8', '--storage', 'disk', '--work-dir', str(tmp_path), '--stats', str(stats), '--quiet']) == 0
    report = json.loads(stats.read_text())
    assert report['triangles'] == 1
    assert report['voxels'] > 0
    assert nbtlib.load(output)['Width'] == 8
    assert not list(tmp_path.glob('.voxelizer-*'))
    assert main([str(triangle_glb), '-o', str(output), '--quiet']) == 1
    assert main([str(triangle_glb), '-o', str(tmp_path/'bad.obj'), '-r', '3', '4', '--quiet']) == 1
    assert main([str(triangle_glb), '-o', str(tmp_path/'bad.obj'), '--stats', str(triangle_glb), '--quiet']) == 1


def test_greedy_merging_and_normals(tmp_path):
    output = tmp_path / 'greedy.obj'
    with VoxelGrid((4, 2, 3)) as grid:
        grid.values[:] = 1
        assert export_obj(grid, output, greedy=True) == 6
    vertices = np.array([[float(v) for v in line.split()[1:4]] for line in output.read_text().splitlines() if line.startswith('v ')])
    for face in vertices.reshape(-1, 4, 3):
        normal = np.cross(face[1]-face[0], face[2]-face[0])
        assert np.dot(normal, face.mean(0)-[2, 1, 1.5]) > 0


def test_custom_palette_and_resource_pack_builder(tmp_path):
    from PIL import Image
    from tools.build_palette import build_palette

    Image.new('RGBA', (2, 2), (255, 0, 0, 255)).save(tmp_path/'red.png')
    entries = build_palette({'minecraft:red_wool': ['red.png']}, tmp_path)
    path = tmp_path/'palette.json'
    path.write_text(json.dumps(entries))
    palette = BlockPalette(custom=path, legacy=True)
    assert palette.names == ['minecraft:air', 'minecraft:red_wool']
    assert palette.ids[1] == 35 and palette.metadata[1] == 14
    np.testing.assert_allclose(entries[0]['colour']['r'], 1)
