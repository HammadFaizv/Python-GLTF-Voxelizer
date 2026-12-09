import struct
from pathlib import Path

import numpy as np
import pytest

from voxelizer.loader import GLBReader


def test_interleaved_offsets_uint16_and_node_instances(write_glb):
    packed = np.array([[99, 0, 0, 0, 0, 0], [99, 1, 0, 0, 1, 0], [99, 0, 1, 0, 0, 1]], dtype='<f4')
    binary = packed.tobytes() + struct.pack('<4H', 99, 0, 1, 2)
    model = {
        'bufferViews': [{'buffer': 0, 'byteLength': packed.nbytes, 'byteStride': 24},
                        {'buffer': 0, 'byteOffset': packed.nbytes, 'byteLength': 8}],
        'accessors': [{'bufferView': 0, 'byteOffset': 4, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
                      {'bufferView': 1, 'byteOffset': 2, 'componentType': 5123, 'count': 3, 'type': 'SCALAR'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
        'nodes': [{'translation': [10, 0, 0], 'children': [1]}, {'mesh': 0, 'scale': [2, 2, 2]},
                  {'mesh': 0, 'translation': [-1, 0, 0]}],
        'scenes': [{'nodes': [0, 2]}],
    }
    with GLBReader(write_glb(model, binary)) as reader:
        batches = list(reader.batches(1))
        assert len(batches) == 2
        np.testing.assert_allclose(batches[0].positions[0], [[10, 0, 0], [12, 0, 0], [10, 2, 0]])
        np.testing.assert_allclose(reader.bounds(), [[-1, 0, 0], [12, 2, 0]])


def test_sparse_normalized_accessor(write_glb):
    model = {
        'bufferViews': [{'buffer': 0, 'byteLength': 1}, {'buffer': 0, 'byteOffset': 4, 'byteLength': 3}],
        'accessors': [{'componentType': 5121, 'count': 3, 'type': 'VEC3', 'normalized': True,
                       'sparse': {'count': 1, 'indices': {'bufferView': 0, 'componentType': 5121},
                                  'values': {'bufferView': 1}}}],
    }
    with GLBReader(write_glb(model, b'\x01\0\0\0\xff\x80\0')) as reader:
        np.testing.assert_allclose(reader._attribute(0, [0, 1, 2]), [[0, 0, 0], [1, 128/255, 0], [0, 0, 0]])


def test_bad_accessor_and_truncation(write_glb, tmp_path):
    model = {'bufferViews': [{'buffer': 0, 'byteLength': 4}],
             'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3'}]}
    path = write_glb(model, b'\0' * 4)
    with GLBReader(path) as reader, pytest.raises(ValueError, match='exceeds'):
        reader.accessor(0)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='complete'):
        GLBReader(path)


def test_scene_cycle_rejected(write_glb):
    path = write_glb({'nodes': [{'children': [1]}, {'children': [0]}], 'scenes': [{'nodes': [0]}]})
    with GLBReader(path) as reader, pytest.raises(ValueError, match='cycle'):
        list(reader.instances())


@pytest.mark.parametrize('name', ['kettle', 'mutant_skull', 'treasure_chest', 'crate_box', 'christmas_bell'])
def test_bundled_models(name):
    path = Path(__file__).resolve().parents[1] / 'meshes' / (name + '.glb')
    with GLBReader(path) as reader:
        lower, upper = reader.bounds()
        assert np.all(upper >= lower)
        count = 0
        for batch in reader.batches(257):
            assert len(batch.positions) <= 257
            assert np.all(np.isfinite(batch.positions))
            count += len(batch.positions)
        assert count > 0


def test_large_sparse_accessor_only_gathers_requested_elements(write_glb):
    model = {
        'bufferViews': [{'buffer': 0, 'byteLength': 4}, {'buffer': 0, 'byteOffset': 4, 'byteLength': 12}],
        'accessors': [{'componentType': 5126, 'count': 1000000000, 'type': 'VEC3',
                       'sparse': {'count': 1, 'indices': {'bufferView': 0, 'componentType': 5125},
                                  'values': {'bufferView': 1}}}],
    }
    with GLBReader(write_glb(model, struct.pack('<I3f', 999999999, 1, 2, 3))) as reader:
        values = reader.accessor(0, [0, 999999999, 999999999])
        assert values.nbytes == 36
        np.testing.assert_array_equal(values, [[0, 0, 0], [1, 2, 3], [1, 2, 3]])


def test_embedded_texture_transform_and_vertex_colors(write_glb):
    from io import BytesIO
    from PIL import Image

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<f4').tobytes()
    uv = np.array([[0, 0], [1, 0], [0, 1]], dtype='<f4').tobytes()
    colors = bytes([255, 128, 0, 255] * 3)
    png = BytesIO()
    Image.new('RGBA', (2, 2), (100, 50, 25, 255)).save(png, format='PNG')
    payloads = [vertices, uv, colors, png.getvalue()]
    binary = b''
    views = []
    for payload in payloads:
        binary += b'\0' * (-len(binary) % 4)
        views.append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(payload)})
        binary += payload
    model = {
        'bufferViews': views,
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
                      {'bufferView': 1, 'componentType': 5126, 'count': 3, 'type': 'VEC2'},
                      {'bufferView': 2, 'componentType': 5121, 'count': 3, 'type': 'VEC4', 'normalized': True}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'TEXCOORD_0': 1, 'COLOR_0': 2}, 'material': 0}]}],
        'materials': [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0, 'extensions': {'KHR_texture_transform': {'scale': [2, 3], 'offset': [0.1, 0.2]}}}, 'baseColorFactor': [0.5, 1, 1, 1]}}],
        'textures': [{'source': 0, 'sampler': 0}],
        'samplers': [{'wrapS': 33071, 'wrapT': 33648}],
        'images': [{'bufferView': 3, 'mimeType': 'image/png'}],
    }
    with GLBReader(write_glb(model, binary)) as reader:
        batch = next(reader.batches())
        np.testing.assert_allclose(batch.uv[0], [[0.1, 0.2], [2.1, 0.2], [0.1, 3.2]])
        np.testing.assert_allclose(batch.colors[0, 0], [1, 128/255, 0, 1])
        assert batch.material.image.shape == (2, 2, 4)
        assert batch.material.wrap_s == 33071 and batch.material.wrap_t == 33648


def test_unsupported_required_extension(write_glb):
    with pytest.raises(ValueError, match='Unsupported required'):
        GLBReader(write_glb({'extensionsRequired': ['KHR_draco_mesh_compression']}))
