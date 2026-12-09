import json
import struct

import numpy as np
import pytest


@pytest.fixture
def write_glb(tmp_path):
    def write(model, binary=b'', name='test.glb'):
        model.setdefault('asset', {'version': '2.0'})
        if binary:
            model.setdefault('buffers', [{'byteLength': len(binary)}])
        document = json.dumps(model).encode()
        document += b' ' * (-len(document) % 4)
        binary += b'\0' * (-len(binary) % 4)
        payload = struct.pack('<II', len(document), 0x4e4f534a) + document
        if binary:
            payload += struct.pack('<II', len(binary), 0x004e4942) + binary
        path = tmp_path / name
        path.write_bytes(struct.pack('<4sII', b'glTF', 2, 12+len(payload)) + payload)
        return path
    return write


@pytest.fixture
def triangle_glb(write_glb):
    positions = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype='<f4')
    model = {
        'bufferViews': [{'buffer': 0, 'byteLength': positions.nbytes}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
        'nodes': [{'mesh': 0}], 'scenes': [{'nodes': [0]}],
    }
    return write_glb(model, positions.tobytes())


@pytest.fixture
def tetrahedron_glb(write_glb):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1],
                          [0, 0, 0], [0, 1, 1], [1, 0, 1],
                          [1, 0, 0], [1, 0, 1], [0, 1, 1]], dtype='<f4')
    model = {
        'bufferViews': [{'buffer': 0, 'byteLength': positions.nbytes}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': len(positions), 'type': 'VEC3'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
    }
    return write_glb(model, positions.tobytes())
