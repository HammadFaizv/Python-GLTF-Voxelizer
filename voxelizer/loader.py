import base64
import json
import struct
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image


COMPONENTS = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


@dataclass
class Material:
    factor: np.ndarray
    image: np.ndarray
    textured: bool = False
    wrap_s: int = 10497
    wrap_t: int = 10497
    alpha_mode: int = 0
    alpha_cutoff: float = 0.5
    texcoord: int = 0
    uv_offset: tuple = (0.0, 0.0)
    uv_scale: tuple = (1.0, 1.0)
    uv_rotation: float = 0.0


@dataclass
class TriangleBatch:
    positions: np.ndarray
    uv: np.ndarray
    colors: np.ndarray
    material: Material


def node_matrix(node):
    if 'matrix' in node:
        return np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    rotation = np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.asarray(node.get('scale', [1, 1, 1]))
    matrix[:3, 3] = node.get('translation', [0, 0, 0])
    return matrix


class GLBReader:
    def __init__(self, filename, texture_cache_mb=128):
        self.path = Path(filename).resolve()
        self._maps = []
        self._textures = OrderedDict()
        self._validated_sparse = set()
        self.texture_cache_bytes = int(texture_cache_mb * 1024**2)
        self._closed = False
        try:
            self._open()
        except Exception:
            self.close()
            raise

    def _open(self):
        if self.path.suffix.lower() == '.gltf':
            model = json.loads(self.path.read_text(encoding='utf8'))
            self._load_model(model, None)
            return
        with self.path.open('rb') as stream:
            header = stream.read(12)
            if len(header) != 12:
                raise ValueError('Truncated GLB header')
            magic, version, length = struct.unpack('<4sII', header)
            if magic != b'glTF' or version != 2 or length != self.path.stat().st_size:
                raise ValueError('Expected a complete GLB 2.0 file')
            binary = None
            model = None
            while stream.tell() < length:
                chunk_header = stream.read(8)
                if len(chunk_header) != 8:
                    raise ValueError('Truncated GLB chunk')
                size, kind = struct.unpack('<II', chunk_header)
                offset = stream.tell()
                if offset + size > length or size % 4:
                    raise ValueError('Invalid GLB chunk length')
                if kind == 0x4E4F534A:
                    model = json.loads(stream.read(size))
                elif kind == 0x004E4942:
                    binary = (offset, size)
                    stream.seek(size, 1)
                else:
                    stream.seek(size, 1)
        if model is None:
            raise ValueError('GLB has no JSON chunk')
        self._load_model(model, binary)

    def _load_model(self, model, binary):
        if model.get('asset', {}).get('version') != '2.0':
            raise ValueError('Expected glTF asset version 2.0')
        self.model = model
        supported = {'KHR_texture_transform', 'KHR_materials_unlit'}
        unsupported = set(model.get('extensionsRequired', [])) - supported
        if unsupported:
            raise ValueError(f'Unsupported required extensions: {sorted(unsupported)}')
        self.buffers = []
        for index, buffer in enumerate(model.get('buffers', [])):
            if 'uri' in buffer:
                data = self._uri(buffer['uri'], mapped=True)
            elif index == 0 and binary:
                data = np.memmap(self.path, mode='r', dtype='u1', offset=binary[0], shape=(binary[1],))
                self._maps.append(data)
            else:
                raise ValueError('Missing buffer data')
            if len(data) < buffer['byteLength']:
                raise ValueError('Buffer is shorter than its declared length')
            self.buffers.append(data)

    def _uri(self, uri, mapped=False):
        if uri.startswith('data:'):
            metadata, payload = uri.split(',', 1)
            if ';base64' not in metadata:
                raise ValueError('Only base64 data URIs are supported')
            return base64.b64decode(payload, validate=True)
        if '://' in uri:
            raise ValueError('Remote resources are not supported')
        path = (self.path.parent / unquote(uri)).resolve()
        if not path.is_relative_to(self.path.parent):
            raise ValueError('External resources must stay inside the model directory')
        if mapped:
            data = np.memmap(path, mode='r', dtype='u1')
            self._maps.append(data)
            return data
        return path.read_bytes()

    def _view(self, view_index, offset, count, dtype, width):
        view = self.model['bufferViews'][view_index]
        if 'EXT_meshopt_compression' in view.get('extensions', {}):
            raise ValueError('Decompress meshopt geometry before conversion')
        dtype = np.dtype(dtype)
        stride = view.get('byteStride', dtype.itemsize * width)
        required = offset + (count - 1) * stride + dtype.itemsize * width if count else offset
        if offset < 0 or count < 0 or stride < dtype.itemsize * width or required > view['byteLength']:
            raise ValueError('Accessor exceeds its buffer view')
        start = view.get('byteOffset', 0)
        buffer = self.buffers[view['buffer']]
        if start < 0 or start + view['byteLength'] > len(buffer):
            raise ValueError('Buffer view exceeds its buffer')
        return np.ndarray((count, width), dtype=dtype, buffer=buffer,
                          offset=start + offset, strides=(stride, dtype.itemsize))

    def accessor(self, index, selection=None):
        accessor = self.model['accessors'][index]
        if accessor['type'] not in WIDTHS or accessor['componentType'] not in COMPONENTS:
            raise ValueError('Unsupported accessor type')
        width = WIDTHS[accessor['type']]
        dtype = COMPONENTS[accessor['componentType']]
        count = accessor['count']
        if 'bufferView' in accessor:
            data = self._view(accessor['bufferView'], accessor.get('byteOffset', 0), count, dtype, width)
        else:
            data = None
        if selection is not None:
            selection = np.asarray(selection, dtype=np.int64)
            if np.any(selection < 0) or np.any(selection >= count):
                raise ValueError('Accessor selection is out of range')
            data = np.zeros((len(selection), width), dtype=dtype) if data is None else data[selection].copy()
        elif data is None:
            data = np.zeros((count, width), dtype=dtype)
        sparse = accessor.get('sparse')
        if sparse:
            ids = sparse['indices']
            values = sparse['values']
            if ids['componentType'] not in (5121, 5123, 5125):
                raise ValueError('Invalid sparse index type')
            indices = self._view(ids['bufferView'], ids.get('byteOffset', 0), sparse['count'],
                                 COMPONENTS[ids['componentType']], 1).ravel()
            sparse_values = self._view(values['bufferView'], values.get('byteOffset', 0),
                                       sparse['count'], dtype, width)
            if index not in self._validated_sparse:
                previous = -1
                for start in range(0, len(indices), 65536):
                    chunk = indices[start:start+65536]
                    if np.any(chunk >= count) or int(chunk[0]) <= previous or np.any(chunk[1:] <= chunk[:-1]):
                        raise ValueError('Sparse indices must be ordered, unique, and in range')
                    previous = int(chunk[-1])
                self._validated_sparse.add(index)
            if selection is None:
                data = data.copy()
                data[indices] = sparse_values
            elif len(indices):
                locations = np.searchsorted(indices, selection)
                valid = locations < len(indices)
                valid[valid] &= indices[locations[valid]] == selection[valid]
                data[valid] = sparse_values[locations[valid]]
        return data

    def _attribute(self, index, ids):
        data = self.accessor(index, ids).astype(np.float64)
        accessor = self.model['accessors'][index]
        if accessor.get('normalized') and accessor['componentType'] != 5126:
            info = np.iinfo(COMPONENTS[accessor['componentType']])
            data /= info.max
            if info.min < 0:
                data = np.maximum(data, -1)
        return data

    def instances(self):
        nodes = self.model.get('nodes', [])
        scenes = self.model.get('scenes', [])
        if scenes:
            roots = scenes[self.model.get('scene', 0)].get('nodes', [])
        elif nodes:
            children = {child for node in nodes for child in node.get('children', [])}
            roots = [i for i in range(len(nodes)) if i not in children]
            if not roots:
                raise ValueError('Scene graph has no root')
        else:
            for mesh in self.model.get('meshes', []):
                yield mesh, np.eye(4)
            return
        stack = [(i, np.eye(4), frozenset()) for i in reversed(roots)]
        while stack:
            index, parent, ancestors = stack.pop()
            if index in ancestors:
                raise ValueError('Scene graph contains a cycle')
            node = nodes[index]
            matrix = parent @ node_matrix(node)
            if 'skin' in node:
                raise ValueError('Skinned meshes must be baked before conversion')
            if 'mesh' in node:
                mesh = self.model['meshes'][node['mesh']]
                if any(p.get('targets') for p in mesh['primitives']):
                    raise ValueError('Morph targets must be baked before conversion')
                yield mesh, matrix
            for child in reversed(node.get('children', [])):
                stack.append((child, matrix, ancestors | {index}))

    def primitives(self):
        for mesh, matrix in self.instances():
            for primitive in mesh['primitives']:
                if primitive.get('mode', 4) != 4:
                    raise ValueError('Only TRIANGLES primitives are supported')
                if 'KHR_draco_mesh_compression' in primitive.get('extensions', {}):
                    raise ValueError('Decompress Draco geometry before conversion')
                yield primitive, matrix

    def triangle_count(self):
        total = 0
        for primitive, _ in self.primitives():
            index = primitive.get('indices', primitive['attributes']['POSITION'])
            count = self.model['accessors'][index]['count']
            if count % 3:
                raise ValueError('Triangle index count must be divisible by three')
            total += count // 3
        return total

    def bounds(self, batch_size=65536):
        lower = np.full(3, np.inf)
        upper = np.full(3, -np.inf)
        for primitive, matrix in self.primitives():
            position_index = primitive['attributes']['POSITION']
            count = self.model['accessors'][position_index]['count']
            for start in range(0, count, batch_size):
                ids = np.arange(start, min(count, start + batch_size))
                points = self._attribute(position_index, ids) @ matrix[:3, :3].T + matrix[:3, 3]
                if not np.all(np.isfinite(points)):
                    raise ValueError('Mesh contains non-finite positions')
                lower = np.minimum(lower, points.min(0))
                upper = np.maximum(upper, points.max(0))
        if not np.all(np.isfinite([lower, upper])):
            raise ValueError('Scene has no vertices')
        return lower, upper

    def _image(self, index):
        if index in self._textures:
            self._textures.move_to_end(index)
            return self._textures[index]
        image = self.model['images'][index]
        if 'bufferView' in image:
            view = self.model['bufferViews'][image['bufferView']]
            start = view.get('byteOffset', 0)
            payload = self.buffers[view['buffer']][start:start + view['byteLength']]
        else:
            payload = self._uri(image['uri'])
        with Image.open(BytesIO(bytes(payload))) as source:
            result = np.asarray(source.convert('RGBA'))
        while self._textures and sum(v.nbytes for v in self._textures.values()) + result.nbytes > self.texture_cache_bytes:
            self._textures.popitem(last=False)
        if result.nbytes <= self.texture_cache_bytes:
            self._textures[index] = result
        return result

    def material(self, primitive):
        materials = self.model.get('materials', [])
        source = materials[primitive['material']] if 'material' in primitive else {}
        pbr = source.get('pbrMetallicRoughness', {})
        material = Material(np.asarray(pbr.get('baseColorFactor', [1, 1, 1, 1]), dtype=np.float64),
                            np.full((1, 1, 4), 255, dtype=np.uint8),
                            alpha_mode={'OPAQUE': 0, 'MASK': 1, 'BLEND': 2}[source.get('alphaMode', 'OPAQUE')],
                            alpha_cutoff=source.get('alphaCutoff', 0.5))
        texture_info = pbr.get('baseColorTexture')
        if texture_info:
            texture = self.model['textures'][texture_info['index']]
            sampler = self.model.get('samplers', [])[texture['sampler']] if 'sampler' in texture else {}
            transform = texture_info.get('extensions', {}).get('KHR_texture_transform', {})
            material.image = self._image(texture['source'])
            material.textured = True
            material.wrap_s = sampler.get('wrapS', 10497)
            material.wrap_t = sampler.get('wrapT', 10497)
            material.texcoord = transform.get('texCoord', texture_info.get('texCoord', 0))
            material.uv_offset = tuple(transform.get('offset', [0, 0]))
            material.uv_scale = tuple(transform.get('scale', [1, 1]))
            material.uv_rotation = transform.get('rotation', 0)
        return material

    def batches(self, batch_size=8192):
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        for primitive, matrix in self.primitives():
            attributes = primitive['attributes']
            position_index = attributes['POSITION']
            vertex_count = self.model['accessors'][position_index]['count']
            material = self.material(primitive)
            index_accessor = primitive.get('indices')
            if index_accessor is not None:
                accessor = self.model['accessors'][index_accessor]
                if accessor['componentType'] not in (5121, 5123, 5125) or accessor['type'] != 'SCALAR':
                    raise ValueError('Invalid triangle index accessor')
            count = vertex_count if index_accessor is None else self.model['accessors'][index_accessor]['count']
            if count % 3:
                raise ValueError('Triangle index count must be divisible by three')
            for start in range(0, count, batch_size * 3):
                selection = np.arange(start, min(count, start + batch_size * 3))
                ids = selection if index_accessor is None else self.accessor(index_accessor, selection).ravel()
                if np.any(ids >= vertex_count):
                    raise ValueError('Triangle index exceeds vertex count')
                points = self._attribute(position_index, ids) @ matrix[:3, :3].T + matrix[:3, 3]
                if not np.all(np.isfinite(points)):
                    raise ValueError('Mesh contains non-finite positions')
                uv = np.zeros((len(ids), 2), dtype=np.float64)
                if material.textured:
                    key = f'TEXCOORD_{material.texcoord}'
                    if key not in attributes:
                        raise ValueError(f'Textured primitive has no {key}')
                    uv = self._attribute(attributes[key], ids)
                    uv *= material.uv_scale
                    angle = material.uv_rotation
                    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                    uv = uv @ rotation.T + material.uv_offset
                colors = np.ones((len(ids), 4), dtype=np.float64)
                if 'COLOR_0' in attributes:
                    vertex_colors = self._attribute(attributes['COLOR_0'], ids)
                    colors[:, :vertex_colors.shape[1]] = vertex_colors
                if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(colors)):
                    raise ValueError('Mesh contains non-finite UVs or colors')
                yield TriangleBatch(points.reshape(-1, 3, 3), uv.reshape(-1, 3, 2),
                                    colors.reshape(-1, 3, 4), material)

    def close(self):
        if self._closed:
            return
        self._textures.clear()
        for array in self._maps:
            array._mmap.close()
        self._maps.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
