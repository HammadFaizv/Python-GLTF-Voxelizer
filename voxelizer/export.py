import gzip
import os
import struct
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .assign import linear_to_srgb
from .kernel import encode_varints, merge_rectangles, pack_block_states
from .catalog import parse_state


@contextmanager
def atomic_output(filename, binary=False, overwrite=False):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise ValueError(f'Output exists: {path}; pass --overwrite to replace it')
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb' if binary else 'w') as stream:
            yield stream
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _header(stream, tag, name):
    encoded = name.encode('utf8')
    stream.write(struct.pack('>BH', tag, len(encoded)) + encoded)


def _number(stream, tag, name, value, fmt='i'):
    _header(stream, tag, name)
    stream.write(struct.pack('>' + fmt, value))


def _string(stream, name, value):
    encoded = value.encode('utf8')
    _header(stream, 8, name)
    stream.write(struct.pack('>H', len(encoded)) + encoded)


def _empty_list(stream, name):
    _header(stream, 9, name)
    stream.write(struct.pack('>Bi', 10, 0))


def export_schematic(grid, palette, filename, legacy=False, overwrite=False, data_version=None, work_dir=None):
    data_version = palette.data_version if data_version is None else data_version
    if legacy and not palette.legacy:
        raise ValueError("Legacy export requires a legacy block palette")
    if data_version < 1:
        raise ValueError("Minecraft data version must be positive")
    lower, upper = grid.bounds()
    width, height, length = (int(v) for v in upper-lower+1)
    if max(width, height, length) > 32767:
        raise ValueError('Schematic dimensions must fit signed 16-bit integers')
    total = width * height * length
    if total > 2**31-1:
        raise ValueError('Schematic block count exceeds the NBT byte-array limit')
    with atomic_output(filename, binary=True, overwrite=overwrite) as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as stream:
            _header(stream, 10, 'Schematic')
            for name, value in [('Width', width), ('Height', height), ('Length', length)]:
                _number(stream, 2, name, value, 'h')
            if legacy:
                _string(stream, 'Materials', 'Alpha')
                for tag, lookup in [('Blocks', palette.ids), ('Data', palette.metadata)]:
                    _header(stream, 7, tag)
                    stream.write(struct.pack('>i', total))
                    for y in range(int(lower[1]), int(upper[1])+1):
                        for z in range(int(lower[2]), int(upper[2])+1):
                            row = grid.values[z, y, lower[0]:upper[0]+1]
                            stream.write(lookup[palette.grid_row(grid, z, y, int(lower[0]), int(upper[0])+1)].tobytes())
                _empty_list(stream, 'Entities')
                _empty_list(stream, 'TileEntities')
            else:
                _number(stream, 3, 'Version', 2)
                _number(stream, 3, 'DataVersion', data_version)
                _header(stream, 11, 'Offset')
                stream.write(struct.pack('>iiii', 3, *[int(v) for v in lower]))
                _number(stream, 3, 'PaletteMax', len(palette.names))
                _header(stream, 10, 'Palette')
                for index, name in enumerate(palette.names):
                    _number(stream, 3, name, index)
                stream.write(b'\0')
                with tempfile.TemporaryFile(dir=work_dir) as block_data:
                    size = 0
                    for y in range(int(lower[1]), int(upper[1])+1):
                        for z in range(int(lower[2]), int(upper[2])+1):
                            row = grid.values[z, y, lower[0]:upper[0]+1]
                            encoded = encode_varints(palette.grid_row(grid, z, y, int(lower[0]), int(upper[0])+1))
                            size += len(encoded)
                            if size > 2**31-1:
                                raise ValueError('Encoded block data exceeds the NBT byte-array limit')
                            block_data.write(encoded.tobytes())
                    _header(stream, 7, 'BlockData')
                    stream.write(struct.pack('>i', size))
                    block_data.seek(0)
                    while chunk := block_data.read(1024**2):
                        stream.write(chunk)
                _empty_list(stream, 'BlockEntities')
                _empty_list(stream, 'Entities')
            stream.write(b'\0')


FACES = (
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
)


def export_obj(grid, filename, overwrite=False, greedy=False):
    if greedy:
        return export_greedy_obj(grid, filename, overwrite)
    width, height, depth = grid.shape
    faces = 0
    with atomic_output(filename, overwrite=overwrite) as stream:
        stream.write('# Voxel surface; vertex colors use the OBJ RGB extension\n')
        for z, y, row in grid.rows():
            occupied = np.flatnonzero(row[:, 3])
            if not len(occupied):
                continue
            colors = linear_to_srgb(row[occupied, :3] / row[occupied, 3, None])
            for x, color in zip(occupied, colors):
                rgb = ' '.join(f'{v:.6f}' for v in color)
                for (dx, dy, dz), corners in FACES:
                    nx, ny, nz = x+dx, y+dy, z+dz
                    if 0 <= nx < width and 0 <= ny < height and 0 <= nz < depth and grid.values[nz, ny, nx, 3] > 0:
                        continue
                    for cx, cy, cz in corners:
                        stream.write(f'v {x+cx} {y+cy} {z+cz} {rgb}\n')
                    stream.write('f -4 -3 -2 -1\n')
                    faces += 1
    return faces



def _plane(values, axis, coordinate):
    if axis == 0:
        return values[:, :, coordinate]
    if axis == 1:
        return values[:, coordinate, :].transpose(1, 0, 2)
    return values[coordinate]


def export_greedy_obj(grid, filename, overwrite=False):
    faces = 0
    with atomic_output(filename, overwrite=overwrite) as stream:
        stream.write('# Greedy voxel surface; vertex colors quantized to 8-bit RGB\n')
        for axis in range(3):
            u_axis, v_axis = (axis+1) % 3, (axis+2) % 3
            for coordinate in range(grid.shape[axis]):
                plane = _plane(grid.values, axis, coordinate)
                occupied = plane[..., 3] > 0
                rgb = np.zeros((*occupied.shape, 3), dtype=np.uint32)
                rgb[occupied] = np.rint(255 * linear_to_srgb(plane[occupied, :3] / plane[occupied, 3, None])).astype(np.uint32)
                packed = ((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]) + 1
                for direction in (-1, 1):
                    neighbor = coordinate + direction
                    visible = occupied.copy()
                    if 0 <= neighbor < grid.shape[axis]:
                        visible &= _plane(grid.values, axis, neighbor)[..., 3] == 0
                    mask = np.where(visible, packed, 0).astype(np.int64)
                    for u, v, width, height, color in merge_rectangles(mask):
                        color = int(color)-1
                        rgb_text = ' '.join(f'{((color >> shift) & 255)/255:.6f}' for shift in (16, 8, 0))
                        corners = [(u, v), (u+width, v), (u+width, v+height), (u, v+height)]
                        if direction < 0:
                            corners.reverse()
                        for first, second in corners:
                            point = [0, 0, 0]
                            point[axis] = coordinate + (direction > 0)
                            point[u_axis], point[v_axis] = first, second
                            stream.write(f'v {point[0]} {point[1]} {point[2]} {rgb_text}\n')
                        stream.write('f -4 -3 -2 -1\n')
                        faces += 1
    return faces


def _vector(stream, name, values):
    _header(stream, 10, name)
    for axis, value in zip(('x', 'y', 'z'), values):
        _number(stream, 3, axis, int(value))
    stream.write(b'\0')


def export_litematic(grid, palette, filename, overwrite=False, data_version=None):
    data_version = palette.data_version if data_version is None else data_version
    if data_version < 1:
        raise ValueError('Minecraft data version must be positive')
    lower, upper = grid.bounds()
    shape = upper-lower+1
    volume = int(np.prod(shape))
    if volume > 2**31-1:
        raise ValueError('Litematic region exceeds the supported block-count limit')
    bits = max(2, (len(palette.names)-1).bit_length())
    word_count = (volume*bits+63)//64
    if word_count > 2**31-1:
        raise ValueError('Litematic packed array exceeds the NBT limit')
    with atomic_output(filename, binary=True, overwrite=overwrite) as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as stream:
            _header(stream, 10, '')
            _number(stream, 3, 'Version', 6)
            _number(stream, 3, 'SubVersion', 1)
            _number(stream, 3, 'MinecraftDataVersion', data_version)
            _header(stream, 10, 'Metadata')
            _string(stream, 'Name', Path(filename).stem)
            _string(stream, 'Author', 'GLTF Voxelizer')
            _string(stream, 'Description', 'Voxelized surface mesh')
            now = int(time.time()*1000)
            _number(stream, 4, 'TimeCreated', now, 'q')
            _number(stream, 4, 'TimeModified', now, 'q')
            _number(stream, 3, 'RegionCount', 1)
            _number(stream, 3, 'TotalVolume', volume)
            _number(stream, 3, 'TotalBlocks', grid.count())
            _vector(stream, 'EnclosingSize', shape)
            stream.write(b'\0')
            _header(stream, 10, 'Regions')
            _header(stream, 10, 'main')
            _vector(stream, 'Position', lower)
            _vector(stream, 'Size', shape)
            _header(stream, 9, 'BlockStatePalette')
            stream.write(struct.pack('>Bi', 10, len(palette.names)))
            for state in palette.names:
                name, properties = parse_state(state)
                _string(stream, 'Name', name)
                if properties:
                    _header(stream, 10, 'Properties')
                    for key, value in sorted(properties.items()):
                        _string(stream, key, value)
                    stream.write(b'\0')
                stream.write(b'\0')
            for tag in ('Entities', 'TileEntities', 'PendingBlockTicks', 'PendingFluidTicks'):
                _empty_list(stream, tag)
            _header(stream, 12, 'BlockStates')
            stream.write(struct.pack('>i', word_count))
            carry, used = np.uint64(0), 0
            for y in range(int(lower[1]), int(upper[1])+1):
                for z in range(int(lower[2]), int(upper[2])+1):
                    values = palette.grid_row(grid, z, y, int(lower[0]), int(upper[0])+1)
                    words, carry, used = pack_block_states(values, bits, np.uint64(carry), used)
                    stream.write(words.astype('>u8').tobytes())
            if used:
                stream.write(struct.pack('>Q', int(carry)))
            stream.write(b'\0\0\0')
