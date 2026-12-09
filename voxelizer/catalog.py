import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


DATA_DIR = Path(__file__).parent / 'data'
CATALOG_PATH = DATA_DIR / 'full_blocks_26_2.json'
DATA_VERSION = 4903
FACE_NAMES = ('down', 'up', 'north', 'south', 'west', 'east')
DIRECTIONS = {'down': (0, -1, 0), 'up': (0, 1, 0), 'north': (0, 0, -1),
              'south': (0, 0, 1), 'west': (-1, 0, 0), 'east': (1, 0, 0)}
DEFAULT_PROPERTIES = {'axis': 'y', 'facing': 'north', 'lit': 'false', 'open': 'false',
                      'powered': 'false', 'waterlogged': 'false', 'snowy': 'false',
                      'persistent': 'true', 'distance': '7', 'half': 'bottom', 'type': 'bottom'}


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def parse_state(name):
    block, separator, properties = name.partition('[')
    if not separator:
        return block, {}
    if not properties.endswith(']'):
        raise ValueError(f'Invalid block state: {name}')
    result = {}
    for pair in properties[:-1].split(','):
        key, value = pair.split('=', 1)
        if not key or not value or key in result:
            raise ValueError(f'Invalid block state: {name}')
        result[key] = value
    return block, result


def state_name(block, properties):
    suffix = ','.join(f'{key}={value}' for key, value in sorted(properties.items()))
    return block + (f'[{suffix}]' if suffix else '')


def _resource(name):
    return name if ':' in name else 'minecraft:' + name


def _linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb+0.055)/1.055)**2.4)


def _srgb(rgb):
    return np.clip(np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.maximum(rgb, 0)**(1/2.4)-0.055), 0, 1)


class BlockModels:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    @lru_cache(maxsize=None)
    def model(self, name, ancestors=()):
        name = _resource(name)
        if name in ancestors:
            raise ValueError('Model inheritance cycle')
        source = self.snapshot['models'].get(name)
        if source is None:
            raise ValueError(f'Missing or builtin model: {name}')
        parent = self.model(source['parent'], ancestors+(name,)) if 'parent' in source else {}
        return {**parent, **source, 'textures': {**parent.get('textures', {}), **source.get('textures', {})}}

    def cube_faces(self, name, partial=False):
        model = self.model(name)
        elements = model.get('elements', [])
        for element in elements:
            if element.get('rotation', {}).get('angle', 0):
                raise ValueError('Rotated model geometry')
            if any(v < 0 for v in element.get('from', [0, 0, 0])) or any(v > 16 for v in element.get('to', [16, 16, 16])):
                raise ValueError('Geometry extends outside a full block')
        cube = next((element for element in elements
                     if element.get('from') == [0, 0, 0] and element.get('to') == [16, 16, 16]
                     and set(element.get('faces', {})) == set(FACE_NAMES)), None)
        if partial:
            if not elements:
                raise ValueError('Multipart model has no geometry')
            descriptions = {}
            for element in elements:
                lower, upper = element['from'], element['to']
                for face, description in element.get('faces', {}).items():
                    direction = DIRECTIONS[face]
                    axis = next(i for i, value in enumerate(direction) if value)
                    boundary = lower[axis] if direction[axis] < 0 else upper[axis]
                    if boundary != (0 if direction[axis] < 0 else 16) or any(lower[i] != 0 or upper[i] != 16 for i in range(3) if i != axis):
                        raise ValueError('Multipart face does not cover a cube boundary')
                    descriptions[face] = description
        elif cube is None:
            raise ValueError('Model does not contain a complete rendered cube')
        else:
            descriptions = cube['faces']
        result = {}
        for face, description in descriptions.items():
            texture = description['texture']
            visited = set()
            while isinstance(texture, str) and texture.startswith('#'):
                if texture in visited:
                    raise ValueError('Texture reference cycle')
                visited.add(texture)
                texture = model['textures'][texture[1:]]
            translucent = isinstance(texture, dict) and texture.get('force_translucent', False)
            texture = texture['sprite'] if isinstance(texture, dict) else texture
            result[face] = {'texture': _resource(texture), 'tinted': 'tintindex' in description,
                            'translucent': translucent}
        return result

    def block(self, name, source):
        variants = source.get('variants')
        if not variants:
            return self.multipart_block(name, source)
        choices = []
        for selector, options in variants.items():
            options = options if isinstance(options, list) else [options]
            for option in options:
                self.cube_faces(option['model'])
            properties = dict(pair.split('=', 1) for pair in selector.split(',') if pair)
            score = sum(value != DEFAULT_PROPERTIES.get(key, value) for key, value in properties.items())
            choices.append((score, selector, properties, options[0]))
        _, _, properties, option = min(choices, key=lambda item: (item[0], item[1]))
        faces = self.cube_faces(option['model'])
        rotated = {}
        inverse = {direction: face for face, direction in DIRECTIONS.items()}
        for face, descriptor in faces.items():
            x, y, z = DIRECTIONS[face]
            for _ in range((option.get('x', 0) // 90) % 4):
                y, z = z, -y
            for _ in range((option.get('y', 0) // 90) % 4):
                x, z = -z, x
            rotated[inverse[(x, y, z)]] = descriptor
        return state_name(name, properties), rotated


    def multipart_block(self, name, source):
        rules = source.get('multipart', [])
        if not rules:
            raise ValueError('Special-rendered block has no model geometry')
        domains = {}
        def collect(condition):
            for key, value in condition.items():
                if key in ('OR', 'AND'):
                    for item in value:
                        collect(item)
                else:
                    domains.setdefault(key, set()).update(value.split('|'))
        for rule in rules:
            collect(rule.get('when', {}))
        properties = {}
        for key, values in domains.items():
            preferred = 'true' if key in FACE_NAMES and 'true' in values else DEFAULT_PROPERTIES.get(key)
            properties[key] = preferred if preferred in values else sorted(values)[0]
        def matches(condition):
            for key, value in condition.items():
                if key == 'OR' and not any(matches(item) for item in value):
                    return False
                if key == 'AND' and not all(matches(item) for item in value):
                    return False
                if key not in ('OR', 'AND') and properties.get(key) not in value.split('|'):
                    return False
            return True
        result = {}
        inverse = {direction: face for face, direction in DIRECTIONS.items()}
        for rule in rules:
            if not matches(rule.get('when', {})):
                continue
            options = rule['apply']
            option = options[0] if isinstance(options, list) else options
            for face, descriptor in self.cube_faces(option['model'], partial=True).items():
                x, y, z = DIRECTIONS[face]
                for _ in range((option.get('x', 0)//90) % 4):
                    y, z = z, -y
                for _ in range((option.get('y', 0)//90) % 4):
                    x, z = -z, x
                result[inverse[(x, y, z)]] = descriptor
        if set(result) != set(FACE_NAMES):
            raise ValueError('Multipart model does not cover all six cube faces')
        return state_name(name, properties), result


def texture_statistics(path, tinted=False, block=''):
    path = Path(path)
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGBA'), dtype=np.float64)/255
    metadata = path.with_name(path.name + '.mcmeta')
    if metadata.exists() and 'animation' in read_json(metadata):
        animation = read_json(metadata)['animation']
        width = animation.get('width', pixels.shape[1])
        height = animation.get('height', min(pixels.shape[:2]))
        frames = animation.get('frames', [0])
        first = frames[0] if frames else 0
        index = first.get('index', 0) if isinstance(first, dict) else first
        columns = max(1, pixels.shape[1]//width)
        left, top = (index % columns)*width, (index//columns)*height
        pixels = pixels[top:top+height, left:left+width]
    if not pixels.size:
        raise ValueError(f'Invalid texture frame: {path.name}')
    if tinted:
        tint = [0.57, 0.74, 0.35] if 'grass' in block else [0.47, 0.67, 0.18]
        if 'spruce' in block:
            tint = [0.38, 0.60, 0.38]
        elif 'birch' in block:
            tint = [0.50, 0.65, 0.33]
        pixels[..., :3] *= tint
    alpha = pixels[..., 3]
    weight = float(alpha.sum())
    if weight == 0:
        raise ValueError(f'Invisible texture: {path.name}')
    rgb = _linear(pixels[..., :3])
    mean = (rgb*alpha[..., None]).sum(axis=(0, 1))/weight
    variance = float((((rgb-mean)**2).sum(axis=2)*alpha).sum()/weight)
    return {'r': float(_srgb(mean)[0]), 'g': float(_srgb(mean)[1]), 'b': float(_srgb(mean)[2]),
            'a': float(alpha.mean())}, variance


def build_catalog(texture_dir, snapshot_path=None):
    texture_dir = Path(texture_dir)
    inventory = read_json(texture_dir/'_list.json')
    files = set(inventory['files'] if isinstance(inventory, dict) else inventory)
    snapshot = read_json(snapshot_path or DATA_DIR/'models_26_2.json.gz')
    models = BlockModels(snapshot)
    blocks, excluded, retained = [], {}, set()
    cache = {}
    for name, source in sorted(snapshot['blockstates'].items()):
        try:
            state, faces = models.block(name, source)
            face_colors, face_variance, textures = [], [], {}
            for face in FACE_NAMES:
                descriptor = faces[face]
                texture = descriptor['texture']
                filename = texture.split(':', 1)[1].removeprefix('block/') + '.png'
                if filename not in files:
                    raise ValueError(f'Texture not in supplied inventory: {filename}')
                key = (filename, descriptor['tinted'], name if descriptor['tinted'] else '')
                if key not in cache:
                    cache[key] = texture_statistics(texture_dir/filename, descriptor['tinted'], name)
                color, variance = cache[key]
                face_colors.append(color)
                face_variance.append(variance)
                textures[face] = filename
            linear = np.array([_linear(np.array([c['r'], c['g'], c['b']])) for c in face_colors])
            mean = _srgb(linear.mean(axis=0))
            color = dict(zip(('r', 'g', 'b'), mean.tolist()))
            color['a'] = min(c['a'] for c in face_colors)
            block = {'name': state, 'block': name, 'colour': color,
                     'faces': dict(zip(FACE_NAMES, face_colors)), 'textures': textures,
                     'texture_variance': float(np.mean(face_variance)),
                     'transparent': any(d['translucent'] for d in faces.values()),
                     'gravity': name in ('minecraft:sand', 'minecraft:red_sand', 'minecraft:gravel') or name.endswith('_concrete_powder')}
            blocks.append(block)
            retained.update(textures.values())
        except (ValueError, KeyError, OSError) as error:
            excluded[name] = str(error)
    return {'schema': 1, 'minecraft_version': snapshot['version'], 'data_version': snapshot['data_version'],
            'source': {'url': snapshot['source'], 'sha1': snapshot['sha1']}, 'face_order': list(FACE_NAMES),
            'blocks': blocks}, {'blocks': excluded, 'textures': sorted(files-retained)}, sorted(retained)
