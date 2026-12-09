import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .assign import linear_to_srgb, srgb_to_linear
from .catalog import CATALOG_PATH, DATA_DIR, FACE_NAMES, parse_state, read_json


def texture_frame(filename):
    filename = Path(filename)
    with Image.open(filename) as image:
        image = image.convert('RGBA')
        metadata = filename.with_name(filename.name+'.mcmeta')
        if metadata.exists():
            animation = read_json(metadata).get('animation')
            if animation is not None:
                width = animation.get('width', image.width)
                height = animation.get('height', min(image.size))
                frames = animation.get('frames', [0]) or [0]
                first = frames[0]
                index = first.get('index', 0) if isinstance(first, dict) else first
                columns = max(1, image.width//width)
                x, y = index % columns*width, index//columns*height
                image = image.crop((x, y, x+width, y+height))
        return np.asarray(image.resize((16, 16), Image.Resampling.NEAREST)).copy()


def build_texture_atlas(texture_dir, catalog=None, output_dir=DATA_DIR):
    catalog = catalog or read_json(CATALOG_PATH)
    names = ['minecraft:air'] + [block['name'] for block in catalog['blocks']]
    columns, tile_size, padding = 64, 18, 1
    rows = math.ceil(len(names)*6/columns)
    atlas = np.zeros((rows*tile_size, columns*tile_size, 4), dtype=np.uint8)
    for index, block in enumerate(catalog['blocks'], 1):
        for face, name in enumerate(FACE_NAMES):
            pixels = texture_frame(Path(texture_dir)/block['textures'][name])
            linear = srgb_to_linear(pixels[..., :3]/255)
            alpha = pixels[..., 3]/255
            mean = (linear*alpha[..., None]).sum(axis=(0, 1))/max(alpha.sum(), 1e-12)
            target = srgb_to_linear([block['faces'][name][channel] for channel in ('r', 'g', 'b')])
            gain = np.divide(target, mean, out=np.ones(3), where=mean > 1e-12)
            pixels[..., :3] = np.rint(linear_to_srgb(linear*gain)*255).astype(np.uint8)
            pixels = np.pad(pixels, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
            slot = index*6+face
            x, y = slot % columns*tile_size, slot//columns*tile_size
            atlas[y:y+tile_size, x:x+tile_size] = pixels
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas).save(output_dir/'block_atlas_26_2.png')
    metadata = {'columns': columns, 'rows': rows, 'tile_size': tile_size, 'padding': padding,
                'names': names, 'minecraft_version': catalog['minecraft_version']}
    (output_dir/'block_atlas_26_2.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def palette_atlas(palette):
    metadata = read_json(DATA_DIR/'block_atlas_26_2.json')
    indices = {name: index for index, name in enumerate(metadata.pop('names'))}
    for name, index in list(indices.items()):
        indices.setdefault(parse_state(name)[0], index)
    metadata['indices'] = [indices.get(name, indices.get(parse_state(name)[0], 0)) for name in palette.names]
    return metadata
