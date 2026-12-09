import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from voxelizer.assign import linear_to_srgb, srgb_to_linear
from voxelizer.export import atomic_output


def build_palette(manifest, texture_dir):
    entries = []
    root = Path(texture_dir).resolve()
    for name, filenames in manifest.items():
        if isinstance(filenames, str):
            filenames = [filenames]
        if not filenames:
            raise ValueError(f'No textures for {name}')
        total = np.zeros(3)
        alpha_sum = pixels = 0
        for filename in filenames:
            path = (root / filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Texture paths must stay within the texture directory')
            with Image.open(path) as image:
                rgb = np.asarray(image.convert('RGBA'), dtype=np.float64) / 255
            alpha = rgb[..., 3]
            total += (srgb_to_linear(rgb[..., :3]) * alpha[..., None]).sum(axis=(0, 1))
            alpha_sum += alpha.sum()
            pixels += alpha.size
        if alpha_sum == 0:
            raise ValueError(f'All textures are transparent for {name}')
        color = linear_to_srgb(total / alpha_sum)
        entries.append({'name': name, 'colour': dict(zip(('r', 'g', 'b', 'a'), [*color.tolist(), float(alpha_sum / pixels)]))})
    return entries


def main():
    parser = argparse.ArgumentParser(description='Build a color palette from explicit block-to-texture mappings.')
    parser.add_argument('manifest', type=Path, help='JSON object: block state -> PNG path or list of PNG paths')
    parser.add_argument('texture_dir', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    try:
        entries = build_palette(json.loads(args.manifest.read_text()), args.texture_dir)
        with atomic_output(args.output, overwrite=args.overwrite) as stream:
            json.dump(entries, stream, indent=2)
            stream.write('\n')
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
