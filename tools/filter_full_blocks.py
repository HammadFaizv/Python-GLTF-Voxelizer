import argparse
import json
from pathlib import Path

from voxelizer.catalog import CATALOG_PATH, build_catalog
from voxelizer.export import atomic_output
from voxelizer.textures import build_texture_atlas


def main():
    parser = argparse.ArgumentParser(description='Build a full-cube block catalog from the 26.2 texture inventory and matching block models.')
    parser.add_argument('texture_dir', type=Path)
    parser.add_argument('-o', '--output', type=Path, default=CATALOG_PATH)
    parser.add_argument('--models', type=Path, help='Version-matched model snapshot; defaults to bundled 26.2 metadata')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    catalog, rejected, textures = build_catalog(args.texture_dir, args.models)
    outputs = [(args.output, catalog),
               (args.output.with_name('excluded_blocks_26_2.json'), rejected),
               (args.output.with_name('full_block_textures_26_2.json'), {'directories': [], 'files': textures})]
    for path, _ in outputs:
        if path.exists() and not args.overwrite:
            parser.error(f'Output exists: {path}; pass --overwrite')
    for path, data in outputs:
        with atomic_output(path, overwrite=args.overwrite) as stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
    build_texture_atlas(args.texture_dir, catalog, args.output.parent)
    print(f"Saved {len(catalog['blocks'])} full blocks and {len(textures)} face textures; excluded {len(rejected['blocks'])} blocks")


if __name__ == '__main__':
    main()
