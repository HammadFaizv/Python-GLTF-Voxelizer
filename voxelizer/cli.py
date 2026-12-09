import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from .assign import BlockPalette
from .export import export_obj, export_schematic, export_litematic
from .grid import VoxelGrid
from .loader import GLBReader
from .pipeline import voxelize
from .preprocess import GridTransform


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def parser():
    result = argparse.ArgumentParser(description='Convert a static GLTF/GLB scene into colored surface voxels.')
    result.add_argument('input', type=Path)
    result.add_argument('-o', '--output', type=Path, required=True, help='.obj, .schem or .litematic (26.2), .schematic (legacy 1.12.2)')
    result.add_argument('-r', '--resolution', type=positive_int, nargs='+', default=[128], help='longest-axis cell count, or X Y Z limits')
    result.add_argument('--batch-size', type=positive_int, default=8192, help='triangles per batch')
    result.add_argument('--workers', type=positive_int, default=min(4, os.cpu_count() or 1))
    result.add_argument('--memory-mb', type=positive_int, default=512, help='RAM threshold for automatic grid storage')
    result.add_argument('--texture-cache-mb', type=positive_int, default=128)
    result.add_argument('--storage', choices=['auto', 'memory', 'disk'], default='auto')
    result.add_argument('--work-dir', type=Path, help='temporary grid and export storage directory')
    result.add_argument('--palette', choices=['opaque', 'all', 'wool', 'concrete'], default='opaque')
    result.add_argument('--palette-file', type=Path, help='custom palette JSON')
    result.add_argument('--blocks', nargs='+', help='match only these block names or states')
    result.add_argument('--match-candidates', type=positive_int, default=16, help='number of perceptual-match candidates per voxel')
    result.add_argument('--texture-weight', type=float, default=0.05, help='penalty for within-texture color variation')
    result.add_argument('--color-metric', choices=['ciede2000', 'lab', 'rgb'], default='ciede2000')
    result.add_argument('--alpha-cutoff', type=float, default=0.5, help='occupancy threshold for BLEND materials')
    result.add_argument('--greedy', action='store_true', help='merge equal-color OBJ faces using 8-bit RGB')
    result.add_argument('--data-version', type=positive_int, default=None, help='Minecraft data version; default follows palette (26.2: 4903)')
    result.add_argument('--overwrite', action='store_true')
    result.add_argument('--stats', type=Path, help='write JSON timings and counts')
    result.add_argument('--quiet', action='store_true')
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if arguments.quiet else logging.INFO, format='%(message)s')
    log = logging.getLogger(__name__)
    try:
        if len(arguments.resolution) not in (1, 3):
            raise ValueError('Resolution needs one value or three values: X Y Z')
        if not 0 <= arguments.alpha_cutoff <= 1:
            raise ValueError('Alpha cutoff must be between zero and one')
        suffix = arguments.output.suffix.lower()
        if suffix not in ('.obj', '.schem', '.schematic', '.litematic'):
            raise ValueError('Output extension must be .obj, .schem, .schematic, or .litematic')
        if arguments.output.resolve() == arguments.input.resolve():
            raise ValueError('Input and output must be different files')
        if arguments.output.exists() and not arguments.overwrite:
            raise ValueError('Output exists; pass --overwrite to replace it')
        if arguments.stats and arguments.stats.resolve() in (arguments.input.resolve(), arguments.output.resolve()):
            raise ValueError('Statistics must use a different path from input and output')
        if arguments.stats and arguments.stats.exists() and not arguments.overwrite:
            raise ValueError('Statistics file exists; pass --overwrite to replace it')
        started = time.perf_counter()
        palette = BlockPalette(arguments.palette, arguments.palette_file, suffix == '.schematic', arguments.color_metric, selected=arguments.blocks, candidates=arguments.match_candidates, texture_weight=arguments.texture_weight) if suffix != '.obj' else None
        with GLBReader(arguments.input, arguments.texture_cache_mb) as reader:
            transform = GridTransform.from_bounds(*reader.bounds(), arguments.resolution)
            bounds_seconds = time.perf_counter() - started
            with VoxelGrid(transform.shape, arguments.memory_mb, arguments.storage, arguments.work_dir) as grid:
                log.info('Grid: %s; %.1f MiB; %s storage', grid.shape, grid.required_bytes/1024**2, grid.storage)
                stats = voxelize(reader, grid, transform, arguments.batch_size, arguments.workers, arguments.alpha_cutoff)
                stats.update({'shape_xyz': grid.shape, 'storage': grid.storage, 'grid_bytes': grid.required_bytes,
                              'bounds_seconds': bounds_seconds, 'voxels': grid.count(),
                              'origin': transform.origin.tolist(), 'scale': transform.scale})
                if stats['voxels'] == 0:
                    raise ValueError('No voxels were generated; check geometry and alpha settings')
                export_started = time.perf_counter()
                if suffix == '.obj':
                    stats['faces'] = export_obj(grid, arguments.output, arguments.overwrite, arguments.greedy)
                elif suffix == '.litematic':
                    export_litematic(grid, palette, arguments.output, arguments.overwrite, arguments.data_version)
                else:
                    export_schematic(grid, palette, arguments.output, suffix == '.schematic', arguments.overwrite, arguments.data_version, arguments.work_dir)
                stats['export_seconds'] = time.perf_counter()-export_started
                stats['total_seconds'] = time.perf_counter()-started
        if arguments.stats:
            from .export import atomic_output
            with atomic_output(arguments.stats, overwrite=arguments.overwrite) as stream:
                json.dump(stats, stream, indent=2)
                stream.write('\n')
        log.info('Saved %s: %s voxels in %.2fs', arguments.output, f"{stats['voxels']:,}", stats['total_seconds'])
        if stats['degenerate_triangles']:
            log.warning('Skipped %s degenerate triangles', stats['degenerate_triangles'])
        return 0
    except (ValueError, OSError, KeyError, IndexError, MemoryError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
