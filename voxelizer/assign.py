import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .block_id import BLOCK_IDS
from .vanilla import get_block_color_data


def srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    rgb = np.clip(np.asarray(rgb), 0, 1)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def linear_to_lab(rgb):
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
    xyz = np.asarray(rgb) @ matrix.T / [0.95047, 1.0, 1.08883]
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    return np.stack([116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])], axis=-1)


class BlockPalette:
    def __init__(self, preset='opaque', custom=None, legacy=False, metric='lab'):
        if preset not in ('opaque', 'all', 'wool', 'concrete') or metric not in ('lab', 'rgb'):
            raise ValueError('Invalid palette or color metric')
        entries = get_block_color_data()
        if custom:
            entries = json.loads(Path(custom).read_text())
            if not isinstance(entries, list) or not entries:
                raise ValueError('Custom palette must be a nonempty list')
        selected = []
        for block in entries:
            name, color = block['name'], block['colour']
            if name == 'minecraft:air' or not name.startswith('minecraft:'):
                raise ValueError('Palette blocks must be namespaced Minecraft blocks other than air')
            if not custom:
                if preset == 'opaque' and (color.get('a', 1) < 1 or name.endswith('_concrete_powder') or name in ('minecraft:sand', 'minecraft:red_sand', 'minecraft:gravel')):
                    continue
                if preset in ('wool', 'concrete') and not name.endswith('_' + preset):
                    continue
            if legacy and name not in BLOCK_IDS:
                if custom:
                    raise ValueError(f'Block has no 1.12.2 mapping: {name}')
                continue
            rgb = [color[channel] for channel in ('r', 'g', 'b')]
            if not np.all(np.isfinite(rgb)) or min(rgb) < 0 or max(rgb) > 1:
                raise ValueError('Palette RGB values must be finite numbers between zero and one')
            selected.append((name, rgb))
        if not selected or len({name for name, _ in selected}) != len(selected):
            raise ValueError('Palette must contain distinct block names')
        self.legacy = legacy
        self.names = ['minecraft:air'] + [name for name, _ in selected]
        self.rgb = np.asarray([rgb for _, rgb in selected])
        self.metric = metric
        self.tree = cKDTree(linear_to_lab(srgb_to_linear(self.rgb)) if metric == 'lab' else self.rgb)
        self.ids = np.zeros(len(self.names), dtype=np.uint8)
        self.metadata = np.zeros(len(self.names), dtype=np.uint8)
        if legacy:
            for i, name in enumerate(self.names[1:], 1):
                self.ids[i] = BLOCK_IDS[name]['id']
                self.metadata[i] = BLOCK_IDS[name]['meta']

    def match(self, linear_rgb):
        colors = np.asarray(linear_rgb).reshape(-1, 3)
        points = linear_to_lab(colors) if self.metric == 'lab' else linear_to_srgb(colors)
        return self.tree.query(points)[1].astype(np.int32) + 1

    def row(self, values):
        result = np.zeros(len(values), dtype=np.int32)
        mask = values[:, 3] > 0
        if np.any(mask):
            result[mask] = self.match(values[mask, :3] / values[mask, 3, None])
        return result


def nearest_block_by_color(color, block_colors=None):
    if block_colors is not None:
        raise ValueError('Use BlockPalette for custom block colors')
    global _legacy_palette
    if _legacy_palette is None:
        _legacy_palette = BlockPalette(legacy=True)
    index = int(_legacy_palette.match(srgb_to_linear(np.asarray(color)[:3] / 255))[0])
    return BLOCK_IDS[_legacy_palette.names[index]]


_legacy_palette = None
