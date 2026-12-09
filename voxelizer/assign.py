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
    def __init__(self, preset='opaque', custom=None, legacy=False, metric='ciede2000',
                 selected=None, candidates=16, texture_weight=0.05):
        from .catalog import CATALOG_PATH, FACE_NAMES, parse_state, read_json

        if preset not in ('opaque', 'all', 'wool', 'concrete') or metric not in ('ciede2000', 'lab', 'rgb'):
            raise ValueError('Invalid palette or color metric')
        if candidates < 1 or texture_weight < 0 or not np.isfinite(texture_weight):
            raise ValueError('Candidate count must be positive and texture weight must be nonnegative')
        catalog = read_json(CATALOG_PATH)
        entries = get_block_color_data() if legacy else catalog['blocks']
        full_blocks = {block['block'] for block in catalog['blocks']}
        self.data_version = 1343 if legacy else catalog['data_version']
        if custom:
            document = read_json(custom)
            if isinstance(document, dict):
                self.data_version = document.get('data_version', self.data_version)
                entries = document.get('blocks', [])
            elif isinstance(document, list):
                entries = document
            else:
                raise ValueError('Custom palette must be a list or catalog object')
            if not entries:
                raise ValueError('Custom palette must not be empty')
            if all(isinstance(item, str) for item in entries):
                if selected is not None:
                    raise ValueError('Use a selection file or --blocks, not both')
                selected = entries
                entries = get_block_color_data() if legacy else catalog['blocks']
        chosen = set(selected) if selected is not None else None
        if chosen is not None and not chosen:
            raise ValueError('Select at least one block')
        records, matched = [], set()
        for block in entries:
            name, color = block['name'], block['colour']
            base, properties = parse_state(name)
            if not legacy and base not in full_blocks:
                raise ValueError(f'Unknown or non-full 26.2 block: {base}')
            if base == 'minecraft:air' or not base.startswith('minecraft:'):
                raise ValueError('Palette entries must be Minecraft block states other than air')
            if chosen is not None:
                requested = chosen & {name, base}
                if not requested:
                    continue
                matched.update(requested)
            elif not custom:
                if preset == 'opaque' and (color.get('a', 1) < 0.999 or block.get('transparent')
                                          or block.get('gravity') or base.endswith('_concrete_powder')
                                          or base in ('minecraft:sand', 'minecraft:red_sand', 'minecraft:gravel')):
                    continue
                if preset in ('wool', 'concrete') and not base.endswith('_'+preset):
                    continue
            if legacy and (base not in BLOCK_IDS or properties):
                raise ValueError(f'Block state cannot be exported to legacy 1.12.2: {name}')
            rgb = np.array([color[channel] for channel in ('r', 'g', 'b')], dtype=np.float64)
            faces = block.get('faces', {})
            face_rgb = np.array([[faces.get(face, color)[channel] for channel in ('r', 'g', 'b')]
                                 for face in FACE_NAMES], dtype=np.float64)
            if not np.all(np.isfinite(face_rgb)) or face_rgb.min() < 0 or face_rgb.max() > 1 or not np.all(np.isfinite(rgb)) or rgb.min() < 0 or rgb.max() > 1:
                raise ValueError('Palette RGB values must be finite and between zero and one')
            variance = float(block.get('texture_variance', 0))
            if not np.isfinite(variance) or variance < 0:
                raise ValueError('Texture variance must be finite and nonnegative')
            records.append((name, rgb, face_rgb, variance))
        if chosen is not None and chosen-matched:
            missing = sorted(chosen-matched)
            detail = ', '.join(missing[:8]) + (f' (+{len(missing)-8} more)' if len(missing) > 8 else '')
            target = 'legacy 1.12.2' if legacy else '26.2 full-block catalog'
            raise ValueError(f'Unknown or unavailable blocks for {target}: {detail}')
        if not records or len({item[0] for item in records}) != len(records):
            raise ValueError('Palette must contain distinct block names and must not be empty')
        self.legacy = legacy
        self.names = ['minecraft:air'] + [item[0] for item in records]
        self.rgb = np.array([item[1] for item in records])
        self.face_linear = srgb_to_linear(np.array([item[2] for item in records]))
        self.face_lab = linear_to_lab(self.face_linear)
        self.variance = np.array([item[3] for item in records])
        self.metric = metric
        self.candidates = min(candidates, len(records))
        self.texture_weight = texture_weight
        self._trees = {}
        self.ids = np.zeros(len(self.names), dtype=np.uint8)
        self.metadata = np.zeros(len(self.names), dtype=np.uint8)
        if legacy:
            for index, name in enumerate(self.names[1:], 1):
                self.ids[index] = BLOCK_IDS[name]['id']
                self.metadata[index] = BLOCK_IDS[name]['meta']

    def _tree(self, mask):
        if mask not in self._trees:
            faces = [face for face in range(6) if mask & (1 << face)]
            rgb = self.face_linear[:, faces].mean(axis=1)
            points = linear_to_srgb(rgb) if self.metric == 'rgb' else linear_to_lab(rgb)
            self._trees[mask] = cKDTree(points)
        return self._trees[mask]

    def match(self, linear_rgb, face_masks=None):
        from .color import rank_candidates

        colors = np.clip(np.asarray(linear_rgb, dtype=np.float64).reshape(-1, 3), 0, 1)
        if not np.all(np.isfinite(colors)):
            raise ValueError('Voxel colors must be finite')
        masks = np.full(len(colors), 63, dtype=np.uint8) if face_masks is None else np.asarray(face_masks, dtype=np.uint8).reshape(-1).copy()
        if len(masks) != len(colors) or np.any(masks > 63):
            raise ValueError('Face masks must match the number of colors and fit six bits')
        masks[masks == 0] = 63
        result = np.empty(len(colors), dtype=np.int32)
        for mask in np.unique(masks):
            rows = np.flatnonzero(masks == mask)
            tree = self._tree(int(mask))
            for start in range(0, len(rows), 4096):
                selected = rows[start:start+4096]
                rgb = colors[selected]
                points = linear_to_srgb(rgb) if self.metric == 'rgb' else linear_to_lab(rgb)
                if self.metric != 'ciede2000':
                    result[selected] = tree.query(points)[1]+1
                else:
                    candidates = tree.query(points, k=self.candidates)[1].reshape(len(selected), self.candidates)
                    result[selected] = rank_candidates(points, candidates, self.face_lab, masks[selected],
                                                       self.variance, self.texture_weight)
        return result

    def row(self, values, face_masks=None):
        result = np.zeros(len(values), dtype=np.int32)
        occupied = values[:, 3] > 0
        if np.any(occupied):
            masks = None if face_masks is None else face_masks[occupied]
            result[occupied] = self.match(values[occupied, :3]/values[occupied, 3, None], masks)
        return result

    def grid_row(self, grid, z, y, start, stop):
        from .color import exposure_masks

        x = np.arange(start, stop)
        masks = exposure_masks(grid, z, np.full(len(x), y), x)
        return self.row(grid.values[z, y, start:stop], masks)

    def selection(self):
        return self.names[1:]


def nearest_block_by_color(color, block_colors=None):
    if block_colors is not None:
        raise ValueError('Use BlockPalette for custom block colors')
    global _legacy_palette
    if _legacy_palette is None:
        _legacy_palette = BlockPalette(legacy=True)
    index = int(_legacy_palette.match(srgb_to_linear(np.asarray(color)[:3] / 255))[0])
    return BLOCK_IDS[_legacy_palette.names[index]]


_legacy_palette = None
