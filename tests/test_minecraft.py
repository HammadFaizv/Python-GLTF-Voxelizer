import json

import nbtlib
import numpy as np
import pytest
from litemapy import Schematic

from voxelizer.assign import BlockPalette, linear_to_lab, srgb_to_linear
from voxelizer.catalog import CATALOG_PATH, DATA_DIR, BlockModels, build_catalog, read_json
from voxelizer.color import delta_e_2000, exposure_masks
from voxelizer.export import export_litematic, export_schematic
from voxelizer.grid import VoxelGrid
from voxelizer.kernel import pack_block_states
from voxelizer.preview import create_preview


@pytest.mark.parametrize('first,second,expected', [
    ([50, 2.6772, -79.7751], [50, 0, -82.7485], 2.0425),
    ([50, 3.1571, -77.2803], [50, 0, -82.7485], 2.8615),
    ([50, 2.8361, -74.0200], [50, 0, -82.7485], 3.4412),
    ([50, -1.3802, -84.2814], [50, 0, -82.7485], 1.0000),
    ([50, 0, 0], [50, -1, 2], 2.3669),
])
def test_ciede2000_reference_pairs(first, second, expected):
    assert delta_e_2000(np.array(first, dtype=float), np.array(second, dtype=float)) == pytest.approx(expected, abs=5e-5)


def test_catalog_filters_geometry_instead_of_block_name_keywords():
    catalog = read_json(CATALOG_PATH)
    names = {block['block'] for block in catalog['blocks']}
    assert {'minecraft:stone', 'minecraft:grass_block', 'minecraft:budding_amethyst', 'minecraft:oak_log', 'minecraft:red_mushroom_block'} <= names
    assert not names & {'minecraft:dandelion', 'minecraft:short_grass', 'minecraft:oak_door', 'minecraft:oak_trapdoor',
                        'minecraft:small_amethyst_bud', 'minecraft:stone_button', 'minecraft:lever',
                        'minecraft:redstone_wire', 'minecraft:anvil', 'minecraft:oak_slab', 'minecraft:oak_stairs'}
    assert catalog['data_version'] == 4903 and catalog['minecraft_version'] == '26.2'
    models = BlockModels(read_json(DATA_DIR/'models_26_2.json.gz'))
    for block in catalog['blocks']:
        source = models.snapshot['blockstates'][block['block']]
        name, _ = models.block(block['block'], source)
        assert name == block['name']
        assert len(block['faces']) == 6


def test_full_block_filter_reproducible_and_source_unchanged():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]/'InventivetalentDev minecraft-assets_26.2'
    if not root.exists():
        pytest.skip('Source textures are not installed')
    before = (root/'_list.json').read_bytes()
    catalog, excluded, textures = build_catalog(root)
    assert catalog == read_json(CATALOG_PATH)
    assert 'minecraft:anvil' in excluded['blocks']
    assert 'stone.png' in textures and 'anvil.png' not in textures
    assert before == (root/'_list.json').read_bytes()


def test_strict_selection_and_reload(tmp_path):
    selected = ['minecraft:white_wool', 'minecraft:black_wool']
    palette = BlockPalette(selected=selected)
    path = tmp_path/'selected.json'
    path.write_text(json.dumps(selected))
    loaded = BlockPalette(custom=path)
    assert palette.names == loaded.names
    ids = loaded.match(np.random.default_rng(2).random((500, 3)))
    assert set(ids) <= {1, 2}
    with pytest.raises(ValueError, match='at least one'):
        BlockPalette(selected=[])
    with pytest.raises(ValueError, match='Unknown'):
        BlockPalette(selected=['minecraft:dandelion'])
    with pytest.raises(ValueError, match='Unknown'):
        BlockPalette(legacy=True, selected=['minecraft:pale_oak_planks'])


def test_visible_faces_influence_assignment(tmp_path):
    red = {'r': 1, 'g': 0, 'b': 0}
    blue = {'r': 0, 'g': 0, 'b': 1}
    names = ('down', 'up', 'north', 'south', 'west', 'east')
    data = [
        {'name': 'minecraft:oak_log', 'colour': red, 'faces': {face: red if face == 'up' else blue for face in names}},
        {'name': 'minecraft:birch_log', 'colour': red, 'faces': {face: blue if face == 'up' else red for face in names}},
    ]
    path = tmp_path/'faces.json'
    path.write_text(json.dumps(data))
    palette = BlockPalette(custom=path, texture_weight=0)
    target = np.array([[1., 0, 0]])
    top = palette.match(target, np.array([2]))[0]
    side = palette.match(target, np.array([4]))[0]
    assert palette.names[top] == 'minecraft:oak_log'
    assert palette.names[side] == 'minecraft:birch_log'


def test_matching_reranks_by_perceptual_distance():
    palette = BlockPalette('concrete', candidates=1000, texture_weight=0)
    samples = np.random.default_rng(4).random((30, 3))
    ids = palette.match(samples)
    lab = linear_to_lab(samples)
    for index, color in enumerate(lab):
        scores = [np.mean([delta_e_2000(color, face) for face in faces]) for faces in palette.face_lab]
        assert ids[index] == int(np.argmin(scores))+1


@pytest.mark.parametrize('size', [2, 3, 16, 17, 257, 423])
def test_bit_packing_across_rows_and_long_boundaries(size):
    bits = max(2, (size-1).bit_length())
    source = np.random.default_rng(1).integers(0, size, 137, dtype=np.int32)
    result = []
    carry, used = np.uint64(0), 0
    for chunk in np.array_split(source, 11):
        words, carry, used = pack_block_states(chunk, bits, np.uint64(carry), used)
        result.extend(int(value) for value in words)
    if used:
        result.append(int(carry))
    packed = sum(word << (64*index) for index, word in enumerate(result))
    decoded = [(packed >> (index*bits)) & ((1 << bits)-1) for index in range(len(source))]
    np.testing.assert_array_equal(decoded, source)


def test_litematic_independent_reader_and_modern_schematic(tmp_path):
    palette = BlockPalette(selected=['minecraft:pale_oak_planks', 'minecraft:oak_log', 'minecraft:white_wool'])
    with VoxelGrid((6, 5, 7)) as grid:
        expected = {}
        for index, point in enumerate([(1, 1, 1), (4, 3, 5), (2, 2, 4)]):
            x, y, z = point
            grid.values[z, y, x, :3] = srgb_to_linear(palette.rgb[index])
            grid.values[z, y, x, 3] = 1
        for z, y, row in grid.rows():
            values = palette.grid_row(grid, z, y, 0, grid.shape[0])
            for x in np.flatnonzero(values):
                expected[(int(x)-1, y-1, z-1)] = palette.names[values[x]]
        litematic = tmp_path/'modern.litematic'
        schematic = tmp_path/'modern.schem'
        export_litematic(grid, palette, litematic)
        export_schematic(grid, palette, schematic)
    loaded = Schematic.load(str(litematic))
    assert int(loaded.mc_version) == 4903
    region = loaded.regions['main']
    assert (region.width, region.height, region.length) == (4, 3, 5)
    assert (region.x, region.y, region.z) == (1, 1, 1)
    for point, state in expected.items():
        assert region[point].to_block_state_identifier() == state
    assert region[0, 1, 0].id == 'minecraft:air'
    assert int(nbtlib.load(schematic)['DataVersion']) == 4903
    assert int(nbtlib.load(litematic)['Metadata']['TotalBlocks']) == 3


def test_selected_palette_is_shared_with_preview(tmp_path):
    palette = BlockPalette(selected=['minecraft:white_wool'])
    with VoxelGrid((2, 2, 2)) as grid:
        grid.values[:] = [1, 0, 0, 1]
        result = create_preview(grid, tmp_path/'preview.bin', palette=palette)
        assert result['palette'] == ['minecraft:air', 'minecraft:white_wool']
        masks = exposure_masks(grid, 0, np.array([0]), np.array([0]))
        assert masks[0] == 1+4+16


def test_all_catalog_colors_and_presets_are_valid():
    for preset in ('opaque', 'all', 'wool', 'concrete'):
        palette = BlockPalette(preset)
        assert len(palette.names) > 1
        assert np.all((palette.rgb >= 0) & (palette.rgb <= 1))
    assert len(BlockPalette('all').names)-1 == len(read_json(CATALOG_PATH)['blocks'])
