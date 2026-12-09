# Python GLTF Voxelizer

Convert static GLTF/GLB scenes into colored surface voxels, OBJ meshes, and Minecraft schematics. Geometry is read through memory maps in bounded batches. A Numba-compiled rasterizer checks triangle–box overlap and samples textures at each voxel's closest surface point.

## Minecraft Block Assets

I used this github repo for meta information of blocks in different versions : https://github.com/InventivetalentDev/minecraft-assets/tree/26.2

## Setup

Python 3.11 or newer is required. Python 3.14 was used for local validation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

`requirements-lock.txt` records the exact Python 3.14 environment used for validation, including the optional GUI dependencies. For that environment, install it before installing this project. Other Python versions should resolve compatible dependencies from `pyproject.toml`.

## Desktop GUI

![Voxelizer Studio showing the Minecraft palette preview](images/gui-preview.png)

```bash
source .venv/bin/activate
python -m pip install -e '.[gui]'
python -m voxelizer.gui
```

The installed `gltf-voxelizer-gui` command opens the same window. It needs a desktop display and WebGL 2 graphics support. The PySide6 desktop shell embeds a Three.js viewport; the rendering modules are bundled, so no internet connection is needed at runtime. A random-port, token-protected server listens only on `127.0.0.1` to provide model files to the embedded viewport. Files are not uploaded to an external service.

1. Click **Open model** and select a `.gltf` or `.glb` file. Keep external `.bin` and image files in their original locations within the model directory.
2. Inspect **Original mesh**, including materials and textures.
3. Set **Length (Z)**, **Breadth (X)**, and **Height (Y)** in Minecraft blocks. **Keep proportions** updates the other dimensions automatically; uncheck it to stretch axes independently. Flat axes remain one block thick. The dimensions describe the bounding grid; the occupied count is calculated after voxelization.
4. Click **2. Voxelize mesh**. This builds colored voxels only. The Minecraft assignment button stays disabled until this step finishes.
5. Select a palette and click **3. Assign Minecraft blocks**. This assigns every occupied cell, stores the assignments, and opens the textured Minecraft view. Click a block to inspect its name.
6. Choose **Schematic (.schem)** or **Litematica (.litematic)** in **Export type**, then **Export result**. Both reuse the stored full-resolution assignments. Colored OBJ export is also available after voxelization, before block assignment.

Drag to orbit, right-drag to pan, and scroll to zoom. **F** frames the model, **Ctrl+O** opens a file, and **Turntable** rotates the view. Grid visibility can be toggled. The sidebar scrolls on smaller windows.

The GUI initially fits the longest axis to 96 blocks; dimension fields can then resize it. **Select Minecraft blocks…** opens a searchable checkbox palette; selections can be saved and loaded as JSON. Changing the palette clears the assignment and requires clicking **Assign Minecraft blocks** again, while preserving the colored voxel grid. Changing size clears both voxels and block assignments and requires voxelizing again. Dithering remains deferred. Voxel previews omit completely enclosed cells and display at most 200,000 surface voxels; larger results show a sampling notice. The original scene is loaded into the graphics renderer in full, so extremely large originals still depend on available RAM and GPU capacity. Closing the window waits for an active operation to stop before releasing its grid and temporary files.

## Convert a model

```bash
python -m voxelizer meshes/mutant_skull.glb -o output/skull.obj -r 128 --greedy
python -m voxelizer meshes/christmas_bell.glb -o schem/bell.schem -r 128
python -m voxelizer meshes/treasure_chest.glb -o schem/chest.schematic -r 128
```

The installed `gltf-voxelizer` command accepts the same arguments. Input and output paths are explicit, directories are created automatically, and existing files require `--overwrite`. Exports use a temporary file and are published only after writing succeeds.

Output formats:

| Extension | Format |
| --- | --- |
| `.obj` | Exposed quad faces with the OBJ vertex RGB extension. `--greedy` merges adjacent faces with identical 8-bit RGB colors. Viewer support for vertex colors varies. |
| `.schem` | Sponge schematic v2 with Minecraft Java 26.2 block states and DataVersion 4903. |
| `.litematic` | Litematica v6/subversion 1, MinecraftDataVersion 4903, explicit block-state properties and packed region data. |
| `.schematic` | Legacy MCEdit schematic, numeric IDs and metadata for Minecraft Java 1.12.2. |

A resolution is a cell count, not a coordinate maximum. `-r 128` fits the longest dimension into 128 cells while preserving proportions. `-r 256 128 64` fits into separate X/Y/Z limits. Flat axes receive one cell. Coordinates are translated to the model's minimum corner and uniformly scaled. Voxel `(x, y, z)` occupies `[x, x+1] × [y, y+1] × [z, z+1]`. Surface contact is inclusive; faces on a grid boundary can occupy both neighboring cells within the grid.

Schematic output is cropped to occupied bounds. Its storage order is X fastest, then Z, then Y. Sponge `Offset` records the cropped lower corner in normalized voxel coordinates. OBJ coordinates use the same normalized grid. The optional statistics JSON records original-space `origin` and `scale` for recovering model coordinates.

## Large meshes

```bash
python -m voxelizer large.glb -o output/large.schem -r 512 \
  --batch-size 8192 --workers 4 --memory-mb 512 \
  --storage auto --work-dir /tmp --stats output/large-stats.json
```

- Geometry stays in read-only memory maps. Each batch gathers only its own positions, UVs, vertex colors, and sparse accessor updates. Mesh instances reuse the same input buffers.
- Triangles are projected along their dominant normal axis. Only a thin band of candidate cells around the triangle's plane is tested, avoiding a scan of its full three-dimensional bounding volume.
- Compiled loops write directly into a grid of accumulated linear RGB and weights. No growing Python voxel list or linear duplicate search is used.
- Workers own disjoint Z ranges, avoiding concurrent writes to the same cell. Triangle order is preserved within each range. More workers can be slower on small or very flat models.
- The grid uses 16 bytes per cell. It automatically moves to a temporary disk-backed array when it exceeds `--memory-mb`. `--storage disk` forces that behavior. Disk space is checked before allocation, and temporary files are removed on normal exit or handled errors.
- OBJ writing streams faces. Schematic palette matching processes rows, and encoded block data is spooled to disk. Greedy OBJ processing holds one two-dimensional face plane at a time.

`--memory-mb` is a grid-storage threshold, not a hard process RAM cap. Python, compiled code, geometry batches, decoded textures, and operating-system page caches also use memory. Texture caching is limited by `--texture-cache-mb` (default 128), but a single image must still fit in memory while decoding. Embedded base64 buffers are decoded in memory; ordinary GLB binary buffers and external binary buffers are mapped. The first run compiles the numerical kernel and is slower; compiled kernels are cached.

The explicit GUI assignment step stores an additional uint16 index per cell for the bundled palette (2 bytes/cell). Large assignments are disk-backed and released when the size or palette changes. CLI exports continue to stream matching directly.

Grid cost depends on resolution: a full 512³ grid needs 2 GiB of working storage, and a full 1024³ grid needs 16 GiB. Disk backing does not remove the cubic storage cost. Large triangles, high resolutions, page faults, and output size can dominate runtime. A dense grid is not suitable for arbitrarily large, mostly empty spatial domains.

## Colors and block palettes

Texture UVs are interpolated using closest-point barycentric coordinates. Sampling uses bilinear filtering with repeat, mirrored-repeat, and clamp wrapping. Texture RGB is converted from sRGB before filtering and combined with linear vertex colors and material factors. Shared voxels blend contributions using distance and alpha weights, then convert back to sRGB for OBJ output. This is a surface approximation, not area-integrated antialiasing or material lighting.

`OPAQUE` ignores alpha. `MASK` uses the material cutoff. `BLEND` uses `--alpha-cutoff` (default 0.5) to decide occupancy; accepted samples contribute with alpha weighting. Degenerate triangles are skipped and counted. Interiors remain hollow; this is surface voxelization.

Modern exports use the 26.2 full-block catalog in `voxelizer/data/full_blocks_26_2.json`. The old `vanilla.py` palette is retained only for legacy 1.12.2 output.

The matcher uses the actual block textures rather than hand-entered RGB samples:

1. Calculate alpha-weighted colors in linear light for each of the six block faces. Resolve model texture references and the selected block state's rotations. Animated textures use their first declared frame. Biome-tinted textures use documented fixed preview tint estimates, not an in-game biome simulation.
2. For each voxel, determine which faces are exposed to air. A top-only voxel is compared against the candidate's top; side-only voxels use the relevant sides. Completely enclosed cells use all six faces.
3. Query a cached Lab nearest-neighbor tree for a shortlist of 16 candidates, based on the exposed-face average. Re-rank them using average **CIEDE2000** distance over those faces. This is a perceptual color metric that accounts for differences in lightness, chroma, and hue more carefully than RGB distance or Euclidean Lab.
4. Add a small within-texture variance penalty to reduce selection of busy textures when a smoother block is a similar color. Geometry, preview matching, and export use the same palette and face-mask convention.

Shortlisting bounds work and memory for large models; it is an approximation to searching every block. `--match-candidates 512` evaluates all candidates in the bundled catalog. `--texture-weight 0` disables the texture-variation penalty. `--color-metric lab` and `--color-metric rgb` keep the faster nearest-average alternatives. Matching runs in chunks; reranking and Litematica packing use compiled loops.

In a reproducible check with 500 random colors and the 16 concrete blocks, average CIEDE2000 error fell from 18.70 with RGB matching to 15.92 with perceptual matching (texture penalty disabled). This measures that palette and workload, not every model. Lighting, full texture layouts, and separate target colors for each voxel face are not simulated.

| Palette | Contents |
| --- | --- |
| `opaque` | Opaque full cubes, excluding gravity-affected blocks. Default. |
| `all` | All catalog full cubes, including transparent and gravity-affected blocks. |
| `wool` | The 16 wool colors. |
| `concrete` | The 16 concrete colors. |

Restrict matching to specific blocks directly:

```bash
python -m voxelizer meshes/kettle.glb -o schem/kettle.litematic -r 128 \
  --blocks minecraft:white_wool minecraft:black_wool
```

Or save a reusable selection as `palette.json`:

```json
["minecraft:white_concrete", "minecraft:black_concrete", "minecraft:red_concrete"]
```

```bash
python -m voxelizer meshes/kettle.glb -o schem/kettle.schem --palette-file palette.json
```

Only those blocks are considered. Empty selections and unavailable/non-full blocks produce errors; there is no fallback to other blocks. Base names resolve to the catalog's selected default orientation/state. GUI selections use the same format and are applied to the full grid in the explicit assignment step, then reused for previews and exports.

A palette file can also be a full generated catalog object, or a list of color overrides:

```json
[
  {"name": "minecraft:red_wool", "colour": {"r": 0.63, "g": 0.15, "b": 0.14, "a": 1}}
]
```

RGB values are normalized sRGB from 0 to 1. Custom color records may optionally provide `faces` in down/up/north/south/west/east order and a `texture_variance` value. Without face records, the same supplied color is used for all faces. Modern overrides must refer to blocks in the full-block catalog.

`.schem` and `.litematic` default to 26.2's verified DataVersion **4903**, read from the official client's `version.json`. Legacy `.schematic` uses numeric block IDs and cannot represent modern 26.2 blocks. Its CLI default remains the historical 1.12.2 palette; explicit selections of unavailable legacy blocks are rejected. `--data-version` overrides a modern file's metadata but does not translate names or properties to other versions.

## Filter the 26.2 asset inventory

```bash
python tools/filter_full_blocks.py 'InventivetalentDev minecraft-assets_26.2'
```

Pass `--overwrite` to rebuild existing output files. The supplied `_list.json` is a texture-file inventory, not a block registry: `oak_log.png` and `oak_log_top.png`, for example, are two faces of one block. Name-based removal alone would misclassify blocks such as `budding_amethyst` or `grass_block`.

The script therefore combines that inventory with bundled, version-matched blockstates and model metadata extracted from the official 26.2 client. It resolves parent models, verifies complete 16×16×16 cube surfaces, and rejects partial, rotated, or unprovable/special-rendered geometry. Multipart faces are accepted when their combination proves a complete cube. Classification is conservative: excluded special-rendered blocks may have full collision boxes, but they are not admitted without geometric proof. Variant-based blocks must have cube geometry across their variants; multipart blocks use the selected state.

Saved files:

| File in `voxelizer/data/` | Purpose |
| --- | --- |
| `full_blocks_26_2.json` | 426 block states, six face colors/textures, texture variance, transparency/gravity flags, version and source metadata. |
| `full_block_textures_26_2.json` | Filtered inventory of 489 PNG face textures referenced by retained blocks. |
| `excluded_blocks_26_2.json` | 772 excluded block names with reasons, plus unused texture filenames. |
| `block_atlas_26_2.png` and `block_atlas_26_2.json` | Padded Minecraft texture atlas and block-to-tile mapping, bundled for offline rendering. |
| `models_26_2.json.gz` | Compressed model/blockstate metadata for offline, reproducible filtering; records the official client URL and SHA-1. |

The original inventory and PNGs are left untouched. Flowers, short grass, doors, trapdoors, buds, buttons, levers, redstone wire, anvils, stairs, and slabs are excluded. Full blocks such as grass blocks, logs, and budding amethyst are retained. The GUI Minecraft view now uses a bundled pixel-art texture atlas with a separate texture tile for each block face. Atlas generation resolves the selected face PNGs, takes the same representative animation frame, and adjusts tinted textures to the catalog color statistics. Nearest filtering and padded tile edges preserve crisp pixels. Transparency sorting, animated playback, and biome-specific rendering remain approximations.

To regenerate colors from a resource pack, extract the pack and write a manifest that explicitly maps block names or states to texture PNG paths:

```json
{
  "minecraft:red_wool": "red_wool.png",
  "minecraft:oak_log[axis=y]": ["oak_log.png", "oak_log_top.png"]
}
```

```bash
python tools/build_palette.py manifest.json /path/to/textures/block -o palette.json
python -m voxelizer model.glb -o output/model.schem --palette-file palette.json
```

The palette builder averages alpha-weighted texture pixels in linear light. Each supplied image contributes its pixels equally; supply the desired faces explicitly. It does not infer block geometry, biome tinting, or animation timing.

## Supported input

GLTF/GLB 2.0 triangle primitives, indexed or non-indexed; 8/16/32-bit indices; buffer/accessor offsets and strides; sparse accessors; normalized attributes; scene hierarchy and repeated mesh instances; node matrix or translation/rotation/scale transforms; embedded and local image resources; base color factors, textures, vertex colors, alpha modes, and `KHR_texture_transform`.

Only the selected/default scene is converted. Animations are not evaluated. Bake skins and morph targets before conversion. Draco, meshopt, unsupported required extensions, and non-triangle primitive modes are rejected with an error. External files must remain inside the model's directory. Remote URIs are not supported. Sampler minification/magnification and mipmap choices are replaced with bilinear sampling. Metallic, roughness, emissive, normal, and lighting effects are not baked into output colors.

## Tests and benchmarks

```bash
python -m pytest -q
python benchmarks/large_mesh.py --triangles 1000000 --resolution 128 --workers 4
python tools/smoke_gui.py meshes/kettle.glb --screenshots /tmp/voxelizer-screenshots
```

The GUI smoke test requires the GUI extra and a desktop display; it loads a model, voxelizes it, switches all three view modes, and can capture screenshots.

Tests cover accessor decoding, sparse normalized attributes, scene transforms, all bundled model loaders, independent polygon-clipping checks against randomized triangle–box results, UV wrapping, interpolation and alpha, disk cleanup, parallel determinism, schematic decoding and axis order, OBJ winding and face merging, custom palettes, atomic output, and CLI execution. CI runs Python 3.11 and 3.14.

The synthetic benchmark streams small random triangles into a temporary GLB and reports warmed voxelization time, input size, grid size, and Linux process peak RSS. It includes geometry gathering and accumulation, but excludes input generation, bounds calculation, and output export. Its peak RSS includes the compiler runtime and file mappings. It is not representative of large triangles spanning most of the grid. See `benchmarks/results.json` for measurements from this workspace.

Measured on an Intel Core i5-13420H with four workers, resolution 128, disk-backed grids, and warmed kernels:

| Synthetic triangles | Input size | Voxelization | Peak process RSS |
| --- | --- | --- | --- |
| 1 million | 36 MB | 2.59 seconds | 281 MiB |
| 10 million | 360 MB | 24.96 seconds | 590 MiB |

These numbers describe this workload and machine, not an upper bound for arbitrary meshes. The local suite currently has 57 passing tests. All five bundled models were also converted through the CLI.

Implementation references: [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), [Sponge schematic v2](https://github.com/SpongePowered/Schematic-Specification/blob/master/versions/schematic-2.md), and [PrismarineJS Minecraft block data](https://github.com/PrismarineJS/minecraft-data). Legacy grass, mushroom-cap, and smooth red sandstone mappings were corrected against the reference block table. Modern catalog geometry and DataVersion come from the official 26.2 client recorded in the generated catalog. CIEDE2000 tests use published Sharma reference pairs; Litematica files are round-tripped with the independent `litemapy` reader, including non-cubic regions and word-boundary packing.
