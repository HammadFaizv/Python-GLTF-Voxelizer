# Python GLTF Voxelizer

Convert static GLTF/GLB scenes into colored surface voxels, OBJ meshes, and Minecraft schematics. Geometry is read through memory maps in bounded batches. A Numba-compiled rasterizer checks triangle–box overlap and samples textures at each voxel's closest surface point.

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
3. Click **Voxelize model**. Conversion runs on a worker thread and can be cancelled between batches.
4. Switch to **Colored voxels** or **Minecraft blocks**. Minecraft mode shows assigned block palette colors; click a block to see its name. Resource-pack block textures are not rendered yet.
5. Use **Export result** to save `.obj`, `.schem`, or `.schematic`. Exports use the full voxel result.

Drag to orbit, right-drag to pan, and scroll to zoom. **F** frames the model, **Ctrl+O** opens a file, and **Turntable** rotates the view. Grid visibility can be toggled. The sidebar scrolls on smaller windows.

The first GUI version uses a fixed longest-axis resolution of 96 and the existing opaque Minecraft palette. Size controls, palette editing, and dithering are deferred. Voxel previews omit completely enclosed cells and display at most 200,000 surface voxels; larger results show a sampling notice. The original scene is loaded into the graphics renderer in full, so extremely large originals still depend on available RAM and GPU capacity. Closing the window waits for an active operation to stop before releasing its grid and temporary files.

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
| `.schem` | Sponge schematic v2, namespaced block palette, default Minecraft Java 1.16.5 data version 2586. |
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

Grid cost depends on resolution: a full 512³ grid needs 2 GiB of working storage, and a full 1024³ grid needs 16 GiB. Disk backing does not remove the cubic storage cost. Large triangles, high resolutions, page faults, and output size can dominate runtime. A dense grid is not suitable for arbitrarily large, mostly empty spatial domains.

## Colors and block palettes

Texture UVs are interpolated using closest-point barycentric coordinates. Sampling uses bilinear filtering with repeat, mirrored-repeat, and clamp wrapping. Texture RGB is converted from sRGB before filtering and combined with linear vertex colors and material factors. Shared voxels blend contributions using distance and alpha weights, then convert back to sRGB for OBJ output. This is a surface approximation, not area-integrated antialiasing or material lighting.

`OPAQUE` ignores alpha. `MASK` uses the material cutoff. `BLEND` uses `--alpha-cutoff` (default 0.5) to decide occupancy; accepted samples contribute with alpha weighting. Degenerate triangles are skipped and counted. Interiors remain hollow; this is surface voxelization.

Minecraft matching uses a precomputed CIELAB nearest-neighbor tree by default; `--color-metric rgb` selects RGB distance. Presets:

| Palette | Contents |
| --- | --- |
| `opaque` | Bundled opaque blocks, excluding sand, gravel, and concrete powder. Default. |
| `all` | All bundled entries, including translucent and gravity-affected blocks. |
| `wool` | The 16 wool colors. |
| `concrete` | The 16 concrete colors. |

The bundled 183 color samples originate from [ObjToSchematic](https://github.com/LucasDower/ObjToSchematic). They are a fixed historical palette, not a download of the latest Minecraft textures. The defaults target 1.16.5 and 1.12.2. A custom `--palette-file` replaces the palette:

```json
[
  {"name": "minecraft:red_wool", "colour": {"r": 0.63, "g": 0.15, "b": 0.14, "a": 1}}
]
```

RGB values are normalized sRGB numbers from 0 to 1. Choose complete cube blocks if the intended result is a cube sculpture. Custom entries are explicit selections and bypass preset filtering. Legacy output rejects names without a numeric mapping. For newer Sponge targets, provide a palette valid for that target and pass its integer `--data-version`; changing the version tag alone does not translate block names or properties.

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

These numbers describe this workload and machine, not an upper bound for arbitrary meshes. The local suite currently has 32 passing tests. All five bundled models were also converted through the CLI.

Implementation references: [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), [Sponge schematic v2](https://github.com/SpongePowered/Schematic-Specification/blob/master/versions/schematic-2.md), and [PrismarineJS Minecraft block data](https://github.com/PrismarineJS/minecraft-data). Legacy grass, mushroom-cap, and smooth red sandstone mappings were corrected against the reference block table.
