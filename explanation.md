# Python GLTF Voxelizer: implementation and development history

This document explains the changes made from the first project review through the desktop viewer, Minecraft 26.2 palettes, and Litematica export. It describes the current implementation and distinguishes it from earlier versions and proposed future work.

Use [README.md](README.md) for shorter installation and usage instructions. Use this document to understand why the code is organized as it is and how data moves through it.

## Contents

1. [Starting point and original problems](#1-starting-point-and-original-problems)
2. [Development stages](#2-development-stages)
3. [Architecture and data flow](#3-architecture-and-data-flow)
4. [Environment, dependencies, and packaging](#4-environment-dependencies-and-packaging)
5. [Loading GLTF and GLB correctly](#5-loading-gltf-and-glb-correctly)
6. [Converting model coordinates into a grid](#6-converting-model-coordinates-into-a-grid)
7. [Voxel storage and large-mesh processing](#7-voxel-storage-and-large-mesh-processing)
8. [Triangle voxelization](#8-triangle-voxelization)
9. [Sampling and accumulating colors](#9-sampling-and-accumulating-colors)
10. [Minecraft 26.2 full-block catalog](#10-minecraft-262-full-block-catalog)
11. [Perceptual block matching](#11-perceptual-block-matching)
12. [Custom block palettes](#12-custom-block-palettes)
13. [Desktop GUI and worker lifecycle](#13-desktop-gui-and-worker-lifecycle)
14. [Rendering and preview data](#14-rendering-and-preview-data)
15. [Export formats](#15-export-formats)
16. [Command-line interface](#16-command-line-interface)
17. [Tests and verification](#17-tests-and-verification)
18. [Benchmarks and their limits](#18-benchmarks-and-their-limits)
19. [File-by-file responsibilities](#19-file-by-file-responsibilities)
20. [Current limitations and future work](#20-current-limitations-and-future-work)
21. [Practical workflows](#21-practical-workflows)
22. [Implementation references](#22-implementation-references)

## 1. Starting point and original problems

The original project already had the basic idea: read a GLB model, convert triangles into colored voxels, and write either an OBJ mesh or a Minecraft schematic. It included example models and earlier outputs.

The first review identified several concrete problems.

| Area | Original behavior | Why it needed changing |
| --- | --- | --- |
| Model input | A model path and resolution were embedded in the script. | Each conversion required editing code. |
| Binary decoding | Buffer views were treated as tightly packed arrays with fixed vertex and index types. | Accessor offsets, counts, strides, and other valid layouts could be decoded incorrectly. |
| Scene transforms | Mesh data was read directly without traversing scene nodes. | Instances, placement, rotation, and scale could be lost. |
| Texture sampling | Colors were sampled at triangle vertices and averaged over the triangle. | Texture detail inside a large triangle disappeared. |
| UV boundaries | Pixel coordinates were calculated directly from UV values. | UVs equal to or outside 1 could access pixels outside an image. |
| Voxel lookup | Every new voxel searched a growing Python list. | Duplicate detection became increasingly expensive. |
| Color conflicts | The first triangle to claim a voxel supplied its color. | Colors depended on triangle processing order. |
| Intersection processing | Python loops examined a triangle's full 3D bounding volume. | Large or diagonal triangles generated excessive work. |
| Scaling | Each axis extent was divided into without handling flat geometry. | Flat inputs could cause division by zero or inconsistent bounds. |
| Schematic dimensions | A single dimension was used to allocate a cube. | Non-cubic shapes and axis conventions were difficult to verify. |
| OBJ output | Each occupied cell generated all six cube faces. | Hidden faces increased output size and rendering work. |
| Minecraft palette | Historical average block colors and numeric IDs were used. | Modern blocks and block states were unavailable. |
| Project setup | No reproducible package setup, CLI, or regression suite existed. | Installing, using, and checking the application was difficult. |

The bundled GLB metadata confirmed that accessor offsets, strided buffers, node transforms, and UVs outside the usual range were relevant to the actual examples, rather than hypothetical edge cases.

## 2. Development stages

### 2.1 Engine and command-line rebuild

The initial implementation work replaced the old geometry and voxelization paths with a modular pipeline:

- A memory-mapped GLB reader with correct accessor handling and scene traversal.
- A consistent grid transform and cell convention.
- A compiled triangle–box overlap rasterizer.
- Direct indexed voxel accumulation instead of list-based duplicate searches.
- Bounded geometry batches and optional disk-backed storage.
- Per-voxel UV sampling and linear-light color blending.
- Exposed-face and greedy OBJ export.
- Correctly ordered schematic writing.
- A CLI, dependency metadata, virtual environment, tests, and benchmark tools.

The earlier `Vertex.py` and `Voxel.py` implementations were removed. Their responsibilities moved into `loader.py`, `kernel.py`, and the surrounding pipeline. `glb_loader.py` remains as a compatibility launcher, but no longer contains the model-loading implementation.

An initial review proposed dictionary-based voxel storage as a simple improvement over lists. The final implementation went further: it uses a NumPy grid indexed directly by cell coordinates. This removes membership searches and Python objects per occupied cell, at the cost of allocating space for the entire bounding grid.

A GitHub Actions test workflow was introduced during the initial setup. The current workspace no longer contains `.github/`; local tests and test instructions remain. Automated GitHub CI should not be assumed to exist in this checkout.

### 2.2 Desktop viewer

The next stage added a desktop window inspired by the supplied reference image: a large viewport on the left and a narrow control panel on the right.

It introduced local GLTF/GLB file selection, original-model rendering, colored voxel rendering, Minecraft color previews, background conversion, camera controls, block inspection, and export dialogs. JSON `.gltf` input with external binary buffers was also added to the Python reader.

### 2.3 Minecraft 26.2 catalog and matching

The latest functional stage added:

- A reproducible full-block filtering script for the supplied texture inventory.
- Version-matched blockstate and model metadata from the official 26.2 client.
- A catalog of full cubes with per-face color and texture information.
- Exposed-face-aware CIEDE2000 block matching.
- Strict custom block selections in both CLI and GUI.
- Palette rematching without repeating geometry voxelization.
- Minecraft 26.2 `.schem` metadata and `.litematic` export.
- Independent Litematica decoding and additional regression tests.

The current catalog has 426 retained blocks. The default opaque preset contains 362 of them; the full catalog also contains transparent or gravity-affected choices that are excluded from that preset.

### 2.4 Explicit GUI stages, resizing, and Minecraft textures

The GUI was subsequently split into separate geometry and block-assignment operations. Step 2 creates only colored voxels. Step 3 becomes available after voxelization and assigns the selected Minecraft palette to the complete grid. A format selector provides `.schem` and `.litematic`, with colored OBJ retained as a third option.

Length Z, breadth X, and height Y can now be edited in block units. Proportional resizing is the default; unlocked axes support independent stretching. Size changes invalidate geometry and assignments. Palette changes invalidate only assignments. The Minecraft viewport now renders actual face textures from a bundled atlas rather than only representative colors.

## 3. Architecture and data flow

There are three distinct representations of the same project data:

1. **Source geometry:** triangles, UVs, vertex colors, materials, textures, and node transforms.
2. **Voxel grid:** occupied cells with accumulated source colors and weights.
3. **Assigned Minecraft blocks:** palette indices calculated from voxel colors and exposed faces.

Keeping source colors separate from Minecraft assignments is important. Changing a block palette does not require reconstructing geometry or resampling the original texture. In the GUI, assignments are now explicitly computed and cached for the whole grid after voxelization; CLI exports retain their direct streaming path.

```mermaid
flowchart TD
    A[CLI or desktop GUI] --> B[GLTF / GLB reader]
    B --> C[Scene transforms and bounds]
    C --> D[Grid transform]
    D --> E[Batches of triangles]
    E --> F[Compiled voxelization kernel]
    F --> G[Voxel grid: RGB sums and weights]
    G --> H[Exposed-face masks]
    I[26.2 block catalog and selected palette] --> J[Perceptual matcher]
    H --> J
    G --> J
    G --> K[Colored OBJ export]
    G --> L[Binary viewport preview]
    J --> L
    J --> M[Schematic or Litematica export]
    L --> N[Three.js renderer]
```

The GUI's original-mesh view takes a separate path: Three.js loads the original file directly. It does not reconstruct the original model from Python's triangle batches.

## 4. Environment, dependencies, and packaging

A project-local `.venv` was created so libraries are isolated from the system Python environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gui,test]'
```

The package requires Python 3.11 or newer. Local validation used Python 3.14.4.

| Library | Implementation role |
| --- | --- |
| NumPy | Array views, coordinate transforms, memory maps, grid storage, and batch processing. |
| Numba | Compiles numerical loops for voxelization, color reranking, face merging, and bit packing. |
| Pillow | Decodes model images and reads Minecraft texture PNGs. |
| SciPy | Supplies `cKDTree` for fast nearest-neighbor candidate searches. |
| PySide6 | Native desktop window, widgets, worker threads, embedded browser, and WebChannel. |
| Three.js | JavaScript 3D scene rendering inside the embedded viewport. |
| pytest | Automated regression tests. |
| nbtlib | Independent inspection of exported NBT data in tests. |
| litemapy | Independent decoding of generated `.litematic` files in tests. |

The runtime export implementation writes NBT itself; it does not need `nbtlib` or `litemapy` to generate an export. Those libraries are test dependencies.

`pyproject.toml` defines dependencies, optional extras, package discovery, and these installed commands:

```text
gltf-voxelizer       -> voxelizer.cli:main
gltf-voxelizer-gui   -> voxelizer.gui:main
```

Package-data rules include the viewport HTML/CSS/JavaScript, bundled Three.js files, and Minecraft catalog/model metadata. `requirements-lock.txt` records the exact tested environment, including optional libraries. It is an environment snapshot, not a promise that every pinned wheel is available for every Python version or operating system.

## 5. Loading GLTF and GLB correctly

Implementation: [voxelizer/loader.py](voxelizer/loader.py).

### 5.1 File containers and resources

`GLBReader` retains its original class name but now accepts both formats:

- `.glb`: reads and validates the GLB 2.0 header and chunk lengths, decodes the JSON chunk, and maps binary buffer data.
- `.gltf`: reads the JSON document and resolves its external or embedded buffers.

Ordinary binary buffers are accessed using read-only `numpy.memmap` arrays. A geometry batch gathers the attributes it needs rather than copying the whole input buffer into Python lists.

Embedded base64 buffers must be decoded into memory. External resources are restricted to the model's directory tree, and remote resource URLs are rejected by the Python reader.

### 5.2 Accessors and buffer views

A buffer view describes a region of bytes. An accessor describes how to interpret values within that region. The reader accounts for:

- The buffer view's byte offset and length.
- The accessor's additional byte offset, element count, and component type.
- The number of components per element, such as three for `VEC3` positions.
- A buffer view's `byteStride` for interleaved data.

The conceptual address of element `i` is:

```text
view_start + accessor_offset + i * stride
```

For tightly packed positions, stride is typically 12 bytes: three 32-bit floats. An interleaved vertex can have a larger stride because normals, UVs, or other attributes sit between consecutive positions.

NumPy array views express that layout directly through shape, dtype, offset, and strides. Bounds checks prevent an accessor from extending outside its buffer view.

Triangle indices support unsigned 8-, 16-, and 32-bit integers. Non-indexed triangle primitives use consecutive vertex indices. The implementation supports scalar/vector accessor types needed by the pipeline; it is not a general matrix-accessor reader.

### 5.3 Normalized and sparse attributes

Normalized integer attributes are converted into floating-point values. Unsigned color components are divided by the type's maximum value; signed normalized values are clamped at -1 after conversion.

Sparse accessors describe a mostly implicit array with selected replacement values. When a batch asks for particular indices, the reader allocates only the requested output, locates relevant sparse replacements with `searchsorted`, and applies them. It does not expand a huge sparse accessor just to gather a small batch.

Sparse index validation checks ordering, uniqueness, and bounds. That validation is cached per accessor and performed in bounded chunks.

A regression test requests three values from a declared billion-element sparse accessor and verifies that only a tiny selected result is produced.

### 5.4 Scene hierarchy and instances

Geometry belongs to meshes, while placement belongs to nodes. The reader traverses the selected/default scene and combines transforms:

```text
world_matrix = parent_world_matrix @ local_node_matrix
```

For translation/rotation/scale nodes, the local matrix is equivalent to `T @ R @ S`. Quaternion rotation is converted into a rotation matrix. Explicit glTF matrices are interpreted in their specified column-major layout.

If several nodes reference the same mesh, the input buffer is reused, but each instance is emitted with its own world transform. Cycles are rejected. Bounds are calculated from transformed position-accessor batches of active primitives.

### 5.5 Materials and batches

`Material` carries texture pixels, a base color factor, wrapping modes, alpha settings, and UV-transform information. `TriangleBatch` contains arrays shaped approximately as follows:

| Field | Shape |
| --- | --- |
| Positions | `(triangle_count, 3, 3)` |
| UVs | `(triangle_count, 3, 2)` |
| Vertex RGBA | `(triangle_count, 3, 4)` |

`KHR_texture_transform` applies UV scale, rotation, and offset before sampling. Textures use the requested texture-coordinate attribute. Images are cached with an LRU policy and a configurable byte budget.

Only static `TRIANGLES` primitives are voxelized. Skins and morph targets must be baked beforehand. Unsupported required extensions, compressed geometry requiring unavailable decoders, and other primitive modes fail with an error rather than being silently interpreted as triangles.

## 6. Converting model coordinates into a grid

Implementation: [voxelizer/preprocess.py](voxelizer/preprocess.py).

`GridTransform` stores the world-space lower corner, a uniform scale, and the resulting XYZ grid dimensions.

For positive axis extents:

```text
extent = upper - lower
scale = minimum(requested_axis_limit / extent)
grid_point = (world_point - lower) * scale
```

The grid shape is the ceiling of each scaled extent, with at least one cell on every axis. Zero-extent axes are excluded from the scale division, so flat meshes remain valid.

For example, a model with dimensions `2 × 1 × 0` and resolution 8 produces a grid of `8 × 4 × 1`. Uniform scale preserves the source proportions.

The cell convention is explicit:

```text
cell index:       (x, y, z)
cell center:      (x + 0.5, y + 0.5, z + 0.5)
cell boundaries:  [x, x+1] × [y, y+1] × [z, z+1]
```

A surface touching an internal cell boundary can occupy both neighboring cells. Cells outside the allocated grid are clipped.

Statistics record `origin` and `scale`, allowing source coordinates to be recovered from grid coordinates with:

```text
world_point = grid_point / scale + origin
```

### 6.1 GUI resizing and independent scales

`transform_for_size()` complements the CLI's bounding-limit transform. With **Keep proportions** enabled, the edited non-flat axis supplies the uniform scale and the other cell counts are calculated by ceiling the scaled extents. For example, dimensions 4×2×1 resized to height 20 become 40×20×10 cells. Rounded cell counts can differ slightly from exact geometric aspect ratios.

With the lock disabled, scale is a three-component vector: each requested count is divided by its corresponding source extent. The same `(points - origin) * scale` expression handles both scalar and vector scales. Flat axes must remain one cell; a flat source cannot be expanded into a volume by scaling alone.

The original mesh viewport applies equivalent wrapper scales for immediate visual feedback, while the numerical kernel receives transformed positions during the next voxelization. The source GLTF/GLB file is never modified. Changing size closes the completed result, releases any assignment map, clears the voxel renderer, and disables assignment/export until geometry is rebuilt.

## 7. Voxel storage and large-mesh processing

Implementations: [grid.py](voxelizer/grid.py) and [pipeline.py](voxelizer/pipeline.py).

### 7.1 Direct accumulation

The grid is a float32 array with shape:

```text
(depth_z, height_y, width_x, 4)
```

Each cell stores:

```text
[weighted_red_sum, weighted_green_sum, weighted_blue_sum, weight_sum]
```

A positive weight marks an occupied cell. Its final linear RGB is the first three channels divided by the last channel.

This replaces both the old duplicate-membership search and the separate first-wins color list. Writing another contribution to `(x, y, z)` updates the same cell directly.

### 7.2 RAM and disk storage

Four float32 values require 16 bytes per cell:

```text
working_grid_bytes = width * height * depth * 16
```

| Full cubic grid | Working storage |
| --- | --- |
| 128³ | 32 MiB |
| 256³ | 256 MiB |
| 512³ | 2 GiB |
| 1024³ | 16 GiB |

`--storage auto` chooses disk backing when the estimated grid exceeds `--memory-mb`. `--storage disk` forces a temporary memory-mapped file. Available disk space is checked before allocation.

This is still a dense grid. Empty cells consume address space and storage. Disk backing controls where the array lives; it does not make the algorithm sparse or remove cubic growth with resolution.

The memory budget is not a hard process RSS cap. Python, compiled kernels, decoded textures, geometry batches, browser resources, and OS-managed mapped pages also consume memory.

### 7.3 Batch processing and parallel writes

The default geometry batch size is 8,192 triangles. Each batch is transformed into grid coordinates and sent to the compiled rasterizer.

Workers own disjoint ranges of Z layers. They receive the same batch but clip work to their assigned region. No two workers update the same cell, so floating-point accumulations do not need locks or atomic operations.

`rasterize` releases the Python GIL through Numba's `nogil=True`, allowing those worker threads to execute compiled code concurrently. Numba compilation is warmed before the first parallel dispatch.

This partitioning preserves triangle order within each cell. It does not distribute triangle ownership or eliminate repeated per-triangle setup across workers. Very flat scenes can use fewer workers, and more workers are not always faster.

### 7.4 Cancellation and cleanup

The pipeline checks cancellation around batches and reports completed triangle counts through a callback. Cancellation raises `CancelledError`, which the GUI handles separately from failures.

Grid context managers and GUI result ownership close memory maps and remove temporary grid directories on normal exit or handled errors. Abrupt process termination is not equivalent to a clean close.

## 8. Triangle voxelization

Implementation: [voxelizer/kernel.py](voxelizer/kernel.py).

### 8.1 Candidate cells near a plane

Scanning a triangle's entire 3D bounding box can be very wasteful. A large diagonal triangle may have a large bounding volume while occupying only a thin surface.

The rasterizer computes the triangle normal and chooses its largest absolute component as the dominant axis. It scans the other two coordinate ranges and solves the triangle plane equation for the dominant coordinate:

```text
normal · point = plane_constant
```

At each projected cell center, it examines a small band of dominant-axis cells around the solved surface position. Because the dominant normal component is the largest, the other two slope ratios are bounded. The kernel uses a band of two indices on either side of a base index, then applies an exact overlap test to candidates.

This avoids scanning the whole bounding volume. It still scans a projected rectangle and can do substantial work for large triangles or high resolutions.

### 8.2 Separating Axis Theorem

The triangle–cube test uses 13 candidate separating axes:

- Three coordinate axes of the cube.
- The triangle's normal.
- Nine cross products between triangle edges and cube axes.

If projections are disjoint on any axis, the triangle cannot intersect the cell.

For an axis `a`, a unit cube centered at `c` has projected radius:

```text
radius = 0.5 * (abs(a.x) + abs(a.y) + abs(a.z))
```

The triangle's projected min/max interval is expanded by this radius. Testing the cell center against those expanded intervals avoids rebuilding cube vertices for every candidate. Triangle axes and projection ranges are precomputed once per triangle per kernel invocation.

A small numerical tolerance includes boundary contact. Near-zero-area triangles are skipped and counted.

### 8.3 Surface rather than volume filling

A cell is generated when it touches a triangle surface. The kernel does not flood-fill closed interiors. A watertight source mesh therefore normally produces a hollow voxel shell.

## 9. Sampling and accumulating colors

Implementations: `closest_barycentric`, `sample_texture`, and `rasterize` in [kernel.py](voxelizer/kernel.py).

### 9.1 Closest point and barycentric coordinates

For each accepted cell, the closest point on the triangle to the cell center is found. The calculation handles vertex regions, edge regions, and the triangle interior.

Barycentric weights `(b0, b1, b2)` express the point as a combination of the three vertices. The same weights interpolate UVs and vertex colors:

```text
uv = b0 * uv0 + b1 * uv1 + b2 * uv2
vertex_color = b0 * color0 + b1 * color1 + b2 * color2
```

Two cells on one large triangle can therefore sample different texture locations. This is the main correction to the original per-triangle average-color approach.

### 9.2 Texture wrapping and bilinear filtering

UV coordinates are converted to pixel coordinates using pixel-center alignment. The four neighboring texels are blended using bilinear weights.

The sampler supports repeat, mirrored-repeat, and clamp-to-edge behavior, including negative UV values and UVs at or beyond 1. It uses bilinear sampling consistently; it does not evaluate glTF mipmap or minification/magnification filter choices.

### 9.3 Linear-light processing

Texture RGB is stored in sRGB, whose numerical values are not proportional to light intensity. Before interpolation, each texture component is converted into linear light:

```text
linear = srgb / 12.92                         when srgb <= 0.04045
linear = ((srgb + 0.055) / 1.055) ** 2.4      otherwise
```

The interpolated texture is multiplied by the interpolated vertex color and material base-color factor. Those factors are treated as linear values. Alpha is interpolated separately from RGB transfer conversion.

Final colors are converted back to sRGB for OBJ output and preview display.

### 9.4 Alpha and overlapping triangles

| Alpha mode | Cell treatment |
| --- | --- |
| `OPAQUE` | Ignore material/texture alpha for occupancy and use alpha weight 1. |
| `MASK` | Reject samples below the material's cutoff. |
| `BLEND` | Reject samples below the configured blend cutoff, then use accepted alpha as a contribution weight. |

For accepted samples:

```text
weight = alpha / (0.01 + squared_distance(cell_center, closest_surface_point))
color_sum += sampled_linear_rgb * weight
weight_sum += weight
```

Nearby surfaces contribute more strongly than distant contacts. Multiple triangles contribute to the same cell instead of letting the first triangle win. Reordering floating-point additions can still produce small rounding differences; this is not an exact order-independent area integration.

The color model does not bake metallic reflections, roughness, normal maps, emissive lighting, or scene illumination. It also does not integrate the entire triangle-covered area of a cell.

## 10. Minecraft 26.2 full-block catalog

Implementations: [catalog.py](voxelizer/catalog.py) and [filter_full_blocks.py](tools/filter_full_blocks.py).

### 10.1 Why texture filenames were insufficient

The supplied `InventivetalentDev minecraft-assets_26.2/_list.json` contains an inventory of texture filenames. It is not a list of registered block IDs.

A single block can reference several images, such as `oak_log.png` and `oak_log_top.png`. Conversely, one texture can be shared by multiple models. Filename substring filtering would also confuse full blocks such as budding amethyst with non-full amethyst buds.

The solution combines the supplied images with matching blockstate/model metadata from the official 26.2 client.

### 10.2 Version provenance and offline rebuilding

The official client download was SHA-1 verified. Its embedded `version.json` identifies Minecraft 26.2 and world DataVersion 4903.

Relevant model and blockstate JSON was extracted into `models_26_2.json.gz`. The snapshot contains 1,198 blockstate definitions and 2,657 block model definitions, plus version and source metadata. Rebuilding the catalog uses this bundled snapshot and does not require another network download.

The full client JAR is not required by normal conversions. Its URL and hash are recorded for provenance.

### 10.3 Model inheritance and geometry checks

`BlockModels.model()` follows parent-model references and merges texture dictionaries. Geometry can be inherited from a cube template while a child supplies texture names.

For variant-based blocks, the filter checks the referenced model alternatives for complete cube geometry. A qualifying primary element spans `[0, 0, 0]` to `[16, 16, 16]` and supplies all six faces. Rotated elements and geometry extending outside the block bounds are rejected.

After validation, a deterministic state is selected using preferences such as `axis=y`, `facing=north`, `lit=false`, or `snowy=false` when those properties are present. Its blockstate-level rotations are applied to face directions.

This selects one representative state per retained block; it does not expose every possible orientation and powered/lit variation as a separate palette choice.

### 10.4 Multipart models

Multipart definitions combine model pieces under conditions. The filter collects condition domains, chooses a deterministic state, evaluates its `OR`/`AND` rules, and assembles matching faces.

A component face must cover a complete outer cube boundary. The resulting set must cover all six directions. This admits mushroom blocks assembled from separate full-size faces while rejecting thin fences, panes, and other partial structures.

The check is deliberately conservative. Full collision boxes, special entity renderers, or a visually plausible collection of small elements are not sufficient proof under this implementation. Some usable blocks may therefore be excluded and reported.

### 10.5 Face textures and color statistics

Texture aliases such as `#all` or `#side` are resolved through the model's texture dictionary. The reader also handles 26.2 texture descriptors containing a `sprite` and `force_translucent` flag.

For each chosen face:

1. Verify that its PNG exists in the supplied inventory.
2. Read its pixels as RGBA.
3. If animated metadata exists, use the first declared frame.
4. Apply a fixed preview tint estimate when the model marks the texture as tinted.
5. Convert RGB to linear light.
6. Calculate an alpha-weighted mean and within-texture variance.

For linear pixel colors `c` and alpha values `a`:

```text
mean = sum(a * c) / sum(a)
variance = sum(a * squared_length(c - mean)) / sum(a)
```

These are representative statistics, not a simulation of biome-specific foliage, every animation frame, or every layer of the in-game material renderer. The general cube path uses the selected complete cube element's faces; complex overlays are not fully composited like the game renderer.

### 10.6 Saved outputs

| File in `voxelizer/data/` | Meaning |
| --- | --- |
| `full_blocks_26_2.json` | 426 retained block states, per-face statistics/textures, average color, variance, flags, and provenance. |
| `full_block_textures_26_2.json` | 489 PNGs referenced by the selected retained faces, in inventory-style JSON. |
| `excluded_blocks_26_2.json` | 772 excluded block IDs with reasons, plus unused inventory entries. |
| `models_26_2.json.gz` | Version-matched model/blockstate snapshot for reproducible classification. |

The counts describe the supplied assets and current classification rules. They are not a claim that Minecraft has only 426 full-collision blocks.

The script writes new outputs and leaves the source inventory and PNGs unchanged:

```bash
python tools/filter_full_blocks.py \
  'InventivetalentDev minecraft-assets_26.2' --overwrite
```

## 11. Perceptual block matching

Implementations: [assign.py](voxelizer/assign.py) and [color.py](voxelizer/color.py).

### 11.1 Separating color from block identity

The grid retains the sampled model color. `BlockPalette` stores block names, face colors, texture variance, matcher settings, and optional legacy IDs.

Palette index 0 is reserved for air. Real candidates start at index 1. Matching never assigns air to an occupied cell.

Modern palettes load the 26.2 catalog. Legacy palettes use the historical entries in `vanilla.py` and numeric mappings in `block_id.py`.

### 11.2 Exposed-face masks

Each cell's six neighboring positions determine which faces are visible. The face order and mask bits are:

| Bit | Face | Neighbor direction |
| --- | --- | --- |
| 0 | Down | Y minus one |
| 1 | Up | Y plus one |
| 2 | North | Z minus one |
| 3 | South | Z plus one |
| 4 | West | X minus one |
| 5 | East | X plus one |

An out-of-grid neighbor is air. An in-grid neighbor is air if its weight is zero. A completely enclosed cell uses all six faces for matching.

This matters for blocks such as logs: a top-only voxel should be compared with the log end grain, while a side-only voxel should be compared with bark.

### 11.3 Candidate search

The matcher calculates each block's mean linear color across the exposed faces, converts it into Lab, and builds a `cKDTree`. Trees are cached by face mask, so a repeated surface configuration reuses its tree.

For each target color, the default query returns up to 16 nearby candidates. Work is processed in chunks of at most 4,096 colors within a mask group, preventing a full model-by-palette distance matrix.

RGB and Euclidean Lab modes choose the nearest averaged candidate directly. The default CIEDE2000 mode performs a second ranking step.

### 11.4 CIEDE2000 reranking

CIEDE2000 adjusts for perceptual differences in lightness, chroma, and hue. It is more appropriate for comparing apparent colors than unweighted RGB distance, although it still does not predict the complete appearance of textured, lit Minecraft blocks.

For voxel color `t`, candidate block `b`, and exposed-face set `F`, the implemented score is:

```text
score(b) = mean(delta_E_2000(Lab(t), Lab(face_color(b, f))) for f in F)
           + texture_weight * texture_variance(b) * 100
```

The default texture weight is 0.05. This small variance penalty can favor a smoother block when its color is close to that of a busier texture. It is not image-to-image texture matching.

The numerical CIEDE2000 and reranking loops are compiled with Numba. Equal scores prefer the lower palette index for deterministic tie handling.

Shortlisting is an approximation: the best full perceptual score is not guaranteed to appear among the nearest average colors. Use `--match-candidates 512` to evaluate every candidate in the bundled 426-block catalog. Set `--texture-weight 0` to compare color without the texture-variance penalty.

## 12. Custom block palettes

Implementations: `BlockPalette`, [palette_dialog.py](voxelizer/palette_dialog.py), and GUI task handlers.

### 12.1 Strict selections

A custom selection limits the candidate collection before any nearest-neighbor tree is constructed. The matcher therefore cannot fall back to a block outside the selected set.

Selections accept a catalog base name or its stored state name. Base names resolve to the catalog's representative orientation/state. Empty selections and unavailable names produce errors.

Example selection file:

```json
[
  "minecraft:white_concrete",
  "minecraft:black_concrete",
  "minecraft:red_concrete"
]
```

Example CLI use:

```bash
python -m voxelizer meshes/kettle.glb -o schem/kettle.schem \
  --palette-file palette.json
```

A generated catalog object or a list of explicit color records can also be supplied. Color records can include face colors and texture variance; otherwise the same supplied color is used for every face. Modern color overrides must refer to a retained full-block base name. Such overrides are user-supplied color/state data, not an automatic translator between game versions.

### 12.2 Presets

| Preset | Current meaning |
| --- | --- |
| `opaque` | Full cubes with near-opaque face statistics, no forced translucency, and no flagged gravity behavior. |
| `all` | Every retained catalog choice. |
| `wool` | The sixteen wool colors. |
| `concrete` | The sixteen solid concrete colors. |

Explicit selections bypass preset filtering. A user can intentionally select a transparent or gravity-affected retained cube.

### 12.3 GUI selection and rematching

The palette dialog provides search, checkboxes, check/uncheck-visible actions, selection counts, and JSON load/save.

Accepting a selection updates the palette for the next assignment. If a grid already exists, its stored assignments are closed and the viewport returns to colored voxels. The user explicitly clicks **Assign Minecraft blocks** to apply the new palette; voxelization is not repeated.

`assignment.py` now implements `assign_grid()` and `BlockAssignment`. Every occupied cell is matched row by row, with cancellation checks and Z-layer progress. Air remains index zero. For the bundled catalog, a uint16 array stores block indices at 2 bytes per grid cell. Disk-backed grids or larger assignment arrays use a temporary memory map; completed arrays are marked read-only.

The conversion result owns both its source-color grid and optional completed assignment. The GUI preview reads palette indices directly from that assignment. Modern exports receive the assignment adapter, whose `grid_row()` returns stored indices rather than recomputing colors. This ensures the export uses the completed step-3 result and avoids repeating matching for every export.

Old assignments remain intact during a replacement operation until a new one completes successfully. Cancellation/failure cleans up the incomplete assignment. Resizing, selecting another palette, loading another model, or closing the result releases the appropriate stored maps.

## 13. Desktop GUI and worker lifecycle

Implementation: [voxelizer/gui.py](voxelizer/gui.py).

### 13.1 Window structure

`MainWindow` builds a header, embedded viewport, and scrollable right sidebar. The sidebar contains file selection, three view modes, palette selection, voxelization/export actions, progress, and camera options.

The GUI initially fits the longest axis into 96 cells. Editable Length (Z), Breadth (X), and Height (Y) fields show the requested bounding dimensions in Minecraft blocks. The proportions checkbox controls uniform versus independent resizing. View-mode buttons sit above the viewport, leaving the sidebar for source, size/voxelization, block assignment, and export type.

### 13.2 Background tasks

`Task` subclasses `QThread`. It runs an operation and emits progress, completion, or failure signals. Widgets are updated on the GUI thread through connected handlers, rather than directly from numerical worker code.

Step 2 creates the reader and grid, executes the pipeline, builds an unassigned colored preview, and returns a `Conversion` with no palette or assignment. `create_preview(assign_blocks=False)` does not construct a matcher or perform Minecraft matching. Step 3 runs `assign_grid()`, builds a textured preview from the stored indices, and attaches the completed palette and assignment. Assignment and Minecraft view are unavailable before step 2 completes. The export selector enables modern export only after step 3; colored OBJ can be exported after step 2.

Controls that could replace data used by an active task are disabled. Camera interaction can continue while the numerical task runs.

### 13.3 Cancellation and closing

A `threading.Event` supplies the cancellation predicate. Conversion checks it between batches; preview generation checks it between Z layers. Cancellation is cooperative and is not an immediate interruption of a running compiled batch.

Export currently runs in the background but does not offer the same cooperative cancellation loop. Closing the window while a task is active requests cancellation and waits for completion before releasing its resources. It does not destroy a grid while a worker still uses it.

### 13.4 Python–JavaScript bridge

`Bridge` exposes a Qt WebChannel object. Python emits JSON commands such as `model`, `preview`, `mode`, `frame`, `grid`, and `rotate`. JavaScript reports events such as `ready`, `model`, `preview`, and rendering errors.

Qt's WebChannel JavaScript is read from installed Qt resources and served locally. It is not downloaded at startup.

Model tokens and a JavaScript generation counter prevent stale asynchronous loads from replacing a newer selection.

## 14. Rendering and preview data

Implementations: `viewer_server.py`, `preview.py`, and files in `voxelizer/viewer/`.

### 14.1 Rendering stack

```text
PySide6 desktop widgets
    -> Qt WebEngine embedded browser
        -> Three.js scene and WebGLRenderer
            -> WebGL 2 graphics implementation
                -> graphics driver / GPU
```

No raw OpenGL renderer or PyOpenGL code was written. Three.js handles camera matrices, meshes, materials, buffers, instancing, and WebGL calls. Qt provides the native window and embedded browser.

The bundled Three.js version is r180 / npm 0.180.0. Its modules and license are stored locally, so the renderer does not depend on a CDN at runtime.

### 14.2 Local asset server

`ViewerServer` binds to `127.0.0.1` on an automatically selected port. A random token prefixes routes for application files, the current model directory, and temporary preview data.

Paths are resolved and checked against their registered roots, including after URL decoding. The server supplies MIME types and a content security policy. The application does not upload selected files to a remote service.

The server is an embedded-viewer transport, not a public hosting service or a replacement for file permissions.

### 14.3 Original model view

Three.js `GLTFLoader` reads the model and its local resources directly. The loaded scene retains its material and texture information and is placed in a wrapper that centers and scales it for inspection.

The viewport uses a perspective camera, hemisphere/directional lighting, and a ground grid. Orbit controls provide rotation, panning, zooming, damping, and turntable motion. Framing calculates a camera distance from model bounds and viewport aspect ratio.

The original scene is loaded into browser/GPU memory in full. Python's bounded-memory conversion design does not make original-model rendering out-of-core.

### 14.4 Compact voxel preview

The preview excludes cells surrounded on all six sides. These cells remain in the grid and remain eligible for export.

At most 200,000 surface cells are displayed. If necessary, a deterministic stride samples across the surface-cell sequence. This can leave visible gaps; a notice identifies sampled previews.

The binary payload is little-endian:

| Payload section | Size |
| --- | --- |
| Magic `VXP1` | 4 bytes |
| Displayed cell count | 4-byte unsigned integer |
| XYZ coordinates | Three float32 values per cell |
| Source RGB | Three uint8 values per cell |
| Minecraft representative RGB | Three uint8 values per cell |
| Palette index | One uint16 value per cell |

Total size is `8 + 20 * displayed_cell_count` bytes, excluding JSON metadata. The metadata contains the palette names, grid shape, full surface count, and whether sampling occurred.

Binary arrays avoid sending a huge JSON object for every cube.

### 14.5 Instanced cubes and mode switching

`viewer.js` creates one cube geometry and a `THREE.InstancedMesh`. Each displayed cell supplies a transform and color. The renderer reuses the same geometry rather than creating a separate JavaScript mesh object for every voxel.

Colored-voxel and Minecraft modes share that instanced mesh. Switching modes changes its instance-color attribute; it does not rerun voxelization. GPU instance colors are supplied in linear space and converted for display by the renderer.

Minecraft mode now maps the selected block's actual face PNGs through a bundled atlas. `textures.py` builds a 64-column atlas with 18-pixel tiles: 16 texture pixels plus a one-pixel replicated border on every side. The current atlas has 41 rows. It uses the first declared animation frame and linear-light color gains to align tinted texture means with catalog statistics.

Each preview instance supplies an `atlasBlock` attribute mapping its selected palette index into the atlas's global block index. BoxGeometry's six material groups map to east, west, up, down, south, and north atlas slots. Material shader customization remaps UVs into `block_index * 6 + face_index`. Padded tile edges and nearest filtering avoid filtering neighboring textures into a face. Six textured materials share the atlas image; the source-colored mode uses the original voxel material and instance colors. Switching views keeps both resources available until the preview is disposed.

The atlas is served through a token-protected local texture route. It is bundled as package data, so the supplied source asset directory is not needed just to view completed Minecraft previews. Transparency sorting across instances, exact biome rendering, layered material details, and texture animation playback are still simplified. The original view continues to use the input model's own materials.

Clicking a Minecraft cube raycasts the instanced mesh, obtains its instance ID, looks up the preview palette index, and displays the block state name.

When a model or preview is replaced, old geometries, materials, textures, and instanced rendering resources are disposed to reduce graphics-memory leaks.

## 15. Export formats

Implementation: [voxelizer/export.py](voxelizer/export.py).

### 15.1 Safe publication of output files

`atomic_output` creates a temporary file in the destination directory. After writing succeeds, it publishes the result using replacement or a no-overwrite link operation. On failure, the temporary output is removed.

This prevents a partially written export from replacing an existing completed file during a handled failure. It is a single-file publication mechanism, not a transaction across every output of a multi-file tool.

### 15.2 Colored OBJ

`export_obj` visits occupied cells and emits a face only when its neighbor is absent. Vertex RGB uses the common OBJ vertex-color extension, whose display support varies among viewers.

With `--greedy`, the exporter processes face planes. Visible faces are assigned packed 8-bit RGB keys. A compiled rectangle-merging routine grows adjacent equal-color cells into larger quads.

The greedy path:

- Avoids hidden internal faces.
- Merges coplanar, same-color rectangles.
- Preserves outward winding for all six directions.
- Holds a two-dimensional plane at a time rather than a full exported triangle mesh.

Color equality is tested after 8-bit quantization. OBJ exports represent sampled source colors, not the selected Minecraft block assignments.

### 15.3 Common Minecraft coordinate order

Exports crop the grid to occupied bounds. Dimensions are independently calculated as width X, height Y, and length Z.

Both Minecraft block-data writers traverse X fastest, followed by Z, then Y:

```text
linear_index = x + z * width + y * width * length
```

The cropped lower corner is preserved as Sponge `Offset` or Litematica region `Position`, in normalized grid coordinates rather than original model world units.

### 15.4 Legacy `.schematic`

Legacy MCEdit output contains numeric block IDs and metadata byte arrays, dimensions, `Materials = Alpha`, and empty entity lists. It remains targeted at Minecraft 1.12.2.

The original legacy mappings were checked and selected errors corrected, including grass blocks, mushroom cap metadata, and smooth red sandstone. The legacy palette remains separate from the modern 26.2 catalog.

The old format cannot represent modern named 26.2 states. Renaming a file or changing a version number does not add that capability. Explicit unsupported legacy selections fail; modern results should use `.schem` or `.litematic`.

### 15.5 Sponge `.schem`

The implementation writes Sponge schematic version 2 with a named palette. This schema is separate from the Minecraft data version. Current modern palettes supply DataVersion 4903 for Minecraft 26.2.

Important fields include dimensions, `Version`, `DataVersion`, `Offset`, `PaletteMax`, `Palette`, and `BlockData`.

The palette maps strings such as `minecraft:oak_log[axis=y]` to small indices. Block indices are encoded as VarInts: seven payload bits per byte plus a continuation bit.

Encoded block data is generated row by row and spooled into a temporary file so its final byte-array length is known before writing the NBT array. The completed NBT stream is gzip-compressed.

### 15.6 Litematica `.litematic`

The exporter writes Litematica version 6, subversion 1, with `MinecraftDataVersion` supplied by the active palette.

The file contains metadata and one region named `main`. Region fields include:

- Position and positive XYZ size.
- `BlockStatePalette`, with a `Name` and optional string `Properties` for each state.
- `BlockStates`, a packed NBT long array.
- Empty entity, tile-entity, and pending-tick lists.

Metadata records the export name, author label, timestamps, region count, enclosing size, total volume, and occupied block count.

For a palette of `P` states including air:

```text
bits_per_block = max(2, ceil(log2(P)))
long_count = ceil(total_cells * bits_per_block / 64)
```

Entries are packed into a continuous bitstream. A state can cross a 64-bit boundary. The compiled packer carries unfinished bits between rows, so the writer does not need to materialize every palette index at once.

NBT integers/longs are written in big-endian byte order, while palette indices occupy their specified low-bit-first positions within the packed words. Those two conventions are different and both matter.

Litematica files were decoded with the independent `litemapy` reader. They have not been manually imported into a running Minecraft/Litematica installation during this work.

### 15.7 Size and version limits

The current schematic writers conservatively limit dimensions to signed 16-bit range where that shared check is used, and reject block counts exceeding supported NBT array/metadata limits. Litematica packing similarly checks its supported volume and long-array limits.

`--data-version` overrides a modern file's metadata. It does not rename blocks, migrate properties, or guarantee compatibility with another Minecraft release.

## 16. Command-line interface

Implementation: [voxelizer/cli.py](voxelizer/cli.py).

`python -m voxelizer` calls the CLI through `__main__.py`. The CLI validates paths and options, builds the appropriate palette, loads model bounds, allocates the grid, voxelizes, exports, and optionally writes statistics.

| Option | Purpose |
| --- | --- |
| `-o`, `--output` | Destination; extension selects OBJ, Sponge, legacy, or Litematica format. |
| `-r`, `--resolution` | One longest-axis limit or three XYZ limits. |
| `--batch-size` | Triangles gathered per geometry batch. |
| `--workers` | Z-partitioned numerical worker count. |
| `--memory-mb` | Threshold for automatic RAM/disk grid selection. |
| `--storage` | Force memory/disk, or use automatic selection. |
| `--work-dir` | Temporary storage location where supported. |
| `--texture-cache-mb` | Decoded image cache budget. |
| `--palette` | Opaque, all, wool, or concrete preset. |
| `--palette-file` | Selection JSON, generated catalog, or explicit color records. |
| `--blocks` | Explicit selected block names/states. |
| `--color-metric` | CIEDE2000, Euclidean Lab, or RGB matching. |
| `--match-candidates` | Perceptual shortlist size. |
| `--texture-weight` | Texture-variance penalty strength. |
| `--alpha-cutoff` | Occupancy threshold for blend-mode surfaces. |
| `--greedy` | Merge matching OBJ faces. |
| `--data-version` | Override modern Minecraft data-version metadata. |
| `--overwrite` | Allow replacing an existing output. |
| `--stats` | Write counts, timings, grid transform, and storage information as JSON. |
| `--quiet` | Reduce progress logging. |

Voxelization and export times are reported separately. Input, output, and statistics paths are checked to avoid replacing the input model with generated results.

## 17. Tests and verification

The latest completed automated suite reported **57 passing tests**. That count describes the implementation at this point, rather than a permanent invariant.

| Test file | Coverage |
| --- | --- |
| `tests/conftest.py` | Temporary GLB builders and small shared geometry fixtures. |
| `tests/test_loader.py` | Interleaved layouts, offsets, unsigned indices, hierarchy transforms, sparse data, normalized colors, UV transforms, bundled inputs, and invalid resources. |
| `tests/test_geometry.py` | Overlap accuracy, closest-point interpolation, UV wrapping, alpha, flat inputs, parallel consistency, blending, and temporary-grid cleanup. |
| `tests/test_export.py` | VarInts, decoded dimensions/axis order, OBJ normals, internal-face removal, greedy merging, atomic output, custom palettes, and CLI execution. |
| `tests/test_preview.py` | Preview capping, enclosed-cell removal, external GLTF buffers, progress/cancellation, and local-server path restrictions. |
| `tests/test_stages.py` | Proportional/independent resizing, flat-axis validation, matching-free voxel previews, full-grid assignment caching, reuse by both exporters, cancellation, and atlas mappings. |
| `tests/test_minecraft.py` | Geometry-based catalog filtering, unchanged source inventory, strict selections, face-aware matching, published CIEDE2000 reference pairs, bit packing, modern metadata, and independent Litematica decoding. |

The geometry overlap test uses polygon clipping as an independent reference. Agreement with a different algorithm is more meaningful than checking the rasterizer against a duplicate of its own SAT implementation.

The Litematica packer is checked with palette sizes requiring different bit widths, non-aligned chunks, row boundaries, and values that straddle 64-bit words. Asymmetric regions help reveal XYZ order errors that cubic fixtures can hide.

Desktop smoke tests exercised actual original-model rendering, voxel previews, and Minecraft views for GLB and external-buffer GLTF inputs. Desktop integration checks also verify stage-button gating, proportional and independent resizing, textured assignment on the same grid, `.schem` and `.litematic` format selection, exported dimensions, palette restrictions, and invalidation after size changes.

The graphics test worked with normal desktop settings. Offscreen Qt initialization was not a reliable rendering path in this environment; the GUI is documented as requiring a desktop display and WebGL 2 support.

## 18. Benchmarks and their limits

### 18.1 Large input benchmark

Implementation and recorded results: [large_mesh.py](benchmarks/large_mesh.py) and [results.json](benchmarks/results.json).

The synthetic generator streams small random triangles into a temporary GLB. The measured phase includes reading/gathering batches, transforming geometry, and accumulating voxels. It excludes input generation, bounds calculation, and export. Kernels are warmed before timing.

Recorded on an Intel Core i5-13420H, Python 3.14.4, four workers, resolution 128, disk-backed grid, and batches of 8,192 triangles:

| Input triangles | GLB size | Voxelization | Peak process RSS |
| --- | --- | --- | --- |
| 1,000,000 | About 36 MB | 2.59 s | About 281 MiB |
| 10,000,000 | About 360 MB | 24.96 s | About 590 MiB |

Peak RSS includes the Python/Numba runtime and resident mapped pages. These measurements demonstrate handling many triangles at a moderate grid resolution. They do not establish a constant-memory bound or predict performance for triangles spanning most of a high-resolution grid.

The stored bell/skull end-to-end timings in `results.json` were recorded at the earlier engine/viewer stage. In particular, earlier schematic export timings predate the new 26.2 face-aware matcher and should not be presented as current full-pipeline timings for that matcher.

### 18.2 Matching quality benchmark

Implementation and result: [color_matching.py](benchmarks/color_matching.py) and [color_matching.json](benchmarks/color_matching.json).

A fixed random seed generates 500 linear RGB colors. They are matched to the sixteen concrete blocks with RGB matching and with exhaustive CIEDE2000 reranking. The texture penalty is disabled to isolate color-distance behavior.

| Method | Mean CIEDE2000 error |
| --- | --- |
| RGB nearest color | 18.7040 |
| CIEDE2000 reranking | 15.9186 |

The measured reduction is about 14.89%. This is a reproducible comparison for that palette and sample distribution, not a universal visual improvement percentage for all models, lighting, or resource packs.

## 19. File-by-file responsibilities

### 19.1 Entry points, engine, and data

| File | Responsibility |
| --- | --- |
| `voxelizer/__init__.py` | Package marker and description. |
| `voxelizer/__main__.py` | CLI entry for `python -m voxelizer`. |
| `voxelizer/glb_loader.py` | Compatibility entry forwarding to the CLI. |
| `voxelizer/cli.py` | Argument parsing, validation, pipeline orchestration, export dispatch, and statistics. |
| `voxelizer/loader.py` | File/resource decoding, accessors, scene traversal, materials, and triangle batches. |
| `voxelizer/preprocess.py` | World-to-grid transforms, proportional dimension edits, and independent axis scales. |
| `voxelizer/assignment.py` | Explicit complete-grid block assignment, cached indices, export adapter, progress, and cleanup. |
| `voxelizer/textures.py` | Texture-frame extraction, padded atlas generation, tint alignment, and palette-to-atlas mappings. |
| `voxelizer/pipeline.py` | Batch loop, parallel dispatch, progress, cancellation, and timing. |
| `voxelizer/kernel.py` | Compiled geometry, sampling, accumulation, rectangle merging, VarInts, and packed block states. |
| `voxelizer/grid.py` | Dense RAM/disk grid ownership and queries. |
| `voxelizer/assign.py` | Palette construction, validation, transfer functions, Lab conversion, KD trees, and matching API. |
| `voxelizer/color.py` | Compiled CIEDE2000 ranking and exposed-face masks. |
| `voxelizer/catalog.py` | Block model resolution, full-cube filtering, state selection, and texture statistics. |
| `voxelizer/vanilla.py` | Historical block colors retained for legacy output. |
| `voxelizer/block_id.py` | Legacy numeric block IDs and metadata. |
| `voxelizer/export.py` | Safe output publication, OBJ writers, and streamed Minecraft NBT writers. |
| `voxelizer/data/*.json` | Generated catalog, texture inventory, exclusion report, and texture-atlas mapping. |
| `voxelizer/data/block_atlas_26_2.png` | Bundled per-face Minecraft texture atlas. |
| `voxelizer/data/models_26_2.json.gz` | Offline version-matched geometry metadata. |

### 19.2 GUI and rendering

| File | Responsibility |
| --- | --- |
| `voxelizer/gui.py` | Desktop layout, state, WebChannel bridge, background operations, dialogs, and cleanup. |
| `voxelizer/palette_dialog.py` | Searchable block selection, visible-item checking, and JSON selection load/save. |
| `voxelizer/preview.py` | Preview filtering, sampling, matching, binary payloads, and conversion-result ownership. |
| `voxelizer/viewer_server.py` | Local HTTP transport for embedded-viewer files and model resources. |
| `voxelizer/viewer/index.html` | Viewport page, overlays, and module imports. |
| `voxelizer/viewer/style.css` | Viewport overlay/empty-state styling. Native widget styling lives in `gui.py`. |
| `voxelizer/viewer/viewer.js` | Scene setup, loading, instancing, mode switching, camera controls, picking, and GPU disposal. |
| `voxelizer/viewer/vendor/three.core.js` | Third-party scene, math, geometry, and material foundations. |
| `voxelizer/viewer/vendor/three.module.js` | Third-party Three.js module including WebGL rendering. |
| `voxelizer/viewer/vendor/GLTFLoader.js` | Third-party GLTF/GLB scene loader for the original view. |
| `voxelizer/viewer/vendor/OrbitControls.js` | Third-party camera interaction. |
| `voxelizer/viewer/vendor/BufferGeometryUtils.js` | Third-party geometry utilities used by the loader. |
| `voxelizer/viewer/vendor/README.txt` | Version/source notes and the adjusted local utility import. |
| `voxelizer/viewer/vendor/THREE-LICENSE.txt` | Upstream license and attribution. |

### 19.3 Tools, configuration, examples, and generated files

| File or directory | Responsibility |
| --- | --- |
| `tools/filter_full_blocks.py` | Rebuild the 26.2 catalog and filtered/excluded inventories. |
| `tools/build_palette.py` | Average explicitly mapped PNG textures into reusable color records; simpler than the model-aware catalog builder. |
| `tools/smoke_gui.py` | Drive a real desktop load/convert/view sequence and optionally capture screenshots. |
| `benchmarks/large_mesh.py` | Synthetic large-input generator and performance measurement. |
| `benchmarks/results.json` | Historical engine/viewer benchmark records. |
| `benchmarks/color_matching.py` | Reproducible color-error comparison. |
| `benchmarks/color_matching.json` | Saved comparison results. |
| `tests/` | Fixtures and automated regressions described above. |
| `pyproject.toml` | Build metadata, dependencies, entry points, package data, and pytest configuration. |
| `requirements-lock.txt` | Exact tested environment versions. |
| `.gitignore` | Exclusions for virtual environments, caches, and generated package/build metadata. |
| `README.md` | Shorter project usage and implementation overview. |
| `explanation.md` | This detailed implementation/history document. |
| `meshes/` | Bundled kettle, crate, bell, chest, and skull sample models. |
| `output/` | Generated OBJ files, including earlier examples. |
| `schem/` | Generated Minecraft exports; files from earlier stages can still contain older palettes/version metadata. |
| `images/` | Original/voxel reference images and GUI screenshot. Screenshots reflect the stage at which they were captured. |
| `InventivetalentDev minecraft-assets_26.2/` | Supplied texture PNGs, animation metadata, and original inventory. |
| Corresponding asset ZIP | Original compressed texture collection. |
| `.venv/` | Installed project libraries and launchers. |
| `__pycache__/`, `.pytest_cache/`, `*.egg-info/` | Generated Python/Numba, test, and installation metadata. |

## 20. Current limitations and future work

The following distinctions are important when extending the project:

| Area | Implemented now | Remaining work or limit |
| --- | --- | --- |
| Geometry conversion | Static GLTF/GLB triangle scenes. | Bake animations/skins/morphs; no general compressed-geometry decoder. |
| Occupancy | Surface intersection. | Solid interior filling is not implemented. |
| CPU scaling | Memory maps, batches, compiled loops, disjoint worker writes. | No octree, sparse chunk store, distributed processing, or GPU voxelization. |
| Grid size | Dense RAM/disk array. | Storage grows with bounding volume and resolution cubed. |
| Source color | Closest-point UV sampling, factors, alpha, linear accumulation. | No area-integrated filtering or full material/lighting bake. |
| Catalog classification | Conservative rendered-cube proof. | Not an exhaustive collision-shape registry. |
| Minecraft matching | Exposed-face perceptual scoring and strict subsets. | One target color per cell; no independent source color target for each face, dithering, or contextual optimization. |
| Block states | Representative catalog states and explicit exported properties. | No GUI orientation editor or automatic search over every block state. |
| Biomes and animation | Fixed tint estimates and a representative animation frame. | No actual biome rendering or time-dependent texture matching. |
| Minecraft preview | Assigned per-face texture atlas rendering. | Transparency, animation, biome tinting, and layered details remain simplified. |
| Original preview | Full scene loading into Three.js. | Available browser/GPU memory limits large originals. |
| Voxel preview | Instanced cubes with a 200,000-cell cap. | Sampling may create gaps; no multiresolution renderer. |
| GUI controls | Separate voxelization/assignment steps, size editing, proportions, palettes, views, export type, camera controls. | Dithering and more detailed state/orientation editing remain future work. |
| Cancellation | Conversion batches and preview layers. | Export interruption is not implemented; close waits for completion. |
| Minecraft compatibility | 26.2 metadata and named states; separate legacy output. | No automatic cross-version data fixing; no in-game import verification performed. |

Useful next changes would be a sparse/chunked grid for very large empty domains, more accurate Minecraft material rendering, optional solid filling, and tested dithering. These are future directions, not features already delivered.

## 21. Practical workflows

### Install all development features

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gui,test]'
```

### Open the desktop window

```bash
python -m voxelizer.gui
```

Open a model, edit its length/breadth/height, then click **Voxelize mesh**. Choose the palette and click **Assign Minecraft blocks** to render the textured result. Choose **Schematic (.schem)** or **Litematica (.litematic)** before exporting. Resizing requires revoxelization; changing the palette requires reassignment.

### Create a current Minecraft schematic

```bash
python -m voxelizer meshes/mutant_skull.glb \
  -o schem/skull-26.2.schem -r 128
```

### Create a Litematica file with a restricted palette

```bash
python -m voxelizer meshes/kettle.glb \
  -o schem/kettle-26.2.litematic -r 128 \
  --blocks minecraft:white_wool minecraft:black_wool
```

### Export a merged colored voxel mesh

```bash
python -m voxelizer meshes/mutant_skull.glb \
  -o output/skull-greedy.obj -r 128 --greedy
```

### Process a larger grid with temporary disk storage

```bash
python -m voxelizer meshes/kettle.glb \
  -o schem/kettle-large.schem -r 512 \
  --storage disk --work-dir /tmp --workers 4 \
  --stats output/kettle-large-stats.json
```

### Rebuild the filtered block catalog

```bash
python tools/filter_full_blocks.py \
  'InventivetalentDev minecraft-assets_26.2' --overwrite
```

### Run verification and measurements

```bash
python -m pytest -q
python tools/smoke_gui.py meshes/kettle.glb --screenshots /tmp/voxelizer-screenshots
python benchmarks/large_mesh.py --triangles 1000000 --resolution 128 --workers 4
python benchmarks/color_matching.py
```

The smoke test requires an actual desktop graphics environment. Existing output files require `--overwrite` for CLI replacement.

## 22. Implementation references

These resources informed the implementation; local source files and tests describe the exact supported subset:

- [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html): accessor layouts, scene transforms, materials, texture coordinates, and wrapping.
- [Sponge schematic v2 specification](https://github.com/SpongePowered/Schematic-Specification/blob/master/versions/schematic-2.md): named palettes, metadata, and VarInt block order.
- [Three.js](https://threejs.org/): renderer and loader modules bundled with their MIT license.
- [Qt for Python](https://doc.qt.io/qtforpython-6/): desktop widgets, threading, WebEngine, and WebChannel.
- [ObjToSchematic](https://github.com/LucasDower/ObjToSchematic): inspiration and the historical palette retained for legacy output.
- [PrismarineJS minecraft-data](https://github.com/PrismarineJS/minecraft-data): reference data used when checking legacy mappings.
- [Sharma CIEDE2000 supplementary resources](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/): reference color-difference test pairs.
- [litemapy](https://github.com/SmylerMC/litemapy): independent reader used to validate Litematica serialization.
- The official Minecraft 26.2 client URL and SHA-1 recorded in [full_blocks_26_2.json](voxelizer/data/full_blocks_26_2.json): model/blockstate provenance and game DataVersion.
