import numpy as np
import pytest

from voxelizer.grid import VoxelGrid
from voxelizer.kernel import closest_barycentric, rasterize, sample_texture
from voxelizer.loader import GLBReader
from voxelizer.pipeline import voxelize
from voxelizer.preprocess import GridTransform, resize_model


def clip_triangle(triangle, lower, upper):
    polygon = list(triangle)
    for axis in range(3):
        for boundary, sign in ((lower[axis], 1), (upper[axis], -1)):
            output = []
            if not polygon:
                return False
            previous = polygon[-1]
            previous_inside = sign * (previous[axis]-boundary) >= -1e-10
            for current in polygon:
                inside = sign * (current[axis]-boundary) >= -1e-10
                if inside != previous_inside:
                    ratio = (boundary-previous[axis]) / (current[axis]-previous[axis])
                    output.append(previous + ratio*(current-previous))
                if inside:
                    output.append(current)
                previous, previous_inside = current, inside
            polygon = output
    return bool(polygon)


def run_kernel(positions, shape=(4, 4, 4), colors=None, image=None, textured=False, alpha_mode=0, uv=None):
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3, 3)
    uv = np.zeros((len(positions), 3, 2)) if uv is None else uv
    colors = np.ones((len(positions), 3, 4)) if colors is None else colors
    image = np.full((1, 1, 4), 255, dtype=np.uint8) if image is None else image
    grid = np.zeros((*reversed(shape), 4), dtype=np.float32)
    stats = rasterize(positions, uv, colors, image, textured, np.ones(4), 10497, 10497,
                      alpha_mode, 0.5, 0.5, grid, 0, shape[2])
    return grid, stats


def test_rasterization_matches_independent_polygon_clipping():
    random = np.random.default_rng(8)
    triangles = random.uniform(-1, 5, (60, 3, 3))
    boundary = np.array([[[2, 0, 0], [2, 4, 0], [2, 0, 4]],
                         [[0, 0, 0], [4, 0, 0], [0, 4, 0]],
                         [[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1]]])
    for triangle in np.concatenate([triangles, boundary]):
        grid, _ = run_kernel(triangle)
        for z in range(4):
            for y in range(4):
                for x in range(4):
                    expected = clip_triangle(triangle, np.array([x, y, z]), np.array([x+1, y+1, z+1]))
                    assert bool(grid[z, y, x, 3]) == expected, (triangle, x, y, z)


def test_closest_point_and_degenerate():
    triangle = np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]])
    np.testing.assert_allclose(closest_barycentric(np.array([0.5, 0.5, 1.]), triangle), [0.5, 0.25, 0.25])
    np.testing.assert_allclose(closest_barycentric(np.array([3., 0, 0]), triangle), [0, 1, 0])
    values, stats = run_kernel(np.zeros((3, 3)))
    assert not values.any()
    assert stats == (0, 1)


def test_texture_wrapping_and_linear_filtering():
    image = np.array([[[255, 0, 0, 255], [0, 0, 255, 255]]], dtype=np.uint8)
    np.testing.assert_allclose(sample_texture(image, np.array([0.5, 0.5]), 33071, 33071), [0.5, 0, 0.5, 1])
    np.testing.assert_allclose(sample_texture(image, np.array([1., 1.]), 33071, 33071), [0, 0, 1, 1])
    np.testing.assert_allclose(sample_texture(image, np.array([1.25, -2.]), 10497, 10497), [1, 0, 0, 1])
    np.testing.assert_allclose(sample_texture(image, np.array([1.25, 0.5]), 33648, 33648), [0, 0, 1, 1])


def test_color_interpolation_and_alpha():
    triangle = np.array([[0., 0, 0.5], [4, 0, 0.5], [0, 4, 0.5]])
    colors = np.array([[[1., 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]])
    values, _ = run_kernel(triangle, colors=colors)
    a = values[0, 0, 0, :3] / values[0, 0, 0, 3]
    b = values[0, 0, 2, :3] / values[0, 0, 2, 3]
    assert a[0] > b[0]
    colors[..., 3] = 0
    assert not run_kernel(triangle, colors=colors, alpha_mode=1)[0].any()
    assert run_kernel(triangle, colors=colors, alpha_mode=0)[0].any()


def test_flat_translated_grid_and_input_unchanged():
    triangle = np.array([[[10., 10, 7], [12, 10, 7], [10, 11, 7]]])
    original = triangle.copy()
    result = resize_model(triangle, [8, 8, 8])
    np.testing.assert_array_equal(triangle, original)
    np.testing.assert_allclose(result.min(axis=(0, 1)), 0)
    transform = GridTransform.from_bounds([10, 10, 7], [12, 11, 7], [8])
    assert transform.shape == (8, 4, 1)
    with pytest.raises(ValueError):
        GridTransform.from_bounds([0, 0, 0], [0, 0, 0], [8])


def test_disk_storage_parallel_determinism_and_cleanup(tetrahedron_glb, tmp_path):
    with GLBReader(tetrahedron_glb) as reader:
        transform = GridTransform.from_bounds(*reader.bounds(), [12])
        with VoxelGrid(transform.shape) as memory:
            voxelize(reader, memory, transform, batch_size=1, workers=1)
            expected = memory.values.copy()
        with VoxelGrid(transform.shape, storage='disk', work_dir=tmp_path) as disk:
            directory = disk.directory
            voxelize(reader, disk, transform, batch_size=1, workers=4)
            np.testing.assert_array_equal(expected, disk.values)
            assert disk.count() > 0
        assert not directory.exists()


def test_texture_detail_is_sampled_per_voxel():
    triangle = np.array([[0., 0, 0.5], [4, 0, 0.5], [0, 4, 0.5]])
    image = np.array([[[255, 0, 0, 255], [0, 0, 255, 255]],
                      [[0, 255, 0, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    uv = np.array([[[0., 0], [1, 0], [0, 1]]])
    values, _ = run_kernel(triangle, image=image, textured=True, uv=uv)
    left = values[0, 0, 0, :3] / values[0, 0, 0, 3]
    right = values[0, 0, 2, :3] / values[0, 0, 2, 3]
    assert left[0] > right[0]
    assert right[2] > left[2]


def test_color_accumulation_is_independent_of_triangle_order():
    triangle = np.array([[0., 0, 0.5], [4, 0, 0.5], [0, 4, 0.5]])
    positions = np.stack([triangle, triangle])
    colors = np.array([[[1., 0, 0, 1]]*3, [[0., 0, 1, 1]]*3])
    first, _ = run_kernel(positions, colors=colors)
    second, _ = run_kernel(positions[::-1].copy(), colors=colors[::-1].copy())
    np.testing.assert_allclose(first, second)
