import math

import numpy as np
from numba import njit


@njit(cache=True)
def srgb_to_linear(value):
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


@njit(cache=True)
def linear_to_srgb(value):
    value = min(1.0, max(0.0, value))
    return value * 12.92 if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


@njit(cache=True)
def separating_axes(triangle):
    edges = np.empty((3, 3))
    edges[0] = triangle[1] - triangle[0]
    edges[1] = triangle[2] - triangle[1]
    edges[2] = triangle[0] - triangle[2]
    axes = np.zeros((13, 3))
    axes[0, 0] = axes[1, 1] = axes[2, 2] = 1
    axes[3] = np.cross(edges[0], edges[1])
    for edge in range(3):
        for axis in range(3):
            basis = np.zeros(3)
            basis[axis] = 1
            axes[4 + edge * 3 + axis] = np.cross(edges[edge], basis)
    ranges = np.empty((13, 2))
    for i in range(13):
        projections = triangle @ axes[i]
        radius = 0.5 * np.abs(axes[i]).sum()
        tolerance = 1e-9 * (1 + radius)
        ranges[i, 0] = projections.min() - radius - tolerance
        ranges[i, 1] = projections.max() + radius + tolerance
    return axes, ranges


@njit(cache=True)
def overlaps(center, axes, ranges):
    for axis in range(13):
        projection = np.dot(center, axes[axis])
        if projection < ranges[axis, 0] or projection > ranges[axis, 1]:
            return False
    return True


@njit(cache=True)
def closest_barycentric(point, triangle):
    a, b, c = triangle[0], triangle[1], triangle[2]
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return np.array([1.0, 0.0, 0.0])
    bp = point - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return np.array([0.0, 1.0, 0.0])
    vc = d1*d4 - d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return np.array([1-v, v, 0.0])
    cp = point - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return np.array([0.0, 0.0, 1.0])
    vb = d5*d2 - d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return np.array([1-w, 0.0, w])
    va = d3*d6 - d5*d4
    if va <= 0 and d4-d3 >= 0 and d5-d6 >= 0:
        w = (d4-d3) / ((d4-d3) + (d5-d6))
        return np.array([0.0, 1-w, w])
    denominator = 1 / (va + vb + vc)
    v, w = vb * denominator, vc * denominator
    return np.array([1-v-w, v, w])


@njit(cache=True)
def wrap_index(index, size, mode):
    if mode == 33071:
        return min(size - 1, max(0, index))
    if mode == 33648:
        index %= 2 * size
        return index if index < size else 2 * size - 1 - index
    return index % size


@njit(cache=True)
def sample_texture(image, uv, wrap_s, wrap_t):
    height, width = image.shape[:2]
    px, py = uv[0] * width - 0.5, uv[1] * height - 0.5
    x, y = math.floor(px), math.floor(py)
    fx, fy = px-x, py-y
    result = np.zeros(4)
    for dy in range(2):
        for dx in range(2):
            weight = (fx if dx else 1-fx) * (fy if dy else 1-fy)
            pixel = image[wrap_index(y+dy, height, wrap_t), wrap_index(x+dx, width, wrap_s)]
            for channel in range(3):
                result[channel] += weight * srgb_to_linear(pixel[channel] / 255)
            result[3] += weight * pixel[3] / 255
    return result


@njit(cache=True, nogil=True)
def rasterize(positions, uvs, colors, image, textured, factor, wrap_s, wrap_t,
              alpha_mode, alpha_cutoff, blend_cutoff, grid, z_start, z_end):
    shape = np.array([grid.shape[2], grid.shape[1], grid.shape[0]])
    touched, skipped = 0, 0
    for index in range(len(positions)):
        triangle = positions[index]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if np.dot(normal, normal) <= 1e-24:
            skipped += 1
            continue
        lower = np.empty(3, dtype=np.int64)
        upper = np.empty(3, dtype=np.int64)
        for axis in range(3):
            lower[axis] = max(0, math.ceil(triangle[:, axis].min() - 1 - 1e-9))
            upper[axis] = min(shape[axis]-1, math.floor(triangle[:, axis].max() + 1e-9))
        lower[2] = max(lower[2], z_start)
        upper[2] = min(upper[2], z_end-1)
        if np.any(lower > upper):
            continue
        dominant = np.argmax(np.abs(normal))
        u, v = (dominant+1) % 3, (dominant+2) % 3
        axes, ranges = separating_axes(triangle)
        plane = np.dot(normal, triangle[0])
        center = np.empty(3)
        for first in range(lower[u], upper[u]+1):
            center[u] = first + 0.5
            for second in range(lower[v], upper[v]+1):
                center[v] = second + 0.5
                surface = (plane-normal[u]*center[u]-normal[v]*center[v]) / normal[dominant]
                base = math.floor(surface - 0.5)
                for third in range(max(lower[dominant], base-2), min(upper[dominant], base+2)+1):
                    center[dominant] = third + 0.5
                    if not overlaps(center, axes, ranges):
                        continue
                    barycentric = closest_barycentric(center, triangle)
                    uv = barycentric @ uvs[index]
                    color = barycentric @ colors[index]
                    if textured:
                        color *= sample_texture(image, uv, wrap_s, wrap_t)
                    color *= factor
                    alpha = 1.0 if alpha_mode == 0 else color[3]
                    cutoff = alpha_cutoff if alpha_mode == 1 else blend_cutoff
                    if alpha_mode != 0 and (alpha < cutoff or alpha <= 0):
                        continue
                    closest = barycentric @ triangle
                    delta = center - closest
                    weight = alpha / (0.01 + np.dot(delta, delta))
                    x, y, z = int(center[0]), int(center[1]), int(center[2])
                    for channel in range(3):
                        grid[z, y, x, channel] += color[channel] * weight
                    grid[z, y, x, 3] += weight
                    touched += 1
    return touched, skipped


@njit(cache=True)
def encode_varints(values):
    output = np.empty(len(values) * 5, dtype=np.uint8)
    size = 0
    for value in values:
        number = int(value)
        while number >= 128:
            output[size] = (number & 127) | 128
            size += 1
            number >>= 7
        output[size] = number
        size += 1
    return output[:size]


@njit(cache=True)
def merge_rectangles(mask):
    height, width = mask.shape
    rectangles = np.empty((height * width, 5), dtype=np.int64)
    count = 0
    for v in range(height):
        for u in range(width):
            color = mask[v, u]
            if color == 0:
                continue
            end_u = u + 1
            while end_u < width and mask[v, end_u] == color:
                end_u += 1
            end_v = v + 1
            while end_v < height and np.all(mask[end_v, u:end_u] == color):
                end_v += 1
            mask[v:end_v, u:end_u] = 0
            rectangles[count] = (u, v, end_u-u, end_v-v, color)
            count += 1
    return rectangles[:count]


@njit(cache=True)
def pack_block_states(values, bits, carry, used):
    words = np.empty((len(values)*bits+63)//64+1, dtype=np.uint64)
    count = 0
    for value in values:
        number = np.uint64(value)
        carry |= number << np.uint64(used)
        free = 64-used
        if bits >= free:
            words[count] = carry
            count += 1
            used = bits-free
            carry = number >> np.uint64(free) if used else np.uint64(0)
        else:
            used += bits
    return words[:count], carry, used
