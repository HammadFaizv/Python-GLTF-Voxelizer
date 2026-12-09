import math

import numpy as np
from numba import njit


@njit(cache=True)
def delta_e_2000(first, second):
    l1, a1, b1 = first
    l2, a2, b2 = second
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    mean_c = (c1+c2)/2
    power = mean_c**7
    g = 0.5 * (1-math.sqrt(power/(power+25.0**7)))
    a1, a2 = (1+g)*a1, (1+g)*a2
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    h1 = math.degrees(math.atan2(b1, a1)) % 360
    h2 = math.degrees(math.atan2(b2, a2)) % 360
    dl, dc = l2-l1, c2-c1
    dh = h2-h1
    if c1*c2 == 0:
        dh = 0.0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dh = 2*math.sqrt(c1*c2)*math.sin(math.radians(dh/2))
    mean_l, mean_c = (l1+l2)/2, (c1+c2)/2
    if c1*c2 == 0:
        mean_h = h1+h2
    elif abs(h1-h2) <= 180:
        mean_h = (h1+h2)/2
    elif h1+h2 < 360:
        mean_h = (h1+h2+360)/2
    else:
        mean_h = (h1+h2-360)/2
    t = (1-0.17*math.cos(math.radians(mean_h-30))
         +0.24*math.cos(math.radians(2*mean_h))
         +0.32*math.cos(math.radians(3*mean_h+6))
         -0.20*math.cos(math.radians(4*mean_h-63)))
    sl = 1+0.015*(mean_l-50)**2/math.sqrt(20+(mean_l-50)**2)
    sc, sh = 1+0.045*mean_c, 1+0.015*mean_c*t
    rotation = -2*math.sqrt(mean_c**7/(mean_c**7+25.0**7))*math.sin(math.radians(60*math.exp(-((mean_h-275)/25)**2)))
    dl, dc, dh = dl/sl, dc/sc, dh/sh
    return math.sqrt(max(0.0, dl*dl+dc*dc+dh*dh+rotation*dc*dh))


@njit(cache=True, nogil=True)
def rank_candidates(targets, candidates, face_lab, masks, variance, texture_weight):
    result = np.empty(len(targets), dtype=np.int32)
    for row in range(len(targets)):
        best, best_score = -1, np.inf
        mask = masks[row] if masks[row] else 63
        for index in candidates[row]:
            score, count = 0.0, 0
            for face in range(6):
                if mask & (1 << face):
                    score += delta_e_2000(targets[row], face_lab[index, face])
                    count += 1
            score = score/count + texture_weight*variance[index]*100
            if score < best_score or (score == best_score and index < best):
                best, best_score = index, score
        result[row] = best+1
    return result


def exposure_masks(grid, z, y, x):
    x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    result = np.zeros(x.shape, dtype=np.uint8)
    width, height, depth = grid.shape
    for face, (dx, dy, dz) in enumerate(((0, -1, 0), (0, 1, 0), (0, 0, -1),
                                         (0, 0, 1), (-1, 0, 0), (1, 0, 0))):
        nx, ny, nz = x+dx, y+dy, z+dz
        valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height) & (nz >= 0) & (nz < depth)
        exposed = ~valid
        if np.any(valid):
            exposed[valid] = grid.values[nz, ny[valid], nx[valid], 3] == 0
        result |= exposed.astype(np.uint8) << face
    return result
