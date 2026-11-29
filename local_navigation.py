"""Single-frame camera-relative planning. Distances in metres, grid indexed [z, x]."""
from collections import deque
import cv2
import numpy as np

CELL = .05
SIZE = 80


def observe(depth, projection, plane):
    grid = np.full((SIZE, SIZE), -1, np.int8)
    elevated = np.zeros(depth.shape, bool)
    if plane is None or -plane[0][1] < .7 or not .05 < plane[1] < .6:
        return grid, elevated
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth < SIZE * CELL))
    z = depth[v, u]
    x = (u - projection[0, 2]) * z / projection[0, 0]
    y = (v - projection[1, 2]) * z / projection[1, 1]
    normal, offset = plane
    height = x * normal[0] + y * normal[1] + z * normal[2] + offset
    col = np.floor(x / CELL + SIZE / 2).astype(int)
    row = np.floor(z / CELL).astype(int)
    inside = (col >= 0) & (col < SIZE) & (row < SIZE)
    floor = inside & (abs(height) < .03)
    obstacle = inside & (height >= .03)
    grid[row[floor], col[floor]] = 0
    grid[row[obstacle], col[obstacle]] = 100
    elevated[v[obstacle], u[obstacle]] = True
    return grid, elevated


def locate(box, depth, elevated, projection):
    # Detector uses the 640x360 rectified eye, depth uses the same view at half scale.
    x1, y1, x2, y2 = np.asarray(box[:4], int) // 2
    margin = (x2 - x1) // 4
    left = x1 + margin
    v, u = np.nonzero(elevated[y1:y2, left:x2-margin])
    if len(u) < 12:
        return None
    u += left
    z = depth[v + y1, u]
    bins = (z / .1).astype(int)
    peak = np.bincount(bins).argmax()
    cluster = abs(bins - peak) <= 1
    if cluster.sum() < max(12, len(z) * .5):
        return None
    x = (u[cluster] - projection[0, 2]) * z[cluster] / projection[0, 0]
    return [float(np.median(x)), float(np.median(z[cluster]))]


def approach(grid, target, radius, standoff):
    """Four-connected shortest path over observed floor. No motion commands."""
    cells = int(np.ceil(radius / CELL))
    dy, dx = np.ogrid[-cells:cells+1, -cells:cells+1]
    kernel = (dx*dx + dy*dy <= cells*cells).astype(np.uint8)
    free = cv2.erode((grid == 0).astype(np.uint8), kernel,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # The local camera sees only forward. Require an observed entry patch and
    # report the actual start; the blind zone needs separate chassis sensing.
    start = (cells, SIZE // 2)
    if not free[start]:
        return {'status': 'entry_unobserved'}
    queue = deque([start])
    parent = {start: None}
    while queue:
        r, c = queue.popleft()
        x, z = (c + .5 - SIZE/2)*CELL, (r + .5)*CELL
        if standoff <= np.hypot(x-target[0], z-target[1]) <= standoff + CELL:
            path = []
            node = (r, c)
            while node is not None:
                nr, nc = node
                path.append([(nc + .5 - SIZE/2)*CELL, (nr + .5)*CELL])
                node = parent[node]
            return {'status': 'observed_path', 'path_xz_m': path[::-1]}
        for node in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            nr, nc = node
            if 0 <= nr < SIZE and 0 <= nc < SIZE and free[node] and node not in parent:
                parent[node] = (r,c)
                queue.append(node)
    return {'status': 'unreachable'}
