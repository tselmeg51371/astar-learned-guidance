"""Grid maps, search algorithms and ground-truth computation for the A* / TransPath experiments.

Conventions (match TransPath code): grid[y, x] == 1 -> obstacle, 8-connected,
straight move cost 1, diagonal sqrt(2), corner cutting allowed.
"""
import heapq, math, time
import numpy as np

SQRT2 = math.sqrt(2.0)
MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
         (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]
N = 64

# ---------------------------------------------------------------- heuristics
def octile_map(goal, n=N):
    ys, xs = np.mgrid[0:n, 0:n]
    dx, dy = np.abs(xs - goal[1]), np.abs(ys - goal[0])
    return np.maximum(dx, dy) + (SQRT2 - 1) * np.minimum(dx, dy)

def manhattan_map(goal, n=N):
    ys, xs = np.mgrid[0:n, 0:n]
    return (np.abs(xs - goal[1]) + np.abs(ys - goal[0])).astype(float)

def euclid_map(goal, n=N):
    ys, xs = np.mgrid[0:n, 0:n]
    return np.sqrt((xs - goal[1]) ** 2 + (ys - goal[0]) ** 2)

# ---------------------------------------------------------------- exact cost-to-go
def dijkstra_all(grid, src):
    """Exact distances from src to every cell (inf if unreachable)."""
    n = grid.shape[0]
    d = np.full(grid.shape, np.inf)
    d[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        dv, (y, x) = heapq.heappop(pq)
        if dv > d[y, x]:
            continue
        for dy, dx, c in MOVES:
            ny, nx = y + dy, x + dx
            if 0 <= ny < n and 0 <= nx < n and not grid[ny, nx]:
                nd = dv + c
                if nd < d[ny, nx] - 1e-12:
                    d[ny, nx] = nd
                    heapq.heappush(pq, (nd, (ny, nx)))
    return d

def ground_truth(grid, start, goal):
    """h* map, correction factor map and focal (path-probability) map."""
    hstar = dijkstra_all(grid, goal)
    gstar = dijkstra_all(grid, start)
    c_opt = hstar[start]
    h = octile_map(goal, grid.shape[0])
    cf = np.zeros_like(h)
    ok = np.isfinite(hstar) & (hstar > 0)
    cf[ok] = h[ok] / hstar[ok]
    cf[goal] = 1.0
    tot = gstar + hstar
    focal = np.zeros_like(h)
    okf = np.isfinite(tot) & (tot > 0)
    focal[okf] = (c_opt / tot[okf]) ** 8   # 1 on optimal paths; power 8 matches TransPath GT (r=0.995)
    return hstar, cf, focal, c_opt

# ---------------------------------------------------------------- generic best-first search
def best_first(grid, start, goal, hmap, w=1.0, focal_w=None, secondary=None):
    """A*/WA* (focal_w None) or Focal Search (focal_w >= 1, secondary map: higher = better).

    f(n) = g(n) + w * hmap(n). Returns dict(cost, expanded, time, closed_mask).
    Focal Search: FOCAL = {n in OPEN : f(n) <= focal_w * f_min}, pick max secondary,
    ties broken by smaller f. Uses lazy deletion; f_min recomputed from OPEN heap.
    """
    t0 = time.perf_counter()
    n = grid.shape[0]
    g = {start: 0.0}
    closed = np.zeros(grid.shape, bool)
    expanded = 0
    if focal_w is None:
        open_heap = [(w * hmap[start], 0.0, start)]
        while open_heap:
            f, gn, s = heapq.heappop(open_heap)
            if closed[s] or gn > g[s] + 1e-12:
                continue
            if s == goal:
                return dict(cost=gn, expanded=expanded, time=time.perf_counter() - t0, closed=closed)
            closed[s] = True
            expanded += 1
            y, x = s
            for dy, dx, c in MOVES:
                ny, nx = y + dy, x + dx
                if 0 <= ny < n and 0 <= nx < n and not grid[ny, nx]:
                    m = (ny, nx)
                    gm = gn + c
                    if gm < g.get(m, math.inf) - 1e-12:
                        g[m] = gm
                        if closed[m]:
                            closed[m] = False          # re-open (inconsistent h)
                        heapq.heappush(open_heap, (gm + w * hmap[m], gm, m))
        return dict(cost=math.inf, expanded=expanded, time=time.perf_counter() - t0, closed=closed)

    # ---- Focal search (re-expansions allowed, OPEN kept as dict for exact FOCAL)
    openset = {start: hmap[start]}           # node -> f
    open_heap = [(hmap[start], start)]       # for f_min
    while openset:
        while open_heap and (open_heap[0][1] not in openset or openset[open_heap[0][1]] != open_heap[0][0]):
            heapq.heappop(open_heap)
        fmin = open_heap[0][0]
        bound = focal_w * fmin + 1e-9
        best, bkey = None, None
        for s, f in openset.items():
            if f <= bound:
                key = (-secondary[s], f)
                if bkey is None or key < bkey:
                    best, bkey = s, key
        s = best
        del openset[s]
        gn = g[s]
        if s == goal:
            return dict(cost=gn, expanded=expanded, time=time.perf_counter() - t0, closed=closed)
        closed[s] = True
        expanded += 1
        y, x = s
        for dy, dx, c in MOVES:
            ny, nx = y + dy, x + dx
            if 0 <= ny < n and 0 <= nx < n and not grid[ny, nx]:
                m = (ny, nx)
                gm = gn + c
                if gm < g.get(m, math.inf) - 1e-12:
                    g[m] = gm
                    fm = gm + hmap[m]
                    openset[m] = fm
                    heapq.heappush(open_heap, (fm, m))
    return dict(cost=math.inf, expanded=expanded, time=time.perf_counter() - t0, closed=closed)

# ---------------------------------------------------------------- map generators (64x64)
def gen_forest(rng, density):
    g = np.zeros((N, N), np.uint8)
    target = density * N * N
    while g.sum() < target:
        h, w = rng.integers(1, 5, size=2)
        y, x = rng.integers(0, N - h), rng.integers(0, N - w)
        g[y:y + h, x:x + w] = 1
    return g

def gen_rooms(rng, room=12, door=3):
    g = np.zeros((N, N), np.uint8)
    for k in range(room, N, room):
        g[k, :] = 1
        g[:, k] = 1
    for k in range(room, N, room):           # doors in walls
        for a in range(0, N, room):
            if rng.random() < 0.8:
                p = a + rng.integers(1, room - door)
                g[k, p:p + door] = 0
            if rng.random() < 0.8:
                p = a + rng.integers(1, room - door)
                g[p:p + door, k] = 0
    return g

def gen_maze(rng, cell=4):
    m = N // cell
    g = np.ones((N, N), np.uint8)
    seen = np.zeros((m, m), bool)
    stack = [(0, 0)]
    seen[0, 0] = True
    def carve(cy, cx):
        g[cy * cell + 1:cy * cell + cell, cx * cell + 1:cx * cell + cell] = 0
    carve(0, 0)
    while stack:
        cy, cx = stack[-1]
        nb = [(cy + dy, cx + dx, dy, dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= cy + dy < m and 0 <= cx + dx < m and not seen[cy + dy, cx + dx]]
        if not nb:
            stack.pop(); continue
        ny, nx, dy, dx = nb[rng.integers(len(nb))]
        seen[ny, nx] = True
        carve(ny, nx)
        # open wall between cells
        if dy:
            yy = max(cy, ny) * cell
            g[yy, cx * cell + 1:cx * cell + cell] = 0
        else:
            xx = max(cx, nx) * cell
            g[cy * cell + 1:cy * cell + cell, xx] = 0
        stack.append((ny, nx))
    # a few loops so the maze is not a tree
    for _ in range(12):
        y, x = rng.integers(1, N - 1, size=2)
        g[y, x] = 0
    return g

def gen_bugtrap(rng, k=None):
    g = gen_forest(rng, 0.05)
    k = k or rng.integers(3, 6)
    for _ in range(k):
        s = rng.integers(10, 20)
        y, x = rng.integers(2, N - s - 2, size=2)
        g[y:y + s + 1, x:x + s + 1] = 0
        sides = [(slice(y, y + 1), slice(x, x + s + 1)), (slice(y + s, y + s + 1), slice(x, x + s + 1)),
                 (slice(y, y + s + 1), slice(x, x + 1)), (slice(y, y + s + 1), slice(x + s, x + s + 1))]
        open_side = rng.integers(4)          # U-shaped trap: one side left open
        for i, (sy, sx) in enumerate(sides):
            if i != open_side:
                g[sy, sx] = 1
    return g

GENERATORS = {
    'forest': lambda r: gen_forest(r, r.uniform(0.15, 0.35)),
    'rooms': lambda r: gen_rooms(r),
    'maze': lambda r: gen_maze(r),
    'bugtrap': lambda r: gen_bugtrap(r),
}

def sample_task(rng, grid, min_hard=1.05, min_dist=20, tries=200):
    """Pick start/goal in the same component with C*/octile >= min_hard."""
    free = np.argwhere(grid == 0)
    for _ in range(tries):
        s = tuple(free[rng.integers(len(free))]); t = tuple(free[rng.integers(len(free))])
        oc = octile_map(t)[s]
        if oc < min_dist:
            continue
        d = dijkstra_all(grid, t)
        if not np.isfinite(d[s]):
            continue
        if d[s] / oc >= min_hard:
            return s, t
    return None
