#!/usr/bin/env python3
"""
Beat the Slime Mould - Deterministic railway optimizer (v3).

Design:
1. 2-edge-connected backbone (cut_off_share == 0.0000 on all peaks):
   - Builds multiple valid 2-edge-connected candidates meeting TARGET_DETOUR:
     (a) Population-aware Delaunay triangulation pruned by length-saved per
         detour-increase ratio, followed by validated 1-for-1 edge swaps.
     (b) Planarized Delaunay + PCA orthogonal cross + 2-opt TSP pruned with
         exact peak-bridge checking and Weiszfeld Steiner-node smoothing.
     (c) Fallback 2-opt TSP + shortcut chords + reverse-delete.
   - Selects the shortest valid candidate (all peaks 2-edge-connected, exact
     mean pairwise detour <= TARGET_DETOUR).
2. Population-coverage feeder stage (peak-free spurs keep cut_off_share == 0):
   - Computes a city-adaptive coverage target from the share of people living
     in cells with >= 1000 people/km^2, clamped to [0.66, 0.795].
   - First applies gentle rubber-band bows on backbone edges toward dense
     uncovered cells when detour stays <= TARGET_DETOUR.
   - Then grows edge-branched feeder spurs with perpendicular offsets
     (0, +0.72, -0.72 km) stopping 0.96 km short of target centers to maximize
     new population covered per km of track.
   - Final pass post-prunes redundant trailing leaf spurs while preserving
     target_near + safety margin.
"""
import json
import math
import sys
import numpy as np
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, QhullError, cKDTree

COVER_R = 1.0
STOP_R = 0.96
TARGET_DETOUR = 1.345
POP_EDGE_BONUS_KM = 60.0
MIN_NEAR = 0.66
MAX_NEAR = 0.795
MAX_SPUR_STEP_KM = 5.0
MAX_NODES = 60000


def dist_matrix(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    return np.hypot(diff[:, :, 0], diff[:, :, 1])


def seg_dist_sq(px: np.ndarray, py: np.ndarray,
                x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / l2, 0.0, 1.0)
    return (px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2


def seg_pop(ax: float, ay: float, bx: float, by: float,
            px: np.ndarray, py: np.ndarray, pw: np.ndarray,
            ptree: cKDTree, covered: np.ndarray | None = None):
    L = math.hypot(bx - ax, by - ay)
    ids = ptree.query_ball_point([(ax + bx) * 0.5, (ay + by) * 0.5],
                                 L * 0.5 + COVER_R + 0.03)
    if not ids:
        return 0.0, np.empty(0, dtype=int)
    ia = np.asarray(ids, dtype=int)
    if covered is not None:
        ia = ia[~covered[ia]]
        if len(ia) == 0:
            return 0.0, ia
    d2 = seg_dist_sq(px[ia], py[ia], ax, ay, bx, by)
    hit = ia[d2 <= COVER_R * COVER_R]
    return float(pw[hit].sum()), hit


def bridges_and_comps(n: int, edges: set[tuple[int, int]]):
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)
    disc = [-1] * n
    low = [0] * n
    timer = 0
    br = set()
    for start in range(n):
        if disc[start] != -1:
            continue
        disc[start] = low[start] = timer
        timer += 1
        stack = [(start, -1, 0)]
        while stack:
            u, p, idx = stack[-1]
            if idx < len(g[u]):
                v = g[u][idx]
                stack[-1] = (u, p, idx + 1)
                if v == p:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, u, 0))
                elif disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        br.add((min(u, p), max(u, p)))
    comp = [-1] * n
    cid = 0
    for i in range(n):
        if comp[i] == -1:
            comp[i] = cid
            st = [i]
            while st:
                x = st.pop()
                for y in g[x]:
                    e = (x, y) if x < y else (y, x)
                    if e not in br and comp[y] == -1:
                        comp[y] = cid
                        st.append(y)
            cid += 1
    return br, comp, cid


def is_peak_2ec(n: int, edges: set[tuple[int, int]], n_peaks: int) -> bool:
    if n_peaks <= 1:
        return True
    if not edges:
        return False
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)
    for p in range(n_peaks):
        if len(g[p]) < 2:
            return False
    # Check all peaks are in the same connected component
    seen = {0}
    st = [0]
    while st:
        u = st.pop()
        for v in g[u]:
            if v not in seen:
                seen.add(v)
                st.append(v)
    if any(p not in seen for p in range(n_peaks)):
        return False
    # Check no bridge separates any two peaks
    br, comp, cid = bridges_and_comps(n, edges)
    if not br:
        return True
    bt = [[] for _ in range(cid)]
    for u, v in br:
        cu, cv = comp[u], comp[v]
        bt[cu].append(cv)
        bt[cv].append(cu)
    held = [0] * cid
    for p in range(n_peaks):
        held[comp[p]] += 1
    root = comp[0]
    total_held = n_peaks
    order = []
    par = {root: -1}
    st = [root]
    vis = {root}
    while st:
        u = st.pop()
        order.append(u)
        for v in bt[u]:
            if v not in vis:
                vis.add(v)
                par[v] = u
                st.append(v)
    below = {u: held[u] for u in order}
    for u in reversed(order):
        pu = par[u]
        if pu != -1:
            below[pu] += below[u]
            if 0 < below[u] < total_held:
                return False
    return True


def is_connected_all(n: int, edges: set[tuple[int, int]]) -> bool:
    if n <= 1:
        return True
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)
    seen = {0}
    st = [0]
    while st:
        u = st.pop()
        for v in g[u]:
            if v not in seen:
                seen.add(v)
                st.append(v)
    return len(seen) == n


def total_edge_len(nodes: list[list[float]], edges: set[tuple[int, int]]) -> float:
    return sum(math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1]) for u, v in edges)


def peak_detour_val(nodes: list[list[float]], edges: set[tuple[int, int]],
                    n_peaks: int, inv_D: np.ndarray, iu) -> float:
    n = len(nodes)
    adj = np.zeros((n, n), dtype=float)
    for u, v in edges:
        L = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        adj[u, v] = adj[v, u] = L
    dist = dijkstra(adj, directed=False, indices=list(range(n_peaks)))
    dp = dist[:, :n_peaks]
    if not np.isfinite(dp).all():
        return float("inf")
    return float(np.mean(dp[iu] * inv_D))


def tsp_2opt(D: np.ndarray) -> list[int]:
    n = len(D)
    if n <= 3:
        return list(range(n))
    best_tour = None
    best_len = float("inf")
    for start in range(n):
        unvis = [True] * n
        tour = [start]
        unvis[start] = False
        cur = start
        for _ in range(n - 1):
            row = D[cur]
            nxt = -1
            nd = float("inf")
            for j in range(n):
                if unvis[j] and row[j] < nd:
                    nd = row[j]
                    nxt = j
            tour.append(nxt)
            unvis[nxt] = False
            cur = nxt
        L = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < best_len:
            best_len = L
            best_tour = tour
    tour = best_tour
    for _ in range(200):
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            dab = D[a, b]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = tour[j], tour[(j + 1) % n]
                if (dab + D[c, d]) - (D[a, c] + D[b, d]) > 1e-9:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    b = tour[i + 1]
                    dab = D[a, b]
                    improved = True
        if not improved:
            break
    return tour


def seg_intersect(p1, p2, p3, p4):
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3; x4, y4 = p4
    if max(x1, x2) <= min(x3, x4) + 1e-9 or max(x3, x4) <= min(x1, x2) + 1e-9:
        return None
    if max(y1, y2) <= min(y3, y4) + 1e-9 or max(y3, y4) <= min(y1, y2) + 1e-9:
        return None
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-11:
        return None
    t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
    u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
    if 1e-4 < t < 1.0 - 1e-4 and 1e-4 < u < 1.0 - 1e-4:
        return x1 + t * dx1, y1 + t * dy1
    return None


def planarize(nodes: list[list[float]], edges: set[tuple[int, int]], max_splits: int = 200):
    nodes = [list(p) for p in nodes]
    edges = set((min(u, v), max(u, v)) for u, v in edges if u != v)
    for _ in range(max_splits):
        elist = sorted(edges)
        found = None
        for i in range(len(elist)):
            a, b = elist[i]
            pa, pb = nodes[a], nodes[b]
            for j in range(i + 1, len(elist)):
                c, d = elist[j]
                if a == c or a == d or b == c or b == d:
                    continue
                res = seg_intersect(pa, pb, nodes[c], nodes[d])
                if res is not None:
                    found = ((a, b), (c, d), res[0], res[1])
                    break
            if found:
                break
        if not found:
            break
        (a, b), (c, d), ix, iy = found
        nid = -1
        for k, p in enumerate(nodes):
            if math.hypot(p[0] - ix, p[1] - iy) < 0.02:
                nid = k
                break
        if nid == -1:
            nid = len(nodes)
            nodes.append([max(-30.0, min(30.0, ix)), max(-30.0, min(30.0, iy))])
        edges.discard((a, b))
        edges.discard((c, d))
        for u in (a, b, c, d):
            if u != nid:
                edges.add((min(u, nid), max(u, nid)))
    return nodes, edges


def compact_graph(nodes: list[list[float]], edges: set[tuple[int, int]], n_peaks: int):
    for _ in range(len(nodes)):
        deg = [0] * len(nodes)
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        rm = {i for i in range(n_peaks, len(nodes)) if deg[i] <= 1}
        if not rm:
            break
        edges = {(u, v) for u, v in edges if u not in rm and v not in rm}
    used = sorted(set(range(n_peaks)) | {u for e in edges for u in e})
    remap = {old: new for new, old in enumerate(used)}
    new_nodes = [nodes[i] for i in used]
    new_edges = {(min(remap[u], remap[v]), max(remap[u], remap[v])) for u, v in edges if u != v}
    return new_nodes, new_edges


def prune_ratio_backbone(nodes: list[list[float]], edges: set[tuple[int, int]],
                         n_peaks: int, target_detour: float,
                         D_peak: np.ndarray, inv_D: np.ndarray, iu,
                         eff_L: dict[tuple[int, int], float] | None = None,
                         do_swaps: bool = False):
    nodes = [list(p) for p in nodes]
    edges = set((min(u, v), max(u, v)) for u, v in edges if u != v)
    num_pairs = len(iu[0])

    n = len(nodes)
    adj = np.zeros((n, n), dtype=float)
    for u, v in edges:
        L = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        adj[u, v] = adj[v, u] = L

    def edge_score_len(e):
        if eff_L is not None and e in eff_L:
            return eff_L[e]
        return adj[e[0], e[1]]

    def calc_det():
        dist = dijkstra(adj, directed=False, indices=list(range(n_peaks)))
        dp = dist[:, :n_peaks]
        return float(np.sum(dp[iu] * inv_D) / num_pairs), dist

    for _ in range(len(edges)):
        cur_det, dist = calc_det()
        deg = [0] * n
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        br, _, _ = bridges_and_comps(n, edges)

        cands = []
        for e in sorted(edges):
            if e in br:
                continue
            u, v = e
            if u < n_peaks and deg[u] < 3:
                continue
            if v < n_peaks and deg[v] < 3:
                continue
            cands.append(e)
        if not cands:
            break

        # Instant free deletions: edge strictly longer than shortest path between u and v (peak-only graph)
        if n == n_peaks:
            zero_cost = [e for e in cands if adj[e[0], e[1]] > dist[e[0], e[1]] + 1e-7]
            if zero_cost:
                best_e = max(zero_cost, key=edge_score_len)
                u, v = best_e
                edges.remove(best_e)
                adj[u, v] = adj[v, u] = 0.0
                continue

        eval_cands = cands if len(cands) <= 45 else sorted(cands, key=lambda e: -edge_score_len(e))[:45]
        best_score = -1.0
        best_e = None
        for u, v in eval_cands:
            w = adj[u, v]
            trial = edges - {(u, v)}
            # For graphs with Steiner nodes, verify exact peak 2EC!
            if n > n_peaks and not is_peak_2ec(n, trial, n_peaks):
                continue
            adj[u, v] = adj[v, u] = 0.0
            d2 = dijkstra(adj, directed=False, indices=list(range(n_peaks)))
            dp2 = d2[:, :n_peaks]
            if np.isfinite(dp2).all():
                det2 = float(np.sum(dp2[iu] * inv_D) / num_pairs)
                if det2 <= target_detour:
                    d_det = max(0.0, det2 - cur_det)
                    score = edge_score_len((u, v)) / (d_det + 0.0005)
                    if score > best_score:
                        best_score = score
                        best_e = (u, v)
            adj[u, v] = adj[v, u] = w
        if best_e is None:
            break
        u, v = best_e
        edges.remove(best_e)
        adj[u, v] = adj[v, u] = 0.0

    # Validated 1-for-1 swaps (peak-only graphs)
    if do_swaps and n == n_peaks:
        for _ in range(40):
            improved = False
            for u, v in sorted(edges, key=lambda e: -D_peak[e[0], e[1]]):
                w_uv = D_peak[u, v]
                if w_uv < 3.0:
                    continue
                trial = edges - {(u, v)}
                adj[u, v] = adj[v, u] = 0.0
                br, comp, cid = bridges_and_comps(n, trial)
                if not br:
                    if is_peak_2ec(n, trial, n_peaks):
                        det_t, _ = calc_det()
                        if det_t <= target_detour:
                            edges = trial
                            improved = True
                            break
                    adj[u, v] = adj[v, u] = w_uv
                    continue
                bt_deg = [0] * cid
                for a, b in br:
                    bt_deg[comp[a]] += 1
                    bt_deg[comp[b]] += 1
                leaves = [c for c in range(cid) if bt_deg[c] == 1]
                if len(leaves) == 2:
                    v1 = [i for i in range(n) if comp[i] == leaves[0]]
                    v2 = [i for i in range(n) if comp[i] == leaves[1]]
                    pairs = sorted(((D_peak[a, b], min(a, b), max(a, b)) for a in v1 for b in v2),
                                   key=lambda x: x[0])
                    for wf, a, b in pairs:
                        if wf >= w_uv - 0.05:
                            break
                        if (a, b) in trial or (a, b) == (u, v):
                            continue
                        cand_e = trial | {(a, b)}
                        if not is_peak_2ec(n, cand_e, n_peaks):
                            continue
                        adj[a, b] = adj[b, a] = wf
                        det_f, _ = calc_det()
                        adj[a, b] = adj[b, a] = 0.0
                        if det_f <= target_detour:
                            edges = cand_e
                            adj[a, b] = adj[b, a] = wf
                            improved = True
                            break
                if improved:
                    break
                adj[u, v] = adj[v, u] = w_uv
            if not improved:
                break

    nodes, edges = compact_graph(nodes, edges, n_peaks)
    return nodes, edges


def weiszfeld_smooth(nodes: list[list[float]], edges: set[tuple[int, int]],
                     n_peaks: int, target_detour: float,
                     inv_D: np.ndarray, iu):
    if len(nodes) <= n_peaks:
        return nodes
    nodes = [list(p) for p in nodes]
    adj_list = [[] for _ in range(len(nodes))]
    for u, v in edges:
        adj_list[u].append(v)
        adj_list[v].append(u)

    for _ in range(25):
        moved = False
        for i in range(n_peaks, len(nodes)):
            nbs = adj_list[i]
            if len(nbs) < 3:
                continue
            ox, oy = nodes[i]
            nx_s = ny_s = den = 0.0
            for v in nbs:
                vx, vy = nodes[v]
                d = math.hypot(ox - vx, oy - vy)
                if d > 1e-4:
                    w = 1.0 / d
                    nx_s += w * vx
                    ny_s += w * vy
                    den += w
            if den <= 0.0:
                continue
            nx_p, ny_p = max(-30.0, min(30.0, nx_s / den)), max(-30.0, min(30.0, ny_s / den))
            if math.hypot(nx_p - ox, ny_p - oy) < 0.02:
                continue
            nodes[i] = [nx_p, ny_p]
            if peak_detour_val(nodes, edges, n_peaks, inv_D, iu) <= target_detour:
                moved = True
            else:
                nodes[i] = [(ox + nx_p) * 0.5, (oy + ny_p) * 0.5]
                if peak_detour_val(nodes, edges, n_peaks, inv_D, iu) <= target_detour:
                    moved = True
                else:
                    nodes[i] = [ox, oy]
        if not moved:
            break
    return nodes


def tsp_fallback_backbone(peaks: np.ndarray, target_detour: float,
                          D: np.ndarray, inv_D: np.ndarray, iu):
    n = len(peaks)
    nodes = [[float(x), float(y)] for x, y in peaks]
    if n <= 2:
        return nodes, {(0, 1)} if n == 2 else set()
    tour = tsp_2opt(D)
    edges = {(min(tour[i], tour[(i + 1) % n]), max(tour[i], tour[(i + 1) % n])) for i in range(n)}
    adj = np.zeros((n, n), dtype=float)
    for u, v in edges:
        adj[u, v] = adj[v, u] = D[u, v]
    num_pairs = len(iu[0])

    for _ in range(n * 2):
        dist = dijkstra(adj, directed=False)
        cur_det = float(np.sum(dist[iu] * inv_D) / num_pairs)
        if cur_det <= target_detour:
            break
        best_gain = -1.0
        best_e = None
        for u in range(n):
            du = dist[:, u]
            for v in range(u + 1, n):
                if (u, v) in edges:
                    continue
                w = D[u, v]
                if w >= dist[u, v] - 1e-6:
                    continue
                dv = dist[:, v]
                cand = np.minimum(dist, np.minimum(du[:, None] + w + dv[None, :],
                                                   dv[:, None] + w + du[None, :]))
                new_det = float(np.sum(cand[iu] * inv_D) / num_pairs)
                gain = (cur_det - new_det) / max(w, 0.1)
                if gain > best_gain:
                    best_gain = gain
                    best_e = (u, v)
        if best_e is None:
            break
        u, v = best_e
        edges.add(best_e)
        adj[u, v] = adj[v, u] = D[u, v]

    for u, v in sorted(list(edges), key=lambda e: -D[e[0], e[1]]):
        trial = edges - {(u, v)}
        if not is_peak_2ec(n, trial, n):
            continue
        adj[u, v] = adj[v, u] = 0.0
        dist = dijkstra(adj, directed=False)
        if float(np.sum(dist[iu] * inv_D) / num_pairs) <= target_detour:
            edges = trial
        else:
            adj[u, v] = adj[v, u] = D[u, v]
    return nodes, edges


def build_best_backbone(peaks: np.ndarray, ppl: np.ndarray, target_detour: float):
    n = len(peaks)
    if n <= 2:
        return [[float(x), float(y)] for x, y in peaks], ({(0, 1)} if n == 2 else set())

    D = dist_matrix(peaks)
    iu = np.triu_indices(n, k=1)
    inv_D = 1.0 / np.maximum(D[iu], 1e-9)

    px, py, pw = ppl[:, 0], ppl[:, 1], ppl[:, 2]
    tot_pop = float(pw.sum())
    ptree = cKDTree(ppl[:, :2])

    candidates = []

    # Candidate A: Population-aware Delaunay ratio prune + 1-for-1 swaps
    del_edges = set()
    try:
        tri = Delaunay(peaks)
        for a, b, c in tri.simplices:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                del_edges.add((min(u, v), max(u, v)))
    except QhullError:
        del_edges = set()

    if del_edges:
        base_nodes = [[float(x), float(y)] for x, y in peaks]
        eff_L = {}
        for u, v in del_edges:
            hw, _ = seg_pop(base_nodes[u][0], base_nodes[u][1],
                            base_nodes[v][0], base_nodes[v][1], px, py, pw, ptree)
            eff_L[(u, v)] = max(0.2, float(D[u, v]) - POP_EDGE_BONUS_KM * (hw / tot_pop))
        nA, eA = prune_ratio_backbone(base_nodes, del_edges, n, target_detour,
                                      D, inv_D, iu, eff_L=eff_L, do_swaps=True)
        if is_peak_2ec(len(nA), eA, n) and peak_detour_val(nA, eA, n, inv_D, iu) <= target_detour:
            candidates.append((total_edge_len(nA, eA), nA, eA))

        # Candidate B: Planarized Delaunay + PCA cross + 2-opt TSP + Weiszfeld smoothing
        cross_edges = set(del_edges)
        centered = peaks - np.mean(peaks, axis=0)
        cov = centered.T @ centered
        _, vecs = np.linalg.eigh(cov)
        for axis in (vecs[:, 0], vecs[:, 1]):
            proj = centered @ axis
            perp = np.abs(centered @ np.array([-axis[1], axis[0]]))
            p_hi = int(np.argmax(proj - 0.5 * perp))
            p_lo = int(np.argmin(proj + 0.5 * perp))
            if p_hi != p_lo:
                cross_edges.add((min(p_lo, p_hi), max(p_lo, p_hi)))
        tour = tsp_2opt(D)
        for i in range(n):
            a, b = tour[i], tour[(i + 1) % n]
            cross_edges.add((min(a, b), max(a, b)))
        pn, pe = planarize(base_nodes, cross_edges)
        # Only run Steiner prune if planarization kept graph compact
        if len(pn) <= 140:
            nB, eB = prune_ratio_backbone(pn, pe, n, target_detour, D, inv_D, iu,
                                          eff_L=None, do_swaps=False)
            nB = weiszfeld_smooth(nB, eB, n, target_detour, inv_D, iu)
            if is_peak_2ec(len(nB), eB, n) and peak_detour_val(nB, eB, n, inv_D, iu) <= target_detour:
                candidates.append((total_edge_len(nB, eB), nB, eB))

    # Candidate C: Guaranteed fallback (2-opt TSP + chords + reverse-delete)
    nC, eC = tsp_fallback_backbone(peaks, target_detour, D, inv_D, iu)
    if is_peak_2ec(len(nC), eC, n):
        candidates.append((total_edge_len(nC, eC), nC, eC))

    if not candidates:
        return nC, eC
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[0][2]


def adaptive_target_near(pw: np.ndarray) -> float:
    total = float(pw.sum())
    if total <= 0:
        return MAX_NEAR
    p1k = float(pw[pw >= 1000.0].sum() / total)
    return min(MAX_NEAR, max(MIN_NEAR, p1k))


def bow_backbone_and_feed(bb_nodes: list[list[float]], bb_edges: set[tuple[int, int]],
                          peaks: np.ndarray, ppl: np.ndarray,
                          target_detour: float, target_near: float):
    px, py, pw = ppl[:, 0], ppl[:, 1], ppl[:, 2]
    total_pop = float(pw.sum())
    n_peaks = len(peaks)
    ptree = cKDTree(ppl[:, :2])

    nodes = [list(p) for p in bb_nodes]
    edges = [(int(u), int(v), True) for u, v in sorted(bb_edges)]

    covered = np.zeros(len(ppl), dtype=bool)
    for u, v, _ in edges:
        _, h = seg_pop(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, ptree)
        if len(h):
            covered[h] = True
    cur_near = float(pw[covered].sum() / total_pop)

    D_peak = dist_matrix(peaks)
    iu = np.triu_indices(n_peaks, k=1)
    inv_D = 1.0 / np.maximum(D_peak[iu], 1e-9)

    def current_bb_detour():
        bb_e = {(min(u, v), max(u, v)) for u, v, is_bb in edges if is_bb}
        return peak_detour_val(nodes, bb_e, n_peaks, inv_D, iu)

    # Phase 1: gentle rubber-band bows on backbone edges toward dense uncovered cells
    cur_det = current_bb_detour() if n_peaks >= 2 else 1.0
    for _ in range(40):
        if cur_near >= target_near or cur_det >= target_detour - 0.003 or len(nodes) >= MAX_NODES - 500:
            break
        unc_idx = np.flatnonzero(~covered)
        if len(unc_idx) == 0:
            break
        bb_idxs = [i for i, (_, _, is_bb) in enumerate(edges) if is_bb]
        if not bb_idxs:
            break
        ax = np.array([nodes[edges[i][0]][0] for i in bb_idxs])
        ay = np.array([nodes[edges[i][0]][1] for i in bb_idxs])
        bx = np.array([nodes[edges[i][1]][0] for i in bb_idxs])
        by = np.array([nodes[edges[i][1]][1] for i in bb_idxs])
        dx = bx - ax
        dy = by - ay
        el2 = dx * dx + dy * dy
        el = np.sqrt(el2)

        ux = px[unc_idx]
        uy = py[unc_idx]
        uw = pw[unc_idx]
        best_sd = np.full(len(unc_idx), 1e9)
        best_pos = np.zeros(len(unc_idx), dtype=int)
        best_t = np.zeros(len(unc_idx))
        for start in range(0, len(unc_idx), 1000):
            s = slice(start, min(len(unc_idx), start + 1000))
            cx_ = ux[s, None]
            cy_ = uy[s, None]
            t_ = np.clip(((cx_ - ax[None, :]) * dx[None, :] + (cy_ - ay[None, :]) * dy[None, :]) /
                         np.maximum(el2[None, :], 1e-12), 0.0, 1.0)
            d_ = np.hypot(cx_ - (ax[None, :] + t_ * dx[None, :]),
                          cy_ - (ay[None, :] + t_ * dy[None, :]))
            mi = np.argmin(d_, axis=1)
            ar = np.arange(len(mi))
            best_sd[s] = d_[ar, mi]
            best_pos[s] = mi
            best_t[s] = t_[ar, mi]

        mask = (best_sd > COVER_R + 0.05) & (best_sd <= 4.5) & (best_t >= 0.12) & (best_t <= 0.88)
        if not mask.any():
            break
        m_idx = np.flatnonzero(mask)
        prio = uw[m_idx] / np.maximum(best_sd[m_idx] - STOP_R, 0.2)
        k = min(60, len(m_idx))
        pick = m_idx[np.argpartition(-prio, k - 1)[:k]]

        best_ratio = 0.0
        best_bow = None
        for loc in pick:
            ci = int(unc_idx[loc])
            pos = int(best_pos[loc])
            ei = bb_idxs[pos]
            L_e = float(el[pos])
            if L_e < 1.8:
                continue
            d_seg = float(best_sd[loc])
            t_e = float(best_t[loc])
            x1, y1 = float(ax[pos]), float(ay[pos])
            x2, y2 = float(bx[pos]), float(by[pos])
            proj_x = x1 + t_e * (x2 - x1)
            proj_y = y1 + t_e * (y2 - y1)
            pull = max(0.15, d_seg - 0.94)
            qx = max(-29.99, min(29.99, proj_x + (px[ci] - proj_x) / d_seg * pull))
            qy = max(-29.99, min(29.99, proj_y + (py[ci] - proj_y) / d_seg * pull))
            extra = math.hypot(qx - x1, qy - y1) + math.hypot(x2 - qx, y2 - qy) - L_e
            if extra < 0.04 or extra > 2.5:
                continue
            _, h1 = seg_pop(x1, y1, qx, qy, px, py, pw, ptree, covered)
            _, h2 = seg_pop(qx, qy, x2, y2, px, py, pw, ptree, covered)
            if not (len(h1) or len(h2)):
                continue
            hu = np.unique(np.concatenate([h1, h2]))
            hw = float(pw[hu].sum())
            ratio = hw / extra
            # Only take high-leverage bends (saves way more track than a spur)
            if ratio > best_ratio and ratio > 6000.0:
                best_ratio = ratio
                best_bow = (ei, qx, qy, hu)

        if best_bow is None:
            break
        ei, qx, qy, hu = best_bow
        u, v, is_bb = edges[ei]
        old_e = edges[ei]
        qid = len(nodes)
        nodes.append([qx, qy])
        edges[ei] = (u, qid, is_bb)
        edges.append((qid, v, is_bb))
        nd = current_bb_detour()
        if nd > target_detour:
            edges[ei] = old_e
            edges.pop()
            nodes.pop()
            break
        cur_det = nd
        # Exact coverage refresh around bowed segment
        x1, y1 = nodes[u]
        x2, y2 = nodes[v]
        ids = ptree.query_ball_point([(x1 + x2) * 0.5, (y1 + y2) * 0.5],
                                     math.hypot(x2 - x1, y2 - y1) * 0.5 + math.hypot(qx - x1, qy - y1) + COVER_R + 0.1)
        covered[hu] = True
        if ids:
            ia = np.asarray(ids, dtype=int)
            d_old = seg_dist_sq(px[ia], py[ia], x1, y1, x2, y2)
            lost_cands = ia[covered[ia] & (d_old <= COVER_R * COVER_R)]
            if len(lost_cands) > 0:
                d1 = seg_dist_sq(px[lost_cands], py[lost_cands], x1, y1, qx, qy)
                d2 = seg_dist_sq(px[lost_cands], py[lost_cands], qx, qy, x2, y2)
                drop = lost_cands[~((d1 <= COVER_R * COVER_R) | (d2 <= COVER_R * COVER_R))]
                for c_idx in drop:
                    cx0, cy0 = px[c_idx], py[c_idx]
                    keep = False
                    for uu, vv, _ in edges:
                        if seg_dist_sq(np.array([cx0]), np.array([cy0]),
                                       nodes[uu][0], nodes[uu][1],
                                       nodes[vv][0], nodes[vv][1])[0] <= COVER_R * COVER_R:
                            keep = True
                            break
                    if not keep:
                        covered[c_idx] = False
        cur_near = float(pw[covered].sum() / total_pop)

    # Phase 2: edge-branched perpendicular-offset feeder spurs (peak-free => cut_off_share == 0)
    # Keep track of active edge array incrementally for speed!
    ax_l = [nodes[u][0] for u, v, _ in edges]
    ay_l = [nodes[u][1] for u, v, _ in edges]
    bx_l = [nodes[v][0] for u, v, _ in edges]
    by_l = [nodes[v][1] for u, v, _ in edges]

    for _ in range(2200):
        if cur_near >= target_near or len(nodes) >= MAX_NODES - 4:
            break
        unc_idx = np.flatnonzero(~covered)
        if len(unc_idx) == 0:
            break

        ax = np.asarray(ax_l, dtype=float)
        ay = np.asarray(ay_l, dtype=float)
        bx = np.asarray(bx_l, dtype=float)
        by = np.asarray(by_l, dtype=float)
        dx = bx - ax
        dy = by - ay
        el2 = dx * dx + dy * dy

        ux = px[unc_idx]
        uy = py[unc_idx]
        uw = pw[unc_idx]
        best_sd = np.full(len(unc_idx), 1e9)
        best_ei = np.zeros(len(unc_idx), dtype=int)
        best_t = np.zeros(len(unc_idx))
        for start in range(0, len(unc_idx), 1000):
            s = slice(start, min(len(unc_idx), start + 1000))
            cx_ = ux[s, None]
            cy_ = uy[s, None]
            t_ = np.clip(((cx_ - ax[None, :]) * dx[None, :] + (cy_ - ay[None, :]) * dy[None, :]) /
                         np.maximum(el2[None, :], 1e-12), 0.0, 1.0)
            d_ = np.hypot(cx_ - (ax[None, :] + t_ * dx[None, :]),
                          cy_ - (ay[None, :] + t_ * dy[None, :]))
            mi = np.argmin(d_, axis=1)
            ar = np.arange(len(mi))
            best_sd[s] = d_[ar, mi]
            best_ei[s] = mi
            best_t[s] = t_[ar, mi]

        eff = np.maximum(best_sd - STOP_R, 0.15)
        prio = uw / eff
        k1 = min(140, len(unc_idx))
        top1 = np.argpartition(-prio, k1 - 1)[:k1]
        k2 = min(40, len(unc_idx))
        top2 = np.argpartition(-uw, k2 - 1)[:k2]
        cand_local = np.unique(np.concatenate([top1, top2]))

        best_ratio = -1.0
        best_spur = None
        for loc in cand_local:
            ci = int(unc_idx[loc])
            tx, ty = float(px[ci]), float(py[ci])
            ei = int(best_ei[loc])
            d_seg = float(best_sd[loc])
            t_e = float(best_t[loc])
            if d_seg <= COVER_R + 1e-5:
                continue
            sx = float(ax[ei] + t_e * dx[ei])
            sy = float(ay[ei] + t_e * dy[ei])
            seg_len = min(MAX_SPUR_STEP_KM, max(0.10, d_seg - STOP_R))
            ux_d = (tx - sx) / d_seg
            uy_d = (ty - sy) / d_seg
            px_d = -uy_d
            py_d = ux_d
            for off in (0.0, 0.72, -0.72):
                ex = max(-29.99, min(29.99, sx + ux_d * seg_len + px_d * off))
                ey = max(-29.99, min(29.99, sy + uy_d * seg_len + py_d * off))
                rl = math.hypot(ex - sx, ey - sy)
                if rl < 0.05:
                    continue
                hw, hit = seg_pop(sx, sy, ex, ey, px, py, pw, ptree, covered)
                if hw <= 0:
                    continue
                ratio = hw / rl
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_spur = (ei, t_e, sx, sy, ex, ey, hit)

        if best_spur is None:
            break
        ei, t_e, sx, sy, ex, ey, hit = best_spur
        u, v, is_bb = edges[ei]
        if t_e < 0.03:
            aid = u
        elif t_e > 0.97:
            aid = v
        else:
            aid = len(nodes)
            nodes.append([sx, sy])
            edges[ei] = (u, aid, is_bb)
            bx_l[ei] = sx
            by_l[ei] = sy
            edges.append((aid, v, is_bb))
            ax_l.append(sx)
            ay_l.append(sy)
            bx_l.append(nodes[v][0])
            by_l.append(nodes[v][1])
        eid = len(nodes)
        nodes.append([ex, ey])
        edges.append((aid, eid, False))
        ax_l.append(nodes[aid][0])
        ay_l.append(nodes[aid][1])
        bx_l.append(ex)
        by_l.append(ey)
        covered[hit] = True
        cur_near = float(pw[covered].sum() / total_pop)

    return nodes, [(u, v) for u, v, _ in edges]


def solve(city: dict, target_detour: float = TARGET_DETOUR) -> dict:
    ppl = np.asarray(city["people"], dtype=float)
    peaks = np.asarray(city["peaks"], dtype=float)
    n_peaks = len(peaks)

    target_near = adaptive_target_near(ppl[:, 2])
    bb_nodes, bb_edges = build_best_backbone(peaks, ppl, target_detour)
    nodes, edges = bow_backbone_and_feed(bb_nodes, bb_edges, peaks, ppl,
                                         target_detour, target_near)

    # Guarantee exact peak coordinates and bounds
    out_nodes = []
    for i, (x, y) in enumerate(nodes):
        if i < n_peaks:
            out_nodes.append([float(peaks[i, 0]), float(peaks[i, 1])])
        else:
            out_nodes.append([round(max(-30.0, min(30.0, float(x))), 5),
                              round(max(-30.0, min(30.0, float(y))), 5)])
    # Deduplicate self-loops and parallel edges deterministically
    seen = set()
    out_links = []
    for u, v in edges:
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        if key not in seen:
            seen.add(key)
            out_links.append([int(key[0]), int(key[1])])

    return {
        "nodes": out_nodes,
        "links": out_links,
        "peaks": list(range(n_peaks)),
    }


def main() -> None:
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
