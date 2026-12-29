#!/usr/bin/env python3
"""
Beat the Slime Mould - Deterministic railway optimizer (v4).

Design:
1. Multi-start 2-edge-connected backbone (cut_off_share == 0.0000 on all peaks):
   - Optimizes four diverse starts within TARGET_DETOUR = 1.345:
     (a) Delaunay triangulation
     (b) Population-aware Delaunay triangulation (alpha = 200 km per 100% pop)
     (c) 2-opt TSP tour
     (d) Minimum spanning tree
   - Each start runs ratio reverse-delete (length saved per detour increase),
     multi-pass 2-opt cycle edge flips, validated 1-for-1 bridge-closing swaps,
     and perpendicular T-junction edge shortening (strictly keeping all peaks
     2-edge-connected and exact mean pairwise detour <= TARGET_DETOUR).
   - Selects the candidate minimizing joint cost (backbone_km - 200 * bb_near).
2. Population-coverage feeder stage (peak-free spurs keep cut_off_share == 0):
   - Adaptive target_near = clamp(p_over_1k, 0.66, 0.795), where p_over_1k is
     the share of population in cells with >= 1,000 people/km^2.
   - Grows edge-branched feeder spurs with 5 perpendicular offsets
     (0, +0.45, -0.45, +0.85, -0.85 km) stopping 0.96 km short of target
     centers, using incremental cell-to-edge distance tracking for speed.
   - Post-polishes with (1) exact redundant leaf pruning, (2) exact leaf-tip
     retraction to COVER_R, and (3) safe sibling leaf V-merging when every
     uniquely covered cell remains within COVER_R.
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
POP_EDGE_BONUS_KM = 200.0
MIN_NEAR = 0.66
MAX_NEAR = 0.795
MAX_SPUR_STEP_KM = 5.0
MAX_NODES = 60000
SPUR_OFFSETS = (0.0, 0.45, -0.45, 0.85, -0.85)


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


def closest_pt_on_seg(px: float, py: float,
                      ax: float, ay: float, bx: float, by: float):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return 0.0, ax, ay, math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    qx = ax + t * dx
    qy = ay + t * dy
    return t, qx, qy, math.hypot(px - qx, py - qy)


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
            if 0 < below[u] < n_peaks:
                return False
    return True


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


def fast_det_adj(adj: np.ndarray, n_peaks: int, inv_D: np.ndarray, iu):
    dist = dijkstra(adj, directed=False, indices=list(range(n_peaks)))
    dp = dist[:, :n_peaks]
    if not np.isfinite(dp).all():
        return float("inf"), dist
    return float(np.mean(dp[iu] * inv_D)), dist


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


def optimize_peak_bb(peaks: np.ndarray, init_edges: set[tuple[int, int]],
                     target_detour: float, D: np.ndarray, inv_D: np.ndarray, iu,
                     px: np.ndarray, py: np.ndarray, pw: np.ndarray,
                     ptree: cKDTree, tot_pop: float, alpha: float = 0.0):
    n = len(peaks)
    num_pairs = len(iu[0])
    edges = {(min(u, v), max(u, v)) for u, v in init_edges if u != v}
    adj = np.zeros((n, n), dtype=float)
    for u, v in edges:
        adj[u, v] = adj[v, u] = D[u, v]

    # Ensure all peaks sit inside one 2-edge-connected component
    for _ in range(n * 2):
        if is_peak_2ec(n, edges, n):
            break
        _, comp, _ = bridges_and_comps(n, edges)
        best = None
        for u in range(n):
            for v in range(u + 1, n):
                if comp[u] != comp[v] and (u, v) not in edges:
                    w = float(D[u, v])
                    if best is None or w < best[0]:
                        best = (w, u, v)
        if best is None:
            break
        _, u, v = best
        edges.add((u, v))
        adj[u, v] = adj[v, u] = D[u, v]

    # Lower detour to target_detour using best (detour_reduction / km) chords
    for _ in range(n * 2):
        cur_det, dist = fast_det_adj(adj, n, inv_D, iu)
        if cur_det <= target_detour:
            break
        best_gain = -1.0
        best_e = None
        for u in range(n):
            du = dist[:, u]
            for v in range(u + 1, n):
                if (u, v) in edges:
                    continue
                w = float(D[u, v])
                if w >= dist[u, v] - 1e-5:
                    continue
                dv = dist[:, v]
                cand = np.minimum(dist, np.minimum(du[:, None] + w + dv[None, :],
                                                   dv[:, None] + w + du[None, :]))
                new_det = float(np.sum(cand[iu] * inv_D) / num_pairs)
                gain = (cur_det - new_det) / max(w, 0.2)
                if gain > best_gain:
                    best_gain = gain
                    best_e = (u, v)
        if best_e is None:
            break
        u, v = best_e
        edges.add(best_e)
        adj[u, v] = adj[v, u] = D[u, v]

    ecov = {}
    ccnt = None
    if alpha > 0.0:
        ccnt = np.zeros(len(pw), dtype=int)
        for u, v in edges:
            _, h = seg_pop(float(peaks[u, 0]), float(peaks[u, 1]),
                           float(peaks[v, 0]), float(peaks[v, 1]), px, py, pw, ptree)
            ecov[(u, v)] = h
            if len(h):
                ccnt[h] += 1

    def prune_pass(use_alpha: float) -> None:
        nonlocal edges
        for _ in range(len(edges)):
            cur_det, dist = fast_det_adj(adj, n, inv_D, iu)
            deg = [0] * n
            for u, v in edges:
                deg[u] += 1
                deg[v] += 1
            br, _, _ = bridges_and_comps(n, edges)
            cands = [e for e in sorted(edges) if e not in br and deg[e[0]] >= 3 and deg[e[1]] >= 3]
            if not cands:
                break
            if use_alpha <= 0.0:
                free = [e for e in cands if D[e[0], e[1]] > dist[e[0], e[1]] + 1e-7]
                if free:
                    be = max(free, key=lambda e: D[e[0], e[1]])
                    edges.remove(be)
                    adj[be[0], be[1]] = adj[be[1], be[0]] = 0.0
                    continue
            best_sc = -1e12
            be = None
            eval_cands = cands if len(cands) <= 45 else sorted(cands, key=lambda e: -D[e[0], e[1]])[:45]
            for u, v in eval_cands:
                w = float(D[u, v])
                net_save = w
                if use_alpha > 0.0 and (u, v) in ecov:
                    h = ecov[(u, v)]
                    if len(h):
                        uniq_p = float(pw[h[ccnt[h] == 1]].sum()) / tot_pop
                        net_save = w - use_alpha * uniq_p
                adj[u, v] = adj[v, u] = 0.0
                d2, _ = fast_det_adj(adj, n, inv_D, iu)
                adj[u, v] = adj[v, u] = w
                if d2 <= target_detour:
                    sc = net_save / (max(0.0, d2 - cur_det) + 0.0005)
                    if sc > best_sc:
                        best_sc = sc
                        be = (u, v)
            if be is None:
                break
            edges.remove(be)
            adj[be[0], be[1]] = adj[be[1], be[0]] = 0.0
            if use_alpha > 0.0 and be in ecov and len(ecov[be]):
                ccnt[ecov[be]] -= 1

    prune_pass(alpha)

    # Multi-pass local search: 2-opt edge flips and validated 1-for-1 swaps
    for _ in range(8):
        improved = False
        elist = sorted(edges, key=lambda e: -D[e[0], e[1]])
        for i in range(len(elist)):
            a, b = elist[i]
            if (a, b) not in edges:
                continue
            dab = float(D[a, b])
            for j in range(i + 1, len(elist)):
                c, d = elist[j]
                if (c, d) not in edges or a == c or a == d or b == c or b == d:
                    continue
                cur_pair = dab + float(D[c, d])
                for (x1, y1), (x2, y2) in (
                    ((min(a, c), max(a, c)), (min(b, d), max(b, d))),
                    ((min(a, d), max(a, d)), (min(b, c), max(b, c))),
                ):
                    if (x1, y1) in edges or (x2, y2) in edges:
                        continue
                    if float(D[x1, y1] + D[x2, y2]) >= cur_pair - 0.05:
                        continue
                    trial = (edges - {(a, b), (c, d)}) | {(x1, y1), (x2, y2)}
                    if not is_peak_2ec(n, trial, n):
                        continue
                    adj[a, b] = adj[b, a] = 0.0
                    adj[c, d] = adj[d, c] = 0.0
                    adj[x1, y1] = adj[y1, x1] = D[x1, y1]
                    adj[x2, y2] = adj[y2, x2] = D[x2, y2]
                    det_t, _ = fast_det_adj(adj, n, inv_D, iu)
                    if det_t <= target_detour:
                        edges = trial
                        improved = True
                        break
                    adj[x1, y1] = adj[y1, x1] = 0.0
                    adj[x2, y2] = adj[y2, x2] = 0.0
                    adj[a, b] = adj[b, a] = dab
                    adj[c, d] = adj[d, c] = D[c, d]
                if improved:
                    break
            if improved:
                break
        if improved:
            prune_pass(0.0)
            continue

        for u, v in sorted(edges, key=lambda e: -D[e[0], e[1]]):
            w_uv = float(D[u, v])
            if w_uv < 2.0:
                continue
            trial = edges - {(u, v)}
            adj[u, v] = adj[v, u] = 0.0
            br, comp, cid = bridges_and_comps(n, trial)
            if not br:
                det_t, dist = fast_det_adj(adj, n, inv_D, iu)
                if det_t <= target_detour and is_peak_2ec(n, trial, n):
                    edges = trial
                    improved = True
                    break
                cands = sorted(
                    (float(D[a, b]), a, b)
                    for a in range(n)
                    for b in range(a + 1, n)
                    if (a, b) not in trial and (a, b) != (u, v) and D[a, b] < w_uv - 0.05
                )
                checked = 0
                for wf, a, b in cands:
                    if wf >= dist[a, b] - 0.05:
                        continue
                    checked += 1
                    if checked > 60:
                        break
                    adj[a, b] = adj[b, a] = wf
                    det_f, _ = fast_det_adj(adj, n, inv_D, iu)
                    if det_f <= target_detour and is_peak_2ec(n, trial | {(a, b)}, n):
                        edges = trial | {(a, b)}
                        improved = True
                        break
                    adj[a, b] = adj[b, a] = 0.0
                if improved:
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
                pairs = sorted(((float(D[a, b]), min(a, b), max(a, b)) for a in v1 for b in v2))
                for wf, a, b in pairs:
                    if wf >= w_uv - 0.05:
                        break
                    if (a, b) in trial or (a, b) == (u, v):
                        continue
                    adj[a, b] = adj[b, a] = wf
                    det_f, _ = fast_det_adj(adj, n, inv_D, iu)
                    if det_f <= target_detour and is_peak_2ec(n, trial | {(a, b)}, n):
                        edges = trial | {(a, b)}
                        improved = True
                        break
                    adj[a, b] = adj[b, a] = 0.0
                if improved:
                    break
            adj[u, v] = adj[v, u] = w_uv
        if improved:
            prune_pass(0.0)
            continue
        break

    return [[float(x), float(y)] for x, y in peaks], edges


def tjunction_shorten_backbone(nodes: list[list[float]], edges: set[tuple[int, int]],
                               n_peaks: int, target_detour: float,
                               inv_D: np.ndarray, iu):
    nodes = [list(p) for p in nodes]
    edges = {(min(u, v), max(u, v)) for u, v in edges if u != v}
    for _ in range(30):
        improved = False
        elist = sorted(edges, key=lambda e: -math.hypot(nodes[e[0]][0] - nodes[e[1]][0],
                                                        nodes[e[0]][1] - nodes[e[1]][1]))
        for u, v in elist:
            w_uv = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
            if w_uv < 3.0:
                continue
            trial_base = edges - {(u, v)}
            best = None
            for end in (u, v):
                ex, ey = nodes[end]
                for a, b in sorted(trial_base):
                    if end == a or end == b:
                        continue
                    t, qx, qy, d = closest_pt_on_seg(ex, ey, nodes[a][0], nodes[a][1],
                                                     nodes[b][0], nodes[b][1])
                    if t < 0.06 or t > 0.94 or d >= w_uv - 0.15 or d < 0.15:
                        continue
                    if best is None or d < best[0]:
                        qid = len(nodes)
                        tn = list(nodes) + [[max(-30.0, min(30.0, qx)), max(-30.0, min(30.0, qy))]]
                        te = (trial_base - {(a, b)}) | {
                            (min(a, qid), max(a, qid)),
                            (min(b, qid), max(b, qid)),
                            (min(end, qid), max(end, qid)),
                        }
                        if is_peak_2ec(len(tn), te, n_peaks):
                            if peak_detour_val(tn, te, n_peaks, inv_D, iu) <= target_detour:
                                best = (d, tn, te)
            if best is not None:
                _, nodes, edges = best
                improved = True
                break
        if not improved:
            break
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

    starts = []
    try:
        tri = Delaunay(peaks)
        del_e = {
            (min(int(a), int(b)), max(int(a), int(b)))
            for s in tri.simplices
            for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0]))
        }
        starts.append((del_e, 0.0))
        starts.append((del_e, POP_EDGE_BONUS_KM))
    except QhullError:
        pass

    tour = tsp_2opt(D)
    tsp_e = {(min(tour[i], tour[(i + 1) % n]), max(tour[i], tour[(i + 1) % n])) for i in range(n)}
    starts.append((tsp_e, 0.0))

    M = minimum_spanning_tree(D).tocoo()
    mst_e = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(M.row, M.col)}
    starts.append((mst_e, 0.0))

    candidates = []
    for init_e, alpha in starts:
        bn, be = optimize_peak_bb(peaks, init_e, target_detour, D, inv_D, iu,
                                  px, py, pw, ptree, tot_pop, alpha=alpha)
        bn, be = tjunction_shorten_backbone(bn, be, n, target_detour, inv_D, iu)
        if not is_peak_2ec(len(bn), be, n):
            continue
        if peak_detour_val(bn, be, n, inv_D, iu) > target_detour:
            continue
        bl = total_edge_len(bn, be)
        bcov = np.zeros(len(ppl), dtype=bool)
        for u, v in be:
            _, h = seg_pop(bn[u][0], bn[u][1], bn[v][0], bn[v][1], px, py, pw, ptree)
            if len(h):
                bcov[h] = True
        bnear = float(pw[bcov].sum() / tot_pop)
        joint = bl - POP_EDGE_BONUS_KM * bnear
        candidates.append((joint, bl, bn, be))

    if not candidates:
        return [[float(x), float(y)] for x, y in peaks], tsp_e
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2], candidates[0][3]


def adaptive_target_near(pw: np.ndarray) -> float:
    total = float(pw.sum())
    if total <= 0.0:
        return MAX_NEAR
    p1k = float(pw[pw >= 1000.0].sum() / total)
    return min(MAX_NEAR, max(MIN_NEAR, p1k))


def update_best_for_seg(idx_arr: np.ndarray, px: np.ndarray, py: np.ndarray,
                        x1: float, y1: float, x2: float, y2: float,
                        ei: int, best_sd: np.ndarray, best_ei: np.ndarray, best_t: np.ndarray):
    if len(idx_arr) == 0:
        return
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    cx = px[idx_arr]
    cy = py[idx_arr]
    if l2 < 1e-12:
        t = np.zeros(len(idx_arr), dtype=float)
        d = np.hypot(cx - x1, cy - y1)
    else:
        t = np.clip(((cx - x1) * dx + (cy - y1) * dy) / l2, 0.0, 1.0)
        d = np.hypot(cx - (x1 + t * dx), cy - (y1 + t * dy))
    better = d < best_sd[idx_arr]
    if better.any():
        ub = idx_arr[better]
        best_sd[ub] = d[better]
        best_ei[ub] = ei
        best_t[ub] = t[better]


def feed_and_polish(bb_nodes: list[list[float]], bb_edges: set[tuple[int, int]],
                    n_peaks: int, ppl: np.ndarray, target_near: float):
    px = ppl[:, 0]
    py = ppl[:, 1]
    pw = ppl[:, 2]
    total_pop = float(pw.sum())
    n_ppl = len(ppl)
    ptree = cKDTree(ppl[:, :2])

    nodes = [list(p) for p in bb_nodes]
    edges = [(int(u), int(v)) for u, v in sorted(bb_edges)]

    covered = np.zeros(n_ppl, dtype=bool)
    for u, v in edges:
        _, h = seg_pop(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, ptree)
        if len(h):
            covered[h] = True
    cur_near = float(pw[covered].sum() / total_pop)

    # Initial exact nearest-edge assignment for every cell
    ax = np.array([nodes[u][0] for u, v in edges], dtype=float)
    ay = np.array([nodes[u][1] for u, v in edges], dtype=float)
    bx = np.array([nodes[v][0] for u, v in edges], dtype=float)
    by = np.array([nodes[v][1] for u, v in edges], dtype=float)
    dx = bx - ax
    dy = by - ay
    el2 = dx * dx + dy * dy

    best_sd = np.full(n_ppl, 1e9, dtype=float)
    best_ei = np.zeros(n_ppl, dtype=int)
    best_t = np.zeros(n_ppl, dtype=float)
    for start in range(0, n_ppl, 1000):
        s = slice(start, min(n_ppl, start + 1000))
        cx_ = px[s, None]
        cy_ = py[s, None]
        t_ = np.clip(((cx_ - ax[None, :]) * dx[None, :] + (cy_ - ay[None, :]) * dy[None, :]) /
                     np.maximum(el2[None, :], 1e-12), 0.0, 1.0)
        d_ = np.hypot(cx_ - (ax[None, :] + t_ * dx[None, :]),
                      cy_ - (ay[None, :] + t_ * dy[None, :]))
        mi = np.argmin(d_, axis=1)
        ar = np.arange(len(mi))
        best_sd[s] = d_[ar, mi]
        best_ei[s] = mi
        best_t[s] = t_[ar, mi]

    # Incremental edge-branched spur growth (exact distance updates on new/split segments only!)
    for _ in range(2500):
        if cur_near >= target_near or len(nodes) >= MAX_NODES - 4:
            break
        unc_idx = np.flatnonzero(~covered)
        if len(unc_idx) == 0:
            break

        ud = best_sd[unc_idx]
        uw = pw[unc_idx]
        eff = np.maximum(ud - STOP_R, 0.15)
        prio = uw / eff
        k1 = min(140, len(unc_idx))
        top1 = np.argpartition(-prio, k1 - 1)[:k1]
        k2 = min(40, len(unc_idx))
        top2 = np.argpartition(-uw, k2 - 1)[:k2]
        cand_cells = unc_idx[np.unique(np.concatenate([top1, top2]))]

        best_ratio = -1.0
        best_spur = None
        for ci in cand_cells:
            tx = float(px[ci])
            ty = float(py[ci])
            ei = int(best_ei[ci])
            d_seg = float(best_sd[ci])
            t_e = float(best_t[ci])
            if d_seg <= COVER_R + 1e-5:
                continue
            u, v = edges[ei]
            x1, y1 = nodes[u]
            x2, y2 = nodes[v]
            sx = x1 + t_e * (x2 - x1)
            sy = y1 + t_e * (y2 - y1)
            seg_len = min(MAX_SPUR_STEP_KM, max(0.10, d_seg - STOP_R))
            ux_d = (tx - sx) / d_seg
            uy_d = (ty - sy) / d_seg
            px_d = -uy_d
            py_d = ux_d
            for off in SPUR_OFFSETS:
                ex = max(-29.99, min(29.99, sx + ux_d * seg_len + px_d * off))
                ey = max(-29.99, min(29.99, sy + uy_d * seg_len + py_d * off))
                rl = math.hypot(ex - sx, ey - sy)
                if rl < 0.05:
                    continue
                hw, hit = seg_pop(sx, sy, ex, ey, px, py, pw, ptree, covered)
                if hw <= 0.0:
                    continue
                ratio = hw / rl
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_spur = (ei, t_e, sx, sy, ex, ey, hit)

        if best_spur is None:
            break

        ei, t_e, sx, sy, ex, ey, hit = best_spur
        u, v = edges[ei]
        if t_e < 0.03:
            aid = u
        elif t_e > 0.97:
            aid = v
        else:
            aid = len(nodes)
            nodes.append([sx, sy])
            split_idx = len(edges)
            edges[ei] = (u, aid)
            edges.append((aid, v))
            # Remap cells that were attached to edge ei onto the exact sub-edge
            affected = np.flatnonzero((best_ei == ei) & (~covered))
            if len(affected) > 0:
                t_aff = best_t[affected]
                left_mask = t_aff <= t_e
                if left_mask.any():
                    la = affected[left_mask]
                    best_t[la] = np.clip(t_aff[left_mask] / max(t_e, 1e-12), 0.0, 1.0)
                if (~left_mask).any():
                    ra = affected[~left_mask]
                    best_ei[ra] = split_idx
                    best_t[ra] = np.clip((t_aff[~left_mask] - t_e) / max(1.0 - t_e, 1e-12), 0.0, 1.0)

        eid = len(nodes)
        nodes.append([ex, ey])
        new_ei = len(edges)
        edges.append((aid, eid))
        covered[hit] = True
        cur_near = float(pw[covered].sum() / total_pop)

        # Incrementally update nearest-edge info for remaining uncovered cells near new spur
        ax_n, ay_n = nodes[aid]
        rl = math.hypot(ex - ax_n, ey - ay_n)
        upd_ids = ptree.query_ball_point([(ax_n + ex) * 0.5, (ay_n + ey) * 0.5],
                                         rl * 0.5 + 15.0)
        if upd_ids:
            ua = np.asarray(upd_ids, dtype=int)
            ua = ua[~covered[ua]]
            update_best_for_seg(ua, px, py, ax_n, ay_n, ex, ey, new_ei,
                                best_sd, best_ei, best_t)

    # Post-polish 1: Exact redundant leaf pruning (keep cur_near >= target_near)
    fe_set = {(min(u, v), max(u, v)) for u, v in edges if u != v}
    ccnt = np.zeros(n_ppl, dtype=int)
    ecov = {}
    for u, v in fe_set:
        _, h = seg_pop(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], px, py, pw, ptree)
        ecov[(u, v)] = h
        if len(h):
            ccnt[h] += 1
    cur_pop = float(pw[ccnt > 0].sum())
    target_pop = target_near * total_pop

    for _ in range(len(fe_set)):
        deg = [0] * len(nodes)
        for u, v in fe_set:
            deg[u] += 1
            deg[v] += 1
        leaves = []
        for u, v in fe_set:
            if u >= n_peaks and deg[u] == 1:
                leaves.append((u, v, (u, v)))
            elif v >= n_peaks and deg[v] == 1:
                leaves.append((v, u, (u, v)))
        if not leaves:
            break
        best_rm = None
        best_val = 1e18
        for tip, par, e in leaves:
            L = math.hypot(nodes[tip][0] - nodes[par][0], nodes[tip][1] - nodes[par][1])
            h = ecov[e]
            lost = float(pw[h[ccnt[h] == 1]].sum()) if len(h) else 0.0
            if cur_pop - lost >= target_pop:
                val = lost / max(L, 0.01)
                if val < best_val:
                    best_val = val
                    best_rm = (e, lost, h)
        if best_rm is None:
            break
        e, lost, h = best_rm
        fe_set.remove(e)
        if len(h):
            ccnt[h] -= 1
        cur_pop -= lost

    # Post-polish 2: Exact leaf-tip retraction (pull every peak-free tip back to COVER_R)
    deg = [0] * len(nodes)
    for u, v in fe_set:
        deg[u] += 1
        deg[v] += 1
    for u, v in list(fe_set):
        if u >= n_peaks and deg[u] == 1:
            tip, par = u, v
        elif v >= n_peaks and deg[v] == 1:
            tip, par = v, u
        else:
            continue
        h = ecov[(u, v)]
        uniq = h[ccnt[h] == 1] if len(h) else np.empty(0, dtype=int)
        if len(uniq) == 0:
            continue
        ax0, ay0 = nodes[par]
        bx0, by0 = nodes[tip]
        dx0 = bx0 - ax0
        dy0 = by0 - ay0
        if math.hypot(dx0, dy0) < 0.06:
            continue
        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = (lo + hi) * 0.5
            mx = ax0 + mid * dx0
            my = ay0 + mid * dy0
            d2 = seg_dist_sq(px[uniq], py[uniq], ax0, ay0, mx, my)
            if (d2 <= COVER_R * COVER_R - 1e-5).all():
                hi = mid
            else:
                lo = mid
        if hi < 0.99:
            nodes[tip] = [ax0 + hi * dx0, ay0 + hi * dy0]

    # Post-polish 3: Safe sibling leaf V-merge (collapse 2 leaves at same parent if shorter & exact!)
    for _ in range(len(fe_set)):
        deg = [0] * len(nodes)
        kids: dict[int, list[tuple[int, tuple[int, int]]]] = {}
        for u, v in fe_set:
            deg[u] += 1
            deg[v] += 1
        for u, v in fe_set:
            if u >= n_peaks and deg[u] == 1:
                kids.setdefault(v, []).append((u, (u, v)))
            elif v >= n_peaks and deg[v] == 1:
                kids.setdefault(u, []).append((v, (u, v)))
        merged = False
        for par in sorted(kids.keys()):
            lst = kids[par]
            if len(lst) < 2:
                continue
            px0, py0 = nodes[par]
            for i in range(len(lst)):
                t1, e1 = lst[i]
                for j in range(i + 1, len(lst)):
                    t2, e2 = lst[j]
                    x1, y1 = nodes[t1]
                    x2, y2 = nodes[t2]
                    L1 = math.hypot(x1 - px0, y1 - py0)
                    L2 = math.hypot(x2 - px0, y2 - py0)
                    old_L = L1 + L2
                    if old_L < 0.25:
                        continue
                    # Only test narrow V pairs (< 110 deg)
                    if L1 > 1e-5 and L2 > 1e-5:
                        cos_a = ((x1 - px0) * (x2 - px0) + (y1 - py0) * (y2 - py0)) / (L1 * L2)
                        if cos_a < -0.34:
                            continue
                    # Uniquely covered cells of e1 U e2 (counting cells covered ONLY by e1 and/or e2)
                    h1 = ecov[e1]
                    h2 = ecov[e2]
                    hu = np.unique(np.concatenate([h1, h2])) if (len(h1) or len(h2)) else np.empty(0, int)
                    if len(hu) == 0:
                        continue
                    # Compute coverage count excluding e1 and e2
                    sub_cnt = ccnt[hu].copy()
                    if len(h1):
                        pos1 = np.searchsorted(hu, h1)
                        sub_cnt[pos1] -= 1
                    if len(h2):
                        pos2 = np.searchsorted(hu, h2)
                        sub_cnt[pos2] -= 1
                    uniq = hu[sub_cnt == 0]
                    if len(uniq) == 0:
                        continue
                    # Try merged direction = average tip vector, scaled to keep all uniq inside COVER_R
                    mx = 0.5 * (x1 + x2)
                    my = 0.5 * (y1 + y2)
                    dm = math.hypot(mx - px0, my - py0)
                    if dm < 1e-4:
                        continue
                    ux_m = (mx - px0) / dm
                    uy_m = (my - py0) / dm
                    # Test max reach needed along direction (ux_m, uy_m)
                    rx = px[uniq] - px0
                    ry = py[uniq] - py0
                    perp = np.abs(rx * (-uy_m) + ry * ux_m)
                    if (perp > COVER_R - 1e-4).any():
                        continue
                    along = rx * ux_m + ry * uy_m
                    req = np.maximum(0.0, along - np.sqrt(np.maximum(0.0, (COVER_R - 1e-4) ** 2 - perp ** 2)))
                    new_L = float(np.max(req))
                    if new_L < old_L - 0.05:
                        nx_m = max(-29.99, min(29.99, px0 + ux_m * new_L))
                        ny_m = max(-29.99, min(29.99, py0 + uy_m * new_L))
                        real_new_L = math.hypot(nx_m - px0, ny_m - py0)
                        if real_new_L < old_L - 0.05:
                            # Double check exact coverage of uniq
                            d2 = seg_dist_sq(px[uniq], py[uniq], px0, py0, nx_m, ny_m)
                            if (d2 <= COVER_R * COVER_R - 1e-5).all():
                                # Commit merge!
                                if len(h1):
                                    ccnt[h1] -= 1
                                if len(h2):
                                    ccnt[h2] -= 1
                                fe_set.remove(e1)
                                fe_set.remove(e2)
                                nodes[t1] = [nx_m, ny_m]
                                ne = (min(par, t1), max(par, t1))
                                fe_set.add(ne)
                                _, h_new = seg_pop(px0, py0, nx_m, ny_m, px, py, pw, ptree)
                                ecov[ne] = h_new
                                if len(h_new):
                                    ccnt[h_new] += 1
                                merged = True
                                break
                if merged:
                    break
            if merged:
                break
        if not merged:
            break

    # Compact unused nodes cleanly
    used = sorted(set(range(n_peaks)) | {u for e in fe_set for u in e})
    remap = {old: new for new, old in enumerate(used)}
    out_nodes = [nodes[i] for i in used]
    out_edges = [(remap[u], remap[v]) for u, v in sorted(fe_set)]
    return out_nodes, out_edges


def solve(city: dict, target_detour: float = TARGET_DETOUR) -> dict:
    ppl = np.asarray(city["people"], dtype=float)
    peaks = np.asarray(city["peaks"], dtype=float)
    n_peaks = len(peaks)

    target_near = adaptive_target_near(ppl[:, 2])
    bb_nodes, bb_edges = build_best_backbone(peaks, ppl, target_detour)
    nodes, edges = feed_and_polish(bb_nodes, bb_edges, n_peaks, ppl, target_near)

    out_nodes = []
    for i, (x, y) in enumerate(nodes):
        if i < n_peaks:
            out_nodes.append([float(peaks[i, 0]), float(peaks[i, 1])])
        else:
            out_nodes.append([round(max(-30.0, min(30.0, float(x))), 5),
                              round(max(-30.0, min(30.0, float(y))), 5)])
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
