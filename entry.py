"""Beat the slime mould entry: population-weighted nodes, greedy edge addition
until coverage/directness/redundancy targets hold, then greedy pruning.
Deterministic, no network, numpy/scipy only."""
import json, math, sys
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, dijkstra
from scipy.spatial.distance import cdist

TP, TD, TC = 0.75, 1.41, 0.035  # people-near / detour / cut-off targets (margins vs real railways)

def build_nodes(peaks, people, offset=(0.0,0.0), div=700.0, cell=2.5):
    P = np.array(peaks, float); X = np.array(people, float)
    total = X[:, 2].sum(); minpop = max(2500.0, total / div)
    agg = {}
    for x, y, p in X:
        k = (int(np.floor((x+offset[0]) / cell)), int(np.floor((y+offset[1]) / cell)))
        a = agg.setdefault(k, [0.0, 0.0, 0.0]); a[0] += x * p; a[1] += y * p; a[2] += p
    nodes = [tuple(p) for p in P]
    for sx, sy, p in agg.values():
        if p >= minpop:
            cx, cy = sx / p, sy / p
            if min(np.hypot(P[:, 0] - cx, P[:, 1] - cy)) > 1.0:
                nodes.append((cx, cy))
    return np.array(nodes, float), X, P

def solve_once(peaks, people, offset=(0.0,0.0), div=700.0, cell=2.5, wd=300.0, wc=3000.0, wp=3000.0):
    nodes, X, P = build_nodes(peaks, people, offset, div, cell)
    n = len(nodes); at = list(range(len(P)))
    es = set()
    try:
        tri = Delaunay(nodes)
        for s in tri.simplices:
            for i in range(3):
                a, b = int(s[i]), int(s[(i + 1) % 3]); es.add((min(a, b), max(a, b)))
    except Exception:
        pass
    d, idx = cKDTree(nodes).query(nodes, k=min(9, n))
    for a in range(n):
        for j in range(1, idx.shape[1]):
            b = int(idx[a, j])
            if d[a, j] <= 7.0:
                es.add((min(a, b), max(a, b)))
    cand = sorted(es)
    elen = {e: float(np.hypot(*(nodes[e[0]] - nodes[e[1]]))) for e in cand}
    M = minimum_spanning_tree(cdist(nodes, nodes)).tocoo()
    alive = set((min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(M.row, M.col))
    alive = {e for e in alive if e in elen} | {e for e in alive if e not in elen}
    for e in alive:
        if e not in elen:
            cand.append(e); elen[e] = float(np.hypot(*(nodes[e[0]] - nodes[e[1]])))
    tree = cKDTree(X[:, :2]); cover = {}
    for e in cand:
        a, b = e; L = elen[e]; mid = (nodes[a] + nodes[b]) / 2
        ii = np.array(tree.query_ball_point(mid, L / 2 + 1.05), dtype=int)
        if len(ii) == 0:
            cover[e] = ii; continue
        p = X[ii, :2]; u = nodes[b] - nodes[a]
        t = np.clip(((p - nodes[a]) @ u) / (L * L), 0, 1)
        dist = np.hypot(*(p - (nodes[a] + t[:, None] * u)).T)
        cover[e] = ii[dist <= 1.0]
    cnt = np.zeros(len(X), int)
    for e in alive:
        cnt[cover[e]] += 1
    total_pop = X[:, 2].sum()
    straight = np.array([[math.dist(P[i], P[j]) for j in at] for i in at])
    iu = np.triu_indices(len(at), 1)

    def peak_dist():
        idxs = list(alive)
        rows = np.array([e[0] for e in idxs] + [e[1] for e in idxs])
        cols = np.array([e[1] for e in idxs] + [e[0] for e in idxs])
        vals = np.array([elen[e] for e in idxs] * 2)
        return dijkstra(csr_matrix((vals, (rows, cols)), shape=(n, n)), indices=at)

    def detour_of(D):
        return float(np.mean(D[:, at][iu] / straight[iu]))

    def bridge_info():
        adj = [[] for _ in range(n)]
        for a, b in alive:
            adj[a].append((b, elen[(a, b)])); adj[b].append((a, elen[(a, b)]))
        tin, low, bridges, timer = {}, {}, [], 0
        root = at[0]; stack = [(root, -1, iter(adj[root]))]
        timer += 1; tin[root] = low[root] = timer
        while stack:
            u, par, it = stack[-1]; adv = False
            for v, dd in it:
                if v == par:
                    continue
                if v in tin:
                    low[u] = min(low[u], tin[v])
                else:
                    timer += 1; tin[v] = low[v] = timer
                    stack.append((v, u, iter(adj[v]))); adv = True; break
            if not adv:
                stack.pop()
                if par != -1:
                    low[par] = min(low[par], low[u])
                    if low[u] > tin[par]:
                        bridges.append((par, u, elen[(min(par, u), max(par, u))]))
        bset = {(min(a, b), max(a, b)) for a, b, _ in bridges}
        part, cid = {}, 0
        for s in tin:
            if s in part:
                continue
            stack = [s]; part[s] = cid
            while stack:
                u = stack.pop()
                for v, _ in adj[u]:
                    if (min(u, v), max(u, v)) in bset or v in part:
                        continue
                    part[v] = cid; stack.append(v)
            cid += 1
        held = {}
        for a in at:
            if a in part:
                held[part[a]] = held.get(part[a], 0) + 1
        tadj = {}
        for a, b, dd in bridges:
            tadj.setdefault(part[a], []).append((part[b], dd))
            tadj.setdefault(part[b], []).append((part[a], dd))
        parent, depth, pw, order = {}, {}, {}, []
        for s in list(tadj):
            if s in parent:
                continue
            parent[s] = -1; depth[s] = 0; stack = [s]
            while stack:
                u = stack.pop(); order.append(u)
                for v, dd in tadj.get(u, []):
                    if v not in parent:
                        parent[v] = u; depth[v] = depth[u] + 1; pw[v] = dd; stack.append(v)
        sub = {u: held.get(u, 0) for u in order}
        for u in reversed(order):
            if parent[u] != -1:
                sub[parent[u]] += sub[u]
        tot = len(at); strand, low_km = {}, 0.0
        for u in order:
            if parent[u] != -1:
                s_km = pw[u] if 0 < sub[u] < tot else 0.0
                strand[u] = s_km; low_km += s_km
        return part, parent, depth, strand, low_km, tin

    length = sum(elen[e] for e in alive)
    D = peak_dist()
    for _ in range(500):
        det = detour_of(D)
        part, parent, depth, strand, low_km, tin = bridge_info()
        cut = low_km / length if length else 1.0
        ppl = X[cnt > 0, 2].sum() / total_pop
        if det <= TD and cut <= TC and ppl >= TP and len(tin) >= len(at):
            break
        best, bestscore = None, 0.0
        Dp = D[:, at]
        for e in cand:
            if e in alive:
                continue
            a, b = e; L = elen[e]; gain = 0.0
            if det > TD:
                nd = np.minimum(Dp, np.minimum(D[:, a][:, None] + L + D[:, b][None, :],
                                                D[:, b][:, None] + L + D[:, a][None, :]))
                gain += wd * max(0.0, det - float(np.mean(nd[iu] / straight[iu]))) / (det - TD)
            if cut > TC and a in part and b in part and part[a] != part[b]:
                u, v = part[a], part[b]; s = 0.0
                du, dv = depth.get(u, 0), depth.get(v, 0); uu, vv = u, v
                while du > dv:
                    s += strand.get(uu, 0); uu = parent[uu]; du -= 1
                while dv > du:
                    s += strand.get(vv, 0); vv = parent[vv]; dv -= 1
                while uu != vv:
                    s += strand.get(uu, 0) + strand.get(vv, 0); uu = parent[uu]; vv = parent[vv]
                gain += wc * (s / length) / (cut - TC)
            if ppl < TP:
                c = cover[e]
                gain += wp * (X[c[cnt[c] == 0], 2].sum() / total_pop) / (TP - ppl)
            if a not in tin or b not in tin:
                gain += 1000
            score = gain / L
            if score > bestscore:
                bestscore, best = score, e
        if best is None:
            break
        alive.add(best); length += elen[best]; cnt[cover[best]] += 1
        D = peak_dist()

    # prune: longest / least-covering first, keep targets with small safety slack
    def ok():
        det = detour_of(peak_dist())
        _, _, _, _, low_km, tin = bridge_info()
        ln = sum(elen[e] for e in alive)
        used = set()
        for a, b in alive:
            used.add(a); used.add(b)
        return (det <= TD and low_km / ln <= TC and X[cnt > 0, 2].sum() / total_pop >= TP
                and used <= set(tin))
    order = sorted(alive, key=lambda e: -(elen[e] / (1 + X[cover[e], 2].sum() / total_pop * 20)))
    for e in order:
        if e not in alive:
            continue
        alive.discard(e); cnt[cover[e]] -= 1
        if not ok():
            alive.add(e); cnt[cover[e]] += 1
    # drop isolated non-peak nodes
    used = set(at)
    for a, b in alive:
        used.add(a); used.add(b)
    remap = {old: i for i, old in enumerate(sorted(used))}
    out_nodes = [nodes[old].tolist() for old in sorted(used)]
    out_links = [[remap[a], remap[b]] for a, b in sorted(alive)]
    ln = sum(elen[e] for e in alive)
    feas = (X[cnt > 0, 2].sum() / total_pop >= TP and detour_of(peak_dist()) <= TD)
    return {"nodes": out_nodes, "links": out_links, "peaks": [remap[a] for a in at]}, ln, feas

def solve(peaks, people):
    configs = []
    for off in [(0,0),(1.25,0),(0,1.25),(1.25,1.25),(0.6,1.9),(1.9,0.6)]:
        for div in (550.0, 700.0, 900.0):
            configs.append(dict(offset=off, div=div))
    for wd,wc,wp in [(600,1500,1500),(150,6000,6000),(300,3000,9000),(900,9000,1000)]:
        configs.append(dict(wd=wd, wc=wc, wp=wp))
    for cell,div in [(2.0,900.0),(3.0,550.0),(2.2,650.0),(2.8,800.0)]:
        configs.append(dict(cell=cell, div=div))
    best, bestlen = None, 1e18
    for cfg in configs:
        try:
            net, ln, feas = solve_once(peaks, people, **cfg)
        except Exception:
            continue
        if feas and ln < bestlen:
            best, bestlen = net, ln
    if best is None:
        best, _, _ = solve_once(peaks, people)
    return best

def main():
    city = json.load(open(sys.argv[1]))
    net = solve(city["peaks"], city["people"])
    json.dump(net, open(sys.argv[2], "w"))

if __name__ == "__main__":
    main()
