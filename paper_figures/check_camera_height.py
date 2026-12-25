"""Does a camera height of 3.0 m fit the Pasadena panoramas? A check that needs no camera positions.

The camera drives between the two rows of trees that line a street, so the distance across the street between opposite trees
on the map is proportional to the assumed camera height. The same distance in the city inventory does not depend on it.
For every pair of opposite inventory records the script compares the two and reports the median ratio (map / inventory).
A ratio of 1 means that 3.0 m fits; 2.5 m would have given 0.83 times the map distance.
Added after all results of the paper were known. Usage: python check_camera_height.py [results folder]"""
import json, math, os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
R = 6371008.8
en = lambda la, lo: np.c_[np.radians(np.asarray(lo)+118.13)*R*math.cos(math.radians(34.15)), np.radians(np.asarray(la)-34.15)*R]
G = pd.read_csv(os.path.join(RES, 'pas_test_gt.csv')); T = pd.read_csv(os.path.join(RES, 'pas_student_test_trees.csv'))
g, t = en(G.lat, G.lng), en(T.lat, T.lng); kg = cKDTree(g)

def row_direction(i):
    """Direction of the row of trees at record i: the line through it that holds most records within 35 m (at least 3 within 1.5 m of the line)."""
    d = g[[j for j in kg.query_ball_point(g[i], 35) if j != i]] - g[i]; d = d[np.hypot(*d.T) > 3]; best = (0, None)
    for a in np.radians(np.arange(0, 180, 3)):
        u = np.array([math.cos(a), math.sin(a)]); c = int((np.abs(d @ np.array([-u[1], u[0]])) < 1.5).sum()) if len(d) else 0
        if c > best[0]: best = (c, u)
    return best[1] if best[0] >= 3 else None

direction = [row_direction(i) for i in range(len(g))]; pairs = []
for i, u in enumerate(direction):
    if u is None: continue
    n = np.array([-u[1], u[0]]); c = []
    for j in kg.query_ball_point(g[i], 32):
        if j <= i or direction[j] is None: continue
        d = g[j]-g[i]
        if abs(d @ u) < 3 and 10 <= abs(d @ n) <= 30 and abs(direction[j] @ u) > 0.97: c.append((abs(d @ n), j))
    if c: pairs.append((i, min(c)[1]))

def ratios(scale=1.0, radius=6.0):
    """Map distance / inventory distance across the street for every pair whose two trees are both mapped within `radius`.
    `scale` stretches the map across the street, as a camera height of 3.0 m x scale would."""
    k = cKDTree(t); out = []
    for i, j in pairs:
        u = direction[i]; n = np.array([-u[1], u[0]]); mid = (g[i]+g[j])/2; near = k.query_ball_point(mid, abs((g[j]-g[i]) @ n)/2+12)
        if not near: continue
        q = t[near]-mid; q = q + np.outer(q @ n*(scale-1), n) + mid; loc = []
        for e in (i, j):
            dist = np.hypot(*(q-g[e]).T); m = dist.argmin(); loc.append(q[m] if dist[m] <= radius else None)
        if loc[0] is None or loc[1] is None or np.allclose(loc[0], loc[1]): continue
        out.append(abs((loc[1]-loc[0]) @ n)/abs((g[j]-g[i]) @ n))
    return np.array(out)

if __name__ == '__main__':
    rng = np.random.default_rng(1); out = dict(opposite_pairs=len(pairs), median_distance_m=round(float(np.median([abs((g[j]-g[i]) @ np.array([-direction[i][1], direction[i][0]])) for i, j in pairs])), 1), by_radius={})
    for rad in (4, 6, 8):
        r = ratios(1.0, rad); b = [np.median(rng.choice(r, len(r))) for _ in range(2000)]
        out['by_radius'][rad] = dict(n=len(r), median_ratio=round(float(np.median(r)), 3), ci95=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])], ratio_if_2p5_m=round(float(np.median(ratios(2.5/3, rad))), 3))
    print(json.dumps(out, indent=1)); json.dump(out, open('camera_height_check.json', 'w'), indent=1)
