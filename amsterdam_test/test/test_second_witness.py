"""The second witness against a slow version written from the wording of the rules, on made-up streets. Usage: python test_second_witness.py"""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import ams_lib as L, second_witness as W
rng = np.random.default_rng(3); ok = {}
ch = [dict(xy=np.array([[0.0, 200.0 * i], [n, 200.0 * i]]), L=float(n)) for i, n in enumerate(rng.integers(60, 260, 25))]; net = L.Network(ch)
cs = lambda n, lo, hi: pd.DataFrame(dict(chain=rng.integers(0, 25, n), side=rng.choice([-1, 1], n), s=rng.uniform(lo, hi, n)))
trees = cs(260, 0, 250).assign(n_views=rng.integers(1, 5, 260), score=rng.uniform(.05, 1, 260)); boxes = cs(900, 0, 250).assign(r=rng.uniform(2, 25, 900), score=rng.uniform(.05, 1, 900)); reg = cs(300, 0, 250).assign(state=rng.choice(['present', 'later', 'unknown'], 300, p=[.8, .1, .1]))
C = []
for c in range(25):
    for sd in (-1, 1):
        s = np.arange(0, ch[c]['L'] + 1e-6, 1.0); h = np.zeros((len(s), 12))
        for _ in range(rng.integers(0, 5)): a, b = rng.uniform(0, ch[c]['L']), rng.uniform(0, 12); d = np.hypot(s[:, None] - a, np.arange(1, 13)[None] - b); h = np.maximum(h, np.where(d < rng.uniform(1, 5), rng.uniform(1, 12), 0))
        C.append(pd.DataFrame(dict(chain=c, side=sd, s=s, **{f'c{q}': (h >= q).sum(1) for q in (2, 3, 5)})))
C = pd.concat(C, ignore_index=True); photos = np.vstack([net.points(c, np.arange(0, ch[c]['L'], 8.0))[0] for c in range(25)]); photos = photos[rng.random(len(photos)) > .15]
K = W.kerb(net, range(25), photos)
# kerb: every metre at least 10 m from the ends with a photo within 10 m, on both sides
n = sum(2 for c in range(25) for s in np.arange(10, ch[c]['L'] - 10 + 1e-9) if min(math.dist((s, 200.0 * c), p) for p in photos) <= 10.0); ok['kerb'] = n == len(K)


def slow(c, sd, s, S, far, can, h):
    near = lambda T: any(t.chain == c and t.side == sd and abs(t.s - s) < S for t in T.itertuples())
    if near(trees[trees.n_views >= 2]): return 'tree'
    g = C[(C.chain == c) & (C.side == sd) & ((C.s - s).abs() <= S + 1e-6)]; share = g[f'c{h}'].sum() / (12 * len(g)); return 'empty' if not near(boxes[boxes.r <= far]) and share <= can else 'unsure'


bad = 0
for S, far, can, h in ((12.0, 20.0, .10, 3), (8.0, 20.0, .10, 3), (12.0, 15.0, .05, 2), (15.0, 20.0, .20, 5)):
    A = W.labels(K, trees, boxes, C, S, far=far, can=can, h=h)
    for i in rng.choice(len(K), 600, replace=False): bad += slow(K.chain[i], K.side[i], K.s[i], S, far, can, h) != A.label[i]
ok['labels'] = bad == 0
# check against the register: sides with a present tree, no unknown tree within S
y, use = W.reference(K, reg, 12.0); P = reg[reg.state == 'present']; U = reg[reg.state == 'unknown']; bad = 0
for i in rng.choice(len(K), 600, replace=False):
    f = lambda T: T[(T.chain == K.chain[i]) & (T.side == K.side[i])].s.values; p, u = f(P), f(U); bad += (bool(use[i]), bool(y[i]) if use[i] else None) != (len(p) > 0 and not (abs(u - K.s[i]) < 12).any(), (not (abs(p - K.s[i]) < 12).any()) if use[i] else None)
ok['truly empty'] = bad == 0
# Eq. (3): with the dependence K that was counted, it must return the counted share exactly
A = W.labels(K, trees, boxes, C); A['y'], A['unit'] = y, K.chain.values; r, _ = W.check(A[use], nb=50); o = 1 - r['by_chance']; both = A[use & A.photos & A.low]
ok['Eq. (3)'] = abs(1 / (1 + o / (1 - o) * r['dependence_K'] * r['photos_miss_F'] * r['canopy_miss_G'] / r['both_silent_if_empty_E']) - both.y.mean()) < 1e-9
ok['shares add up'] = abs(sum(r[c + '_kerb'] for c in ('tree', 'empty', 'unsure')) - 1) < 1e-9 and abs(r['empty_kerb'] + r['unsure_kerb'] - r['old_kerb']) < 1e-9 and bool((A[A.label == 'empty'].photos & A[A.label == 'empty'].low).all())
print(ok, f'{len(K)} m of made-up kerb: ' + ', '.join(f"{c} {r[c + '_kerb']:.2f}" for c in ('tree', 'empty', 'unsure'))); sys.exit(not all(ok.values()))
