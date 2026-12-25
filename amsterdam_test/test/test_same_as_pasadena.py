"""The Amsterdam code must give the same answers as the Pasadena code on the same input. Usage: python test_same_as_pasadena.py REPO"""
import math, os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'), os.path.dirname(os.path.abspath(__file__))]
import ams_lib as L
R = sys.argv[1]; rng = np.random.default_rng(1)
s = open(f'{R}/src/pas_e2.py').read(); g = dict(np=np, pd=pd, math=math); exec(s[s.index('lat0 = 34.15; R = 6371008.8'):s.index('def evaluate(')], g)
base = rng.uniform(0, 900, (2000, 2)); pts = np.repeat(base, 3, 0) + rng.normal(0, 1.6, (6000, 2)); sc = rng.uniform(.05, .95, 6000)
lat, lon = pts[:, 1] / g['R'] * 180 / math.pi + 34.15, pts[:, 0] / (g['R'] * math.cos(math.radians(34.15))) * 180 / math.pi - 118.13
A, B = g['merge'](pd.DataFrame(dict(tlat=lat, tlon=lon, score=sc)), radius=5.0), L.merge(pts, sc, 5.0)
ok = [len(A) == len(B) and np.abs(g['enu'](A.lat.values, A.lng.values) - B[['x', 'y']].values).max() < 1e-6 and (A.n_views.values == B.n_views.values).all()]
s = open(f'{R}/src/pas_gaps.py').read(); h = dict(np=np, END_MARGIN=10.0, GRID=1.0); exec(s[s.index('def plantable_mask'):s.index('def runs_count')], h); bad = 0
for _ in range(500):
    n = rng.uniform(25, 400); sv = np.sort(rng.uniform(0, n, rng.integers(0, 30))); S = rng.choice([8, 10, 12, 15]); q, m = h['plantable_mask'](sv, n, S); bad += int((m != (L.nearest_on_side(sv, q) >= S)).sum())
ok.append(bad == 0); ch = []
for k in range(60):
    p = np.array([rng.uniform(0, 1500, 2)]); a = rng.uniform(0, 2 * math.pi)
    for _ in range(rng.integers(5, 25)): a += rng.normal(0, .15); p = np.vstack([p, p[-1] + 9.0 * np.array([math.sin(a), math.cos(a)])])
    ch.append(dict(xy=p, L=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())))
seg = [(c, q['xy'][j], q['xy'][j + 1], j * 9.0) for c, q in enumerate(ch) for j in range(len(q['xy']) - 1)]
f = dict(np=np, pd=pd, math=math, seg=seg, kd=cKDTree(np.array([(a + b) / 2 for _, a, b, _ in seg])), ASSIGN_MAX=12.0); exec(s[s.index('def assign(T):'):s.index('def plantable_mask')], f)
T = rng.uniform(0, 1500, (4000, 2)); o, m = f['assign'](T), L.Network(ch).assign(T); ok.append(bool((o.chain.values == m.chain.values).all() and (o.side.values == m.side.values).all() and np.nanmax(np.abs(o.s - m.s)) < 1e-6))
P, G = pd.read_csv(f'{R}/results/pas_student_test_trees.csv'), pd.read_csv(f'{R}/results/pas_test_gt.csv'); E = 6371000.0
en = lambda la, lo: np.c_[np.radians(np.asarray(lo, float) + 118.13) * E * math.cos(math.radians(34.15)), np.radians(np.asarray(la, float) - 34.15) * E]
ap, rc = L.ap_metric(en(P.lat, P.lng), P.score, en(G.lat, G.lng), G['diff'].astype(bool)); ok.append(abs(ap - .6405) < 5e-4 and abs(rc - .8513) < 5e-4)
print(dict(zip(('merged trees', 'empty kerb', 'street and side', 'map score'), ok)), f'AP {ap:.4f}, recall {rc:.4f} on the published Pasadena map (0.6405, 0.8513)'); sys.exit(not all(ok))
