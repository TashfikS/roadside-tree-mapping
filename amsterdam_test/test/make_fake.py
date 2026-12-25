"""A made-up city in the same tables as the Kaggle job, with known answers, to test the scoring code. Not data."""
import json, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import ams_lib as L

def make(folder, p_big=0.8, p_small=0.35, h_true=(2.2, 2.7), n_test=14, seed=3, false_per_photo=0.25, spacing=17.0):
    os.makedirs(folder, exist_ok=True); r = np.random.default_rng(seed); chains, photos, trees, fel = [], [], [], []; pid = 0; tid = 1000; north = 0.39
    roles = ['test'] * n_test + ['setup'] * 3 + ['train'] * 3
    for k, role in enumerate(roles):
        nb = f'{role[0].upper()}{k:02d}'; ox, oy = 120000 + (k % 6) * 2000.0, 480000 + (k // 6) * 2000.0; veh = 'A' if k % 4 else 'B'
        for j in range(18):
            horiz = j % 2 == 0; n = r.integers(12, 26); s = np.arange(n) * 10.0; base = np.c_[ox + s, np.full(n, oy + j * 60.0)] if horiz else np.c_[np.full(n, ox + 400 + j * 60.0), oy + s]
            chains.append(dict(cid=len(chains), name=f'{nb}-{j}', kind='RB', nb=nb, role=role, xy=base.tolist())); Lc = s[-1]; u = (base[1] - base[0]) / 10.0; nrm = np.array([-u[1], u[0]])
            date = pd.Timestamp('2025-06-10') + pd.Timedelta(days=int(r.integers(0, 120)))
            for q in np.arange(2.0, Lc, 10.0):
                c = base[0] + u * q + nrm * r.normal(0.5, 0.3); head = (math.degrees(math.atan2(u[0], u[1])) - north) % 360
                photos.append((pid, f'{veh}_{nb}_{pid:06d}', f'{veh}_{nb}', veh, str(date.date()), c[0], c[1], north, head, nb, role)); pid += 1
            for sd in (1, -1):
                if r.random() < 0.15: continue
                x = r.uniform(0, spacing)
                while x < Lc:
                    if r.random() < 0.86:
                        small = r.random() < 0.25; yr = int(r.choice([2015, 2021, 2023]) if small else r.integers(1950, 2010)); kind = 'Boom vrij uitgroeiend'; z = r.random(); pos = base[0] + u * x + nrm * sd * r.uniform(4, 8); st = 'present'
                        if z < 0.03: yr, st = 2026, 'later'
                        elif z < 0.05: kind, st = 'Stobbe', 'vacant'; fel.append((tid, pos[0], pos[1], tid, None, 'Vellen (boom verwijderen)', '2024-11-02', None))
                        elif z < 0.06: yr, st = 2025, 'unknown'
                        elif z < 0.07: kind = 'Stobbe'; fel.append((tid, pos[0], pos[1], tid, None, 'Vellen (boom verwijderen)', '2026-02-02', None))
                        stood = st == 'present' or (st == 'unknown' and r.random() < .5)
                        trees.append((tid, pos[0], pos[1], kind, yr, 'a. tot 6 m.' if small else 'd. 12 tot 15 m.', stood, small, st)); tid += 1
                    x += spacing * r.uniform(.8, 1.2)
    P = pd.DataFrame(photos, columns=['pid', 'pano', 'drive', 'vehicle', 'date', 'x', 'y', 'north', 'yaw', 'nb', 'role']); T = pd.DataFrame(trees, columns=['id', 'x', 'y', 'kind', 'year', 'height', 'stood', 'small', 'true_state'])
    T['found'] = r.random(len(T)) < np.where(T.small, p_small, p_big)                      # a tree is recognisable or not in all of its photos
    det = []; X = T[T.stood][['x', 'y']].values; ok = T[T.stood].found.values; from scipy.spatial import cKDTree; kd = cKDTree(X)
    for q in P.itertuples():
        h = h_true[0] if q.vehicle == 'A' else h_true[1]
        for j in kd.query_ball_point((q.x, q.y), 24.0):
            if not ok[j] or r.random() > 0.9: continue
            d = X[j] - (q.x, q.y); D = np.hypot(*d); az = (math.degrees(math.atan2(d[0], d[1])) - north - q.yaw + 180) % 360 + r.normal(0, .4); y1 = 416 + math.atan(h / D) * 832 / math.pi + r.normal(0, 2.5)
            c = (az % 360) / 360 * 1664; w = 60; det.append((q.pid, c - w, 100, c + w, y1, r.uniform(.15, .9)))
        for _ in range(r.poisson(false_per_photo)): c = r.uniform(80, 1580); det.append((q.pid, c - 50, 100, c + 50, 416 + r.uniform(30, 150), r.uniform(.05, .3)))
    pd.DataFrame(det, columns=['pid', 'x0', 'y0', 'x1', 'y1', 'score']).to_csv(f'{folder}/detections.csv.gz', index=False)
    P.to_csv(f'{folder}/photos.csv.gz', index=False); T[['id', 'x', 'y', 'kind', 'year', 'height']].to_csv(f'{folder}/register.csv.gz', index=False)
    pd.DataFrame(fel, columns=['id', 'x', 'y', 'boomId', 'boomNieuwId', 'decision', 'kapmaatregelDatumUitgevoerd', 'plantmaatregelDatumUitgevoerd']).to_csv(f'{folder}/felling.csv.gz', index=False)
    json.dump(chains, open(f'{folder}/chains.json', 'w'))
    # canopy samples: crowns of 3 m radius (big trees) or 1 m (small ones), 4 years old
    C = []; big = T[T.stood & ~T.small][['x', 'y']].values; kb = cKDTree(big)
    net = L.Network([dict(xy=np.array(c['xy']), L=float((len(c['xy']) - 1) * 10)) for c in chains])
    for ci, c in enumerate(chains):
        if c['role'] == 'train': continue
        s = np.arange(0, net.L[ci] + .1, 1.0); xy, u = net.points(ci, s)
        for sd in (1, -1):
            off = np.arange(1, 13)[None, :, None] * sd; pts = xy[:, None] + off * np.stack([-u[:, 1], u[:, 0]], -1)[:, None]; hit = (kb.query(pts.reshape(-1, 2))[0] <= 3).reshape(len(s), 12).sum(1)
            C.append(pd.DataFrame(dict(chain=ci, side=sd, s=s, c2=hit, c3=hit, c5=hit)))
    pd.concat(C).to_csv(f'{folder}/canopy.csv.gz', index=False); T.to_csv(f'{folder}/truth.csv', index=False); return P, T
if __name__ == '__main__': make(sys.argv[1])
