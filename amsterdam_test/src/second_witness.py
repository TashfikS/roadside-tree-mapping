"""A second witness for empty kerb: the photo map and a satellite canopy height map, read together.

The tree map is not changed. Every metre of kerb gets one of three labels:
  tree     a tree seen in two or more photos stands within S metres along that side (the published map)
  empty    no photo within 20 m shows even a doubtful tree there, and canopy of 3 m or more covers at most 10 % of the ground
           (S metres either way along the street, 1 to 12 m beside its line; one crown 6 m wide covers 11 % of it at S = 12 m)
  unsure   the rest: the published map calls it empty, but one of the two witnesses disagrees
There is nothing to train, and all settings are the same in every city. The register is used only to check the labels.

Eq. (3) of the paper: if photos miss a share F of the occupied kerb, canopy misses a share G, and both miss K*F*G of it, the
odds that kerb on which both see nothing is truly empty are (1 - occ) / occ * E / (K * F * G), E being the share of truly
empty kerb on which both see nothing. K = 1 if the two fail independently of each other.

Usage: python second_witness.py FOLDER [ROLE] [CANOPY.csv.gz]     (the folder that ams_score.py reads)"""
import json, math, os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_lib as L

S_MAIN, FAR, CAN_H, CAN_MAX = 12.0, 20.0, 3, 0.10
SEED, NB = 20261225, 2000


# ------------------------------------------------------------------ kerb and what each witness says about it
def groups(K): return K.groupby(['chain', 'side']).indices.items()


def kerb(net, keep, photo_xy):
    """Every photographed metre on both sides of the kept streets, at least 10 m from their ends. No register is involved."""
    kd, rows = cKDTree(np.asarray(photo_xy, float)), []
    for c in keep:
        g = np.arange(L.END_MARGIN, net.L[c] - L.END_MARGIN + 1e-9, L.GRID)
        if len(g) == 0: continue
        xy = net.points(c, g)[0]; ok = kd.query(xy)[0] <= L.PHOTO_REACH
        for sd in (-1, 1): rows.append(pd.DataFrame(dict(chain=c, side=sd, s=g, x=xy[:, 0], y=xy[:, 1]))[ok])
    return pd.concat(rows, ignore_index=True)


def nearest(K, T):
    """Distance along the street from every metre to the nearest entry of T (chain, side, s) on the same side."""
    out = np.full(len(K), np.inf); G = {k: g.s.values for k, g in T[T.chain >= 0].groupby(['chain', 'side'])}; s = K.s.values
    for k, i in groups(K):
        if k in G: out[i] = L.nearest_on_side(G[k], s[i])
    return out


def canopy_share(K, C, w=S_MAIN, h=CAN_H):
    """Share of the ground 1 to 12 m beside the street, within w metres along it, under canopy of at least h metres.
    C: chain, side, s, c3 (number of the 12 samples across that are at least 3 m high), one row per metre."""
    out = np.full(len(K), np.nan); G = {k: g for k, g in C.sort_values(['chain', 'side', 's']).groupby(['chain', 'side'])}; s = K.s.values
    for k, i in groups(K):
        g = G.get(k)
        if g is None: continue
        t, cs = g.s.values, np.r_[0, np.cumsum(g[f'c{h}'].values)]; a, b = np.searchsorted(t, s[i] - w - 1e-6), np.searchsorted(t, s[i] + w + 1e-6, 'right'); out[i] = (cs[b] - cs[a]) / (12.0 * np.maximum(b - a, 1))
    return out


def labels(K, trees, boxes, C, S=S_MAIN, far=FAR, can=CAN_MAX, h=CAN_H):
    """trees: merged map with n_views; boxes: every single box with its distance r from the camera; both with chain, side, s."""
    old = nearest(K, trees[trees.n_views >= L.VIEWS_GAP]) >= S; photos = nearest(K, boxes[boxes.r <= far]) >= S; share = canopy_share(K, C, S, h)
    if np.isnan(share).any(): raise ValueError('canopy height is missing beside some streets')
    low = share <= can; return pd.DataFrame(dict(old=old, photos=old & photos, low=low, label=np.where(~old, 'tree', np.where(photos & low, 'empty', 'unsure')), canopy=share), index=K.index)


# ------------------------------------------------------------------ check against the register
def sums(A):
    """Metres per unit. A: unit, y (truly empty), label, photos, low."""
    g = A.groupby('unit'); T = pd.DataFrame(dict(n=g.size(), y=g.y.sum())); one = lambda m: A[m].groupby('unit').size()
    for c in ('tree', 'empty', 'unsure'): T['n_' + c], T['y_' + c] = one(A.label == c), one((A.label == c) & A.y)
    T['n_ph'], T['y_ph'], T['n_low'], T['y_low'] = one(A.photos), one(A.photos & A.y), one(A.low), one(A.low & A.y)
    T['both'], T['y_both'] = one(A.photos & A.low), one(A.photos & A.low & A.y); return T.fillna(0.0)


def ratios(t):
    d = lambda a, b: a / b if b else float('nan'); occ = t['n'] - t['y']; fo, yo = t['n_empty'] + t['n_unsure'], t['y_empty'] + t['y_unsure']
    F, G, B, E = d(t['n_ph'] - t['y_ph'], occ), d(t['n_low'] - t['y_low'], occ), d(t['both'] - t['y_both'], occ), d(t['y_both'], t['y'])
    r = dict(km=t['n'] / 1000, by_chance=d(t['y'], t['n']), old_kerb=d(fo, t['n']), old_truly_empty=d(yo, fo), old_found=d(yo, t['y']))
    for c in ('empty', 'unsure', 'tree'): r[c + '_kerb'], r[c + '_truly_empty'], r[c + '_found'] = d(t['n_' + c], t['n']), d(t['y_' + c], t['n_' + c]), d(t['y_' + c], t['y'])
    r.update(gain=r['empty_truly_empty'] - r['old_truly_empty'], photos_kerb=d(t['n_ph'], t['n']), photos_truly_empty=d(t['y_ph'], t['n_ph']), photos_found=d(t['y_ph'], t['y']),
             canopy_kerb=d(t['n_low'], t['n']), canopy_truly_empty=d(t['y_low'], t['n_low']), canopy_found=d(t['y_low'], t['y']),
             photos_miss_F=F, canopy_miss_G=G, both_miss=B, both_silent_if_empty_E=E, dependence_K=d(B, F * G))
    r['eq3_if_independent'] = d(1.0, 1.0 + d(occ, t['y']) * d(F * G, E)) if F == F else float('nan'); return r


def interval(T, fun, nb=NB, seed=SEED):
    """95 % interval of every number in fun(totals), from resamples of whole units."""
    rng = np.random.default_rng(seed); A = T.values.astype(float); n = len(A); v = pd.DataFrame([fun(dict(zip(T.columns, A[rng.integers(0, n, n)].sum(0)))) for _ in range(nb)])
    return {c: [float(np.nanpercentile(v[c], 2.5)), float(np.nanpercentile(v[c], 97.5))] for c in v}


def check(A, nb=NB):
    T = sums(A); out = ratios(T.sum().to_dict()); out['ci95'] = interval(T, ratios, nb); out['units'] = int(len(T)); return out, T


# ------------------------------------------------------------------ Amsterdam tables
def amsterdam(folder, role='test', canopy='canopy.csv.gz'):
    """Everything that is needed for one role of a run of the Kaggle job, from its raw tables."""
    import ams_score as Q
    from ams_state import tree_states
    ph, det, ch, reg, fel = Q.load(folder); net = L.Network(ch); H, _ = Q.drive_heights(ph, det); det['h'] = det.drive.map(H.set_index('drive').height).values
    M = Q.make_map(det[det.role == role].reset_index(drop=True), det.h.values[det.role == role], net); r = L.ground_range(det.dep.values, det.h.values); m = (det.role == role).values & np.isfinite(r) & (r <= FAR)
    d = det[m]; b = net.assign(L.place(d[['cx', 'cy']].values, d.az.values, r[m])); b['r'], b['score'] = r[m], d.score.values
    t = tree_states(reg, fel, ph[['x', 'y']].values, ph.date.values); t = pd.concat([t, net.assign(t[['x', 'y']].values)], axis=1)
    keep = [i for i, c in enumerate(ch) if c['role'] == role]; K = kerb(net, keep, ph.loc[ph.role == role, ['x', 'y']].values); K['unit'] = [ch[c]['nb'] for c in K.chain]
    f = canopy if os.path.exists(canopy) else os.path.join(folder, canopy); C = pd.read_csv(f); return dict(K=K, trees=M, boxes=b[b.chain >= 0].reset_index(drop=True), C=C[C.chain.isin(keep)], states=t, net=net)


def reference(K, states, S):
    """Truly empty: no present tree within S on that side. Kerb is checked on sides with at least one present tree, away from trees of unknown state."""
    P = states[(states.state == 'present') & (states.chain >= 0)]; has = pd.MultiIndex.from_frame(K[['chain', 'side']]).isin(pd.MultiIndex.from_frame(P[['chain', 'side']].drop_duplicates()))
    return nearest(K, P) >= S, has & (nearest(K, states[states.state == 'unknown']) >= S)


def run(D, S=S_MAIN, nb=NB, **kw):
    y, ok = reference(D['K'], D['states'], S); A = labels(D['K'], D['trees'], D['boxes'], D['C'], S, **kw); A['y'], A['unit'] = y, D['K'].unit.values; return check(A[ok], nb) + (A, ok)


if __name__ == '__main__':
    folder, role = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'test'); D = amsterdam(folder, role, *(sys.argv[3:4])); out = {}
    for S in (8.0, 10.0, 12.0, 15.0): out[f'S{S:.0f}'] = run(D, S)[0]
    for n, kw in (('canopy_5pct', dict(can=.05)), ('canopy_20pct', dict(can=.20)), ('canopy_2m', dict(h=2)), ('canopy_5m', dict(h=5)), ('photos_to_15m', dict(far=15.0))): out[n] = run(D, nb=200, **kw)[0]
    json.dump(out, open(os.path.join(folder, f'witness_{role}.json'), 'w'), indent=1); r = out['S12']; c = r['ci95']; p = lambda k: f"{100 * r[k]:.0f}% ({100 * c[k][0]:.0f}-{100 * c[k][1]:.0f})"
    print(f"{r['km']:.0f} km in {r['units']} neighbourhoods; truly empty by chance {p('by_chance')}"); print(f"published map: calls {p('old_kerb')} of the kerb empty, truly empty {p('old_truly_empty')}")
    for k in ('empty', 'unsure', 'tree'): print(f"  {k:7s} {p(k + '_kerb')} of the kerb, truly empty {p(k + '_truly_empty')}, holds {p(k + '_found')} of all empty kerb")
    print(f"gain {100 * r['gain']:.0f} points ({100 * c['gain'][0]:.0f} to {100 * c['gain'][1]:.0f}); photos alone {p('photos_truly_empty')}, canopy alone {p('canopy_truly_empty')}"); print(f"both miss {r['dependence_K']:.2f} ({c['dependence_K'][0]:.2f}-{c['dependence_K'][1]:.2f}) times as often as if independent")
