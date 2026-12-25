"""Scores the Amsterdam map against the city's tree register. Rules: protocols/ams_prereg.md (fixed before any result).

Usage: python ams_score.py FOLDER [detections.csv.gz] [tag]
Reads the tables that the Kaggle job writes (photos, detections, chains, register, felling, and where present depth pairs
and canopy) and writes results_<tag>.json, neighbourhoods_<tag>.csv, kerb_<tag>.csv.gz, map_<tag>.csv.gz, trees_<tag>.csv.gz.
"""
import json, math, os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_lib as L
from ams_state import tree_states

SEED, NB = 20261225, 2000
PAS_FALSE, PAS_K, PAS_H = 0.164, 0.44, 3.0     # Pasadena: false-gap share at S = 12 m, depth scale factor, camera height
MIN_PAIRS = 40                                 # pairs in the peak below which a drive takes the height of its vehicle type
MATCH = 4.0                                    # m; a register tree counts as found if a mapped tree lies within this


# ---------------------------------------------------------------- tables
def load(folder, det_file='detections.csv.gz'):
    p = lambda n: os.path.join(folder, n)
    ph = pd.read_csv(p('photos.csv.gz'), dtype=dict(pano=str, drive=str, nb=str, role=str, vehicle=str)).sort_values('pid').reset_index(drop=True)
    det = pd.read_csv(p(det_file)); det = det[det.pid.isin(ph.pid)].reset_index(drop=True)
    ch = json.load(open(p('chains.json')))
    for c in ch: c['xy'] = np.array(c['xy'], float); c['L'] = float(np.linalg.norm(np.diff(c['xy'], axis=0), axis=1).sum())
    reg = pd.read_csv(p('register.csv.gz'), dtype=dict(kind=str, height=str), low_memory=False)
    fel = pd.read_csv(p('felling.csv.gz'), dtype=str, low_memory=False)
    fel['x'], fel['y'] = pd.to_numeric(fel.x, errors='coerce'), pd.to_numeric(fel.y, errors='coerce')
    q = ph.set_index('pid').loc[det.pid]
    az, dep = L.box_angles(det.x0, det.x1, det.y1, q.yaw.values)
    det['az'], det['dep'] = (az + q.north.values) % 360.0, dep           # `north`: true north in the national grid, deg
    det['cx'], det['cy'], det['role'], det['nb'], det['drive'] = q.x.values, q.y.values, q.role.values, q.nb.values, q.drive.values
    return ph, det, ch, reg, fel


# ---------------------------------------------------------------- camera height from photo overlap, per drive
def drive_heights(ph, det):
    """One height per drive from its own photos; a drive with too few pairs takes the height found from the pooled pairs of
    all drives of the same vehicle type (told by the form of the photo names)."""
    rows, pool = [], {}
    for dr, g in ph.groupby('drive', sort=True):
        d = det[det.drive == dr]; pos = pd.Series(np.arange(len(g)), index=g.pid.values)
        h = L.overlap_heights(g[['x', 'y']].values, pos.loc[d.pid].values, d.az.values, d.dep.values, d.score.values) if len(d) else np.zeros(0)
        m, k = L.peak_height(h); v = g.vehicle.iloc[0]; pool.setdefault(v, []).append(h); rows.append(dict(drive=dr, vehicle=v, photos=len(g), pairs=len(h), in_peak=k, own=m))
    R = pd.DataFrame(rows); R['from_own_photos'] = R.own.notna() & (R.in_peak >= MIN_PAIRS)
    P = {v: L.peak_height(np.concatenate(x)) for v, x in pool.items()}; allp = L.peak_height(np.concatenate([np.concatenate(x) for x in pool.values()]))
    P = {v: (m if k >= MIN_PAIRS else allp[0], k) for v, (m, k) in P.items()}
    R['height'] = np.where(R.from_own_photos, R.own, R.vehicle.map({v: m for v, (m, _) in P.items()})); assert R.height.notna().all(), 'camera height could not be found from the photos'
    return R, P


# ---------------------------------------------------------------- the map
def make_map(det, height, net, factor=1.0, rmax=L.RANGE_MAX):
    """Merged trees per role (test, setup, train are kept apart), with street, side and distance along it."""
    r = L.ground_range(det.dep.values, height * factor); ok = np.isfinite(r) & (r <= rmax); out = []
    d = det[ok]; xy = L.place(d[['cx', 'cy']].values, d.az.values, r[ok])
    for role in sorted(d.role.unique()):
        m = (d.role == role).values; t = L.merge(xy[m], d.score.values[m]); t['role'] = role; out.append(t)
    T = pd.concat(out, ignore_index=True)
    return pd.concat([T, net.assign(T[['x', 'y']].values)], axis=1)


def kerb(net, ph, trees, M, ci, views, unknown_as=None):
    """Kerb table of all roles; `views`: minimum number of photos that show a mapped tree."""
    P, U = trees[trees.state == 'present'], trees[trees.state == 'unknown']
    if unknown_as == 'present': P, U = pd.concat([P, U]), U.iloc[:0]
    if unknown_as == 'absent': U = U.iloc[:0]
    out = []
    for role in ('test', 'setup', 'train'):
        keep = ci.index[ci.role == role].values; q = ph[ph.role == role]
        if len(q) == 0 or len(keep) == 0: continue
        kd = cKDTree(q[['x', 'y']].values); m = M[(M.role == role) & (M.n_views >= views)]
        seen = lambda c, g: kd.query(net.points(c, g)[0])[0] <= L.PHOTO_REACH
        near = lambda A: A[A.chain.isin(keep)]
        K = L.kerb_table(net, seen, keep, near(P), near(U), near(m), near(trees[trees.state == 'later']))
        if len(K): K['role'] = role; K['nb'] = ci.nb.loc[K.chain].values; out.append(K)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- statistics
def boot(per, fun, nb=NB, seed=SEED):
    """95% interval of fun(sum over neighbourhoods), resampling whole neighbourhoods. per: DataFrame of sums, one row each."""
    rng = np.random.default_rng(seed); A = per.values.astype(float); n = len(A); v = []
    for _ in range(nb):
        s = A[rng.integers(0, n, n)].sum(0); v.append(fun(dict(zip(per.columns, s))))
    v = np.array(v, float); return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def gap_block(K, S, flag=None, names=('empty_share', 'flagged_share', 'found', 'truly_empty', 'empty_if_not_flagged', 'false_share', 'lift', 'F1')):
    per = pd.DataFrame({nb: L.gap_scores(g, S, flag) for nb, g in K.groupby('nb')}).T
    out = L.ratios(per.sum().to_dict()); out['ci95'] = {n: boot(per, lambda t, n=n: L.ratios(t)[n]) for n in names}
    return out, per


def nearest(A, B):
    if len(B) == 0: return np.full(len(A), np.inf)
    return cKDTree(np.asarray(B, float)).query(np.asarray(A, float))[0] if len(A) else np.zeros(0)


def bearing_pairs(ph, det, trees, dmax=25.0, tol=2.5, clear=6.0, min_score=0.25):
    """Detections that can only be one register tree, judged by direction alone, so that the match does not depend on any
    computed distance: exactly one present tree within `tol` deg and `dmax` m, no other register tree within `clear` deg."""
    X = trees[trees.state.isin(['present', 'unknown'])].reset_index(drop=True); kd = cKDTree(X[['x', 'y']].values); rows = []
    d = det[det.score >= min_score]
    for pid, g in d.groupby('pid'):
        c = g[['cx', 'cy']].values[0]; j = np.array(kd.query_ball_point(c, dmax), int)
        if len(j) == 0: continue
        v = X[['x', 'y']].values[j] - c; D = np.hypot(v[:, 0], v[:, 1]); A = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360.0
        for i, az in zip(g.index, g.az.values):
            df = np.abs((A - az + 180.0) % 360.0 - 180.0); k = np.where(df <= clear)[0]
            if len(k) == 1 and df[k[0]] <= tol and X.state.values[j[k[0]]] == 'present' and D[k[0]] >= 2.0:
                rows.append((i, pid, int(j[k[0]]), float(D[k[0]]), float((az - A[k[0]] + 180.0) % 360.0 - 180.0)))
    R = pd.DataFrame(rows, columns=['det', 'pid', 'tree', 'survey_m', 'bearing_diff'])
    return R


def distance_block(R, col, ref='survey_m'):
    e = (R[col] - R[ref]).abs(); q = R[col] / R[ref]; rng = np.random.default_rng(SEED); nbs = R.nb.unique(); by = {n: np.where(R.nb.values == n)[0] for n in nbs}; a, b = [], []
    for _ in range(NB):
        i = np.concatenate([by[n] for n in rng.choice(nbs, len(nbs))]); a.append(np.median(e.values[i])); b.append(np.median(q.values[i]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(n=len(R), trees=int(R.tree.nunique()), median_error_m=float(e.median()), median_error_ci95=ci(a), median_ratio=float(q.median()), median_ratio_ci95=ci(b),
                within_2m=float((e <= 2).mean()), by_distance={f'{lo}-{hi} m': dict(n=int(m.sum()), median_error_m=float(e[m].median()), median_ratio=float(q[m].median()))
                                                               for lo, hi in ((2, 5), (5, 10), (10, 15), (15, 20), (20, 25)) for m in [R[ref].between(lo, hi, inclusive='left')] if m.sum() >= 20})


# ---------------------------------------------------------------- main
def score(folder, det_file='detections.csv.gz', tag='A', quick=False):
    ph, det, ch, reg, fel = load(folder, det_file); net = L.Network(ch); out = {'tag': tag}
    ci = pd.DataFrame(dict(nb=[c['nb'] for c in ch], role=[c['role'] for c in ch], L=[c['L'] for c in ch]))
    # ---- reference on the photo days
    trees = tree_states(reg, fel, ph[['x', 'y']].values, ph.date.values)
    trees = pd.concat([trees, net.assign(trees[['x', 'y']].values)], axis=1); trees['nb'] = [ci.nb[c] if c >= 0 else '' for c in trees.chain]
    trees['role'] = [ci.role[c] if c >= 0 else '' for c in trees.chain]
    trees['photo_m'] = np.inf
    for role in ('test', 'setup', 'train'):
        m = trees.role == role; q = ph[ph.role == role]
        if m.any() and len(q): trees.loc[m, 'photo_m'] = nearest(trees.loc[m, ['x', 'y']].values, q[['x', 'y']].values)
    out['reference'] = {r: trees[trees.role == r].state.value_counts().to_dict() for r in ('test', 'setup', 'train')}
    out['photos'] = {r: dict(n=int((ph.role == r).sum()), first=str(ph.date[ph.role == r].min()), last=str(ph.date[ph.role == r].max())) for r in ph.role.unique()}
    out['detections'] = {r: int((det.role == r).sum()) for r in ph.role.unique()}
    # ---- camera height
    H, pooled = drive_heights(ph, det); hmap = H.set_index('drive').height; det['h'] = det.drive.map(hmap).values; v = H[H.from_own_photos]
    out['camera_height'] = dict(drives=len(H), drives_with_own_estimate=int(len(v)), photos_in_them=float(v.photos.sum() / H.photos.sum()), median_over_photos=float(np.median(np.repeat(H.height.values, H.photos.values))),
                                pooled={k: dict(height=float(m), pairs=int(n)) for k, (m, n) in pooled.items()},
                                per_vehicle={k: dict(drives=len(g), median=float(g.own.median()), low=float(g.own.min()), high=float(g.own.max())) for k, g in v.groupby('vehicle')})
    H.to_csv(os.path.join(folder, f'heights_{tag}.csv'), index=False)
    # ---- the map
    M = make_map(det, det.h.values, net); test_nb = sorted(ci.nb[ci.role == 'test'].unique())
    K = kerb(net, ph, trees, M, ci, L.VIEWS_GAP); Kt = K[K.role == 'test'].reset_index(drop=True)
    # ---- outcome 1: empty kerb
    out['gaps'] = {}; per12 = None
    for S in L.S_ALL:
        b, per = gap_block(Kt, S); out['gaps'][f'S{S}'] = b
        if S == L.S_MAIN: per12 = per
    g12 = out['gaps'][f'S{L.S_MAIN}']; out['outcome1_carries_over'] = bool(g12['ci95']['lift'][0] > 1.5)
    out['sides'] = int(Kt[Kt.seen][['chain', 'side']].drop_duplicates().shape[0])
    # ---- outcome 2: detection rate and what the rule allows
    st = trees[(trees.role == 'test') & (trees.state == 'present') & (trees.photo_m <= L.RANGE_MAX)].copy(); mt = M[M.role == 'test']
    st['d_any'], st['d_gap'] = nearest(st[['x', 'y']], mt[['x', 'y']]), nearest(st[['x', 'y']], mt.loc[mt.n_views >= L.VIEWS_GAP, ['x', 'y']])
    st['any'], st['gap'] = st.d_any <= MATCH, st.d_gap <= MATCH
    per = st.groupby('nb').agg(n=('any', 'size'), a=('any', 'sum'), g=('gap', 'sum')).astype(float); ra = per.a.sum() / per.n.sum()
    out['detection'] = dict(trees=len(st), found_any=float(ra), found_any_ci95=boot(per, lambda t: t['a'] / t['n']), found_gap=float(per.g.sum() / per.n.sum()), found_gap_ci95=boot(per, lambda t: t['g'] / t['n']),
                            by_height={k: dict(n=len(g), any=float(g['any'].mean()), gap=float(g['gap'].mean())) for k, g in st.groupby(st.height.fillna('not given'))})
    out['outcome2_rule_allows'] = 'individual gaps' if ra >= .70 else ('trees per km' if ra >= .40 else 'no map')
    # ---- outcome 3: Eq. (2) as a forecast, per neighbourhood
    rows = []; dens = trees[(trees.role == 'test') & (trees.state == 'present')].groupby(['chain', 'side']).size()
    for nb in test_nb:
        k = Kt[(Kt.nb == nb) & Kt.seen & (Kt.d_unknown >= L.S_MAIN)]; occ = k[k.d_present < L.S_MAIN]
        s = [(c, sd) for c, sd in k[['chain', 'side']].drop_duplicates().values if net.L[c] >= 100]
        dn = np.median([dens.get((c, sd), 0) / net.L[c] * 1000 for c, sd in s]) if s else np.nan; d = 1000 / dn if dn and np.isfinite(dn) else np.nan
        r = {}
        for nm in ('any', 'gap'): r[nm] = per.loc[nb, nm[0]] / per.loc[nb, 'n'] if nb in per.index else np.nan
        S = L.S_MAIN; f = lambda q: (1 - q if d >= 2 * S else L.eq2(q, d, S)) if np.isfinite(d) and np.isfinite(q) else np.nan
        rows.append(dict(nb=nb, km=len(k) / 1000, occupied_km=len(occ) / 1000, trees=per.n.get(nb, 0), r_any=r['any'], r_gap=r['gap'], spacing=d,
                         observed=float((occ.d_mapped >= S).mean()) if len(occ) else np.nan, eq2_gap=f(r['gap']), eq2_any=f(r['any']),
                         counted_gap=float(((1 - r['gap']) ** occ[f'n_{S}']).mean()) if len(occ) else np.nan, **{f'gap_{a}': b for a, b in L.ratios(per12.loc[nb].to_dict()).items()} if nb in per12.index else {}))
    N = pd.DataFrame(rows); q = N[(N.occupied_km >= 1) & N.observed.notna() & N.eq2_any.notna()]
    err = {n: float((q[n] - q.observed).abs().median()) for n in ('eq2_gap', 'eq2_any', 'counted_gap')}; err['pasadena_value'] = float((PAS_FALSE - q.observed).abs().median()); err['missed_share'] = float((1 - q.r_any - q.observed).abs().median())
    rng = np.random.default_rng(SEED); e2, eP = (q.eq2_any - q.observed).abs().values, (PAS_FALSE - q.observed).abs().values
    dif = [float(np.median(e2[i]) - np.median(eP[i])) for i in rng.integers(0, len(q), (NB, len(q)))] if len(q) else []
    out['eq2'] = dict(neighbourhoods=len(q), median_abs_error=err, eq2_minus_pasadena_value_ci95=[float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))] if len(q) else None,
                      spearman={n: float(spearmanr(q[n], q.observed)[0]) for n in ('eq2_gap', 'eq2_any', 'counted_gap')} if len(q) > 3 else None,
                      pooled=dict(observed=g12['false_share'], median_spacing=float(q.spacing.median()) if len(q) else None))
    out['outcome3_useful'] = bool(err['eq2_any'] < err['pasadena_value'])
    # ---- outcome 4: scale, from directions alone
    B = bearing_pairs(ph, det, trees); B['nb'], B['role'] = det.nb.loc[B.det].values, det.role.loc[B.det].values; dp = det.dep.loc[B.det].values
    B['overlap_m'], B['h3_m'] = L.ground_range(dp, det.h.loc[B.det].values), L.ground_range(dp, PAS_H); T = B[(B.role == 'test') & B.overlap_m.notna()].reset_index(drop=True)
    out['distance'] = dict(overlap_height=distance_block(T, 'overlap_m'), pasadena_height=distance_block(T, 'h3_m'), median_bearing_diff_deg=float(T.bearing_diff.median()),
                           within_range=distance_block(T[T.overlap_m <= L.RANGE_MAX].reset_index(drop=True), 'overlap_m'))
    out['outcome4_scale_ok'] = bool(0.9 <= out['distance']['overlap_height']['median_ratio'] <= 1.1)
    f = os.path.join(folder, 'depth.csv.gz')
    if tag == 'A' and os.path.exists(f):
        Z = pd.read_csv(f).merge(B, on='det', how='inner'); Z = Z[Z.depth_m.notna() & (Z.role == 'test')].reset_index(drop=True); Z['scaled_m'] = Z.depth_m * PAS_K
        loc = Z.groupby('nb').apply(lambda g: float((Z.survey_m[Z.nb != g.name] / Z.depth_m[Z.nb != g.name]).median()), include_groups=False); Z['local_m'] = Z.depth_m * Z.nb.map(loc)
        out['depth'] = {n: distance_block(Z, c) for n, c in (('as_published', 'depth_m'), ('pasadena_factor', 'scaled_m'), ('local_factor', 'local_m'), ('camera_height_same_pairs', 'overlap_m'))}
    # ---- tree positions
    near_st = M[(M.role == 'test') & (M.chain >= 0)]; near_st = near_st[near_st.chain.map(ci.role) == 'test'].copy()
    pres, unk = trees.loc[trees.state == 'present', ['x', 'y']], trees.loc[trees.state == 'unknown', ['x', 'y']]
    pos = {}
    for nm, A in (('all', M[M.role == 'test']), ('near_street', near_st)):
        d, u = nearest(A[['x', 'y']], pres), nearest(A[['x', 'y']], unk); keep = ~((u <= MATCH) & (d > MATCH)); d = d[keep]
        pos[nm] = dict(mapped=int(len(d)), within_10m=float((d <= 10).mean()), median_of_those=float(np.median(d[d <= 10])), median_all=float(np.median(d)), within_4m=float((d <= 4).mean()))
    gt = pd.concat([st[['x', 'y']].assign(ig=False), trees[trees.state.isin(['present', 'unknown']) & ~trees.index.isin(st.index)][['x', 'y']].assign(ig=True)]); a, r = L.ap_metric(near_st[['x', 'y']], near_st.score, gt[['x', 'y']], gt.ig)
    pos['AP_4m'], pos['AP_max_recall'] = float(a), float(r); out['positions'] = pos
    # ---- places planted after the photos, and vacant sites; all neighbourhoods, each compared with its own flagged share
    out['later'] = {}
    for S in (8, 12):
        kk = K[K.seen & (K.d_unknown >= S)].copy(); kk['f'] = kk.d_mapped >= S; kk['e'] = kk.d_present >= S; share = kk.groupby('nb').f.mean(); ix = kk.assign(m=kk.s.round().astype(int)).set_index(['chain', 'side', 'm'])
        for nm, sel in (('planted_later', trees.state == 'later'), ('vacant', trees.state == 'vacant')):
            z = trees[sel & trees.role.ne('')].copy(); z['m'] = z.s.round().astype(int); z = z.join(ix[['f', 'e']], on=['chain', 'side', 'm']); z = z[z.f.notna()]
            z['c'] = z.nb.map(share).astype(float); p = z.groupby('nb').agg(n=('m', 'size'), f=('f', 'sum'), c=('c', 'sum'), e=('e', 'sum')).astype(float); t = p.sum()
            if len(z) >= 20: out['later'][f'{nm}_S{S}'] = dict(sites=int(t.n), in_flagged=t.f / t.n, by_chance=t.c / t.n, empty_in_register=t.e / t.n, difference_ci95=boot(p, lambda q: (q['f'] - q['c']) / q['n'] if q['n'] else np.nan))
    # ---- satellite canopy
    f = os.path.join(folder, 'canopy.csv.gz')
    if tag == 'A' and os.path.exists(f): out['canopy'] = canopy_block(K, pd.read_csv(f))
    # ---- sensitivity (descriptive)
    if not quick:
        o = {}
        for nm, kw in (('height_minus_10pct', dict(factor=.9)), ('height_plus_10pct', dict(factor=1.1)), ('height_as_in_pasadena', dict(fixed=PAS_H))):
            h = np.full(len(det), kw['fixed']) if 'fixed' in kw else det.h.values
            k = kerb(net, ph, trees, make_map(det, h, net, kw.get('factor', 1.0)), ci, L.VIEWS_GAP); o[nm] = L.ratios(L.gap_scores(k[k.role == 'test'], L.S_MAIN))
        k = kerb(net, ph, trees, M, ci, 1); o['one_view_enough'] = L.ratios(L.gap_scores(k[k.role == 'test'], L.S_MAIN))
        for w in ('present', 'absent'):
            k = kerb(net, ph, trees, M, ci, L.VIEWS_GAP, unknown_as=w); o[f'unknown_trees_{w}'] = L.ratios(L.gap_scores(k[k.role == 'test'], L.S_MAIN))
        out['sensitivity'] = o
    N.to_csv(os.path.join(folder, f'neighbourhoods_{tag}.csv'), index=False); K.drop(columns=['role']).round(2).to_csv(os.path.join(folder, f'kerb_{tag}.csv.gz'), index=False)
    M.round(3).to_csv(os.path.join(folder, f'map_{tag}.csv.gz'), index=False); trees.round(2).to_csv(os.path.join(folder, f'trees_{tag}.csv.gz'), index=False); B.round(3).to_csv(os.path.join(folder, f'pairs_{tag}.csv.gz'), index=False)
    json.dump(out, open(os.path.join(folder, f'results_{tag}.json'), 'w'), indent=1, default=float)
    return out


def canopy_block(K, C):
    """Empty kerb read from the satellite canopy height map, with its three settings chosen on the setup neighbourhoods against
    the register, which favours it. C: chain, side, s, c2, c3, c5 = canopy samples (of 12, one per metre from 1 to 12 m beside
    the street line) at least 2, 3 and 5 m high."""
    K = K.reset_index(drop=True); C = C.sort_values(['chain', 'side', 's']); parts = {}
    for key, g in C.groupby(['chain', 'side'], sort=False): parts[key] = g
    def flags(h, w, q):
        f = np.zeros(len(K), bool)
        for key, idx in K.groupby(['chain', 'side']).indices.items():
            g = parts.get(key)
            if g is None: continue
            cs = np.r_[0, np.cumsum(g[f'c{h}'].values)]; s = g.s.values; x = K.s.values[idx]; a, b = np.searchsorted(s, x - w - 1e-6, 'left'), np.searchsorted(s, x + w + 1e-6, 'right')
            f[idx] = (cs[b] - cs[a]) <= q * 12 * np.maximum(b - a, 1)
        return f
    S = L.S_MAIN; tr = (K.role == 'setup').values; te = (K.role == 'test').values; best = None
    for h in (2, 3, 5):
        for w in (2, 4, 6, 8, 10, 12):
            for q in (0.0, 0.05, 0.10, 0.20):
                f = flags(h, w, q); r = L.ratios(L.gap_scores(K[tr], S, f))
                if np.isfinite(r['F1']) and (best is None or r['F1'] > best[0]): best = (r['F1'], h, w, q)
    if best is None: return None
    f = flags(*best[1:]); a, pa = gap_block(K[te], S, f); own = (K.d_mapped >= S).values; b, pb = gap_block(K[te], S, own & f); o, po = gap_block(K[te], S, own)
    P = pd.concat([pa.add_prefix('c_'), po.add_prefix('o_'), pb.add_prefix('b_')], axis=1); part = lambda t, p: {k[2:]: v for k, v in t.items() if k.startswith(p)}
    dif = lambda p, q, n: boot(P, lambda t: L.ratios(part(t, p))[n] - L.ratios(part(t, q))[n])
    return dict(setting=dict(min_height_m=best[1], half_window_m=best[2], max_canopy_share=best[3], F1_setup=best[0]), canopy=a, photos=o, both=b,
                photos_minus_canopy_ci95={n: dif('o_', 'c_', n) for n in ('found', 'truly_empty', 'F1')}, both_minus_photos_ci95={n: dif('b_', 'o_', n) for n in ('found', 'truly_empty', 'F1')})


def tidy(o):
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round(float(o), 3) if isinstance(o, (float, np.floating)) else (int(o) if isinstance(o, np.integer) else o)


def summary(r):
    r = tidy(r)
    g, d = r['gaps']['S12'], r['detection']; p = lambda x: f'{100 * x:.0f}%'; c = lambda v: f'({100 * v[0]:.0f}-{100 * v[1]:.0f})'
    s = [f"photos used: {r['photos']}", f"camera height from photo overlap: {r['camera_height']['median_over_photos']:.2f} m; pooled {r['camera_height']['pooled']}; per drive {r['camera_height']['per_vehicle']}",
         f"1 EMPTY KERB (12 m), {g['kerb_km']:.0f} km: truly empty {p(g['empty_share'])}, flagged {p(g['flagged_share'])}, found {p(g['found'])} {c(g['ci95']['found'])}, flagged kerb truly empty {p(g['truly_empty'])} {c(g['ci95']['truly_empty'])}, lift {g['lift']:.2f} ({g['ci95']['lift'][0]:.2f}-{g['ci95']['lift'][1]:.2f}) -> carries over: {r['outcome1_carries_over']}",
         f"2 TREES FOUND: {p(d['found_any'])} {c(d['found_any_ci95'])} of {d['trees']} -> rule allows: {r['outcome2_rule_allows']}",
         f"3 EQ. 2: median error {r['eq2']['median_abs_error']} -> useful: {r['outcome3_useful']}",
         f"4 SCALE: computed/surveyed distance {r['distance']['overlap_height']['median_ratio']:.3f}, median error {r['distance']['overlap_height']['median_error_m']:.2f} m (n {r['distance']['overlap_height']['n']}) -> ok: {r['outcome4_scale_ok']}",
         f"positions: {r['positions']}", f"later planted / vacant: {r['later']}"]
    if r.get('canopy'): s.append(f"canopy map: found {p(r['canopy']['canopy']['found'])}, truly empty {p(r['canopy']['canopy']['truly_empty'])}; both: found {p(r['canopy']['both']['found'])}, truly empty {p(r['canopy']['both']['truly_empty'])}")
    if r.get('depth'): s.append('depth network: ' + ', '.join(f"{k} ratio {v['median_ratio']:.2f} error {v['median_error_m']:.2f} m" for k, v in r['depth'].items()))
    return '\n'.join(s)


if __name__ == '__main__':
    folder = sys.argv[1]; print(summary(score(folder, *(sys.argv[2:4] if len(sys.argv) > 2 else ()))))
