"""The test of the second witness in neighbourhoods that nobody has looked at (rules: RULES.md, amendment 4).

Usage: python witness_test.py NEW_FOLDER SEEN_FOLDER CANOPY_88.csv.gz [NEW_ROLE] [SEEN_ROLES]
NEW_FOLDER: output of the Kaggle job for the 40 new neighbourhoods (role test). SEEN_FOLDER: output of the first run;
CANOPY_88: canopy beside all its streets (canopy_table.py). Its 88 neighbourhoods give the percentages stated for each label
and train the comparison model. Nothing is learned from the new neighbourhoods."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_lib as L, second_witness as W

S = W.S_MAIN
FEATURES = ['d2', 'd1', 'score1', 'score2', 'far', 'c3_4', 'c3_8', 'c3_12', 'c5_8', 'c2_8', 'n50', 'n150']


def in_window(K, T, w, val=None):
    """Number (or largest value) of T's entries less than w metres away along the same side."""
    out = np.zeros(len(K)); G = {k: g.sort_values('s') for k, g in T[T.chain >= 0].groupby(['chain', 'side'])}; s = K.s.values
    for k, i in W.groups(K):
        g = G.get(k)
        if g is None: continue
        t = g.s.values
        if val is None: out[i] = np.searchsorted(t, s[i] + w, 'left') - np.searchsorted(t, s[i] - w, 'right')
        else: d = np.abs(t[None, :] - s[i][:, None]) < w; out[i] = np.where(d.any(1), (d * g[val].values[None, :]).max(1), 0.0)
    return out


def features(D):
    """What a model trained on the city's own register may use: the same photos and the same canopy map, in more detail."""
    K, two, one, far = D['K'], D['trees'][D['trees'].n_views >= 2], D['trees'][D['trees'].n_views == 1], D['boxes'][D['boxes'].r > L.RANGE_MAX]; X = {}
    X['d2'], X['d1'] = np.minimum(W.nearest(K, two), 60), np.minimum(W.nearest(K, one), 60); X['score1'], X['score2'], X['far'] = in_window(K, one, S, 'score'), in_window(K, two, S, 'score'), in_window(K, far, S)
    for h, w in ((3, 4.), (3, 8.), (3, 12.), (5, 8.), (2, 8.)): X[f'c{h}_{w:.0f}'] = W.canopy_share(K, D['C'], w, h)
    n = in_window(K, two, S); X['n50'], X['n150'] = in_window(K, two, 50.) - n, in_window(K, two, 150.) - n; return pd.DataFrame(X)[FEATURES].values


def model(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=12, min_samples_leaf=400, l2_regularization=5, random_state=0).fit(X, y)


def paired(A, a, b, nb=W.NB, seed=W.SEED):
    """Truly empty share of kerb a minus that of kerb b, with a 95 % interval from resamples of whole neighbourhoods."""
    g = A.assign(na=a, nb_=b, ya=a & A.y, yb=b & A.y).groupby('unit')[['na', 'nb_', 'ya', 'yb']].sum().values.astype(float); f = lambda t: t[2] / t[0] - t[3] / t[1]; rng = np.random.default_rng(seed)
    v = [f(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(nb)]; return dict(a=float(A.y[a].mean()), b=float(A.y[b].mean()), difference=float(f(g.sum(0))), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])


def stretches(A, K):
    """Truly empty stretches of kerb by length: how much of each lies under each label."""
    d = A.assign(chain=K.chain.values, side=K.side.values, s=K.s.values).sort_values(['chain', 'side', 's']); new = (d.y != d.y.shift()) | (d.chain != d.chain.shift()) | (d.side != d.side.shift()) | (d.s.diff() > 1.5)
    d['run'] = new.cumsum(); e = d[d.y]; n = e.groupby('run').size(); q = pd.cut(e.run.map(n), [0, 10, 25, 50, 100, 1e9], labels=['up to 10 m', '10-25 m', '25-50 m', '50-100 m', 'over 100 m']); t = pd.crosstab(q, e.label, normalize='index'); t['stretches'], t['km'] = e.groupby(q, observed=False).run.nunique(), e.groupby(q, observed=False).size() / 1000; return t


def main(new, seen, canopy_seen='canopy.csv.gz', role='test', seen_roles='test,train,setup'):
    N = W.amsterdam(new, role); out, T, A, ok = W.run(N); K = N['K'][ok].reset_index(drop=True); A = A[ok].reset_index(drop=True); res = {'S12': out}
    for s in (8., 10., 15.): res[f'S{s:.0f}'] = W.run(N, s)[0]
    for n, kw in (('canopy_5pct', dict(can=.05)), ('canopy_20pct', dict(can=.20)), ('canopy_2m', dict(h=2)), ('canopy_5m', dict(h=5)), ('photos_to_15m', dict(far=15.))): res[n] = W.run(N, nb=200, **kw)[0]
    Z = [W.amsterdam(seen, r, canopy_seen) for r in seen_roles.split(',')]; R = [W.run(z, nb=20) for z in Z]
    # ---- the percentage stated for each label is the one measured in the neighbourhoods already seen
    s = pd.concat([W.sums(r[2][r[3]]) for r in R]).sum(); stated = {c: float(s['y_' + c] / s['n_' + c]) for c in ('empty', 'unsure', 'tree')}; found = {c: out[c + '_truly_empty'] for c in stated}
    res['stated'] = dict(stated=stated, found=found, difference={c: found[c] - stated[c] for c in stated})
    # ---- how much empty kerb per neighbourhood
    est = sum(stated[c] * T['n_' + c] for c in stated); d = pd.DataFrame(dict(true=T.y, layer=est, published=T.n_empty + T.n_unsure, n=T.n)); d = d[d.n >= 1000]
    true = d.true / d.n; top = set(true.nlargest(10).index)
    res['totals'] = {c: dict(km=float(d[c].sum() / 1000), true_km=float(d.true.sum() / 1000), neighbourhoods=int(len(d)), mean_abs_error_share=float((d[c] / d.n - true).abs().mean()), r=float(np.corrcoef(d[c] / d.n, true)[0, 1]),
                             rank_r=float((d[c] / d.n).rank().corr(true.rank())), top10_shared=len(top & set((d[c] / d.n).nlargest(10).index))) for c in ('layer', 'published')}
    # ---- the same length of kerb, chosen in other ways
    y = [r[2].y.values[r[3]] for r in R]; X = [features(z)[r[3]] for z, r in zip(Z, R)]; m = model(np.concatenate(X), np.concatenate(y)); rng = np.random.default_rng(0); P = m.predict_proba(features(N)[ok])[:, 1] + 1e-9 * rng.random(len(A))
    e = (A.label == 'empty').values; k = int(e.sum()); top = lambda v: np.isin(np.arange(len(v)), np.argsort(-v)[:k]); box = np.minimum(W.nearest(N['K'], N['boxes'])[ok], 400) + 1e-6 * rng.random(len(A))
    res['same_length'] = dict(model_trained_on_register=paired(A, e, top(P)), farthest_from_any_box=paired(A, e, top(box)), least_canopy=paired(A, e, top(-A.canopy.values + 1e-6 * rng.random(len(A)))))
    # ---- places planted after the photos, and vacant sites
    st = N['states']; lab = pd.Series(A.label.values, index=pd.MultiIndex.from_arrays([K.chain, K.side, K.s.round().astype(int)])); share = {c: float((A.label == c).mean()) for c in stated}; res['sites'] = {'kerb': share}
    for w in ('later', 'vacant'): q = st[(st.state == w) & (st.chain >= 0)]; h = pd.MultiIndex.from_arrays([q.chain, q.side, q.s.round().astype(int)]); h = lab.loc[h[h.isin(lab.index)]]; res['sites'][w] = dict(n=int(len(h)), **{c: float((h == c).mean()) for c in stated})
    t = stretches(A, K); res['stretches'] = t.to_dict('index')
    c = out['ci95']; res['pass'] = dict(A_truly_empty_over_70=bool(c['empty_truly_empty'][0] > .70), B_gain_over_10_points=bool(c['gain'][0] > .10), C_holds_40_percent=bool(out['empty_found'] >= .40), D_stated_within_10_points=bool(max(abs(v) for v in res['stated']['difference'].values()) <= .10))
    json.dump(res, open(os.path.join(new, f'witness_test_{role}.json'), 'w'), indent=1, default=float); return res, t


def text(r, t):
    o, c = r['S12'], r['S12']['ci95']; p = lambda k: f"{100 * o[k]:.0f}% ({100 * c[k][0]:.0f}-{100 * c[k][1]:.0f})"
    s = [f"{o['km']:.0f} km of kerb in {o['units']} neighbourhoods; truly empty by chance {p('by_chance')}", f"published map: calls {p('old_kerb')} empty; truly empty {p('old_truly_empty')}; holds {p('old_found')} of the empty kerb"]
    s += [f"  {k:7s}{p(k + '_kerb')} of the kerb; truly empty {p(k + '_truly_empty')} (stated {100 * r['stated']['stated'][k]:.0f}%); holds {p(k + '_found')} of the empty kerb" for k in ('empty', 'unsure', 'tree')]
    s += [f"gain over the published map {100 * o['gain']:.0f} points ({100 * c['gain'][0]:.0f} to {100 * c['gain'][1]:.0f}); photos alone {p('photos_truly_empty')}, canopy alone {p('canopy_truly_empty')}", f"photos miss {p('photos_miss_F')}, canopy misses {p('canopy_miss_G')}, both miss {p('both_miss')}: {o['dependence_K']:.2f} ({c['dependence_K'][0]:.2f}-{c['dependence_K'][1]:.2f}) times as often as if independent; Eq. (3) with K = 1 gives {100 * o['eq3_if_independent']:.0f}%"]
    s += [f"same length chosen by {k}: {100 * v['b']:.0f}%, difference {100 * v['difference']:+.1f} points ({100 * v['ci95'][0]:+.1f} to {100 * v['ci95'][1]:+.1f})" for k, v in r['same_length'].items()]
    s += [f"empty kerb per neighbourhood, {k}: {v['km']:.0f} km against {v['true_km']:.0f} km, mean error {100 * v['mean_abs_error_share']:.1f} points, r {v['r']:.2f}, rank r {v['rank_r']:.2f}, {v['top10_shared']} of the 10 emptiest shared" for k, v in r['totals'].items()] + ['sites: ' + json.dumps(r['sites']), t.round(2).to_string(), 'PASS MARKS: ' + json.dumps(r['pass'])]; return '\n'.join(s)


if __name__ == '__main__': print(text(*main(*sys.argv[1:])))
