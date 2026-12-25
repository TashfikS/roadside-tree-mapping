"""The second witness in Pasadena, with the same functions and settings as in Amsterdam. Usage: python pasadena_witness.py FOLDER
FOLDER: output of job_pasadena/pasadena_boxes.py (boxes of the released detector on the validation and test panoramas, the
link graph and inventory of the benchmark, and canopy heights). Writes witness_pasadena.json."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_lib as L, pasadena_tables as P, second_witness as W


def inputs(folder):
    ph, det, ch, inv, _ = P.load(folder); net = L.Network(ch); r = L.ground_range(det.dep.values, det.h.values); ok = np.isfinite(r) & (r <= W.FAR); d = det[ok].reset_index(drop=True); r = r[ok]
    xy = L.place(d[['cx', 'cy']].values, d.az.values, r); C = P.canopy_strips(folder, ch, net); inv = pd.concat([inv, net.assign(inv[['x', 'y']].values)], axis=1); out = {}
    for role in ('val', 'test'):
        m = (d.role == role).values; a = m & (r <= L.RANGE_MAX); t = L.merge(xy[a], d.score.values[a]); t = pd.concat([t, net.assign(t[['x', 'y']].values)], axis=1); b = net.assign(xy[m]); b['r'], b['score'] = r[m], d.score.values[m]
        keep = [i for i, c in enumerate(ch) if c['role'] == role]; K = W.kerb(net, keep, np.vstack([net.points(i, np.arange(0, net.L[i] + 1e-9, 2.0))[0] for i in keep]))   # streets run from panorama to panorama: every metre counts, as in the paper
        K['unit'] = [f'{int(p // 400)}_{int(q // 400)}' for p, q in K[['x', 'y']].values]; i = inv[(inv.role == role) & (inv.chain >= 0)]
        out[role] = dict(K=K, trees=t, boxes=b[b.chain >= 0].reset_index(drop=True), C=C[C.chain.isin(keep)], inv=i, net=net)
    return out


def run(D, S=W.S_MAIN, nb=W.NB, **kw):
    T = D['inv'][D['inv'].tree]; K = D['K']; has = pd.MultiIndex.from_frame(K[['chain', 'side']]).isin(pd.MultiIndex.from_frame(T[['chain', 'side']].drop_duplicates()))
    A = W.labels(K, D['trees'], D['boxes'], D['C'], S, **kw); A['y'], A['unit'] = W.nearest(K, T) >= S, K.unit.values; return W.check(A[has], nb) + (A, has)


if __name__ == '__main__':
    X = inputs(sys.argv[1]); out = {}
    for role, D in X.items():
        out[role] = {f'S{S:.0f}': run(D, S)[0] for S in (8., 10., 12., 15.)}
        for n, kw in (('canopy_5pct', dict(can=.05)), ('canopy_20pct', dict(can=.20)), ('canopy_2m', dict(h=2)), ('canopy_5m', dict(h=5)), ('photos_to_15m', dict(far=15.))): out[role][n] = run(D, nb=200, **kw)[0]
        r = out[role]['S12']; c = r['ci95']; print(role, f"{r['km']:.0f} km, {r['units']} blocks of 400 m:", {k: f'{100 * r[k]:.1f} ({100 * c[k][0]:.0f}-{100 * c[k][1]:.0f})' for k in ('by_chance', 'old_kerb', 'old_truly_empty', 'old_found', 'empty_kerb', 'empty_truly_empty', 'empty_found', 'unsure_truly_empty', 'tree_truly_empty', 'gain')}, 'K', round(r['dependence_K'], 2), [round(v, 2) for v in c['dependence_K']])
    json.dump(out, open(os.path.join(sys.argv[1], 'witness_pasadena.json'), 'w'), indent=1, default=float)
