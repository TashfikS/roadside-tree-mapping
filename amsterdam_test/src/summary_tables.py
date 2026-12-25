"""Tables behind the figures and the text: what each part of the rule contributes in every sample, and lengths per label and
neighbourhood. Written after the second test; nothing here changes a rule or a result.
Usage: python summary_tables.py NEW_OUTPUT FIRST_OUTPUT CANOPY_88.csv.gz PASADENA_OUTPUT OUT_FOLDER"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_lib as L, pasadena_witness as PW, second_witness as W, witness_test as T
new, first, can, pas, out = sys.argv[1:6]; os.makedirs(out, exist_ok=True); R = {}
for name, D in (('Amsterdam, 40 new', W.amsterdam(new, 'test')), ('Amsterdam, first 40', W.amsterdam(first, 'test', can)), ('Amsterdam, further 40', W.amsterdam(first, 'train', can)), ('Amsterdam, setup 8', W.amsterdam(first, 'setup', can))):
    o, S, A, ok = W.run(D); R[name] = (o, S, A[ok].reset_index(drop=True), D['K'][ok].reset_index(drop=True), D)
for role, D in PW.inputs(pas).items(): o, S, A, ok = PW.run(D); R[f'Pasadena, {role} area'] = (o, S, A[ok].reset_index(drop=True), D['K'][ok].reset_index(drop=True), D)

rows, units = [], []
for name, (o, S, A, K, D) in R.items():
    # the same length of kerb, chosen from the photos alone: farthest from any single detection
    e = (A.label == 'empty').values; d = np.minimum(W.nearest(K, D['boxes']), 400) + 1e-6 * np.random.default_rng(0).random(len(K)); far = np.isin(np.arange(len(d)), np.argsort(-d)[:int(e.sum())]); p = T.paired(A, e, far); c = o['ci95']
    m, y = (A.label != 'tree').values, A.y.values
    rows.append(dict(sample=name, km=o['km'], units=o['units'], by_chance=o['by_chance'], called_empty=o['old_kerb'], found=o['old_found'], photo_map=o['old_truly_empty'], no_detection_at_all=o['photos_truly_empty'], both=o['empty_truly_empty'], both_lo=c['empty_truly_empty'][0], both_hi=c['empty_truly_empty'][1],
                     both_kerb=o['empty_kerb'], both_found=o['empty_found'], unsure=o['unsure_truly_empty'], unsure_kerb=o['unsure_kerb'], tree=o['tree_truly_empty'], photos_miss_F=o['photos_miss_F'], canopy_misses_G=o['canopy_miss_G'], both_miss=o['both_miss'], canopy_misses_of_photo_misses=o['both_miss'] / o['photos_miss_F'],
                     K=o['dependence_K'], K_lo=c['dependence_K'][0], K_hi=c['dependence_K'][1], same_length_photos_only=p['b'], canopy_adds=p['difference'], canopy_adds_lo=p['ci95'][0], canopy_adds_hi=p['ci95'][1],
                     empty_called_empty=(m & y).mean(), tree_called_empty=(m & ~y).mean(), empty_not_called=(~m & y).mean(), tree_not_called=(~m & ~y).mean(), planted_shown_empty=(m & ~y).sum() / (~y).sum()))
    units.append(S.reset_index().rename(columns={'index': 'unit'}).assign(sample=name))
t = pd.DataFrame(rows); t.to_csv(f'{out}/parts.csv', index=False); u = pd.concat(units, ignore_index=True); u.to_csv(f'{out}/per_unit.csv', index=False); print(t.set_index('sample').T.round(3).to_string())
# shares measured in the 88 neighbourhoods seen before, and what they become if only the share of empty kerb changes
s = u[u['sample'].isin(['Amsterdam, first 40', 'Amsterdam, further 40', 'Amsterdam, setup 8'])].drop(columns=['unit', 'sample']).sum(); o = R['Amsterdam, 40 new'][0]; b0, b1 = s.y / s.n, o['by_chance']; f = (b1 / (1 - b1)) / (b0 / (1 - b0)); g = lambda p: p / (1 - p) * f / (1 + p / (1 - p) * f)
S = R['Amsterdam, 40 new'][1]; q = S[S.n_empty >= 300]; a, b = q.y_empty / q.n_empty, (q.y_empty + q.y_unsure) / (q.n_empty + q.n_unsure)
extra = dict(share_of_empty_kerb=dict(seen=b0, new=b1), stated={k: s['y_' + k] / s['n_' + k] for k in ('empty', 'unsure', 'tree')}, stated_after_change_of_share={k: g(s['y_' + k] / s['n_' + k]) for k in ('empty', 'unsure', 'tree')}, measured={k: o[k + '_truly_empty'] for k in ('empty', 'unsure', 'tree')},
             neighbourhoods_with_300_m_labelled_empty=int(len(q)), of_these_at_least_70_percent=int((a >= .7).sum()), of_these_better_than_photo_map=int((a > b).sum()), median_share=float(a.median()), seen_88={k: float(v) for k, v in W.ratios(s.to_dict()).items()}, all_128={k: float(v) for k, v in W.ratios(u[u['sample'].str.startswith('Amsterdam')].drop(columns=['unit', 'sample']).sum().to_dict()).items()})
# what stands beside kerb labelled empty that is not empty: nearest present tree on that side
for name in ('Amsterdam, 40 new', 'Amsterdam, first 40', 'Amsterdam, further 40'):
    o, S, A, K, D = R[name]; st = D['states']; P = {k: g_ for k, g_ in st[(st.state == 'present') & (st.chain >= 0)].groupby(['chain', 'side'])}; z = []
    for i in np.where((A.label == 'empty').values & ~A.y.values)[0]: w = P[(K.chain[i], K.side[i])]; j = (w.s - K.s[i]).abs().values.argmin(); z.append((str(w.height.values[j])[:2], float(w.dist.values[j])))
    z = pd.DataFrame(z, columns=['h', 'dist']); extra.setdefault('hidden_trees', {})[name] = dict(under_6_m=float((z.h == 'a.').mean()), m_6_to_9=float((z.h == 'b.').mean()), over_9_m=float(z.h.isin(['c.', 'd.', 'e.', 'f.', 'g.']).mean()), more_than_8_m_from_street_line=float((z.dist > 8).mean()))
json.dump(extra, open(f'{out}/extra.json', 'w'), indent=1, default=float); print(json.dumps(extra, indent=1, default=float))
