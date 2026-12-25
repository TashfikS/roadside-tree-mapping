"""Figures S5 (positions and distances) and S6 (the Amsterdam samples, and the labels neighbourhood by neighbourhood).
Usage: python make_figs56.py SRC RESULTS AMSTERDAM_RESULTS FIRST_OUTPUT NEW_OUTPUT OUT_FOLDER [dpi]"""
import json, math, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
SRC, RES, AR, FIRST, NEW, OUT = sys.argv[1:7]; DPI = int(sys.argv[7]) if len(sys.argv) > 7 else None; EXT = 'png' if DPI else 'pdf'
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SRC]; import ams_score as Q, ams_lib as L
from ams_state import tree_states
from style import *
P = lambda f: os.path.join(RES, f)

# ------------------------------------------------------------------ Figure S5
R = 6371008.8; en = lambda la, lo: np.c_[np.radians(np.asarray(lo) + 118.13) * R * math.cos(math.radians(34.15)), np.radians(np.asarray(la) - 34.15) * R]
G = pd.read_csv(P('pas_test_gt.csv')); g = en(G.lat, G.lng); cur = {}
for k, f in (('ours', 'pas_student_test_trees.csv'), ('depth', 'pas_e7_test_trees.csv')): t = pd.read_csv(P(f)); cur[k] = cKDTree(g).query(en(t.lat, t.lng))[0]
ph, det, ch, reg, fel = Q.load(FIRST); net = L.Network(ch); hs, _ = Q.drive_heights(ph, det); det['h'] = det.drive.map(hs.set_index('drive').height).values; M = Q.make_map(det[det.role == 'test'].reset_index(drop=True), det.h.values[det.role == 'test'], net)
st = tree_states(reg, fel, ph[['x', 'y']].values, ph.date.values); to = lambda w: cKDTree(st.loc[st.state == w, ['x', 'y']].astype(float).values).query(M[['x', 'y']].values)[0]; ams, unk = to('present'), to('unknown'); ams = ams[~((unk <= Q.MATCH) & (ams > Q.MATCH))]   # as in ams_score.py
A1, A2 = (json.load(open(f'{AR}/{f}_photo_map.json')) for f in ('first_test', 'second_test')); print('Amsterdam within 10 m', (ams <= 10).mean(), np.median(ams[ams <= 10]), 'file', A1['positions']['all'])
pt = json.load(open(P('q1_upgrades/pas_table.json'))); e7 = json.load(open(P('pas_e7_result.json'))); e7s = json.load(open(P('pas_e7_scaled_result.json')))
H = 4.55; fig = plt.figure(figsize=(TW, H)); ax = fig.add_axes([.075, .610, .235, .315]); xs = np.linspace(0, 10, 201)
for v, c, ls in ((cur['ours'], BLUE, '-'), (cur['depth'], ORANGE, '-'), (ams, GREEN, '-')): ax.plot(xs, [(v <= x).mean() * 100 for x in xs], color=c, lw=1.4, ls=ls)
ax.axvline(4, color='0.6', lw=.6, ls=':'); ax.text(4.2, 3, '4 m', color='0.35'); ax.text(.25, 81, 'Amsterdam', color=GREEN, va='center', ha='left'); ax.text(2.8, 44, 'Pasadena', color=BLUE, va='center', ha='left'); ax.text(9.9, 32, 'Pasadena,\ndepth network', color=ORANGE, ha='right', va='center', linespacing=1)
ax.set(xlim=(0, 10), ylim=(0, 102), xlabel='Distance to nearest tree (m)', ylabel='Mapped trees (%)'); ax.set_xticks([0, 2, 4, 6, 8, 10]); title_at(ax, 'a', 'Positions of mapped trees', .02)
ax = fig.add_axes([.560, .610, .150, .315])
rows = [('Pasadena, camera height', e7['test_ground_plane_reference']['AP_4m'], BLUE, 'o', pt['ci95']['retrained_box']['official']), ('Pasadena, depth network,\nscale fitted there', e7s['test']['AP_4m'], ORANGE, 'o', None), ('Pasadena, depth network,\nas published', e7['test_depth']['AP_4m'], ORANGE, 'o', None), ('Branson et al. (2018),\nstreet view only', .581, GREY, 'D', None), ('Amsterdam, camera height\n(first and final test)', A1['positions']['AP_4m'], GREEN, 'o', None)]
for i, (l, v, c, m, ci) in enumerate(rows):
    ax.plot([0, v], [i, i], color='0.87', lw=1, zorder=1)
    if ci: ax.plot(ci, [i, i], color=c, lw=1.5, solid_capstyle='butt', zorder=2)
    ax.scatter([v], [i], color=c, marker=m, s=18, zorder=3, clip_on=False); ax.text((ci[1] if ci else v) + .05, i, f'{v:.2f}', va='center')
ax.set_yticks(range(5)); ax.set_yticklabels([r[0] for r in rows]); ax.set(xlim=(0, .9), ylim=(4.5, -.5), xlabel='Map score (AP@4 m)'); ax.set_xticks([0, .4, .8]); title_at(ax, 'b', 'Map score', 2.18)
ax = fig.add_axes([.805, .610, .185, .315]); B = pd.read_csv(P('e7_bd_results.csv')); lim = 36; ax.plot([0, lim], [0, lim], color='0.6', lw=.7, ls=':'); ax.scatter(B.aruler_m, B.D_da, color=ORANGE, s=11, marker='s', lw=0); ax.scatter(B.aruler_m, B['D_h1.5'], color=BLUE, s=12, lw=0)
eo, ed = (B['D_h1.5'] - B.aruler_m).abs().median(), (B.D_da - B.aruler_m).abs().median(); ax.text(.8, 35.8, f'depth\nnetwork\n({ed:.1f} m)', color=ORANGE, va='top', linespacing=1); ax.text(35.6, 1.2, f'camera height\n({eo:.1f} m)', color=BLUE, ha='right', va='bottom', linespacing=1)
ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Measured distance (m)', ylabel='From one photo (m)'); ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, 10, 20, 30]); title_at(ax, 'c', 'Bangladesh, phones', 4.62)
# Amsterdam: computed against surveyed distance
q = pd.read_csv(f'{FIRST}/pairs_A.csv.gz'); q = q[q.role == 'test']; m = q[q.survey_m <= 25]; print('pairs', len(m), 'ratio', (m.overlap_m / m.survey_m).median(), 'error', (m.overlap_m - m.survey_m).abs().median(), 'file', A1['distance']['overlap_height']['n'], A1['distance']['overlap_height']['median_ratio'])
ax = fig.add_axes([.075, .095, .235, .345]); h = ax.hist2d(m.survey_m, m.overlap_m, bins=[np.arange(0, 25.5, .5)] * 2, cmap=mpl.colors.LinearSegmentedColormap.from_list('g', ['#e6f1e2', '#7dbb86', '#2f7d4f', '#0c3a20']), cmin=1, norm=mpl.colors.LogNorm(1, 150)); ax.plot([0, 25], [0, 25], color='k', lw=.7, ls=':')
ax.set(xlim=(0, 25), ylim=(0, 25), xlabel='Surveyed distance (m)', ylabel='From camera height (m)'); ax.set_xticks([0, 5, 10, 15, 20, 25]); ax.set_yticks([0, 5, 10, 15, 20, 25]); cb = fig.colorbar(h[3], cax=ax.inset_axes([.66, .12, .045, .34])); cb.set_ticks([1, 10, 100]); cb.set_ticklabels(['1', '10', '100']); cb.outline.set_visible(False); ax.text(.97, .50, 'detections', transform=ax.transAxes, ha='right', va='bottom'); title_at(ax, 'd', 'Amsterdam, one distance per detection', .02)
# the same trees by method
d = pd.read_csv(f'{FIRST}/depth.csv.gz').merge(pd.read_csv(f'{FIRST}/pairs_A.csv.gz'), on='det'); loc = A1['depth']; r = (d.depth_m / d.survey_m).values; k = loc['local_factor']['median_ratio'] / loc['as_published']['median_ratio']; W4 = [('depth network,\nas published', r, ORANGE), ('depth network,\nPasadena factor', .44 * r, ORANGE), ('depth network,\nlocal factor', k * r, ORANGE), ('camera height', (d.overlap_m / d.survey_m).values, GREEN)]
ax = fig.add_axes([.500, .095, .215, .345]); ax.axvline(1, color='0.6', lw=.7, ls=':')
for i, (l, v, c) in enumerate(W4): lo, a, mid, b, hi = np.nanpercentile(v, [10, 25, 50, 75, 90]); ax.plot([lo, hi], [i, i], color=c, lw=1); ax.plot([a, b], [i, i], color=c, lw=4, solid_capstyle='butt'); ax.scatter([mid], [i], color='w', edgecolor=c, s=18, zorder=4, lw=1); ax.text(hi + .10, i, f'{mid:.2f}', va='center'); print(l.replace('\n', ' '), round(mid, 3))
ax.set_yticks(range(4)); ax.set_yticklabels([w[0] for w in W4]); ax.set(xlim=(0, 4.4), ylim=(3.5, -.5), xlabel='Computed / surveyed distance'); ax.set_xticks([0, 1, 2, 3, 4]); title_at(ax, 'e', f'Amsterdam, the same {len(d):,} trees', 2.18)
# camera height per drive
ax = fig.add_axes([.805, .095, .185, .345]); hh = pd.concat([pd.read_csv(f'{f}/heights_A.csv') for f in (FIRST, NEW)]); hh = hh[hh.from_own_photos].sort_values('in_peak').drop_duplicates('drive', keep='last'); b = np.arange(1.8, 3.05, .05)
for v, c, n in (('A', GREEN, 'vehicle A'), ('B', PURPLE, 'vehicle B')): w = hh[hh.vehicle == v].height; ax.hist(w, bins=b, color=c); print(n, len(w), round(w.median(), 3))
ax.text(2.42, 19.5, 'vehicle A', color=GREEN, ha='left'); ax.text(2.78, 6.7, 'vehicle B', color=PURPLE, ha='center'); ax.set(xlim=(1.75, 3.0), xlabel='Camera height (m)', ylabel='Drives'); ax.set_xticks([1.8, 2.2, 2.6, 3.0]); title_at(ax, 'f', 'Heights from photos', 4.62)
fig.savefig(f'{OUT}/Figure_S5.{EXT}', dpi=DPI); plt.close(fig)

# ------------------------------------------------------------------ Figure S6
H = 3.55; fig = plt.figure(figsize=(TW, H)); ax = fig.add_axes([.004, .015, .600, .895]); title(ax, 'a', 'Sampled neighbourhoods of Amsterdam'); ax.set_anchor('NW'); new = json.load(open(f'{NEW}/chains.json')); seen = {c['nb'] for c in ch if c['role'] in ('test', 'train', 'setup')}; nn = {c['nb'] for c in new if c['role'] == 'test'}
S = [(ch, lambda c: c['role'] not in ('test', 'train', 'setup'), '0.84', .5, None), (new, lambda c: c['role'] not in ('test', 'train', 'setup'), '0.84', .5, None), (ch, lambda c: c['role'] == 'test', BLUE, 1.1, 'first test (40)'), (ch, lambda c: c['role'] in ('train', 'setup'), '#8fb3d9', 1.1, 'design only (48)'), (new, lambda c: c['role'] == 'test', GOLD, 1.1, 'final test (40)')]
for src, f, c, lw, l in S: ax.add_collection(LineCollection([np.array(q['xy']) for q in src if f(q)], color=c, lw=lw, zorder=2 if l else 1))
ax.autoscale(); ax.set_aspect('equal'); ax.axis('off'); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); ax.plot([x0 + 300, x0 + 2300], [y0 + 500] * 2, color='k', lw=1.5, solid_capstyle='butt'); ax.text(x0 + 1300, y0 + 650, '2 km', ha='center', va='bottom')
ax.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for _, _, c, _, l in S if l], loc='upper left', frameon=False, bbox_to_anchor=(0, 1.0), borderaxespad=0, handlelength=1.2)
u = pd.read_csv(f'{AR}/per_unit.csv'); u = u[(u['sample'] == 'Amsterdam, 40 new') & (u.n_empty >= 300)].copy(); u['a'], u['b'] = 100 * u.y_empty / u.n_empty, 100 * (u.y_empty + u.y_unsure) / (u.n_empty + u.n_unsure); u = u.sort_values('a').reset_index(drop=True); print('neighbourhoods', len(u), 'better', (u.a > u.b).sum(), 'median', u.a.median())
ax = fig.add_axes([.700, .135, .290, .775]); [ax.plot([r.b, r.a], [i, i], color='0.8', lw=1, zorder=1) for i, r in u.iterrows()]; ax.scatter(u.b, u.index, s=13, facecolor='w', edgecolor='.35', lw=.9, zorder=2); ax.scatter(u.a, u.index, s=13, color=GOLD, zorder=3); ax.set(xlim=(0, 101), ylim=(-.8, len(u) - .2), xlabel='Truly empty (%)', ylabel='30 new neighbourhoods'); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100])
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='w', mec='.35', ms=4, label='photo map: empty'), Line2D([], [], marker='o', ls='', color=GOLD, ms=4, label='labelled empty')], loc='upper left', frameon=False, handletextpad=.1, borderaxespad=0); title_at(ax, 'b', 'Kerb called empty', 4.22)
fig.savefig(f'{OUT}/Figure_S6.{EXT}', dpi=DPI)
