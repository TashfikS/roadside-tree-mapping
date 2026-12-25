"""Figure 2 (distances and positions in all three places) and Figure S5 (map scores, depth network, camera heights).
Usage: python make_fig2.py SRC RESULTS AMSTERDAM_RESULTS FIRST_OUTPUT NEW_OUTPUT OUT_FOLDER [dpi]
SRC: amsterdam_test/src; RESULTS: results/; AMSTERDAM_RESULTS: amsterdam_test/results/; FIRST_OUTPUT, NEW_OUTPUT: outputs of the two Amsterdam runs."""
import json, math, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
SRC, RES, AR, FIRST, NEW, OUT = sys.argv[1:7]; DPI = int(sys.argv[7]) if len(sys.argv) > 7 else None; EXT = 'png' if DPI else 'pdf'
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SRC]; import ams_score as Q, ams_lib as L
from ams_state import tree_states
from style import *
P = lambda f: os.path.join(RES, f)

# ------------------------------------------------------------------ data
B = pd.read_csv(P('e7_bd_results.csv')); A1 = json.load(open(f'{AR}/first_test_photo_map.json')); e7, e7s = json.load(open(P('pas_e7_result.json'))), json.load(open(P('pas_e7_scaled_result.json')))
q = pd.read_csv(f'{FIRST}/pairs_A.csv.gz'); q = q[(q.role == 'test') & (q.survey_m <= 25) & np.isfinite(q.overlap_m)]     # detections whose tree is certain
R = 6371008.8; en = lambda la, lo: np.c_[np.radians(np.asarray(lo) + 118.13) * R * math.cos(math.radians(34.15)), np.radians(np.asarray(la) - 34.15) * R]
G = pd.read_csv(P('pas_test_gt.csv')); g = en(G.lat, G.lng); cur = {}
for k, f in (('ours', 'pas_student_test_trees.csv'), ('depth', 'pas_e7_test_trees.csv')): t = pd.read_csv(P(f)); cur[k] = cKDTree(g).query(en(t.lat, t.lng))[0]
ph, det, ch, reg, fel = Q.load(FIRST); net = L.Network(ch); hs, _ = Q.drive_heights(ph, det); det['h'] = det.drive.map(hs.set_index('drive').height).values; M = Q.make_map(det[det.role == 'test'].reset_index(drop=True), det.h.values[det.role == 'test'], net)
st = tree_states(reg, fel, ph[['x', 'y']].values, ph.date.values); to = lambda w: cKDTree(st.loc[st.state == w, ['x', 'y']].astype(float).values).query(M[['x', 'y']].values)[0]; ams, unk = to('present'), to('unknown'); ams = ams[~((unk <= Q.MATCH) & (ams > Q.MATCH))]   # as in ams_score.py
r_bd = B['D_h1.5'] / B.aruler_m; n_bd = B.D_da / B.aruler_m; k = e7s['k']; dep = A1['depth']
ratio = [('Bangladesh', r_bd.median(), n_bd.median(), (k * n_bd).median()), ('Pasadena', 1.00, e7['range_vs_ground_plane']['median_ratio'], k * e7['range_vs_ground_plane']['median_ratio']), ('Amsterdam', dep['overlap_height']['median_ratio'] if 'overlap_height' in dep else A1['distance']['overlap_height']['median_ratio'], dep['as_published']['median_ratio'], dep['pasadena_factor']['median_ratio'])]   # Pasadena: camera height from opposite trees (check_camera_height.py), network relative to it
print('computed / true distance (camera height, network as published, network with the factor of Pasadena):'); [print(' ', n, *[round(float(v), 2) for v in r]) for n, *r in ratio]
print('median error, phones: camera height', round((B['D_h1.5'] - B.aruler_m).abs().median(), 2), 'network', round((B.D_da - B.aruler_m).abs().median(), 2), '; Amsterdam', len(q), round((q.overlap_m / q.survey_m).median(), 3), round((q.overlap_m - q.survey_m).abs().median(), 2)); print('within 10 m: Pasadena', round((cur['ours'] <= 10).mean(), 3), 'Amsterdam', round((ams <= 10).mean(), 3))

# ------------------------------------------------------------------ Figure 2
H = 2.02; fig = plt.figure(figsize=(TW, H)); at = lambda x, w: fig.add_axes([x / TW, .40 / H, w / TW, 1.28 / H]); lim = 36
ax = at(.40, 1.10); ax.plot([0, lim], [0, lim], color='0.6', lw=.7, ls=':'); ax.scatter(B.aruler_m, B.D_da, color=ORANGE, s=11, marker='s', lw=0); ax.scatter(B.aruler_m, B['D_h1.5'], color=BLUE, s=13, lw=0)
ax.text(.8, 35.6, 'depth\nnetwork', color=ORANGE, va='top', linespacing=1); ax.text(35.6, .8, 'camera height', color=BLUE, ha='right', va='bottom'); ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Measured on site (m)', ylabel='From one photo (m)'); ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, 10, 20, 30]); title_at(ax, 'a', 'Bangladesh, phones', .02)
ax = at(2.00, 1.10); h = ax.hist2d(q.survey_m, q.overlap_m, bins=[np.arange(0, 25.5, .5)] * 2, cmap=mpl.colors.LinearSegmentedColormap.from_list('b', ['#dfeaf4', '#7fa9cf', '#1f5f99', '#0d2c4a']), cmin=1, norm=mpl.colors.LogNorm(1, 150)); h[3].set_rasterized(True); ax.plot([0, 25], [0, 25], color='k', lw=.7, ls=':')
ax.set(xlim=(0, 25), ylim=(0, 25), xlabel='Surveyed by the city (m)', ylabel='From one photo (m)'); ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20]); ax.text(.8, 24.7, f'{len(q):,}\ndetections', color=BLUE, va='top', linespacing=1.05); title_at(ax, 'b', 'Amsterdam', 1.62)
ax = at(3.80, .96); ax.plot([1, 1], [2.5, -.55], color='0.6', lw=.7, ls=':')
for i, (n, a, b, c) in enumerate(ratio): ax.scatter([c], [i + .19], s=17, marker='s', facecolor='w', edgecolor=ORANGE, lw=.9, zorder=3); ax.scatter([b], [i + .19], s=17, marker='s', color=ORANGE, lw=0, zorder=3); ax.plot([c, b], [i + .19] * 2, color='#e8b9a3', lw=.8, zorder=1); ax.scatter([a], [i - .19], s=20, color=BLUE, lw=0, zorder=3)
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in ratio]); ax.tick_params(axis='y', length=0); ax.set(xlim=(0, 3), ylim=(2.5, -1.5), xlabel='Computed / true distance'); ax.set_xticks([0, 1, 2, 3]); title_at(ax, 'c', 'Scale, all places', 3.22)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, ms=4.2, mew=0, label='camera height'), Line2D([], [], marker='s', ls='', color=ORANGE, ms=3.8, mew=0, label='depth network'), Line2D([], [], marker='s', ls='', mfc='w', mec=ORANGE, ms=3.6, mew=.9, label=f'network × {k}')], loc='upper right', bbox_to_anchor=(1.02, 1.03), frameon=False, handletextpad=.1, labelspacing=.22, borderaxespad=0, borderpad=0)
ax = at(5.22, 1.02); xs = np.linspace(0, 10, 201)
for v, c, ls, z in ((cur['depth'], ORANGE, '-', 1), (cur['ours'], BLUE, '-', 2), (ams, BLUE, (0, (4, 1.6)), 3)): ax.plot(xs, [(v <= x).mean() * 100 for x in xs], color=c, lw=1.4, ls=ls, zorder=z)
ax.text(9.9, 6, 'network,\nPasadena', color=ORANGE, ha='right', va='bottom', linespacing=1); ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.4, ls=(0, (4, 1.6)), label='Amsterdam'), Line2D([], [], color=BLUE, lw=1.4, label='Pasadena')], loc='upper left', bbox_to_anchor=(.02, 1.03), frameon=False, handlelength=1.7, handletextpad=.4, labelspacing=.2, borderaxespad=0, borderpad=0); ax.set(xlim=(0, 10), ylim=(0, 119), xlabel='Nearest record (m)', ylabel='Mapped trees (%)'); ax.set_xticks([0, 5, 10]); ax.set_yticks([0, 25, 50, 75, 100]); title_at(ax, 'd', 'Positions on the map', 4.86)
fig.savefig(f'{OUT}/Figure_2.{EXT}', dpi=DPI or 600); plt.close(fig)

# ------------------------------------------------------------------ Figure S5
pt = json.load(open(P('q1_upgrades/pas_table.json'))); H = 2.10; fig = plt.figure(figsize=(TW, H)); at = lambda x, w: fig.add_axes([x / TW, .40 / H, w / TW, 1.36 / H]); ax = at(1.36, .95)
rows = [('Pasadena, camera height', e7['test_ground_plane_reference']['AP_4m'], BLUE, 'o', pt['ci95']['retrained_box']['official']), ('Pasadena, depth network,\nscale fitted there', e7s['test']['AP_4m'], ORANGE, 's', None), ('Pasadena, depth network,\nas published', e7['test_depth']['AP_4m'], ORANGE, 's', None), ('Branson et al. (2018),\nstreet view only', .581, GREY, 'D', None), ('Amsterdam, camera height\n(first and final test)', A1['positions']['AP_4m'], BLUE, 'o', None)]
for i, (l, v, c, m, ci) in enumerate(rows):
    ax.plot([0, v], [i, i], color='0.87', lw=1, zorder=1)
    if ci: ax.plot(ci, [i, i], color=c, lw=1.5, solid_capstyle='butt', zorder=2)
    ax.scatter([v], [i], color=c, marker=m, s=18, zorder=3, clip_on=False); ax.text((ci[1] if ci else v) + .05, i, f'{v:.2f}', va='center')
ax.set_yticks(range(5)); ax.set_yticklabels([r[0] for r in rows]); ax.set(xlim=(0, .9), ylim=(4.5, -.5), xlabel='Map score (AP@4 m)'); ax.set_xticks([0, .4, .8]); title_at(ax, 'a', 'Map score', .02)
d = pd.read_csv(f'{FIRST}/depth.csv.gz').merge(pd.read_csv(f'{FIRST}/pairs_A.csv.gz'), on='det'); r = (d.depth_m / d.survey_m).values; kl = dep['local_factor']['median_ratio'] / dep['as_published']['median_ratio']; W4 = [('depth network,\nas published', r, ORANGE), ('depth network,\nPasadena factor', k * r, ORANGE), ('depth network,\nlocal factor', kl * r, ORANGE), ('camera height', (d.overlap_m / d.survey_m).values, BLUE)]
ax = at(3.36, 1.25); ax.axvline(1, color='0.6', lw=.7, ls=':')
for i, (l, v, c) in enumerate(W4): lo, a, mid, b, hi = np.nanpercentile(v, [10, 25, 50, 75, 90]); ax.plot([lo, hi], [i, i], color=c, lw=1); ax.plot([a, b], [i, i], color=c, lw=4, solid_capstyle='butt'); ax.scatter([mid], [i], color='w', edgecolor=c, s=18, zorder=4, lw=1); ax.text(hi + .10, i, f'{mid:.2f}', va='center'); print(l.replace('\n', ' '), round(mid, 3))
ax.set_yticks(range(4)); ax.set_yticklabels([w[0] for w in W4]); ax.set(xlim=(0, 4.4), ylim=(3.5, -.5), xlabel='Computed / surveyed distance'); ax.set_xticks([0, 1, 2, 3, 4]); title_at(ax, 'b', f'Amsterdam, the same {len(d):,} trees', 2.52)
ax = at(5.10, 1.12); hh = pd.concat([pd.read_csv(f'{f}/heights_A.csv') for f in (FIRST, NEW)]); hh = hh[hh.from_own_photos].sort_values('in_peak').drop_duplicates('drive', keep='last'); b = np.arange(1.8, 3.05, .05)
for v, c, n in (('A', BLUE, 'vehicle A'), ('B', PURPLE, 'vehicle B')): w = hh[hh.vehicle == v].height; ax.hist(w, bins=b, color=c); print(n, len(w), round(w.median(), 3))
ax.text(2.42, 19.5, 'vehicle A', color=BLUE, ha='left'); ax.text(2.78, 6.7, 'vehicle B', color=PURPLE, ha='center'); ax.set(xlim=(1.75, 3.0), xlabel='Camera height (m)', ylabel='Drives'); ax.set_xticks([1.8, 2.2, 2.6, 3.0]); title_at(ax, 'c', 'Heights from photos', 4.78)
fig.savefig(f'{OUT}/Figure_S5.{EXT}', dpi=DPI)
