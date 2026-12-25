"""Figures 3 (from missed trees to false gaps) and 4 (evidence of absence), drawn from the released result files.
Usage: python make_figs34.py SRC PASADENA_FOLDER RESULTS AMSTERDAM_RESULTS OUT_FOLDER [dpi]
SRC: amsterdam_test/src; PASADENA_FOLDER: output of job_pasadena/pasadena_boxes.py; RESULTS: results/; AMSTERDAM_RESULTS: amsterdam_test/results/."""
import json, math, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
SRC, PASF, R, A, OUT = sys.argv[1:6]; DPI = int(sys.argv[6]) if len(sys.argv) > 6 else None; EXT = 'png' if DPI else 'pdf'
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SRC]; import second_witness as W, pasadena_witness as PW
from style import *
P = pd.read_csv(f'{A}/parts.csv').set_index('sample'); U = pd.read_csv(f'{A}/per_unit.csv'); T = json.load(open(f'{A}/second_test.json')); X = json.load(open(f'{A}/extra.json')); J = [json.load(open(f'{A}/{f}_test_photo_map.json')) for f in ('first', 'second')]; N = [pd.read_csv(f'{A}/{f}_test_photo_map_neighbourhoods.csv') for f in ('first', 'second')]
NEW, F40 = 'Amsterdam, 40 new', 'Amsterdam, first 40'; PAS = 'Pasadena, test area'
pct = lambda ax, which='x': (ax.set_xlim(0, 100), ax.set_xticks([0, 25, 50, 75, 100])) if which == 'x' else (ax.set_ylim(0, 100), ax.set_yticks([0, 25, 50, 75, 100]))

# ---------------- Figure 3: from missed trees to false gaps ----------------
H = 5.45; fig = plt.figure(figsize=(TW, H)); FALSE = '#c4572a'
box = lambda x, y, w, h: fig.add_axes([x / TW, 1 - (y + h) / H, w / TW, h / H])                               # inches from the top left corner
D = PW.inputs(PASF)['test']; net, inv = D['net'], D['inv']; rec = inv[inv.tree]; K = D['K']; lab = W.labels(K, D['trees'], D['boxes'], D['C']); K = K.assign(old=lab.old.values, truly=W.nearest(K, rec) >= W.S_MAIN)
K = K[pd.MultiIndex.from_frame(K[['chain', 'side']]).isin(pd.MultiIndex.from_frame(rec[['chain', 'side']].drop_duplicates()))]; print('Pasadena, photo map: kerb', len(K), 'called empty', round(K.old.mean(), 3), 'truly empty of it', round(K[K.old].truly.mean(), 3))
hm = 2.60; X0, X1, Y0 = -2984, -2338, -1784; Y1 = Y0 + (X1 - X0) * hm / (TW - .01); ax = box(.005, .56, TW - .01, hm)
for c in range(len(net.L)):
    xy = net.points(c, np.linspace(0, net.L[c], max(2, int(net.L[c] / 3))))[0]
    if not (xy[:, 0].max() < X0 - 20 or xy[:, 0].min() > X1 + 20 or xy[:, 1].max() < Y0 - 20 or xy[:, 1].min() > Y1 + 20): ax.plot(xy[:, 0], xy[:, 1], color='.86', lw=5.6, solid_capstyle='round', zorder=1)


def runs(col, off, **k):
    """One line along the kerb for every run of metres for which the column is true."""
    q = K[K[col] & K.x.between(X0 - 15, X1 + 15) & K.y.between(Y0 - 15, Y1 + 15)].sort_values(['chain', 'side', 's']); cut = np.r_[0, np.where((np.diff(q.s) > 1.5) | (np.diff(q.chain) != 0) | (np.diff(q.side) != 0))[0] + 1, len(q)]
    for a, b in zip(cut[:-1], cut[1:]):
        g = q.iloc[a:b]; p, u = net.points(int(g.chain.iloc[0]), np.r_[g.s.iloc[0] - .5, g.s.values, g.s.iloc[-1] + .5]); p = p + np.stack([-u[:, 1], u[:, 0]], -1) * int(g.side.iloc[0]) * off; ax.plot(p[:, 0], p[:, 1], solid_capstyle='butt', **k)


runs('old', 9.0, color=GOLD, lw=2.8, zorder=3); runs('truly', 12.8, color='.15', lw=.9, zorder=3); see = lambda q: q[q.x.between(X0 + 1, X1 - 1) & q.y.between(Y0 + 1, Y1 - 1)]
g = see(rec); ax.scatter(g.x, g.y, s=12, facecolor='none', edgecolor='.2', lw=.6, zorder=4); g = see(D['trees'][D['trees'].n_views >= 2]); ax.scatter(g.x, g.y, s=6.5, color=BLUE, lw=0, zorder=5); g = see(inv[inv.cn.astype(str).str.startswith(('PLANTING SITE', 'UNDER PROCESS'))]); ax.scatter(g.x, g.y, s=20, marker='^', color=GREEN, edgecolor='w', lw=.4, zorder=6)
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_xticks([]); ax.set_yticks([]); [(s.set_visible(True), s.set_color('.6')) for s in ax.spines.values()]
ax.plot([X0 + 18, X0 + 118], [Y0 + 10] * 2, color='k', lw=1.4, solid_capstyle='butt'); ax.text(X0 + 68, Y0 + 13, '100 m', ha='center', va='bottom'); ax.annotate('', xy=(X1 - 14, Y1 - 8), xytext=(X1 - 14, Y1 - 36), arrowprops=dict(arrowstyle='-|>', lw=.9, color='k')); ax.text(X1 - 14, Y1 - 38, 'N', ha='center', va='top')
leg = [Line2D([], [], marker='o', ls='', color=BLUE, ms=3.2, mew=0, label='mapped tree (seen in two photos)'), Line2D([], [], marker='o', ls='', mfc='none', mec='.2', ms=3.8, mew=.6, label='tree in the city records'), Line2D([], [], color=GOLD, lw=2.8, label='empty on the photo map'), Line2D([], [], color='.15', lw=.9, label='empty in the city records'), Line2D([], [], marker='^', ls='', color=GREEN, ms=4.4, mew=0, label='planting site in the city records'), Line2D([], [], color='.86', lw=5, label='street')]
ax.legend(handles=leg, loc='lower left', bbox_to_anchor=(-.008, .997), ncols=3, frameon=False, handlelength=1.3, handletextpad=.5, columnspacing=1.8, labelspacing=.25, borderaxespad=.15, borderpad=.1); fig.text(.005 / TW, 1 - .105 / H, 'a', fontsize=9, fontweight='bold', ha='left', va='center'); fig.text(.125 / TW, 1 - .105 / H, 'Pasadena test area (excerpt)', fontsize=8, ha='left', va='center')
yp, hp = 3.55, 1.20
ax = box(.705, yp, 1.65, hp); names = [(PAS, 'Pasadena'), (F40, 'Amsterdam,\nfirst test'), (NEW, 'Amsterdam,\nfinal test')]
parts = [('empty_called_empty', GOLD, 'called empty, truly empty'), ('tree_called_empty', FALSE, 'called empty, has a tree'), ('empty_not_called', '#f3dfae', 'not called empty, but empty'), ('tree_not_called', '0.84', 'not called empty, has a tree')]
for i, (k, _) in enumerate(names):
    left = 0
    for c, col, lab in parts:
        v = 100 * P.loc[k, c]; ax.barh(i, v, left=left, color=col, height=0.66, ec='w', lw=.6, label=lab if i == 0 else None)
        if v >= 6: ax.text(left + v / 2, i, f'{v:.0f}', ha='center', va='center', color='w' if c == 'tree_called_empty' else 'k')
        left += v
ax.set_yticks(range(3)); ax.set_yticklabels([n for _, n in names]); ax.set_ylim(2.5, -0.5); pct(ax); ax.set_xlabel('Share of the kerb examined (%)'); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.legend(loc='upper left', bbox_to_anchor=(-0.43, -0.34), ncols=2, frameon=False, handlelength=.9, handleheight=.8, handletextpad=.4, columnspacing=1.0, labelspacing=.25, borderaxespad=0, fontsize=7); title_at(ax, 'b', 'What the photo map calls empty', 0.005)
D = pd.read_csv(f'{R}/pas_detect_by_dbh.csv'); ax = box(2.95, yp, .77, hp); ax.bar(range(5), 100 * D.retrained, color=BLUE, width=.74); ax.set_xticks(range(5)); ax.set_xticklabels(['≤3', '4–6', '7–12', '13–24', '>24'], rotation=90); pct(ax, 'y'); ax.set_ylabel('Trees found (%)'); ax.set_xlabel('Trunk (inches)'); title_at(ax, 'c', 'Trees found, by size', 2.56); ax.text(0, 97, 'Pasadena', va='top', ha='left')
hh = [('a.', '<6'), ('b.', '6–9'), ('c.', '9–12'), ('d.', '12–15'), ('e.', '15–18'), ('fg', '>18')]; got = []
for key, _ in hh: v = [(q['n'], q['n'] * q['any']) for j in J for k, q in j['detection']['by_height'].items() if k[:2] in ([key] if key != 'fg' else ['f.', 'g.'])]; got.append(100 * sum(b for _, b in v) / sum(a for a, _ in v))
ax = box(3.78, yp, .81, hp); ax.bar(range(6), got, color=GREEN, width=.74); ax.set_xticks(range(6)); ax.set_xticklabels([b for _, b in hh], rotation=90); pct(ax, 'y'); ax.set_yticklabels([]); ax.set_xlabel('Height (m)'); ax.text(-0.4, 97, 'Amsterdam', va='top', ha='left')
ax = box(5.115, yp, 1.08, hp); ax.plot([0, 100], [0, 100], color='0.6', lw=.7, ls=':'); n = []
for q, c, m, l in ((N[0], GREEN, 'o', 'first test'), (N[1], BLUE, 'o', 'final test')): q = q[(q.occupied_km >= 1) & q.eq2_any.notna()]; ax.scatter(100 * q.eq2_any, 100 * q.observed, s=9, facecolor='none' if l == 'first test' else c, edgecolor=c, lw=.7, label=l); n.append(len(q))
def F(r, d, S=12.0): x = 2 * S / d; k = math.floor(x + 1e-9); q = x - k; return (1 - q) * (1 - r) ** k + q * (1 - r) ** (k + 1)
ax.scatter([100 * F(.727, 17)], [100 * P.loc[PAS, 'planted_shown_empty']], marker='D', s=16, color='k', zorder=5, label='Pasadena'); pct(ax); pct(ax, 'y'); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100]); ax.set_xlabel('Eq. (2) forecast (%)'); ax.set_ylabel('Measured (%)', labelpad=0); title_at(ax, 'd', 'Planted kerb shown empty', 4.70)
ax.legend(loc='lower right', bbox_to_anchor=(1.04, 0.0), frameon=False, handletextpad=.0, labelspacing=.25, borderaxespad=0, borderpad=.1, fontsize=7)
fig.savefig(f'{OUT}/Figure_3.{EXT}', dpi=DPI); print('Figure 3: neighbourhoods in d', n, 'found by height', [round(v, 1) for v in got], 'Pasadena forecast', round(100 * F(.727, 17), 1)); plt.close(fig)

# ---------------- Figure 4: evidence of absence ----------------
H = 4.20; fig = plt.figure(figsize=(TW, H))
ax = fig.add_axes([0.150, 0.620, 0.345, 0.315]); s8 = X['seen_88']; ci = {PAS: json.load(open(f'{A}/pasadena.json'))['test']['S12'], NEW: T['S12']}
rows = [(PAS, 'Pasadena\n(design)', ci[PAS]), ('88', 'Amsterdam, 88\n(design)', None), (NEW, 'Amsterdam, 40\nnew (test)', ci[NEW])]
seen = {k: pd.concat([U[U['sample'] == q] for q in ('Amsterdam, first 40', 'Amsterdam, further 40', 'Amsterdam, setup 8')])[['n_' + k, 'y_' + k]].values for k in ('empty', 'unsure', 'tree')}; sm = pd.concat([U[U['sample'] == q] for q in ('Amsterdam, first 40', 'Amsterdam, further 40', 'Amsterdam, setup 8')]); old = np.c_[sm.n_empty + sm.n_unsure, sm.y_empty + sm.y_unsure]
def boot(v, nb=2000): rng = np.random.default_rng(20261225); i = rng.integers(0, len(v), (nb, len(v))); s = v[i].sum(1); return v.sum(0)[1] / v.sum(0)[0], np.percentile(s[:, 1] / s[:, 0], [2.5, 97.5])
ser = [('old', 'photo map: empty', '0.35', 'o', 'w'), ('empty', 'empty', GOLD, 'o', GOLD), ('unsure', 'unsure', PURPLE, 's', PURPLE), ('tree', 'tree', '#5f8069', '^', '#5f8069')]
for i, (k, _, c) in enumerate(rows):
    for j, (q, lab, col, m, face) in enumerate(ser):
        if c is None: v, (lo, hi) = boot(old if q == 'old' else seen[q])
        else: v = c['old_truly_empty' if q == 'old' else q + '_truly_empty']; lo, hi = c['ci95']['old_truly_empty' if q == 'old' else q + '_truly_empty']
        y = i + (j - 1.5) * .19; ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.3, solid_capstyle='butt', zorder=2); ax.scatter([100 * v], [y], s=20, marker=m, facecolor=face, edgecolor=col, lw=.9, zorder=3, label=lab if i == 0 else None)
        if q in ('old', 'empty'): ax.text(100 * hi + 1.5, y, f'{100 * v:.0f}%', va='center', ha='left', color='0.25' if q == 'old' else '#7a5600')
ax.plot([70, 70], [1.55, 2.5], color='k', lw=.8, ls=(0, (3, 2))); ax.text(71, 2.45, 'pass mark', ha='left', va='bottom', color='0.25'); ax.set_yticks(range(3)); ax.set_yticklabels([r[1] for r in rows]); ax.set_ylim(2.5, -0.5); pct(ax); ax.tick_params(axis='y', length=0); ax.set_xlabel('Truly empty (%)')
for y in (.5, 1.5): ax.axhline(y, color='0.88', lw=.6, zorder=0)
ax.legend(loc='upper left', bbox_to_anchor=(-0.43, -0.235), ncols=4, frameon=False, handletextpad=.1, columnspacing=.9, borderaxespad=0, fontsize=7); title_at(ax, 'a', 'Truly empty share, by label', 0.02)
ax = fig.add_axes([0.740, 0.620, 0.225, 0.315]); s = T['same_length']; bars = [('both sources,\nno training', s['model_trained_on_register']['a'], GOLD), ('model trained on\nthe register', s['model_trained_on_register']['b'], '0.60'), ('photos only', s['farthest_from_any_box']['b'], BLUE), ('satellite only', s['least_canopy']['b'], GREEN), ('any kerb', T['S12']['by_chance'], '0.84')]
for i, (l, v, c) in enumerate(bars): ax.barh(i, 100 * v, color=c, height=.64); ax.text(100 * v + 2, i, f'{100 * v:.0f}', va='center')
ax.set_yticks(range(5)); ax.set_yticklabels([b[0] for b in bars]); ax.set_ylim(4.5, -.5); pct(ax); ax.tick_params(axis='y', length=0); ax.set_xlabel('Truly empty (%)'); title_at(ax, 'b', 'Same length, chosen in other ways', 3.50)
ax = fig.add_axes([0.075, 0.098, 0.330, 0.325]); q = U[(U['sample'] == NEW) & (U.n >= 1000)]; st = X['stated']; est = sum(st[k] * q['n_' + k] for k in st) / q.n; tr = q.y / q.n; ph = (q.n_empty + q.n_unsure) / q.n; ax.plot([0, 100], [0, 100], color='0.6', lw=.7, ls=':')
ax.scatter(100 * tr, 100 * ph, s=11, facecolor='w', edgecolor='0.45', lw=.7, label='photo map'); ax.scatter(100 * tr, 100 * est, s=11, color=GOLD, edgecolor='#8a6200', lw=.4, label='three labels'); pct(ax); pct(ax, 'y'); ax.set_xlabel('Empty kerb in the register (% of kerb)'); ax.set_ylabel('On the map (%)'); ax.legend(loc='lower right', frameon=False, handletextpad=.1, borderaxespad=.2, fontsize=7); title_at(ax, 'c', 'Empty kerb per neighbourhood', 0.02)
ax = fig.add_axes([0.575, 0.098, 0.410, 0.325]); ax.axhline(0, color='0.7', lw=.6)
for k, l, tx, ty, ha in ((F40, 'first 40', 34.7, 10.9, 'left'), (NEW, '40 new', 50.0, 4.0, 'right'), ('Amsterdam, further 40', 'further 40', 51.7, 10.2, 'center'), ('Amsterdam, setup 8', '8 setup', 58.7, -2.9, 'center'), (PAS, 'Pasadena', 64.6, 2.9, 'left')):
    r = P.loc[k]; x, y = 100 * r.canopy_misses_of_photo_misses, 100 * r.canopy_adds; c = BLUE if k == PAS else GREEN; ax.plot([x, x], [100 * r.canopy_adds_lo, 100 * r.canopy_adds_hi], color=c, lw=1.2, solid_capstyle='butt'); ax.scatter([x], [y], s=20, color=c, marker='D' if k == PAS else 'o', zorder=3); ax.text(tx, ty, l, ha=ha, va='center', color=c)
ax.text(74.5, 16.2, 'Amsterdam (neighbourhoods)', color=GREEN, ha='right', va='center')
ax.set_xlim(28, 76); ax.set_ylim(-5, 17); ax.set_yticks([0, 5, 10, 15]); ax.set_xticks([30, 40, 50, 60, 70]); ax.set_xlabel('Photo misses that the satellite map misses too (%)'); ax.set_ylabel('Added by the satellite\nmap (points)'); title_at(ax, 'd', 'A second source helps if it fails differently', 3.02)
fig.savefig(f'{OUT}/Figure_4.{EXT}', dpi=DPI); plt.close(fig); print('Figure 4 done; 88 areas', {k: round(boot(seen[k])[0], 3) for k in seen}, 'old', round(boot(old)[0], 3))
