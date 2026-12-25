"""Figure 5: the Dhaka-Chattogram highway, and what missed trees do to gaps there and in the two cities.
Usage: python make_fig5.py RESULTS AMSTERDAM_RESULTS OUT_FOLDER [dpi]     (results/ and amsterdam_test/results/ of the repository)"""
import json, math, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
RES, AR, OUT = sys.argv[1:4]; DPI = int(sys.argv[4]) if len(sys.argv) > 4 else None; P = lambda f: os.path.join(RES, f)
HR = pd.read_csv(P('hw_heat_ranking.csv')); L = pd.read_csv(P('lst_corridor_1km.csv')); TR = pd.read_csv(P('hw_test_results_runs.csv')); TJ = json.load(open(P('hw_test_results.json'))); HO = json.load(open(P('hw_outputs.json')))
sc = json.load(open(P('audit/audit_values.json')))['route_km']['map'] / 239.12; hot = sorted(HR[HR.heat_rank <= 10].km); cov = HR.set_index('km')
fig = plt.figure(figsize=(TW, 3.75)); a1 = fig.add_axes([.085, .755, .905, .185]); a2 = fig.add_axes([.085, .525, .905, .185], sharex=a1)
for k in range(240):
    if k not in cov.index: a1.axvspan(k, k + 1, color='0.93', lw=0, zorder=0)
a1.bar(cov.index + .5, cov.trees_per_km, width=.9, color=GREEN, lw=0)
for k in hot: [ax.axvspan(k, k + 1, color=ORANGE, alpha=.25, lw=0, zorder=0) for ax in (a1, a2)]
a1.set_ylabel('Trees per km'); a1.set_ylim(0, cov.trees_per_km.max() * 1.05); a1.text(133.5, .88 * a1.get_ylim()[1], 'grey: not mapped\norange: ten hottest\nmapped kilometres', ha='center', va='top', color='0.3')
a2.plot((L.stretch + .5) * sc, L.lst_median_c, color=ORANGE, lw=1); a2.set(ylabel='Surface\ntemp. (°C)', xlabel='Distance along the highway from Dhaka (km)', xlim=(0, 240.4), ylim=(30.5, 41.8)); a2.set_yticks([32, 36, 40]); plt.setp(a1.get_xticklabels(), visible=False); title_at(a1, 'a', 'Tree density and hot-season surface temperature along the highway', .02)
ax = fig.add_axes([.138, .110, .190, .265]); ax.axvspan(40, 70, color='0.92', lw=0, zorder=0); ax.text(55, 2.05, 'density\nonly', ha='center', va='top', color='0.3', linespacing=1)
for i, (k, c) in enumerate((('old', GREY), ('new', GREEN))): v = TR[TR.group == k].found_all.values * 100; m = TJ[k]['mean'] * 100; lo, hi = [100 * x for x in TJ[k]['ci95']]; ax.plot([lo, hi], [i, i], color=c, lw=1.6, solid_capstyle='butt'); ax.scatter(v, [i] * len(v), color=c, s=12, zorder=3); ax.plot([m, m], [i - .2, i + .2], color='k', lw=1.5); ax.text(max(hi, v.max()) + 4, i, f'{m:.0f}%', va='center')
ax.set_yticks([0, 1]); ax.set_yticklabels(['without\nhighway photos', 'with\nhighway photos']); ax.set(ylim=(-.6, 2.12), xlim=(0, 100), xlabel='Marked trees found (%)'); ax.set_xticks([0, 25, 50, 75, 100]); title_at(ax, 'b', 'Trees found, of 356 marked', .02)
# what the share of trees found means for gaps: Eq. (2), the rule fixed before the test, and all three places
def F(r, d, S=12.0): x = 2 * S / d; k = math.floor(x + 1e-9); q = x - k; return (1 - q) * (1 - r) ** k + q * (1 - r) ** (k + 1)
PT = pd.read_csv(f'{AR}/parts.csv').set_index('sample').planted_shown_empty; JA = [json.load(open(f'{AR}/{f}_test_photo_map.json'))['detection']['found_any'] for f in ('first', 'second')]; hwy = TJ['new']['mean']
ax = fig.add_axes([.446, .110, .215, .265]); rr = np.linspace(0, 1, 201)
for a, b, c, t in ((0, 40, '0.84', 'no\nmap'), (40, 70, '0.92', 'trees\nper km'), (70, 100, '#fbf0d2', 'single\ngaps')): ax.axvspan(a, b, color=c, lw=0, zorder=0); ax.text((a + b) / 2, 98, t, ha='center', va='top', color='0.25', linespacing=1)
ax.fill_between(rr * 100, [100 * F(r, 12) for r in rr], [100 * F(r, 24) for r in rr], color=BLUE, alpha=.20, lw=0, zorder=1); ax.plot(rr * 100, [100 * F(r, 17) for r in rr], color=BLUE, lw=1.3, zorder=2)
pts = [(100 * hwy, 100 * F(hwy, 17), 'o', 'w', GREEN), (100 * JA[0], 100 * PT['Amsterdam, first 40'], 's', 'k', 'k'), (100 * JA[1], 100 * PT['Amsterdam, 40 new'], 's', 'k', 'k'), (72.7, 100 * PT['Pasadena, test area'], 'D', 'k', 'k')]
for x, y, m, face, edge in pts: ax.scatter([x], [y], marker=m, s=19 if m != 'D' else 17, facecolor=face, edgecolor=edge, lw=1.2 if face == 'w' else .4, zorder=4)
for t, x, y, dx, dy, ha, c in (('Amsterdam', 68, 38, 97, 60, 'right', 'k'), ('Pasadena', 72.7, 16.4, 99, 29, 'right', 'k'), ('highway\n(forecast)', 58.8, 31, 24, 14, 'center', '#1f5c39')): ax.annotate(t, (x, y), (dx, dy), ha=ha, va='center', color=c, linespacing=1, arrowprops=dict(arrowstyle='-', lw=.5, color='.3', shrinkA=1, shrinkB=2.5))
ax.set(xlim=(0, 100), ylim=(0, 100), xlabel='Trees found (%)', ylabel='Planted kerb\nshown empty (%)'); ax.set_xticks([0, 40, 70, 100]); ax.set_yticks([0, 25, 50, 75, 100]); title_at(ax, 'c', 'From missed trees to gaps', 2.28); print('c:', [(round(p[0], 1), round(p[1], 1)) for p in pts])
ax = fig.add_axes([.748, .110, .242, .265]); ax.scatter(HR.canopy_pct, HR.trees_per_km, s=8, color=GREEN, alpha=.75, lw=0); ax.set(xlabel='Canopy cover (%)', ylabel='Trees per km', xlim=(-1.2, 49), ylim=(-2, 76)); ax.set_yticks([0, 20, 40, 60])
ax.text(.99, .985, f"ρ = {HO['heat']['spearman_trees_canopy_1km']:.2f}, {HO['heat']['n_stretches']} km", transform=ax.transAxes, ha='right', va='top'); title_at(ax, 'd', 'Against the satellite map', 4.33)
fig.savefig(f"{OUT}/Figure_5.{'png' if DPI else 'pdf'}", dpi=DPI); lst = [c for c in HR.columns if 'lst' in c][0]; print('ten hottest:', hot, 'median trees per km', HR[HR.heat_rank <= 10].trees_per_km.median(), '; ten coolest', HR.sort_values(lst).head(10).trees_per_km.median())
