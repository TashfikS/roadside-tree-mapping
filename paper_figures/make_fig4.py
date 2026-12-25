"""Figure 4: the Dhaka-Chattogram highway, drawn from the released result files.
Usage: python make_fig4.py RESULTS OUT_FOLDER [dpi]     (results/ of the repository)"""
import json, os, sys
import pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
RES, OUT = sys.argv[1:3]; DPI = int(sys.argv[3]) if len(sys.argv) > 3 else None; P = lambda f: os.path.join(RES, f)
HR = pd.read_csv(P('hw_heat_ranking.csv')); L = pd.read_csv(P('lst_corridor_1km.csv')); TR = pd.read_csv(P('hw_test_results_runs.csv')); TJ = json.load(open(P('hw_test_results.json'))); HO = json.load(open(P('hw_outputs.json')))
sc = json.load(open(P('audit/audit_values.json')))['route_km']['map'] / 239.12; hot = sorted(HR[HR.heat_rank <= 10].km); cov = HR.set_index('km')
fig = plt.figure(figsize=(TW, 3.75)); a1 = fig.add_axes([.085, .755, .905, .185]); a2 = fig.add_axes([.085, .525, .905, .185], sharex=a1)
for k in range(240):
    if k not in cov.index: a1.axvspan(k, k + 1, color='0.93', lw=0, zorder=0)
a1.bar(cov.index + .5, cov.trees_per_km, width=.9, color=GREEN, lw=0)
for k in hot: [ax.axvspan(k, k + 1, color=ORANGE, alpha=.25, lw=0, zorder=0) for ax in (a1, a2)]
a1.set_ylabel('Trees per km'); a1.set_ylim(0, cov.trees_per_km.max() * 1.05); a1.text(133.5, .88 * a1.get_ylim()[1], 'grey: not mapped\norange: ten hottest\nmapped kilometres', ha='center', va='top', color='0.3')
a2.plot((L.stretch + .5) * sc, L.lst_median_c, color=ORANGE, lw=1); a2.set(ylabel='Surface\ntemp. (°C)', xlabel='Distance along the highway from Dhaka (km)', xlim=(0, 240.4), ylim=(30.5, 41.8)); a2.set_yticks([32, 36, 40]); plt.setp(a1.get_xticklabels(), visible=False); title_at(a1, 'a', 'Tree density and hot-season surface temperature along the highway', .02)
ax = fig.add_axes([.165, .110, .245, .265]); ax.axvspan(40, 70, color='0.92', lw=0, zorder=0); ax.text(55, 2.05, 'density\nonly', ha='center', va='top', color='0.3', linespacing=1)
for i, (k, c) in enumerate((('old', GREY), ('new', GREEN))): v = TR[TR.group == k].found_all.values * 100; m = TJ[k]['mean'] * 100; lo, hi = [100 * x for x in TJ[k]['ci95']]; ax.plot([lo, hi], [i, i], color=c, lw=1.6, solid_capstyle='butt'); ax.scatter(v, [i] * len(v), color=c, s=12, zorder=3); ax.plot([m, m], [i - .2, i + .2], color='k', lw=1.5); ax.text(max(hi, v.max()) + 4, i, f'{m:.0f}%', va='center')
ax.set_yticks([0, 1]); ax.set_yticklabels(['without\nhighway photos', 'with\nhighway photos']); ax.set(ylim=(-.6, 2.12), xlim=(0, 100), xlabel='Marked trees found (%)'); ax.set_xticks([0, 25, 50, 75, 100]); title_at(ax, 'b', 'Detection rate, 356 marked trees', .02)
ax = fig.add_axes([.540, .110, .450, .265]); ax.scatter(HR.canopy_pct, HR.trees_per_km, s=8, color=GREEN, alpha=.75, lw=0); ax.set(xlabel='Satellite canopy cover within 20 m of the road (%)', ylabel='Trees per km', xlim=(-1.2, 49), ylim=(-2, 70)); ax.set_yticks([0, 20, 40, 60])
ax.text(.99, .97, f"ρ = {HO['heat']['spearman_trees_canopy_1km']:.2f}, n = {HO['heat']['n_stretches']} km", transform=ax.transAxes, ha='right', va='top'); title_at(ax, 'c', 'Tree density and satellite canopy', 2.94)
fig.savefig(f"{OUT}/Figure_4.{'png' if DPI else 'pdf'}", dpi=DPI); lst = [c for c in HR.columns if 'lst' in c][0]; print('ten hottest:', hot, 'median trees per km', HR[HR.heat_rank <= 10].trees_per_km.median(), '; ten coolest', HR.sort_values(lst).head(10).trees_per_km.median())
