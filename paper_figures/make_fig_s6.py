"""Figure S6: the Amsterdam samples, and the labels neighbourhood by neighbourhood.
Usage: python make_fig_s6.py SRC AMSTERDAM_RESULTS FIRST_OUTPUT NEW_OUTPUT OUT_FOLDER [dpi]"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
SRC, AR, FIRST, NEW, OUT = sys.argv[1:6]; DPI = int(sys.argv[6]) if len(sys.argv) > 6 else None; EXT = 'png' if DPI else 'pdf'
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SRC]; import ams_score as Q
from style import *
ch = Q.load(FIRST)[2]

H = 3.55; fig = plt.figure(figsize=(TW, H)); ax = fig.add_axes([.004, .015, .600, .895]); title(ax, 'a', 'Sampled neighbourhoods of Amsterdam'); ax.set_anchor('NW'); new = json.load(open(f'{NEW}/chains.json')); seen = {c['nb'] for c in ch if c['role'] in ('test', 'train', 'setup')}; nn = {c['nb'] for c in new if c['role'] == 'test'}
S = [(ch, lambda c: c['role'] not in ('test', 'train', 'setup'), '0.84', .5, None), (new, lambda c: c['role'] not in ('test', 'train', 'setup'), '0.84', .5, None), (ch, lambda c: c['role'] == 'test', BLUE, 1.1, 'first test (40)'), (ch, lambda c: c['role'] in ('train', 'setup'), '#8fb3d9', 1.1, 'design only (48)'), (new, lambda c: c['role'] == 'test', GOLD, 1.1, 'final test (40)')]
for src, f, c, lw, l in S: ax.add_collection(LineCollection([np.array(q['xy']) for q in src if f(q)], color=c, lw=lw, zorder=2 if l else 1))
ax.autoscale(); ax.set_aspect('equal'); ax.axis('off'); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); ax.plot([x0 + 300, x0 + 2300], [y0 + 500] * 2, color='k', lw=1.5, solid_capstyle='butt'); ax.text(x0 + 1300, y0 + 650, '2 km', ha='center', va='bottom')
ax.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for _, _, c, _, l in S if l], loc='upper left', frameon=False, bbox_to_anchor=(0, 1.0), borderaxespad=0, handlelength=1.2)
u = pd.read_csv(f'{AR}/per_unit.csv'); u = u[(u['sample'] == 'Amsterdam, 40 new') & (u.n_empty >= 300)].copy(); u['a'], u['b'] = 100 * u.y_empty / u.n_empty, 100 * (u.y_empty + u.y_unsure) / (u.n_empty + u.n_unsure); u = u.sort_values('a').reset_index(drop=True); print('neighbourhoods', len(u), 'better', (u.a > u.b).sum(), 'median', u.a.median())
ax = fig.add_axes([.700, .135, .290, .775]); [ax.plot([r.b, r.a], [i, i], color='0.8', lw=1, zorder=1) for i, r in u.iterrows()]; ax.scatter(u.b, u.index, s=13, facecolor='w', edgecolor='.35', lw=.9, zorder=2); ax.scatter(u.a, u.index, s=13, color=GOLD, zorder=3); ax.set(xlim=(0, 101), ylim=(-.8, len(u) - .2), xlabel='Truly empty (%)', ylabel='30 new neighbourhoods'); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100])
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='w', mec='.35', ms=4, label='photo map: empty'), Line2D([], [], marker='o', ls='', color=GOLD, ms=4, label='labelled empty')], loc='upper left', frameon=False, handletextpad=.1, borderaxespad=0); title_at(ax, 'b', 'Kerb called empty', 4.22)
fig.savefig(f'{OUT}/Figure_S6.{EXT}', dpi=DPI)
