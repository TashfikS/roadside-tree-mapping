"""Supplementary Figure S3: trunk-base point against the bottom-centre of the box, Bangladeshi test split (main model, run 0).
Usage: python make_fig_s3.py [repository folder]"""
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
REPO = sys.argv[1] if len(sys.argv) > 1 else '.'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],'font.size':7,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'axes.titlelocation':'left','axes.titlepad':5,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.6,'ytick.major.size':2.6,'axes.labelpad':2.5,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'standard'})
BLUE, GREY = '#1f5f99', '0.45'
v = pd.read_csv(os.path.join(REPO, 'data', 'bangladesh_test_trunk_review.csv')); v = v[(v.vis > 0) & v.pu.notna()].copy()
v['ours'] = np.hypot(v.pu-v.hu, v.pv-v.hv); v['box'] = np.hypot(v.bu-v.hu, v.bv-v.hv); v['ours_rel'] = 100*v.ours/v.box_h; v['box_rel'] = 100*v.box/v.box_h
T3 = pd.read_csv(os.path.join(REPO, 'results', 'trunk_point_main_model_3runs.csv'))
figs3 = plt.figure(figsize=(6.3, 2.5))
a1 = figs3.add_axes([0.075, 0.215, 0.255, 0.66]); a2 = figs3.add_axes([0.425, 0.215, 0.315, 0.66]); a3 = figs3.add_axes([0.835, 0.215, 0.155, 0.66])
xs = np.linspace(0, 150, 301)
a1.plot(xs, [(v.ours <= x).mean()*100 for x in xs], color=BLUE, lw=1.5); a1.plot(xs, [(v.box <= x).mean()*100 for x in xs], color=GREY, lw=1.2, ls='--')
a1.text(66, 88, 'trunk base', color=BLUE, fontweight='bold', va='top'); a1.text(76, 50, 'box bottom', color='0.3', va='center')
a1.set(xlim=(0,150), ylim=(0,101), xlabel='Distance to reviewed point (px)', ylabel='Share of test trees (%)'); a1.set_xticks([0,50,100,150]); a1.set_title(f'All matched trees (n = {len(v)})')
grp = [('all', v), ('visible\nbase', v[(v.vis == 2) & (v.accepted == 1)]), ('hidden\nbase', v[v.vis == 1])]; rng = np.random.default_rng(0)
for k, (nm, d) in enumerate(grp):
    for j, (col, c) in enumerate((('ours_rel', BLUE), ('box_rel', GREY))):
        x = k+(j-0.5)*0.40; y = d[col].clip(upper=60).values
        a2.scatter(x+rng.uniform(-0.12, 0.12, len(y)), y, s=3, color=c, alpha=0.35, lw=0, rasterized=True, marker='o' if j == 0 else 's'); a2.plot([x-0.16, x+0.16], [np.median(d[col])]*2, color='black', lw=1.6)
    a2.text(k, 64, f'n = {len(d)}', ha='center', color='0.3')
a2.text(-0.62, 71.5, 'left: trunk base, right: box bottom', color='0.3')
a2.set_xticks(range(3)); a2.set_xticklabels([g[0] for g in grp]); a2.set(xlim=(-0.65, 2.6), ylim=(0, 76), ylabel='Distance / box height (%)'); a2.set_yticks([0,20,40,60]); a2.set_title('By visibility of the trunk base')
for _, r in T3.iterrows():
    a3.plot([0, 1], [r.median_px, r.box_bottom_median_same_trees], color='0.8', lw=0.8, zorder=1); a3.scatter([0], [r.median_px], color=BLUE, s=18, zorder=3); a3.scatter([1], [r.box_bottom_median_same_trees], color=GREY, s=18, marker='s', zorder=3)
a3.set_xticks([0, 1]); a3.set_xticklabels(['trunk\nbase', 'box\nbottom']); a3.set(xlim=(-0.45, 1.45), ylim=(0, 70), ylabel='Median distance (px)'); a3.set_title('Three runs')
for x, ax, s in ((0.004, a1, 'a'), (0.352, a2, 'b'), (0.765, a3, 'c')): figs3.text(x, ax.get_position().y1+5/72/2.5, s, fontsize=9, fontweight='bold', ha='left', va='bottom')
figs3.savefig('Figure_S3.pdf', dpi=400)
print(len(v), 'matched trees; medians (px):', round(v.ours.median(), 1), round(v.box.median(), 1), '| relative (%):', [(g[0].replace('\n', ' '), len(g[1]), round(g[1].ours_rel.median(), 1), round(g[1].box_rel.median(), 1)) for g in grp], '| above 60%:', int((v.box_rel > 60).sum()), int((v.ours_rel > 60).sum()))
