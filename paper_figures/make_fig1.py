"""Figure 1: the whole method on one street in Amsterdam, from two street photos to a map that a planting team can use.
Usage: python make_fig1.py SRC FIRST_OUTPUT CANOPY_88.csv.gz STRIPS.npz PHOTO_FOLDER RESULTS OUT.pdf [dpi]
SRC: folder with ams_lib.py, ams_score.py, ams_state.py, second_witness.py; FIRST_OUTPUT: output of the first Amsterdam run;
STRIPS: canopy heights at 1-12 m beside the streets (job_pasadena/pasadena_boxes.py); PHOTO_FOLDER: photo_724.png and photo_728.png
(City of Amsterdam, CC BY 4.0; addresses in photo_source.txt); RESULTS: folder with second_test.json."""
import json, math, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image, ImageFilter
SRC, FIRST, CAN, STRIPS, PHOTOS, RESULTS, OUT = sys.argv[1:8]; DPI = int(sys.argv[8]) if len(sys.argv) > 8 else None
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SRC]; import second_witness as W, ams_score as Q
from style import *

# ------------------------------------------------------------------ data
D = W.amsterdam(FIRST, 'test', CAN); net, K = D['net'], D['K']; lab = W.labels(K, D['trees'], D['boxes'], D['C']); K = K.assign(label=lab.label.values, old=lab.old.values)[W.reference(K, D['states'], W.S_MAIN)[1]]   # only kerb that the city's records can check
ph, det, ch, _, _ = Q.load(FIRST); reg = D['states'][D['states'].state == 'present']; mapped = D['trees'][D['trees'].n_views >= 2]
P = {k: ph[ph.pano == f'recording_2025-07-31_06-59-14_00{k}'].iloc[0] for k in (724, 728)}; T = reg.set_index('id')
Z = np.load(STRIPS); HE, IX = Z['heights'], Z['index']; off = np.r_[0, np.cumsum(IX[:, 2])]; strip = {(int(c), int(sd)): HE[off[i]:off[i + 1]] for i, (c, sd, n) in enumerate(IX)}
test = json.load(open(f'{RESULTS}/second_test.json'))['S12']; first_share, last_share = 100 * test['old_truly_empty'], 100 * test['empty_truly_empty']; print('truly empty', first_share, last_share)
LOOK, INK = '#e9b949', '0.15'                                                                                 # "looks empty" on the first map; text and arrows
HEIGHTS = LinearSegmentedColormap.from_list('h', ['#e3f0dd', '#8fc58a', '#2f7d4f', '#0f3d22'])

H = 6.40; fig = plt.figure(figsize=(TW, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, TW); bg.set_ylim(H, 0); bg.axis('off'); bg.set_zorder(5); bg.patch.set_alpha(0)
box = lambda x, y, w, h: fig.add_axes([x / TW, 1 - (y + h) / H, w / TW, h / H])                                # inches from the top left corner
tag = dict(boxstyle='round,pad=0.18', fc=(0, 0, 0, .66), ec='none')


def step(n, y, text): bg.add_patch(Circle((0.095, y), 0.092, fc=INK, ec='none')); bg.text(0.095, y + .004, str(n), color='w', fontsize=8.5, fontweight='bold', ha='center', va='center'); bg.text(0.245, y, text, fontsize=9, fontweight='bold', ha='left', va='center', color=INK)
def name(x, y, letter, text): bg.text(x, y, letter, fontsize=9, fontweight='bold', ha='left', va='baseline'); bg.text(x + .125, y, text, fontsize=8, ha='left', va='baseline')
def arrow(x0, y0, x1, y1, c=INK, lw=1.5, size=9): bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=size, color=c, lw=lw, shrinkA=0, shrinkB=0, joinstyle='miter'))


def chip(y, kind, text, col):
    """What goes in or comes out at a step, at the right end of its heading."""
    t = bg.text(TW - .05, y, text, ha='right', va='center', color=col); w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi; x = TW - .05 - w - .07
    k = bg.text(x - .05, y, kind, ha='right', va='center', color='w', fontweight='bold'); wk = k.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi; bg.add_patch(Rectangle((x - wk - .10, y - .078), wk + .10, .156, fc=col, ec=col, lw=.8, zorder=1)); bg.add_patch(Rectangle((x, y - .078), TW - x - .004, .156, fc='w', ec=col, lw=.8, zorder=1)); k.set_zorder(3); t.set_zorder(3)


# ------------------------------------------------------------------ step 1: photos, distance, first map
def photo(ax, k, heading, fov, horizon, blur):
    im = Image.open(f'{PHOTOS}/photo_{k}.png').convert('RGB'); w, h = im.size
    for b in blur: im.paste(im.crop(b).filter(ImageFilter.GaussianBlur(7)), b)                                # lettering, a person
    f = w / 2 / math.tan(math.radians(fov / 2)); yh = h * (1 - horizon); px = lambda az: w / 2 + f * math.tan(math.radians((az - heading + 180) % 360 - 180)); py = lambda dep, az: yh + f * math.tan(math.radians(dep)) / math.cos(math.radians(az - heading))
    ax.imshow(np.asarray(im), interpolation='lanczos'); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis('off'); return px, py


def main_box(k, score): d = det[det.pid == P[k].pid]; d = d.iloc[(d.score - score).abs().values.argmin()]; return (d.az - P[k].north) % 360, (d.x1 - d.x0) * 180 / 1664, math.degrees(d.dep)


h_cam = float(Q.drive_heights(ph, det)[0].set_index('drive').height[P[724].drive]); y1, hp = 0.42, 1.328; wa, wb, wc, wd, g = 1.66, 1.02, 1.66, 1.42, 0.18
step(1, 0.10, 'Find the trees in street photos, and work out how far away they are'); chip(0.10, 'IN', 'street photos', BLUE); xa = 0; xb = xa + wa + g; xc = xb + wb + g; xd = xc + wc + g
ax = box(xa, y1, wa, hp); px, py = photo(ax, 724, 327, 82, .45, [(0, 425, 14, 462), (968, 338, 1012, 358), (0, 478, 62, 505)]); az, half, dep = main_box(724, .74); da = h_cam / math.tan(math.radians(dep)); yb = py(dep, az)
ax.plot([px(az - half)] * 2 + [px(az + half)] * 2, [-9, yb, yb, -9], color=YEL, lw=1.5); ax.scatter([px(az)], [yb], s=26, color=YEL, edgecolor='k', lw=.7, zorder=5); ax.text(px(az) + 30, yb - 24, f'foot of the tree\n{da:.1f} m away', color='w', ha='left', va='bottom', bbox=tag, linespacing=1.05); name(xa, y1 - .055, 'a', 'Foot in view'); print('a', da, 'register', np.hypot(*(T.loc[994187, ['x', 'y']].astype(float).values - [P[724].x, P[724].y])))
ax = box(xc, y1, wc, hp); px, py = photo(ax, 728, 20, 56, .42, [(497, 316, 532, 372), (140, 398, 188, 420), (690, 512, 812, 560), (28, 476, 162, 520)]); az, half, dep = main_box(728, .352); dc = h_cam / math.tan(math.radians(dep)); yb = py(dep, az); t = T.loc[989640, ['x', 'y']].astype(float).values - [P[728].x, P[728].y]; true = np.hypot(*t); ta = math.degrees(math.atan2(*t)) - P[728].north; yt = py(math.degrees(math.atan(h_cam / true)), ta)
ax.plot([px(az - half)] * 2 + [px(az + half)] * 2, [-9, yb, yb, -9], color=YEL, lw=1.5); ax.scatter([px(az)], [yb], s=26, color=YEL, edgecolor='k', lw=.7, zorder=5); ax.scatter([px(ta)], [yt], s=34, marker='x', color='w', lw=1.8, zorder=5)
ax.text(px(az) - 34, yb - 26, f'box ends too high:\n{dc:.1f} m, dropped', color=YEL, ha='right', va='bottom', bbox=tag, linespacing=1.05, zorder=6); ax.text(px(ta) - 30, yt, f'real foot:\n{true:.1f} m away', color='w', ha='right', va='center', bbox=tag, linespacing=1.05); name(xc, y1 - .055, 'c', 'Foot hidden by a car'); print('c', dc, true)
# distance from the camera height, with the numbers of photo a
ax = box(xb, y1, wb, hp); ax.axis('off'); ax.set_xlim(-13, 113); r = hp / wb * 126; ax.set_ylim(-26, r - 26); al = math.degrees(math.atan(h_cam / da))
ax.add_patch(Rectangle((-10, 0), 122, 5, fc='0.87', ec='none')); ax.plot([-10, 112], [5, 5], color='0.4', lw=.8); ax.plot([10, 10], [5, 42], color='0.25', lw=1.4); ax.add_patch(Rectangle((4.5, 40), 11, 8, fc='0.2', ec='none')); ax.plot([16, 88], [43.5, 43.5], color='0.45', lw=.6, ls=(0, (3, 2)))
ax.add_patch(Rectangle((90, 5), 4.5, 40, fc='#6b4f35', ec='none')); ax.add_patch(Circle((92.2, 62), 19.5, fc=GREEN, ec='none')); arr = lambda a, b, **k: ax.annotate('', xy=b, xytext=a, arrowprops=dict(shrinkA=0, shrinkB=0, **k))
arr((15, 43), (90.3, 5.8), arrowstyle='-|>', color=BLUE, lw=1.3, mutation_scale=7); ax.add_patch(Arc((15, 43.5), 58, 58, theta1=-26.5, theta2=0, color=BLUE, lw=.8)); ax.text(47.5, 35.2, 'α', color=BLUE, fontsize=8.5, ha='left', va='center')
arr((0, 5), (0, 43.5), arrowstyle='<|-|>', lw=.6, color='k', mutation_scale=5); ax.text(-3, 24, 'h', style='italic', fontsize=8.5, ha='right', va='center'); arr((10, -6), (92, -6), arrowstyle='<|-|>', lw=.6, color='k', mutation_scale=5); ax.text(51, -9.5, 'D', style='italic', fontsize=8.5, ha='center', va='top')
ax.text(50, 121, 'D = h / tan α', color=BLUE, fontsize=9, ha='center', va='center'); ax.text(50, 102, f'{h_cam:.2f} m / tan {al:.0f}°\n= {da:.1f} m', color=BLUE, fontsize=7, ha='center', va='center', linespacing=1.15); name(xb, y1 - .055, 'b', 'Distance')


def streets(ax, x0, x1, y0, y1_, lw):
    for c, q in enumerate(ch):
        xy = np.array(q['xy'])
        if q['role'] == 'test' and not (xy[:, 0].max() < x0 - 20 or xy[:, 0].min() > x1 + 20 or xy[:, 1].max() < y0 - 20 or xy[:, 1].min() > y1_ + 20): ax.plot(xy[:, 0], xy[:, 1], color='.86', lw=lw, solid_capstyle='round', zorder=1); yield c


def kerb(ax, c, sd, col, colours, lw, offset=4.2):
    k = K[(K.chain == c) & (K.side == sd)].sort_values('s')
    if not len(k): return
    p, u = net.points(c, k.s.values); q = p + np.stack([-u[:, 1], u[:, 0]], -1) * sd * offset
    for v, z in colours.items(): ax.add_collection(LineCollection([np.array([q[i] - u[i] * .55, q[i] + u[i] * .55]) for i in np.where(k[col].values == v)[0]], color=z, lw=lw, zorder=3, capstyle='butt'))


def cells(c, sd, lo=3):
    v = strip[(c, sd)]; xy, u = net.points(c, np.arange(len(v), dtype=float)); m = np.stack([-u[:, 1], u[:, 0]], -1) * sd; out, z = [], []
    for j in range(12):
        for i in np.where((v[:, j] >= lo) & (v[:, j] <= 60))[0]: p, w, k = xy[i], u[i] * .52, m[i]; out.append([p - w + k * (j + .5), p + w + k * (j + .5), p + w + k * (j + 1.52), p - w + k * (j + 1.52)]); z.append(v[i, j])
    return out, np.array(z, float)


def frame(ax, x0, x1, y0, y1_):
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1_); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color('.6')


inside = lambda A, x0, x1, y0, y1_, m=1: A[A.x.between(x0 + m, x1 - m) & A.y.between(y0 + m, y1_ - m)]
def wedge(ax, k, a, half, R, letter, dx, dy): p = P[k]; ax.add_patch(Polygon([(p.x, p.y)] + [(p.x + R * math.sin(s), p.y + R * math.cos(s)) for s in np.radians(np.linspace(a - half, a + half, 12) + p.north)], fc=YEL, ec='k', lw=.5, alpha=.6, zorder=4)); ax.text(p.x + dx, p.y + dy, letter, fontweight='bold', fontsize=8, ha='center', va='center', zorder=9)


R1 = (118832, 118894, 485056, 485056 + 62 * hp / wd); ax = box(xd, y1, wd, hp)
for c in streets(ax, *R1, 6.5):
    for sd in (-1, 1): kerb(ax, c, sd, 'old', {True: LOOK, False: COL['tree']}, 3.2)
m = inside(mapped, *R1); f = inside(ph[ph.role == 'test'], *R1); ax.scatter(m.x, m.y, s=15, c=DARK, lw=0, zorder=6); ax.scatter(f.x, f.y, s=4, c='.4', marker='s', lw=0, zorder=2); wedge(ax, 724, 327, 28, 9.5, 'a', 4.6, -.6); wedge(ax, 728, 20, 24, 9.5, 'c', -4.4, -.8); frame(ax, *R1); name(xd, y1 - .055, 'd', 'First map')
mid = net.points(6492, np.array([19.]))[0][0]; ax.annotate('looks\nempty', xy=(mid[0] - 1.2, mid[1] + 5.2), xytext=(118861, 485101), ha='center', va='center', fontsize=8, fontweight='bold', color='#8a5f00', linespacing=.95, arrowprops=dict(arrowstyle='-|>', color='#8a5f00', lw=1, mutation_scale=7, shrinkA=1, shrinkB=1), zorder=9)
for x in (xa + wa, xb + wb, xc + wc): arrow(x + .02, y1 + hp / 2, x + g - .02, y1 + hp / 2)
bg.scatter([xd + .05], [y1 + hp + .085], s=15, c=DARK, lw=0); bg.text(xd + .11, y1 + hp + .088, 'tree in two photos', ha='left', va='center'); bg.scatter([xd + 1.08], [y1 + hp + .085], s=5, c='.4', marker='s', lw=0); bg.text(xd + 1.13, y1 + hp + .088, 'photo', ha='left', va='center')

# ------------------------------------------------------------------ step 2: three questions
y2 = 2.10; step(2, y2, 'Kerb with no tree on the map looks empty. Ask before believing it'); chip(y2, 'IN', 'satellite map of tree height', BLUE); yq, hq, wq, gq = y2 + .32, 0.98, 1.44, 0.29; xq = [i * (wq + gq) for i in range(3)]; yl, hl = yq + hq + .25, .23; xe = xq[2] + wq + gq; we = TW - xe
for x, t in zip(xq, ('Is a tree seen in two\nor more photos?', 'Does even one photo\nhint at a tree?', 'Does the satellite map\nshow tree crowns?')): bg.add_patch(FancyBboxPatch((x + .02, yq + .02), wq - .04, hq - .04, boxstyle='round,pad=0.02,rounding_size=0.05', fc='#f6f6f4', ec='0.55', lw=.8, zorder=0)); bg.text(x + wq / 2, yq + .065, t, ha='center', va='top', fontsize=8, linespacing=1.08)
name(0, yq - .055, 'e', 'Three questions for every metre of kerb')
wt, ht = 1.22, .52; yt_ = yq + hq - ht - .07
def thumb(i): a = box(xq[i] + (wq - wt) / 2, yt_, wt, ht); a.set_zorder(6); return a
ax = thumb(0); ax.axis('off'); ax.set_xlim(0, 122); ax.set_ylim(0, 52); ax.add_patch(Rectangle((0, 3), 122, 2.5, fc='0.7', ec='none')); ax.add_patch(Rectangle((59, 5), 4, 21, fc='#6b4f35', ec='none')); ax.add_patch(Circle((61, 36), 14, fc=GREEN, ec='none'))
for s in (-1, 1):
    x = 61 + s * 46; ax.add_patch(Rectangle((x - 7, 9), 14, 6, fc='0.25', ec='none')); ax.add_patch(Rectangle((x - 2, 15), 4, 6, fc='0.25', ec='none')); ax.plot([x - s * 3, 61 + s * 4], [18, 7.5], color=YEL, lw=1.6); ax.plot([x - s * 3, 61 + s * 13], [20, 38], color=YEL, lw=1.6)
    for q in (-4, 4): ax.add_patch(Circle((x + q, 8), 2.6, fc='0.25', ec='none'))
im = Image.open(f'{PHOTOS}/photo_724.png').convert('RGB'); cx0, cx1, cy0 = 180, 850, 430; cy1 = cy0 + (cx1 - cx0) * ht / wt; ax = thumb(1); ax.imshow(np.asarray(im), interpolation='lanczos'); ax.set_xlim(cx0, cx1); ax.set_ylim(cy1, cy0); ax.axis('off'); ax.plot([444, 444, 566, 566], [cy0 - 9, 672, 672, cy0 - 9], color=YEL, lw=1.5, ls=(0, (2.2, 1.4))); ax.text(596, cy0 + 30, 'tree a: seen\nin one photo', color='w', ha='left', va='top', bbox=tag, linespacing=1.05)
R2 = (118848, 118886, 485069, 485069 + 38 * ht / wt); ax = thumb(2); ax.set_facecolor('#f1efe9')
for c in streets(ax, *R2, 9):
    for sd in (-1, 1): v, z = cells(c, sd); ax.add_collection(PolyCollection(v, array=z, cmap=HEIGHTS, clim=(2, 11), edgecolor='face', lw=.2, zorder=2))
t = T.loc[989640]; frame(ax, *R2); ax.scatter([t.x], [t.y], s=26, marker='x', color='w', lw=1.8, zorder=6); ax.text(t.x - 1.8, t.y + 1.2, 'tree c', color='w', ha='right', va='center', bbox=tag, zorder=7)
for i, x in enumerate(xq):
    bg.text(x + wq + gq / 2, yq + hq / 2 - .05, 'no', ha='center', va='bottom', fontsize=8); arrow(x + wq / 2, yq + hq + .015, x + wq / 2, yl - .015); bg.text(x + wq / 2 + .06, yq + hq + .125, 'yes', ha='left', va='center', fontsize=8)
    if i < 2: arrow(x + wq + .02, yq + hq / 2, x + wq + gq - .02, yq + hq / 2)
bg.plot([xq[2] + wq + .02, xe + we / 2, xe + we / 2], [yq + hq / 2] * 2 + [yl - .1], color=INK, lw=1.5, solid_joinstyle='miter'); arrow(xe + we / 2, yl - .12, xe + we / 2, yl - .015)
for x, w, k, do in ((xq[0], wq, 'tree', 'leave it'), (xq[1], xq[2] + wq - xq[1], 'unsure', 'look again, in the photos or on the street'), (xe, we, 'empty', 'go there first')):
    bg.add_patch(Rectangle((x, yl), w, hl, fc=COL[k], ec='none')); bg.text(x + w / 2, yl + hl / 2 + .003, k, color='w' if k == 'unsure' else 'k', fontsize=9, fontweight='bold', ha='center', va='center'); bg.text(x + w / 2, yl + hl + .035, do, ha='center', va='top', fontsize=8)

# ------------------------------------------------------------------ step 3: the map and what it changes
y3 = 4.24; step(3, y3, 'Hand the map to the city'); chip(y3, 'OUT', 'tree, empty or unsure for every metre of kerb', '#8a5f00'); ym, hm, wm = y3 + .42, 1.725, 4.12; R3 = (118835, 119015, 485058.6, 485058.6 + 180 * hm / wm); ax = box(.004, ym, wm, hm)
for c in streets(ax, *R3, 5.5):
    for sd in (-1, 1): ax.add_collection(PolyCollection(cells(c, sd)[0], facecolor=CANOPY, edgecolor=CANOPY, lw=.15, zorder=0)); kerb(ax, c, sd, 'label', COL, 2.8)
a = inside(reg, *R3); ax.scatter(a.x, a.y, s=20, facecolor='none', edgecolor='k', lw=.8, zorder=5); wedge(ax, 724, 327, 28, 9.5, 'a', 4.4, .2); wedge(ax, 728, 20, 24, 9.5, 'c', -4.6, -1.0); frame(ax, *R3)
ax.add_patch(Rectangle((R3[1] - 58, R3[2] + .8), 57.2, 9.6, fc='w', ec='none', alpha=.9, zorder=8)); ax.plot([R3[1] - 55, R3[1] - 5], [R3[2] + 3] * 2, color='k', lw=1.5, solid_capstyle='butt', zorder=9); ax.text(R3[1] - 30, R3[2] + 4, '50 m', ha='center', va='bottom', zorder=9)
HL = [Line2D([], [], color=COL[k], lw=3, label=k) for k in COL] + [Line2D([], [], marker='s', ls='', color=CANOPY, ms=6, label='crowns from above'), Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=4.4, mew=.8, label="city's tree records (check only)")]
ax.legend(handles=HL, loc='lower left', bbox_to_anchor=(-0.008, .995), ncols=5, frameon=False, handlelength=1.1, handletextpad=.35, columnspacing=.85, borderaxespad=0, borderpad=.12, fontsize=7); name(0, ym - .19, 'f', 'Final map of the same streets')
xg = wm + .22; ax = box(xg, ym, TW - xg, hm); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 100); name(xg, ym - .19, 'g', 'What the team finds'); ax.text(0, 101, 'Of 100 m that the map calls empty:', ha='left', va='top')
for y, t, v, col in ((62, 'first map', first_share, LOOK), (22, 'final map', last_share, COL['empty'])):
    ax.text(0, y + 19.5, t, ha='left', va='bottom', fontsize=8, fontweight='bold'); ax.add_patch(Rectangle((0, y), v, 17, fc=col, ec='none')); ax.add_patch(Rectangle((v, y), 100 - v, 17, fc='0.86', ec='none')); ax.text(v / 2, y + 8.5, f'{v:.0f} m empty', ha='center', va='center', fontsize=8, fontweight='bold'); ax.text((100 + v) / 2, y + 8.5, f'{100 - v:.0f} m', ha='center', va='center', color='0.2', fontsize=8); ax.text(100, y - 2, 'has a tree', ha='right', va='top', color='0.3')
ax.text(0, 0, 'Checked in 40 new neighbourhoods', ha='left', va='bottom', color='0.3')
fig.savefig(OUT, dpi=DPI)
