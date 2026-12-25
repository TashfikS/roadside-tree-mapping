"""Figure 1: from the data of three places, through one method, to what each place gets.
Usage: python make_fig1.py SRC FIRST_OUTPUT NEW_OUTPUT PASADENA_FOLDER PHOTO_FOLDER RESULTS AMSTERDAM_RESULTS BASEMAP OUT.pdf [dpi]
SRC: amsterdam_test/src; FIRST_OUTPUT, NEW_OUTPUT: outputs of the two Amsterdam runs; PASADENA_FOLDER: output of job_pasadena/pasadena_boxes.py;
PHOTO_FOLDER: photo_dhaka.png, photo_highway.png and photo_724.png (sources and licences in photo_source.txt); RESULTS: results/;
AMSTERDAM_RESULTS: amsterdam_test/results/; BASEMAP: data/basemap_bangladesh_naturalearth.geojson."""
import gzip, json, math, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image, ImageFilter
SRC, FIRST, NEW, PAS, PHOTOS, RES, AR, BASE, OUT = sys.argv[1:10]; DPI = int(sys.argv[10]) if len(sys.argv) > 10 else None
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SRC]; import second_witness as W, ams_score as Q, pasadena_witness as PW, pasadena_tables as PT
from style import *
PWIN, AWIN = (1200, -980, 240), (121430, 491330, 170)                                                      # excerpts: left, bottom, width in metres
LOOK, INK, KEY, SOFT = '#e9b949', '0.15', '#c4146e', '0.34'

# ------------------------------------------------------------------ data
D = PW.inputs(PAS)['test']; pnet, inv = D['net'], D['inv']; rec = inv[inv.tree]; lab = W.labels(D['K'], D['trees'], D['boxes'], D['C']); PK = D['K'].assign(label=lab.label.values, old=lab.old.values)
PK = PK[pd.MultiIndex.from_frame(PK[['chain', 'side']]).isin(pd.MultiIndex.from_frame(rec[['chain', 'side']].drop_duplicates()))]                      # street sides that the city's records can check
PK['truly'] = W.nearest(PK, rec) >= W.S_MAIN; pmap = D['trees'][D['trees'].n_views >= 2]
pan = np.array([PT.enu(float(v['Location'].get('original_lat', v['Location']['lat'])), float(v['Location'].get('original_lng', v['Location']['lng']))) for v in json.load(gzip.open(f'{PAS}/panos_val_test.json.gz', 'rt')).values()])
A = W.amsterdam(NEW, 'test', 'canopy.csv.gz'); lab = W.labels(A['K'], A['trees'], A['boxes'], A['C']); ref = W.reference(A['K'], A['states'], W.S_MAIN); AK = A['K'].assign(label=lab.label.values, truly=np.asarray(ref[0]))[np.asarray(ref[1])]; areg = A['states'][A['states'].state == 'present']
two = {k: json.load(open(f'{AR}/{f}.json'))[g]['S12'] for k, f, g in (('Pasadena', 'pasadena', 'test'),)} | {'Amsterdam': json.load(open(f'{AR}/second_test.json'))['S12']}
share = {k: (100 * v['old_truly_empty'], 100 * v['empty_truly_empty']) for k, v in two.items()}; hw = json.load(open(f'{RES}/hw_test_results.json')); found = [100 * hw[k]['mean'] for k in ('old', 'new')]; print('truly empty', share, 'found', found)

H = 6.47; fig = plt.figure(figsize=(TW, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, TW); bg.set_ylim(H, 0); bg.axis('off'); bg.set_zorder(0)
top = fig.add_axes([0, 0, 1, 1]); top.set_xlim(0, TW); top.set_ylim(H, 0); top.axis('off'); top.set_zorder(9); top.patch.set_alpha(0)
def box(x, y, w, h): a = fig.add_axes([x / TW, 1 - (y + h) / H, w / TW, h / H]); a.set_zorder(3); return a                                             # inches from the top left corner
tag = dict(boxstyle='square,pad=0.22', fc=(0, 0, 0, .70), ec='none')


def head(y, text, note): t = top.text(0, y, text, fontsize=9.5, fontweight='bold', color=BLUE, ha='left', va='center'); w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi; top.text(w + .07, y + .003, note, fontsize=8, color=SOFT, ha='left', va='center')
def name(x, y, letter, text, sub=None):
    top.text(x, y, letter, fontsize=9, fontweight='bold', ha='left', va='baseline'); top.text(x + .13, y, text, fontsize=8, ha='left', va='baseline')
    if sub: top.text(x, y + .135, sub, color=SOFT, ha='left', va='baseline')
def arrow(x0, y0, x1, y1, c=INK, lw=1.3, size=8, ax=None): (ax or top).add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=size, color=c, lw=lw, shrinkA=0, shrinkB=0, joinstyle='miter'))


def picture(ax, im, x0, x1, y0):
    """Part of a photo from column x0 to x1, from row y0 down, filling the axes."""
    w, h = ax.get_position().width * TW, ax.get_position().height * H; ax.imshow(np.asarray(im), interpolation='lanczos'); ax.set_xlim(x0, x1); ax.set_ylim(y0 + (x1 - x0) * h / w, y0); ax.axis('off')


def streets(ax, net, x0, x1, y0, y1, lw):
    for c in range(len(net.L)):
        xy = net.points(c, np.linspace(0, net.L[c], max(2, int(net.L[c] / 3))))[0]
        if not (xy[:, 0].max() < x0 - 20 or xy[:, 0].min() > x1 + 20 or xy[:, 1].max() < y0 - 20 or xy[:, 1].min() > y1 + 20): ax.plot(xy[:, 0], xy[:, 1], color='.86', lw=lw, solid_capstyle='round', zorder=1)


def kerb(ax, K, net, col, colours, lw, x0, x1, y0, y1, offset=4.2):
    k = K[K.x.between(x0 - 9, x1 + 9) & K.y.between(y0 - 9, y1 + 9)]
    for (c, sd), g in k.groupby(['chain', 'side']):
        p, u = net.points(c, g.s.values); q = p + np.stack([-u[:, 1], u[:, 0]], -1) * sd * offset
        s, v = g.s.values, g[col].values; cut = np.r_[0, np.where((np.diff(s) > 1.5) | (v[1:] != v[:-1]))[0] + 1, len(s)]                                    # one line for each run of metres with the same label
        for a, b in zip(cut[:-1], cut[1:]):
            if v[a] in colours: ln = np.vstack([q[a] - u[a] * .5, q[a:b], q[b - 1] + u[b - 1] * .5]); ax.plot(ln[:, 0], ln[:, 1], color=colours[v[a]], lw=lw, zorder=3, solid_capstyle='butt', solid_joinstyle='round')


def frame(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color('.6')
def bar(ax, x0, y0, length, label, left=False): wx = (ax.get_xlim()[1] - ax.get_xlim()[0]); a = x0 if left else x0 - length; ax.add_patch(Rectangle((a - .02 * wx, y0 - .012 * wx), length + .04 * wx, .085 * wx, fc='w', ec='none', alpha=.88, zorder=8)); ax.plot([a, a + length], [y0, y0], color='k', lw=1.4, solid_capstyle='butt', zorder=9); ax.text(a + length / 2, y0 + .008 * wx, label, ha='center', va='bottom', zorder=9)
inside = lambda A, x0, x1, y0, y1, m=1: A[A.x.between(x0 + m, x1 - m) & A.y.between(y0 + m, y1 - m)]

# ------------------------------------------------------------------ row 1: data
gx = .14; wt = (TW - 3 * gx) / 4; ht = .96; xt = [i * (wt + gx) for i in range(4)]; yd = .52
head(.08, 'Data', 'three places'); f22 = pd.read_csv(f'{RES}/e7_bd_results.csv').set_index('key').loc['e3/23']; print('Dhaka photo: measured', f22.aruler_m, 'from the camera height', f22['D_h1.5'])
name(xt[0], .31, 'a', 'Dhaka, phone photos', '22 trees measured on site'); im = Image.open(f'{PHOTOS}/photo_dhaka.png').convert('RGB'); ax = box(xt[0], yd, wt, ht); picture(ax, im, 0, im.size[0], 0); ax.scatter([236], [343], s=34, facecolor='none', edgecolor='#39d353', lw=1.8, zorder=5); ax.text(268, 343, f'measured {f22.aruler_m:.1f} m', color='w', ha='left', va='center', bbox=tag)
name(xt[1], .31, 'b', 'Bangladesh highway', '240 km, crowd-sourced photos'); im = Image.open(f'{PHOTOS}/photo_highway.png').convert('RGB'); ax = box(xt[1], yd, wt, ht); picture(ax, im, 0, im.size[0], 0); w = im.size[0]; q = pd.read_csv(f'{RES}/hw_test_preds_hwb_s0.csv', dtype={'id': str}); q = q[(q.id == '1000078231284036') & (q.score >= .25)]
for r in q.itertuples(): ax.add_patch(Rectangle((r.x0 * w, (r.y0 * .75 - .09802) * w), (r.x1 - r.x0) * w, (r.y1 - r.y0) * .75 * w, fill=False, ec=YEL, lw=1.2))         # the crop starts 0.098 widths below the top of the 4:3 photo
c0 = np.asarray(PT.enu(34.1464, -118.1524), float); R = (c0[0] - 172, c0[0] + 172, c0[1] - 172 * ht / wt, c0[1] + 172 * ht / wt)
name(xt[2], .31, 'c', 'Pasadena', None); ax = box(xt[2], yd, wt, ht); streets(ax, pnet, *R, 3.4); g = rec[rec.x.between(*R[:2]) & rec.y.between(*R[2:])]; ax.scatter(g.x, g.y, s=8, facecolor='none', edgecolor='.2', lw=.6, zorder=4); g = pan[(pan[:, 0] > R[0]) & (pan[:, 0] < R[1]) & (pan[:, 1] > R[2]) & (pan[:, 1] < R[3])]; ax.scatter(g[:, 0], g[:, 1], s=2.2, marker='s', c=BLUE, lw=0, zorder=3); frame(ax, *R); bar(ax, R[1] - 14, R[2] + 14, 100, '100 m')
top.scatter([xt[2] + .035], [.418], s=9, facecolor='none', edgecolor='.2', lw=.7); top.text(xt[2] + .09, .445, '9,782 city records', color=SOFT, va='baseline'); top.scatter([xt[2] + 1.08], [.418], s=5, marker='s', c=BLUE, lw=0); top.text(xt[2] + 1.13, .445, 'camera', color=SOFT, va='baseline')
name(xt[3], .31, 'd', 'Amsterdam', '57,507 city photos, tree register'); im = Image.open(f'{PHOTOS}/photo_724.png').convert('RGB'); iw, ih = im.size
for b in [(0, 425, 14, 462), (968, 338, 1012, 358), (0, 478, 62, 505)]: im.paste(im.crop(b).filter(ImageFilter.GaussianBlur(7)), b)                       # lettering
ph, det, ch, _, _ = Q.load(FIRST); p = ph[ph.pano == 'recording_2025-07-31_06-59-14_00724'].iloc[0]; h_cam = float(Q.drive_heights(ph, det)[0].set_index('drive').height[p.drive]); d = det[det.pid == p.pid]; d = d.iloc[(d.score - .74).abs().values.argmin()]; az, half, dep = (d.az - p.north) % 360, (d.x1 - d.x0) * 180 / 1664, math.degrees(d.dep); dist = h_cam / math.tan(math.radians(dep))
f = iw / 2 / math.tan(math.radians(41)); yh = ih * .55; px = lambda a: iw / 2 + f * math.tan(math.radians((a - 327 + 180) % 360 - 180)); yb = yh + f * math.tan(math.radians(dep)) / math.cos(math.radians(az - 327))
ax = box(xt[3], yd, wt, ht); picture(ax, im, 0, iw, 100); ax.plot([px(az - half)] * 2 + [px(az + half)] * 2, [96, yb, yb, 96], color=YEL, lw=1.4); ax.scatter([px(az)], [yb], s=22, color=KEY, edgecolor='w', lw=.8, zorder=5); ax.text(px(az) - 34, yb - 12, f'{dist:.1f} m away', color='w', ha='right', va='bottom', bbox=tag); print('Amsterdam photo', h_cam, dep, dist)

# ------------------------------------------------------------------ row 2: method
ym = 1.70; hm = 2.15; bg.add_patch(FancyBboxPatch((.02, ym + .02), TW - .04, hm - .04, boxstyle='round,pad=0.02,rounding_size=0.06', fc='#f4f5f3', ec='0.78', lw=.7))
for x in xt: arrow(x + wt / 2, yd + ht + .02, x + wt / 2, ym - .015, c='.45', lw=1.6, size=9)
m0 = .08; top.text(m0, ym + .13, 'Method', fontsize=9.5, fontweight='bold', color=BLUE, ha='left', va='center'); top.text(m0 + .575, ym + .133, 'from photo to label', fontsize=8, color=SOFT, ha='left', va='center'); yn = ym + .39; yc = yn + .19; hc = hm - (yc - ym) - .07
we, wf = 1.40, 1.50; xe = m0; xf = xe + we + .17; xg = xf + wf + .18; wg = TW - xg - .08
name(xe, yn, 'e', 'Distance, from', None); top.text(xe + .13, yn + .13, 'the camera height', fontsize=8, ha='left', va='baseline'); ax = box(xe, yc, we, hc); ax.axis('off'); ax.set_xlim(-14, 114); r = hc / we * 128; ax.set_ylim(-20, r - 20)
ax.add_patch(Rectangle((-10, 0), 124, 5, fc='0.84', ec='none')); ax.plot([-10, 114], [5, 5], color='0.4', lw=.8); ax.plot([10, 10], [5, 40], color='0.25', lw=1.4); ax.add_patch(Rectangle((4.5, 38), 11, 8, fc='0.2', ec='none')); ax.plot([16, 88], [41.5, 41.5], color='0.45', lw=.6, ls=(0, (3, 2)))
ax.add_patch(Rectangle((90, 5), 4.5, 36, fc='#6b4f35', ec='none')); ax.add_patch(Circle((92.2, 55), 18, fc=GREEN, ec='none')); arr = lambda a, b, **k: ax.annotate('', xy=b, xytext=a, arrowprops=dict(shrinkA=0, shrinkB=0, **k)); ax.scatter([92.2], [5], s=18, color=KEY, edgecolor='w', lw=.6, zorder=6)
arr((15, 41), (89.6, 6.6), arrowstyle='-|>', color=BLUE, lw=1.3, mutation_scale=7); ax.add_patch(Arc((15, 41.5), 62, 62, theta1=-24.5, theta2=0, color=BLUE, lw=.8)); ax.text(50, 33.8, 'α', color=BLUE, fontsize=8.5, ha='left', va='center')
arr((0, 5), (0, 41.5), arrowstyle='<|-|>', lw=.6, color='k', mutation_scale=5); ax.text(-3, 23, 'h', style='italic', fontsize=8.5, ha='right', va='center'); arr((10, -5), (92, -5), arrowstyle='<|-|>', lw=.6, color='k', mutation_scale=5); ax.text(51, -7.5, 'D', style='italic', fontsize=8.5, ha='center', va='top')
ax.text(46, 101, 'D = h / tan α', color=BLUE, fontsize=9, ha='center', va='center'); ax.text(37, 84, f'photo d: {h_cam:.2f} m / tan {dep:.0f}°\n= {dist:.1f} m', color=BLUE, ha='center', va='center', linespacing=1.15)

name(xf, yn, 'f', 'Photo map: kerb without', None); top.text(xf + .13, yn + .13, 'a tree looks empty', fontsize=8, ha='left', va='baseline'); ax = box(xf, yc, wf, hc); R = (-2986, -2800, -1737, -1737 + 186 * hc / wf); c = int(pnet.assign(np.array([[-2833.8, -1725.5]])).chain.iloc[0])
xy = pnet.points(c, np.arange(0, pnet.L[c], 2.))[0]; ax.plot(xy[:, 0], xy[:, 1], color='.80', lw=6, solid_capstyle='round', zorder=1); one = PK[PK.chain == c]; kerb(ax, one, pnet, 'old', {True: LOOK}, 3.6, *R, offset=7.5); g = pmap[pmap.chain == c]; ax.scatter(g.x, g.y, s=9, c=BLUE, lw=0, zorder=5); g = rec[rec.chain == c]; ax.scatter(g.x, g.y, s=13, facecolor='none', edgecolor='.2', lw=.6, zorder=4)
dpan = pnet.assign(pan); g = pan[(dpan.chain == c).values & (dpan.dist < 3).values]; ax.scatter(g[:, 0], g[:, 1], s=4, marker='s', c='.45', lw=0, zorder=2); ax.set_xlim(*R[:2]); ax.set_ylim(*R[2:]); ax.set_aspect('equal'); ax.axis('off')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, ms=3.4, mew=0, label='mapped tree'), Line2D([], [], marker='o', ls='', mfc='none', mec='.2', ms=3.8, mew=.6, label='city record'), Line2D([], [], marker='s', ls='', color='.45', ms=2.4, mew=0, label='camera'), Line2D([], [], color=LOOK, lw=3, label='looks empty')], loc='upper left', bbox_to_anchor=(-.02, .98), frameon=False, handlelength=1.0, handletextpad=.4, labelspacing=.28, borderaxespad=0, borderpad=0)

name(xg, yn, 'g', 'Three questions for every metre of kerb', None); yr = [yn + .11 + i * .465 for i in range(3)]; tw, th = .74, .375; xc = xg + wg - .66
Qs = ('Is a tree seen in\ntwo or more photos?', 'Does even one photo\nhint at a tree?', 'Does the satellite map\nshow tree crowns?')
for i, (y, t) in enumerate(zip(yr, Qs)):
    top.text(xg + tw + .08, y + th / 2, t, ha='left', va='center', fontsize=7.6, linespacing=1.08); top.text(xc - .16, y + th / 2 - .035, 'yes', ha='center', va='bottom'); arrow(xc - .27, y + th / 2, xc - .03, y + th / 2)
    if i < 2: arrow(xg + tw / 2, y + th + .008, xg + tw / 2, yr[i + 1] - .008, lw=1.1, size=6); top.text(xg + tw / 2 + .05, y + th + .047, 'no', ha='left', va='center')
def chip(y, h, k, t, sub): top.add_patch(Rectangle((xc, y), .66, h, fc=COL[k], ec='none')); c_ = 'w' if k == 'unsure' else 'k'; top.text(xc + .33, y + h / 2 - (.055 if sub else 0) + .004, t, color=c_, fontsize=8.5, fontweight='bold', ha='center', va='center'); top.text(xc + .33, y + h / 2 + .075, sub, color=c_, ha='center', va='center') if sub else None
chip(yr[0] + .02, th - .04, 'tree', 'tree', 'leave it'); chip(yr[1] + .02, yr[2] - yr[1] + th - .04, 'unsure', 'unsure', 'look again'); ye = yr[2] + th + .075; chip(ye, .215, 'empty', 'empty', None); top.plot([xg + tw / 2] * 2 + [xc - .12], [yr[2] + th + .008, ye + .107, ye + .107], color=INK, lw=1.1, solid_joinstyle='miter'); arrow(xc - .14, ye + .107, xc - .03, ye + .107); top.text(xg + tw / 2 + .05, ye + .09, 'no to all three: go there first', ha='left', va='bottom')
# small pictures for the three questions
def thumb(i): a = box(xg, yr[i], tw, th); a.set_zorder(6); return a
ax = thumb(0); ax.set_facecolor('w'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_xlim(-3, 125); ax.set_ylim(0, 128 * th / tw); ax.add_patch(Rectangle((-3, 4), 128, 2.5, fc='0.7', ec='none')); ax.add_patch(Rectangle((59, 6), 4, 24, fc='#6b4f35', ec='none')); ax.add_patch(Circle((61, 41), 15.5, fc=GREEN, ec='none'))
for s in (-1, 1):
    x = 61 + s * 46; ax.add_patch(Rectangle((x - 8, 10), 16, 7, fc='0.25', ec='none')); ax.add_patch(Rectangle((x - 2, 17), 4, 7, fc='0.25', ec='none')); ax.plot([x - s * 3, 61 + s * 4], [21, 9], color=BLUE, lw=1.2); ax.plot([x - s * 3, 61 + s * 14], [23, 43], color=BLUE, lw=1.2)
    for q in (-4.5, 4.5): ax.add_patch(Circle((x + q, 9), 3, fc='0.25', ec='none'))
ax = thumb(1); picture(ax, im, 235, 745, 452); ax.plot([444, 444, 566, 566], [440, 672, 672, 440], color=YEL, lw=1.4, ls=(0, (2.2, 1.3)))
STR = np.load(f'{PAS}/amsterdam_canopy_strips.npz'); HE, IX = STR['heights'], STR['index']; off = np.r_[0, np.cumsum(IX[:, 2])]; net1 = W.L.Network(ch); ax = thumb(2); ax.set_facecolor('#efece4'); R = (118848, 118886, 485069, 485069 + 38 * th / tw); CM = mpl.colors.LinearSegmentedColormap.from_list('h', ['#e3f0dd', '#8fc58a', '#2f7d4f', '#0f3d22'])
for i, (c, sd, n) in enumerate(IX):
    xy, u = net1.points(int(c), np.array([net1.L[int(c)] / 2]))
    if abs(xy[0, 0] - 118867) > 160 or abs(xy[0, 1] - 485079) > 160: continue
    v = HE[off[i]:off[i + 1]]; xy, u = net1.points(int(c), np.arange(len(v), dtype=float)); m = np.stack([-u[:, 1], u[:, 0]], -1) * int(sd); P_, z = [], []
    if int(sd) == 1: ax.plot(xy[:, 0], xy[:, 1], color='w', lw=5, zorder=1)
    for j in range(12):
        for a in np.where((v[:, j] >= 3) & (v[:, j] <= 60))[0]: b, t_, k = xy[a], u[a] * .52, m[a]; P_.append([b - t_ + k * (j + .5), b + t_ + k * (j + .5), b + t_ + k * (j + 1.52), b - t_ + k * (j + 1.52)]); z.append(v[a, j])
    if P_: ax.add_collection(PolyCollection(P_, array=np.array(z, float), cmap=CM, clim=(2, 11), edgecolor='face', lw=.2, zorder=2))
ax.set_xlim(*R[:2]); ax.set_ylim(*R[2:]); ax.set_xticks([]); ax.set_yticks([]); [(s.set_visible(True), s.set_color('.6')) for s in ax.spines.values()]

# ------------------------------------------------------------------ row 3: output
yo = ym + hm + .17; go = .16; wo = (TW - 2 * go) / 3; xo = [i * (wo + go) for i in range(3)]; ho = 1.20; yp = yo + .53
for x in xo: arrow(x + wo / 2, ym + hm + .015, x + wo / 2, ym + hm + .15, c='.45', lw=1.6, size=9)
head(yo + .10, 'Output', 'what each place gets')


def pair(x, y, title, rows, mark=None):
    """Two bars on a scale from 0 to 100 with their names, under an output."""
    top.text(x, y, title, ha='left', va='baseline'); xb, L = x + .70, wo - .70
    for i, (t, v, col, c_) in enumerate(rows):
        yy = y + .055 + i * .165; top.add_patch(Rectangle((xb, yy), L, .135, fc='0.90', ec='none')); top.add_patch(Rectangle((xb, yy), L * v / 100, .135, fc=col, ec='none')); top.text(xb + L * v / 100 - .035, yy + .072, f'{v:.0f}', color=c_, ha='right', va='center', fontweight='bold'); top.text(x, yy + .072, t, ha='left', va='center', color='k')
    if mark: xm = xb + L * mark / 100; top.plot([xm, xm], [y + .045, y + .375], color=INK, lw=1, ls=(0, (2.5, 1.5))); top.text(xm, y, 'for gaps: 70', ha='center', va='baseline')


# the highway on the map
RT = pd.read_csv(f'{RES}/chm_corridor_100m.csv').sort_values('km'); den = pd.read_csv(f'{RES}/hw_heat_ranking.csv').set_index('km').trees_per_km; feats = json.load(open(BASE))['features']; name(xo[0], yo + .33, 'h', 'Highway: trees per km', 'no single gaps: too many trees missed')
ax = box(xo[0], yp, wo, ho); ax.set_facecolor('#dde9f2'); la0, la1 = 22.24, 23.82; mid = 91.22; half_w = (la1 - la0) * wo / ho / math.cos(math.radians(23)) / 2
for q in feats:
    g, l = q['geometry'], q['properties']['layer']
    if l == 'admin_0_countries':
        for r in ([g['coordinates'][0]] if g['type'] == 'Polygon' else [p[0] for p in g['coordinates']]): ax.add_patch(Polygon(r, closed=True, fc='#f3f1ec' if q['properties']['ADM0_A3'] == 'BGD' else '#e4e1da', ec='0.6', lw=.5, zorder=1))
    if l == 'rivers_lake_centerlines':
        for r in ([g['coordinates']] if g['type'] == 'LineString' else g['coordinates']): r = np.array(r); ax.plot(r[:, 0], r[:, 1], color='#a9c6dc', lw=.8, zorder=2)
cls = [(0, 10, '#e9b949', 'under 10'), (10, 20, '#8dbb8a', '10 to 20'), (20, 1e9, '#1f6b3f', 'over 20')]; pts = RT[['lon', 'lat']].values; km = RT.km.values.astype(int) // 5; five = den.groupby(den.index // 5).mean()     # mean of the mapped kilometres in each stretch of 5 km
ax.plot(pts[:, 0], pts[:, 1], color='w', lw=6.2, zorder=3, solid_capstyle='round')
for j in range(km.max() + 1):
    w_ = np.where(km == j)[0]; ln = pts[w_[0]:min(w_[-1] + 2, len(pts))]; c = next((c for a, b, c, _ in cls if a <= five.get(j, -1) < b), None); ax.plot(ln[:, 0], ln[:, 1], color=c or '0.55', lw=4.4 if c else 1.8, zorder=5 if c else 4, solid_capstyle='butt', solid_joinstyle='round')
for n_, (lo, la), dx, ha in (('Dhaka', pts[0], -.07, 'right'), ('Chattogram', pts[-1], -.08, 'right')): ax.plot([lo], [la], 's', ms=3.4, color='k', zorder=7); ax.text(lo + dx, la + (.03 if n_ == 'Dhaka' else -.01), n_, ha=ha, va='center', zorder=7)
ax.set_xlim(mid - half_w, mid + half_w); ax.set_ylim(la0, la1); ax.set_xticks([]); ax.set_yticks([]); [(s.set_visible(True), s.set_color('.6')) for s in ax.spines.values()]
ax.legend(handles=[Line2D([], [], color=c, lw=3, label=t) for _, _, c, t in cls] + [Line2D([], [], color='0.55', lw=1.8, label='no photos')], loc='upper right', frameon=False, handlelength=1.1, handletextpad=.4, labelspacing=.22, borderaxespad=.35, borderpad=0)
kx = 50 / (111.32 * math.cos(math.radians(22.3))); x0 = mid - half_w + .12; ax.plot([x0, x0 + kx], [la0 + .09] * 2, color='k', lw=1.4, solid_capstyle='butt'); ax.text(x0 + kx / 2, la0 + .12, '50 km', ha='center', va='bottom'); print('stretches of 5 km by class', [(t, int(((five >= a) & (five < b)).sum())) for a, b, _, t in cls], 'of 48; mapped km', len(den))
pair(xo[0], yp + ho + .155, 'Of 100 marked trees, found:', (('no local photos', found[0], '0.62', 'k'), ('local photos', found[1], GREEN, 'w')), mark=70)
# the two cities
for i, (city, K, net, trees, R) in enumerate((('Pasadena', PK, pnet, rec, PWIN), ('Amsterdam', AK, A['net'], areg, AWIN)), 1):
    name(xo[i], yo + .33, 'hij'[i], f'{city}: labelled kerb', None); ax = box(xo[i], yp, wo, ho); R_w = R[2]; R = (R[0], R[0] + R[2], R[1], R[1] + R[2] * ho / wo); streets(ax, net, *R, 4.6); kerb(ax, K, net, 'label', COL, 2.8, *R); g = inside(trees, *R); ax.scatter(g.x.astype(float), g.y.astype(float), s=11, facecolor='none', edgecolor='k', lw=.6, zorder=5); frame(ax, *R); bar(ax, R[0] + .045 * R_w, R[2] + (.045 if i == 1 else .535) * R_w, 50, '50 m', left=True)
    q = K[K.x.between(*R[:2]) & K.y.between(*R[2:])]; print(city, 'excerpt', R, len(q), {k: (int((q.label == k).sum()), round(q[q.label == k].truly.mean(), 2)) for k in COL}); a, b = share[city]; pair(xo[i], yp + ho + .155, 'Of 100 m called empty, truly empty:', (('photo map', a, LOOK, 'k'), ('final label', b, COL['empty'], 'k')))
y = yo + .455
for i in (1, 2):
    x = xo[i]
    for k, wk in (('tree', .36), ('empty', .47), ('unsure', .52)): top.plot([x, x + .13], [y - .028] * 2, color=COL[k], lw=2.6, solid_capstyle='butt'); top.text(x + .165, y, k, color=SOFT, va='baseline'); x += wk
    top.scatter([x + .04], [y - .028], s=11, facecolor='none', edgecolor='k', lw=.6); top.text(x + .10, y, 'record', color=SOFT, va='baseline')
for x, t in zip(xo, ('Use: which stretch to survey first', 'Use: which kerb to visit first', 'Use: which kerb to visit first')): top.text(x, yp + ho + .67, t, ha='left', va='baseline', fontsize=8, fontweight='bold', color='#7a5600')
fig.savefig(OUT, dpi=DPI)
