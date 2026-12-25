"""Street trees and empty kerb from Amsterdam's open panoramas.

Functions shared by the Kaggle job (kaggle_jobs/templates/amsterdam_transfer.py) and by every later re-scoring.
The rules they follow are in protocols/ams_prereg.md, written before any Amsterdam result was computed.
All coordinates are metres in the Dutch national grid (EPSG:28992) unless stated otherwise.

The mapping and gap rules are those of the Pasadena test (src/pas_e2.py, src/pas_gaps.py), with the settings that were
chosen on the Pasadena validation area. Nothing here is tuned on Amsterdam's tree register.
"""
import math
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

W, H = 1664, 832                     # panorama size the detector was trained on (pixels)
RANGE_MAX, MERGE_R = 15.0, 5.0       # m; Pasadena validation choice
VIEWS_POS, VIEWS_GAP = 1, 2          # minimum views: tree positions / gap analysis; Pasadena validation choice
ASSIGN_MAX = 12.0                    # m; tree -> street cut-off, Pasadena validation choice
END_MARGIN, GRID = 10.0, 1.0         # m; as in Pasadena
S_MAIN, S_ALL = 12, (8, 10, 12, 15)  # m; planting spacings (8 m added for Amsterdam, descriptive)
PHOTO_GAP = 8.0                      # m; photos are thinned to at least this distance (about 10 m along a drive)
PHOTO_REACH = 10.0                   # m; a point of a street counts as photographed if a used photo lies this close


# ------------------------------------------------------------------ pixels -> bearing, depression, position
def box_angles(x0, x1, y1, yaw=0.0):
    """Bearing (deg clockwise from north) and depression (rad below the horizon) of a box's bottom centre, in a level
    360 x 180 deg panorama whose centre column looks in direction `yaw`."""
    az = ((np.asarray(x0, float) + np.asarray(x1, float)) / 2 / W * 360.0 - 180.0 + np.asarray(yaw, float)) % 360.0
    dep = (np.asarray(y1, float) - H / 2) * math.pi / H
    return az, dep


def turn(heading, w=W):
    """Columns by which a north-centred panorama is rolled so that its centre looks in the driving direction, as in the Google
    panoramas on which the detector was trained (the seam, which cuts trees in two, then lies behind the car), and the
    bearing that its centre column has afterwards."""
    shift = int(round(w / 2 - ((heading + 180.0) % 360.0) / 360.0 * w))
    return shift, (-shift / w * 360.0) % 360.0


def turn_to(img, heading):
    shift, yaw = turn(heading, img.shape[1]); return np.roll(img, shift, axis=1), yaw


def drive_heading(xy, max_step=30.0):
    """Driving direction (deg clockwise from grid north) at each photo of one drive, from the positions of the photos before
    and after it; nan where the neighbours are missing or too far away. xy in driving order."""
    xy = np.asarray(xy, float); n = len(xy); out = np.full(n, np.nan)
    for i in range(n):
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        if np.linalg.norm(xy[i] - xy[a]) > max_step: a = i
        if np.linalg.norm(xy[b] - xy[i]) > max_step: b = i
        d = xy[b] - xy[a]
        if d @ d > 1.0: out[i] = math.degrees(math.atan2(d[0], d[1])) % 360.0
    return out


def ground_range(dep, h):
    """Distance on a flat road from a camera h metres high; nan at or above the horizon (same limit as treegeo.py)."""
    dep = np.asarray(dep, float); out = np.full(dep.shape, np.nan); ok = dep >= 1e-2
    out[ok] = np.broadcast_to(h, dep.shape)[ok] / np.tan(dep[ok])
    return out


def place(cam_xy, az_grid_deg, rng):
    a = np.radians(np.asarray(az_grid_deg, float)); r = np.asarray(rng, float)
    return np.asarray(cam_xy, float) + np.stack([r * np.sin(a), r * np.cos(a)], -1)


# ------------------------------------------------------------------ choosing photos
def thin(xy, dmin=PHOTO_GAP):
    """Greedy thinning in the given order: keep a photo if no kept photo lies closer than dmin. Returns kept indices."""
    keep, grid = [], {}
    for i, (x, y) in enumerate(np.asarray(xy, float)):
        gx, gy = int(math.floor(x / dmin)), int(math.floor(y / dmin)); ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (a, b) in grid.get((gx + dx, gy + dy), ()):
                    if (a - x) ** 2 + (b - y) ** 2 < dmin * dmin: ok = False
        if ok:
            keep.append(i); grid.setdefault((gx, gy), []).append((x, y))
    return np.array(keep, int)


# ------------------------------------------------------------------ camera height from the overlap of the photos
def overlap_heights(cam_xy, det_cam, az_grid_deg, dep, score, min_score=0.10, base=(4.0, 20.0), rmax=15.0, rmin=2.0,
                    min_cross=25.0, tol=0.15):
    """Camera heights implied by pairs of detections in two photos of one drive, without any surveyed tree.

    Two bearings to the same trunk from two known camera positions fix its distance R by triangulation; the height that
    puts the box bottom at that distance on the ground is R * tan(depression). A pair is kept if both photos give the same
    height to within `tol` (log ratio). Pairs of different trees give scattered heights, pairs of the same tree one peak."""
    cam_xy = np.asarray(cam_xy, float); det_cam = np.asarray(det_cam, int)
    ok = (np.asarray(score, float) >= min_score) & (np.asarray(dep, float) >= math.radians(4.0)) & (np.asarray(dep, float) <= math.radians(45.0))
    a = np.radians(np.asarray(az_grid_deg, float)); U = np.stack([np.sin(a), np.cos(a)], -1); T = np.tan(np.asarray(dep, float))
    by = {}
    for i in np.where(ok)[0]: by.setdefault(int(det_cam[i]), []).append(i)
    pairs = cKDTree(cam_xy).query_pairs(base[1], output_type='ndarray'); out = []
    for i, j in pairs:
        if i not in by or j not in by: continue
        b = cam_xy[j] - cam_xy[i]
        if b @ b < base[0] ** 2: continue
        I, J = np.array(by[i]), np.array(by[j]); ui, uj = U[I], U[J]
        cr = ui[:, None, 0] * uj[None, :, 1] - ui[:, None, 1] * uj[None, :, 0]          # sin of the crossing angle
        with np.errstate(divide='ignore', invalid='ignore'):
            Ri = (b[0] * uj[None, :, 1] - b[1] * uj[None, :, 0]) / cr                    # distance from photo i
            Rj = (b[0] * ui[:, None, 1] - b[1] * ui[:, None, 0]) / cr                    # distance from photo j
            hi, hj = Ri * T[I][:, None], Rj * T[J][None, :]
            good = (np.abs(cr) >= math.sin(math.radians(min_cross))) & (Ri > rmin) & (Ri < rmax) & (Rj > rmin) & (Rj < rmax)
            good &= np.abs(np.log(np.where(good, hi / hj, 1.0))) <= tol
        if good.any(): out.append(np.sqrt(hi[good] * hj[good]))
    return np.concatenate(out) if out else np.zeros(0)


def peak_height(h, lo=1.0, hi=5.0, width=0.07):
    """Most common height: centre of the +-7 % window that holds the most pairs, then the median inside +-10 % of it."""
    h = np.asarray(h, float); h = np.sort(h[(h > lo) & (h < hi)])
    if len(h) < 30: return float('nan'), len(h)
    c = np.exp(np.arange(math.log(lo), math.log(hi), 0.005))
    n = np.searchsorted(h, c * (1 + width), 'right') - np.searchsorted(h, c * (1 - width), 'left')
    n = n / c                                                                        # pairs per metre, not per log-unit
    m = float(c[int(np.argmax(n))])
    for _ in range(5): m = float(np.median(h[(h > m * 0.9) & (h < m * 1.1)]))
    return m, int(((h > m * 0.9) & (h < m * 1.1)).sum())


# ------------------------------------------------------------------ detections of one tree in several photos
def merge(xy, score, radius=MERGE_R):
    """Greedy, score-ordered merge (the Pasadena rule, src/pas_e2.py): each detection joins the nearest existing centre
    within `radius` (centre = running score-weighted mean), otherwise it starts a new tree."""
    xy = np.asarray(xy, float); score = np.asarray(score, float); order = np.argsort(-score, kind='stable')
    cen, wsum, best, nv, grid = [], [], [], [], {}
    key = lambda x: (int(math.floor(x[0] / radius)), int(math.floor(x[1] / radius)))
    for i in order:
        x, s = xy[i], score[i]; gx, gy = key(x); bk, bd = -1, radius + 1e-9
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for k in grid.get((gx + dx, gy + dy), ()):
                    dd = math.hypot(cen[k][0] - x[0], cen[k][1] - x[1])
                    if dd < bd: bk, bd = k, dd
        if bk >= 0 and bd <= radius:
            old = key(cen[bk]); cen[bk] = (cen[bk] * wsum[bk] + x * s) / (wsum[bk] + s); wsum[bk] += s; nv[bk] += 1
            new = key(cen[bk])
            if new != old: grid[old].remove(bk); grid.setdefault(new, []).append(bk)
            continue
        cen.append(np.array(x, float)); wsum.append(s); best.append(s); nv.append(1); grid.setdefault((gx, gy), []).append(len(cen) - 1)
    C = np.array(cen).reshape(-1, 2)
    return pd.DataFrame(dict(x=C[:, 0], y=C[:, 1], score=best, n_views=nv))


# ------------------------------------------------------------------ streets
STREET_TYPES = ('RB', 'HR', 'PAR', 'VWG', 'ERF')   # carriageway, main carriageway, parallel road, service road, home zone


def build_chains(segments):
    """segments: list of dict(xy=(n,2) array, name, kind). Segments of one street are joined where exactly two of them
    meet, and split at every junction (the Pasadena rule). Returns a list of dict(xy, name, kind, L)."""
    node = lambda p: (int(round(p[0] * 2)), int(round(p[1] * 2)))                    # 0.5 m
    at = {}
    for i, s in enumerate(segments):
        for e in (0, -1): at.setdefault(node(s['xy'][e]), []).append(i)
    def nxt(n, i):
        c = at[n]
        if len(c) != 2 or c[0] == c[1]: return None
        j = c[0] if c[1] == i else c[1]
        return j if (segments[j]['name'] == segments[i]['name'] and segments[j]['kind'] == segments[i]['kind']) else None
    used, chains = set(), []
    for i0 in range(len(segments)):
        if i0 in used: continue
        used.add(i0); xy = [np.asarray(p, float) for p in segments[i0]['xy']]
        for end in (-1, 0):                                                          # extend forwards, then backwards
            i, n = i0, node(xy[end])
            while True:
                j = nxt(n, i)
                if j is None or j in used: break
                q = [np.asarray(p, float) for p in segments[j]['xy']]
                if node(q[0]) != n: q = q[::-1]
                xy = xy + q[1:] if end == -1 else q[1:][::-1] + xy
                used.add(j); i, n = j, node(xy[end])
        P = np.array(xy); P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]]
        if len(P) < 2: continue
        chains.append(dict(xy=P, name=segments[i0]['name'], kind=segments[i0]['kind'], L=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())))
    return chains


class Network:
    """Nearest street, side and distance along it for any point; exact, because lines are cut into pieces of <= 10 m."""

    def __init__(self, chains, piece=10.0):
        A, B, C, S = [], [], [], []
        for ci, c in enumerate(chains):
            P = c['xy']; s = 0.0
            for a, b in zip(P[:-1], P[1:]):
                L = float(np.linalg.norm(b - a)); n = max(1, int(math.ceil(L / piece)))
                for k in range(n):
                    A.append(a + (b - a) * k / n); B.append(a + (b - a) * (k + 1) / n); C.append(ci); S.append(s + L * k / n)
                s += L
        self.A, self.B, self.C, self.S = np.array(A), np.array(B), np.array(C, int), np.array(S)
        self.L = np.array([c['L'] for c in chains]); self.kd = cKDTree((self.A + self.B) / 2); self.piece = piece

    def assign(self, T, cut=ASSIGN_MAX):
        T = np.asarray(T, float).reshape(-1, 2); n = len(T)
        ch, sd, s, dist = np.full(n, -1), np.zeros(n, int), np.full(n, np.nan), np.full(n, np.inf)
        for i, c in enumerate(self.kd.query_ball_point(T, cut + self.piece / 2 + 1e-6) if n else []):
            if not c: continue
            c = np.array(sorted(c)); a, ab = self.A[c], self.B[c] - self.A[c]; L2 = np.maximum((ab ** 2).sum(1), 1e-12)
            u = np.clip(((T[i] - a) * ab).sum(1) / L2, 0, 1); d = np.linalg.norm(T[i] - (a + u[:, None] * ab), axis=1); k = int(np.argmin(d))
            if d[k] > cut: continue
            cr = ab[k, 0] * (T[i, 1] - a[k, 1]) - ab[k, 1] * (T[i, 0] - a[k, 0])
            ch[i], sd[i], s[i], dist[i] = self.C[c[k]], (1 if cr > 0 else -1), self.S[c[k]] + u[k] * math.sqrt(L2[k]), d[k]
        return pd.DataFrame(dict(chain=ch, side=sd, s=s, dist=dist))

    def points(self, ci, s):
        """Coordinates and unit direction at distances s along chain ci."""
        m = np.where(self.C == ci)[0]; j = m[np.clip(np.searchsorted(self.S[m], s, 'right') - 1, 0, len(m) - 1)]
        ab = self.B[j] - self.A[j]; L = np.linalg.norm(ab, axis=1); u = ab / L[:, None]
        return self.A[j] + u * np.minimum(np.asarray(s) - self.S[j], L)[:, None], u


# ------------------------------------------------------------------ empty kerb
def nearest_on_side(sv, g):
    """Distance along the street from each grid position to the nearest tree position in sv."""
    if len(sv) == 0: return np.full(len(g), np.inf)
    sv = np.sort(np.asarray(sv, float)); i = np.searchsorted(sv, g)
    dl = np.where(i > 0, g - sv[np.maximum(i - 1, 0)], np.inf); dr = np.where(i < len(sv), sv[np.minimum(i, len(sv) - 1)] - g, np.inf)
    return np.minimum(dl, dr)


def kerb_table(net, photographed, keep_chain, present, unknown, mapped, later, s_max=max(S_ALL)):
    """One row per metre of examined street side: distance to the nearest tree of each list.
    Examined = sides of the kept chains with at least one present register tree, >= 10 m from the chain ends, photographed."""
    rows = []
    sides = present.loc[present.chain.isin(keep_chain), ['chain', 'side']].drop_duplicates().sort_values(['chain', 'side']).values
    pick = lambda A, c, sd: A.s.values[(A.chain.values == c) & (A.side.values == sd)]
    for c, sd in sides:
        g = np.arange(END_MARGIN, net.L[c] - END_MARGIN + 1e-9, GRID)
        if len(g) == 0: continue
        seen = photographed(c, g); p = pick(present, c, sd)
        rows.append(pd.DataFrame(dict(chain=c, side=sd, s=g, seen=seen, d_present=nearest_on_side(p, g), d_unknown=nearest_on_side(pick(unknown, c, sd), g),
                                      d_mapped=nearest_on_side(pick(mapped, c, sd), g), d_later=nearest_on_side(pick(later, c, sd), g),
                                      **{f'n_{S}': (np.searchsorted(np.sort(p), g + S, 'left') - np.searchsorted(np.sort(p), g - S, 'right')) for S in S_ALL})))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def gap_scores(K, S, flag=None):
    """Lengths (m) by truth and map at spacing S. Kerb within S of a tree of unknown state is left out."""
    K = K[K.seen & (K.d_unknown >= S)]
    e = K.d_present.values >= S; f = (K.d_mapped.values >= S) if flag is None else flag[K.index]
    tp, fp, fn, tn = int((e & f).sum()), int((~e & f).sum()), int((e & ~f).sum()), int((~e & ~f).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def ratios(t):
    n = t['tp'] + t['fp'] + t['fn'] + t['tn']; d = lambda a, b: a / b if b else float('nan')
    r = dict(kerb_km=n / 1000, empty_share=d(t['tp'] + t['fn'], n), flagged_share=d(t['tp'] + t['fp'], n), found=d(t['tp'], t['tp'] + t['fn']),
             truly_empty=d(t['tp'], t['tp'] + t['fp']), empty_if_not_flagged=d(t['fn'], t['fn'] + t['tn']), false_share=d(t['fp'], t['fp'] + t['tn']))
    r['lift'] = d(r['truly_empty'], r['empty_share']); r['F1'] = d(2 * t['tp'], 2 * t['tp'] + t['fp'] + t['fn'])
    return r


# ------------------------------------------------------------------ Eq. (2) of the paper
def eq2(r, d, S):
    """Share of a fully planted kerb shown as empty: trees every d metres, each found with probability r."""
    n = math.floor(2 * S / d); f = 2 * S / d - n
    return (1 - f) * (1 - r) ** n + f * (1 - r) ** (n + 1)


# ------------------------------------------------------------------ map score
def ap_metric(det_xy, score, gt_xy, ignore, thr=4.0):
    """Average precision as in the Pasadena evaluator (audit/fast_ap.py), with distances in the national grid: detections in
    order of score take the nearest remaining tree within thr; trees marked `ignore` are consumed without counting."""
    det_xy, gt_xy = np.asarray(det_xy, float), np.asarray(gt_xy, float); ignore = np.asarray(ignore, bool); ngt = int((~ignore).sum())
    order = np.argsort(-np.asarray(score, float), kind='stable'); cand = cKDTree(gt_xy).query_ball_point(det_xy[order], thr)
    alive = np.ones(len(gt_xy), bool); tp = num = 0; psum = 0.0
    for k, i in enumerate(order):
        c = np.asarray(cand[k], int); c = c[alive[c]] if len(c) else c
        d = np.linalg.norm(gt_xy[c] - det_xy[i], axis=1) if len(c) else np.zeros(0); c, d = c[d < thr], d[d < thr]
        real = c[~ignore[c]] if len(c) else c
        if len(real):
            j = real[int(np.argmin(d[~ignore[c]]))]; tp += 1; num += 1; psum += tp / num; alive[j] = False
        elif len(c): alive[c[int(np.argmin(d))]] = False
        else: num += 1
    return psum / max(ngt, 1), tp / max(ngt, 1)
