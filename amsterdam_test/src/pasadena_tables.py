"""Pasadena in the same form as the Amsterdam tables: photos, boxes with ground positions, streets, register trees, canopy
beside the street. Same rules as src/pas_e2.py and src/pas_gaps.py; the kerb code is then shared by both cities."""
import ast, collections, gzip, json, math, os, sys
import numpy as np, pandas as pd
import ams_lib as L

RE, LAT0, LON0 = 6371008.8, 34.15, -118.13
KX, KY = RE * math.cos(math.radians(LAT0)) * math.pi / 180, RE * math.pi / 180          # metres per degree
NONTREE = ['UNDER PROCESS FOR PLANT', 'NO ROOM FOR REPLANT', 'PLANTING SITE-SMALL', 'PLANTING SITE-MEDIUM', 'PLANTING SITE-LARGE',
           'STUMP', 'NO TREE AT THIS SITE', 'INSUFFICIENT PLANTING SITE']
enu = lambda la, lo: np.stack([(np.asarray(lo, float) - LON0) * KX, (np.asarray(la, float) - LAT0) * KY], -1)
ll = lambda xy: (np.asarray(xy)[..., 1] / KY + LAT0, np.asarray(xy)[..., 0] / KX + LON0)
is_fwy = lambda n: n == '' or n.startswith(('I-', 'SR-', 'CA-', 'US-')) or 'Fwy' in n or 'Freeway' in n


def load(folder, h_cam=3.0):
    J = lambda n: json.load(gzip.open(os.path.join(folder, n), 'rt'))
    panos, rois, dd = J('panos_val_test.json.gz'), J('rois.json.gz'), J('trees_val_test.json.gz')

    def where(la, lo):
        for k, r in enumerate(rois):
            a, b, c, d = r['roi']
            if min(a, c) <= la <= max(a, c) and min(b, d) <= lo <= max(b, d): return r['train_val_test'], k
        return None, -1
    used = set(json.load(open(os.path.join(folder, 'photos_used.json')))['photos']); rows = []
    for k, v in panos.items():
        if k not in used: continue
        la, lo = float(v['Location']['original_lat']), float(v['Location']['original_lng']); t, r = where(la, lo)
        rows.append((k, la, lo, float(v['Projection']['pano_yaw_deg']), {1: 'val', 2: 'test'}[t], r, v['Data'].get('image_date', '')))
    ph = pd.DataFrame(rows, columns=['pano', 'lat', 'lon', 'yaw', 'role', 'roi', 'date']); xy = enu(ph.lat, ph.lon); ph['x'], ph['y'] = xy[:, 0], xy[:, 1]; ph['pid'] = np.arange(len(ph))
    det = pd.read_csv(os.path.join(folder, 'student_raw_dets.csv')).merge(ph[['pano', 'pid', 'x', 'y', 'yaw', 'role']], on='pano')
    det = det.rename(columns=dict(x='cx', y='cy')); det['az'], det['dep'] = L.box_angles(det.x0, det.x1, det.y1, det.yaw.values); det['h'] = h_cam
    # streets: the link graph of the panoramas, split at junctions (src/pas_gaps.py)
    pos = {k: enu(float(v['Location']['lat']), float(v['Location']['lng'])) for k, v in panos.items()}; name = {k: v['Location'].get('description', '') for k, v in panos.items()}
    area = {k: where(float(v['Location']['lat']), float(v['Location']['lng'])) for k, v in panos.items()}; chains = []
    for A, role in ((1, 'val'), (2, 'test')):
        S = [k for k in panos if area[k][0] == A and not is_fwy(name[k])]; inS = set(S); nbr = collections.defaultdict(dict); inter = set()
        for k in S:
            for l in panos[k].get('Links', []):
                b = l['panoId']
                if b in inS and name[b] == name[k]: nbr[k][b] = 1; nbr[b][k] = 1
                elif l.get('description', '') not in ('', name[k]): inter.add(k)
        brk = [k for k in S if len(nbr[k]) != 2 or k in inter]; bs = set(brk); seen = set()
        for a in brk:
            for b in list(nbr[a]):
                if tuple(sorted((a, b))) in seen: continue
                p = [a, b]
                while p[-1] not in bs:
                    nx = [n for n in nbr[p[-1]] if n != p[-2]]
                    if not nx or nx[0] in p: break
                    p.append(nx[0])
                for u, v in zip(p, p[1:]): seen.add(tuple(sorted((u, v))))
                P = np.array([pos[k] for k in p]); keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]; P = P[keep]
                if len(P) >= 2: chains.append(dict(xy=P, name=name[a], role=role, roi=area[a][1], L=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())))
    # register
    out = []
    for role in ('val', 'test'):
        inv = pd.DataFrame(dd[role]); ext = inv.extended.apply(lambda e: e if isinstance(e, dict) else ast.literal_eval(e)); inv['cn'] = ext.apply(lambda e: (e.get('Common_Name') or '').upper().strip())
        for c in ('DBH', 'Diameter', 'Height'):
            if any(c in e for e in ext.iloc[:50]): inv[c.lower()] = [e.get(c) for e in ext]
        xy = enu(inv.lat, inv.lng); out.append(inv.assign(x=xy[:, 0], y=xy[:, 1], role=role, tree=~inv.cn.isin(NONTREE))[['x', 'y', 'role', 'tree', 'cn'] + [c for c in ('dbh', 'diameter', 'height') if c in inv]])
    return ph, det, chains, pd.concat(out, ignore_index=True), rois


def canopy_strips(folder, chains, net):
    """Canopy height at 1-12 m beside the street, per metre and side, read from the crops of the global canopy height map."""
    Z = np.load(os.path.join(folder, 'pasadena_canopy.npz')); M = json.load(open(os.path.join(folder, 'pasadena_canopy.json'))); crops = []
    for i, m in enumerate(M):
        for q, t in m['crops'].items(): crops.append((Z[f'{i}|{q}'], t))
    rows = []
    for c in range(len(chains)):
        s = np.arange(0, net.L[c] + 1e-6, 1.0); xy, u = net.points(c, s); nrm = np.stack([-u[:, 1], u[:, 0]], -1)
        for sd in (1, -1):
            pt = xy[:, None] + np.arange(1, 13)[None, :, None] * sd * nrm[:, None]; la, lo = ll(pt); X = np.radians(lo) * 6378137.0; Y = np.log(np.tan(np.pi / 4 + np.radians(la) / 2)) * 6378137.0; v = np.full(X.shape, np.nan)
            for a, t in crops:                                                      # t: x = t0*col + t2, y = t4*row + t5
                co, ro = np.floor((X - t[2]) / t[0]).astype(int), np.floor((Y - t[5]) / t[4]).astype(int); ok = (co >= 0) & (ro >= 0) & (co < a.shape[1]) & (ro < a.shape[0]) & np.isnan(v); v[ok] = a[ro[ok], co[ok]]
            v[v > 60] = 0; rows.append(pd.DataFrame(dict(chain=c, side=sd, s=s, **{f'c{h}': (v >= h).sum(1) for h in (2, 3, 5)}, missing=np.isnan(v).sum(1))))
    return pd.concat(rows, ignore_index=True)
