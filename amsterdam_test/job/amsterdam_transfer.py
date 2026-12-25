"""Amsterdam, map A: the released Pasadena detector, unchanged, on the city's own panoramas (rules: protocols/ams_prereg.md).

Downloads the open data (photos CC BY 4.0, tree register and street network CC0), detects trees, finds the camera height
from the overlap of the photos, and scores the map with ams_score.py. All settings were fixed before the run.
Needs a GPU and internet access; no Kaggle data set. Photos are not kept: only boxes, positions and results are saved.
Panoramas: Gemeente Amsterdam, CC BY 4.0."""
import collections, concurrent.futures as cf, hashlib, json, math, os, subprocess, sys, time
if not os.environ.get('AMS_TEST'): subprocess.run('pip install -q ultralytics pyproj shapely rasterio', shell=True)
import cv2, numpy as np, pandas as pd, requests

OUT = os.environ.get('AMS_OUT', '/kaggle/working'); TMP = os.environ.get('AMS_TMP', '/kaggle/temp/ams'); os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
SRC = __SRC__
for n, t in SRC.items(): open(os.path.join(OUT, n), 'w').write(t)
sys.path.insert(0, OUT)
import ams_lib as L, ams_score as Q
from ams_state import tree_states
CODES = __CODES__
WEIGHTS = 'https://github.com/TashfikS/roadside-tree-mapping/releases/download/v1.0/pasadena_retrained_student.pt'
SHA = '570bb3301579b4b1265d6923389344d5bc9823d9ff8b3cd2eea4ae19ec8edfb2'
CITY = 'https://api.data.amsterdam.nl/v1/'; PHOTOS = 'https://api.data.amsterdam.nl/panorama/panoramas/'
ROADS = 'https://api.pdok.nl/rws/nationaal-wegenbestand-wegen/ogc/v1/collections/wegvakken/items'
CHM = os.environ.get('AMS_CHM') or 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/'
WORKERS, STOP_H = 12, 9.5
T0 = time.time(); INFO = dict(started=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()))
p = lambda n: os.path.join(OUT, n)


def log(*a): print(f'[{(time.time() - T0) / 60:6.1f} min]', *a, flush=True)


def save_info(**k): INFO.update(k); json.dump(INFO, open(p('info.json'), 'w'), indent=1, default=str)


# ================================================================ download helpers
S = requests.Session(); S.headers['User-Agent'] = 'roadside-tree-mapping research (https://github.com/TashfikS/roadside-tree-mapping)'
S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=WORKERS + 4, pool_maxsize=WORKERS + 4))


def get(url, tries=7, **kw):
    err = None
    for k in range(tries):
        try:
            r = S.get(url, timeout=(15, 180), **kw)
            if r.status_code == 200: return r
            err = f'HTTP {r.status_code}'
            if r.status_code in (400, 401, 404): break
        except requests.RequestException as e: err = repr(e)[:200]
        time.sleep(min(60, 2 ** k))
    raise RuntimeError(f'{url[:140]} -> {err}')


def get_json(url, tries=8, **kw):
    """The same for data: asks again when a reply is not valid JSON, as happens when the server fails while it is answering."""
    for k in range(tries):
        r = get(url, **kw)
        try: return r.json()
        except ValueError: err = f'a reply of {len(r.content)} bytes that is not data: {r.text[:100]!r}'
        log('  asking again after', err); time.sleep(min(60, 2 ** k))
    raise RuntimeError(f'{url[:140]} -> {err}')


def many(fn, items, workers=4):
    with cf.ThreadPoolExecutor(workers) as ex: return list(ex.map(fn, items))


# ================================================================ 1. neighbourhoods, streets
from pyproj import Transformer
from shapely.geometry import shape, box, Point
from shapely.ops import unary_union
TO_RD, TO_LL = Transformer.from_crs(4326, 28992, always_xy=True), Transformer.from_crs(28992, 4326, always_xy=True)


def rd(lon, lat): x, y = TO_RD.transform(np.asarray(lon, float), np.asarray(lat, float)); return np.stack([x, y], -1)


def north_of(lon, lat):
    """Direction of true north in the national grid (deg), at each point."""
    a, b = rd(lon, lat), rd(lon, np.asarray(lat, float) + 1e-4); return np.degrees(np.arctan2(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]))


log('neighbourhoods and streets')
j = get_json(CITY + 'gebieden/buurten/', params={'eindGeldigheid[isnull]': 'true', '_pageSize': 1000})['_embedded']['buurten']
AREA = {b['code']: dict(id=b['identificatie'], name=b['naam'], geom=shape(b['geometrie']).buffer(0)) for b in j}
ROLE = {c: r for r in CODES for c in CODES[r]}; missing = [c for c in ROLE if c not in AREA]
assert not missing, f'neighbourhoods not found: {missing}'
seg, url, par, raw = [], ROADS, dict(f='json', limit=1000, gme_naam='Amsterdam', crs='http://www.opengis.net/def/crs/EPSG/0/28992'), 0
while url:
    g = get_json(url, params=par); par = None; raw += len(g['features'])
    for f in g['features']:
        a = f['properties']
        if a['wegbehsrt'] != 'G' or a['bst_code'] not in L.STREET_TYPES or not a['stt_naam']: continue
        for q in (f['geometry']['coordinates'] if f['geometry']['type'] == 'MultiLineString' else [f['geometry']['coordinates']]):
            if len(q) >= 2: seg.append(dict(xy=np.array(q, float)[:, :2], name=a['stt_naam'], kind=a['bst_code']))
    url = next((k['href'] for k in g.get('links', []) if k.get('rel') == 'next'), None)
ALL = L.build_chains(seg); ALL = [c for c in ALL if c['L'] >= 1.0]


def middle(c):
    d = np.linalg.norm(np.diff(c['xy'], axis=0), axis=1); s = np.r_[0, np.cumsum(d)]; k = min(int(np.searchsorted(s, s[-1] / 2, 'right')) - 1, len(d) - 1)
    return c['xy'][k] + (c['xy'][k + 1] - c['xy'][k]) * (s[-1] / 2 - s[k]) / max(d[k], 1e-9)


zone = {c: AREA[c]['geom'] for c in ROLE}; near = unary_union([g.buffer(100) for g in zone.values()]); keep = []
for c in ALL:
    x0, y0 = c['xy'].min(0); x1, y1 = c['xy'].max(0); bb = box(x0, y0, x1 + .01, y1 + .01)
    if not near.intersects(bb): continue
    m = Point(*middle(c)); c['nb'] = next((k for k, g in zone.items() if g.contains(m)), ''); c['role'] = ROLE.get(c['nb'], ''); keep.append(c)
CH = keep
json.dump([dict(cid=i, name=c['name'], kind=c['kind'], nb=c['nb'], role=c['role'], xy=np.round(c['xy'], 2).tolist()) for i, c in enumerate(CH)], open(p('chains.json'), 'w'))
km = collections.Counter()
for c in CH: km[c['role'] or 'around'] += c['L'] / 1000
log(f'{raw} road sections, {len(seg)} of them streets; {len(CH)} chains near the sample, km {dict((k, round(v, 1)) for k, v in km.items())}')
save_info(road_sections=raw, street_sections=len(seg), chains=len(CH), km=dict(km))

# ================================================================ 2. photos
log('photo positions')


def photos_of(nb):
    own = [c for c in CH if c['nb'] == nb]
    if not own: return pd.DataFrame()
    P = np.vstack([c['xy'] for c in own]); lo, hi = P.min(0) - 25, P.max(0) + 25
    lon, lat = TO_LL.transform([lo[0], lo[0], hi[0], hi[0]], [lo[1], hi[1], lo[1], hi[1]])
    url, par, rows = PHOTOS, dict(bbox=f'{min(lon):.6f},{min(lat):.6f},{max(lon):.6f},{max(lat):.6f}', srid=4326, tags='mission-2025,surface-land', page_size=5000), []
    while url:
        g = get_json(url, params=par); par = None
        for a in g['_embedded']['panoramas']:
            if a['heading'] or a['pitch'] or a['roll']: continue                     # only levelled, north-centred images
            rows.append((a['pano_id'], a['timestamp'][:10], a['geometry']['coordinates'][0], a['geometry']['coordinates'][1], a['_links']['equirectangular_small']['href']))
        url = (g['_links'].get('next') or {}).get('href')
    d = pd.DataFrame(rows, columns=['pano', 'date', 'lon', 'lat', 'url']).drop_duplicates('pano').sort_values('pano').reset_index(drop=True)
    if len(d) == 0: return d
    xy = rd(d.lon, d.lat); d['x'], d['y'] = xy[:, 0], xy[:, 1]; d['drive'] = d.pano.str.rsplit('_', n=1).str[0]; d['vehicle'] = np.where(d.pano.str.startswith('recording'), 'A', 'B')
    d['head'] = np.nan
    for _, i in d.groupby('drive').indices.items(): d.loc[d.index[i], 'head'] = L.drive_heading(xy[i])
    net = L.Network(own); a = net.assign(xy, cut=8.0); d['chain'] = a.chain.values; d['s'] = a.s.values; d = d[d.chain >= 0].reset_index(drop=True)
    for i in np.where(d['head'].isna())[0]: u = net.points(int(d.chain[i]), np.array([d.s[i]]))[1][0]; d.loc[i, 'head'] = math.degrees(math.atan2(u[0], u[1])) % 360
    found = len(d); d = d.iloc[L.thin(d[['x', 'y']].values)].copy(); d['nb'], d['role'] = nb, ROLE[nb]; d.attrs['found'] = found
    return d.drop(columns=['chain', 's'])


order = [c for r in ('test', 'setup', 'train') for c in CODES[r]]; got = many(photos_of, order, 4)
PH = pd.concat(got, ignore_index=True).drop_duplicates('pano').reset_index(drop=True); PH['pid'] = np.arange(len(PH)); PH['north'] = north_of(PH.lon, PH.lat)
sh = [L.turn((h - n) % 360.0) for h, n in zip(PH['head'], PH.north)]; PH['shift'], PH['yaw'] = [a for a, _ in sh], [b for _, b in sh]
cols = ['pid', 'pano', 'drive', 'vehicle', 'date', 'lon', 'lat', 'x', 'y', 'north', 'yaw', 'nb', 'role']
log('photos on the sampled streets:', sum(d.attrs.get('found', 0) for d in got), '| used after thinning:', PH.role.value_counts().to_dict(), '| neighbourhoods without photos:', [c for c, d in zip(order, got) if len(d) == 0])
save_info(photos_found=int(sum(d.attrs.get('found', 0) for d in got)), photos_used=PH.role.value_counts().to_dict(), drives=int(PH.drive.nunique()), photo_days=[PH.date.min(), PH.date.max()])

# ================================================================ 3. tree register, felling and replanting
log('tree register')
LL = {'Accept-Crs': 'EPSG:4326'}; around = [c for c, a in AREA.items() if near.intersects(a['geom'])]


def pages(ds, **par):
    out, k = [], 1
    while True:                                                                      # follows the server's own link: a page after the last one is an error
        a = get_json(CITY + f'bomen/{ds}/', params={**par, '_pageSize': 1000, 'page': k}, headers=LL); out += next(iter(a['_embedded'].values())); k += 1
        if not (a['_links'].get('next') or {}).get('href'): return out


def table(rows, fields):
    ok = [r for r in rows if r.get('geometrie')]; d = pd.DataFrame({k: [r.get(v) for r in ok] for k, v in fields.items()})
    c = np.array([r['geometrie']['coordinates'][:2] for r in ok], float).reshape(-1, 2); xy = rd(c[:, 0], c[:, 1]); d['x'], d['y'] = xy[:, 0].round(3), xy[:, 1].round(3); return d


REG = table([r for a in many(lambda c: pages('stamgegevens', gbdBuurtId=AREA[c]['id']), around, 4) for r in a],
            dict(id='id', kind='typeObject', year='jaarVanAanleg', height='boomhoogteklasseActueel', species='soortnaam', trunk='stamdiameterklasse', place='standplaats')).drop_duplicates('id')
FEL = table(pages('kapenherplant'), {k: k for k in ('id', 'boomId', 'boomNieuwId', 'kapmaatregelDatumUitgevoerd', 'kapDatumToezicht', 'plantmaatregelDatumUitgevoerd', 'plantenDatumToezicht')} | {'decision': 'boommaatregelBesluit'})
REG.to_csv(p('register.csv.gz'), index=False); FEL.to_csv(p('felling.csv.gz'), index=False)
log(f'{len(REG)} register records in {len(around)} neighbourhoods, {len(FEL)} felling and replanting records'); save_info(register=len(REG), felling=len(FEL), register_date=time.strftime('%Y-%m-%d', time.gmtime()))

# ================================================================ 4. detection
f = os.path.join(TMP, 'detector.pt'); open(f, 'wb').write(get(WEIGHTS).content)
assert hashlib.sha256(open(f, 'rb').read()).hexdigest() == SHA, 'detector file differs from the released one'
from ultralytics import YOLO
import torch, ultralytics
model = YOLO(f); dev = 0 if torch.cuda.is_available() else 'cpu'; cv2.setNumThreads(1)
save_info(torch=torch.__version__, ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0) if dev == 0 else 'none')


def photo(i):
    """One panorama at the size the detector was trained on, turned to the driving direction; None if it cannot be had."""
    for _ in range(2):
        try:
            b = get(PH.url[i], tries=5).content; a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) if b else None
            if a is None or a.shape[1] != 2 * a.shape[0]: continue
            if PH.role[i] == 'test': open(os.path.join(TMP, f'{i}.jpg'), 'wb').write(b)
            return np.roll(cv2.resize(a, (L.W, L.H), interpolation=cv2.INTER_AREA), int(PH['shift'][i]), axis=1)
        except RuntimeError: pass
    return None


def detect(ids, fo, batch=32):
    bad, n, buf = [], 0, collections.deque()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        it = iter(ids); todo = True
        while todo or buf:
            while todo and len(buf) < 6 * batch:
                i = next(it, None)
                if i is None: todo = False; break
                buf.append((i, ex.submit(photo, i)))
            part = [buf.popleft() for _ in range(min(batch, len(buf)))]; got = [(i, r.result()) for i, r in part]; bad += [i for i, a in got if a is None]; got = [(i, a) for i, a in got if a is not None]
            if got:
                for (i, _), r in zip(got, model.predict([a for _, a in got], imgsz=1280, conf=0.05, iou=0.5, device=dev, verbose=False)):
                    for (x0, y0, x1, y1), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()): fo.write(f'{i},{x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f},{s:.4f}\n')
            n += len(part)
            if n % (batch * 40) == 0: log(f'  {n} of {len(ids)} photos, {len(bad)} missing'); fo.flush()
            if (time.time() - T0) / 3600 > STOP_H: log('time limit reached'); todo = False; bad += [i for i, _ in buf] + list(it); [r.cancel() for _, r in buf]; buf.clear()
    return bad


fo = open(p('detections.csv'), 'w'); fo.write('pid,x0,y0,x1,y1,score\n'); BAD = []


def tables(roles):
    """Write the photo and detection tables for the roles that are done and load them as the scoring script does."""
    fo.flush(); q = PH[PH.role.isin(roles) & ~PH.pid.isin(BAD)]; q[cols].to_csv(p('photos.csv.gz'), index=False); pd.read_csv(p('detections.csv')).to_csv(p('detections.csv.gz'), index=False)
    return Q.load(OUT)


for role in ('setup', 'test', 'train'):
    ids = PH.pid[PH.role == role].tolist(); log(f'detecting trees: {role}, {len(ids)} photos'); miss = detect(ids, fo); BAD += miss; save_info(**{f'missing_{role}': len(miss)})
    if role in ('setup', 'test'): assert len(miss) <= 0.1 * len(ids), f'{len(miss)} of {len(ids)} photos could not be downloaded'
    if role != 'setup': continue
    # ---- technical check before any test photo is opened: do the image directions agree with the register?
    ph, det, ch, reg, fel = tables(['setup']); d = det[det.score >= .25]; from scipy.spatial import cKDTree
    X = reg.loc[reg.kind != 'Stobbe', ['x', 'y']].values; kd = cKDTree(X); hit = {}
    for turn in (0, 90, 180, 270):
        k = 0
        for c, az in zip(d[['cx', 'cy']].values, d.az.values + turn):
            v = X[kd.query_ball_point(c, 15.0)] - c; k += bool(len(v)) and bool((np.abs((np.degrees(np.arctan2(v[:, 0], v[:, 1])) - az + 180) % 360 - 180) <= 3).any())
        hit[turn] = k / max(len(d), 1)
    log(f'direction check on the setup neighbourhoods: {len(d)} boxes; share with a register tree within 3 degrees: as is {hit[0]:.2f}, turned {hit[90]:.2f} {hit[180]:.2f} {hit[270]:.2f}'); save_info(direction_check=hit)
    assert len(d) >= 200 and hit[0] >= 1.5 * max(hit[90], hit[180], hit[270]), 'image directions do not agree with the register: stopped before the test photos'
ph, det, ch, reg, fel = tables(['setup', 'test', 'train']); fo.close(); os.remove(p('detections.csv')); log(f'{len(det)} boxes in {len(ph)} photos')

# ================================================================ 5. satellite canopy height beside the test and setup streets
net = L.Network(ch)


def quadkey(lon, lat, z):
    n = 2 ** z; x = int((lon + 180) / 360 * n); y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return ''.join(str((x >> b & 1) + 2 * (y >> b & 1)) for b in range(z - 1, -1, -1))


try:
    import rasterio
    from rasterio.windows import from_bounds
    log('satellite canopy height'); TO_M = Transformer.from_crs(28992, 3857, always_xy=True); os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='2')
    zoom, tiles, rows = None, {}, []
    def tile(q):
        if q not in tiles:
            try: tiles[q] = rasterio.open(('/vsicurl/' if CHM.startswith('http') else '') + CHM + q + '.tif')
            except Exception: tiles[q] = None
        return tiles[q]
    for z in (10, 9, 11, 12, 8):
        if tile(quadkey(4.9, 52.37, z)) is not None: zoom = z; break
    assert zoom, 'no canopy tile found'
    for i, c in enumerate(ch):
        if c['role'] not in ('test', 'setup') or c['L'] < 2 * L.END_MARGIN: continue
        s = np.arange(0, c['L'] + 1e-6, 1.0); xy, u = net.points(i, s); nrm = np.stack([-u[:, 1], u[:, 0]], -1)
        for sd in (1, -1):
            pt = xy[:, None] + np.arange(1, 13)[None, :, None] * sd * nrm[:, None]; X, Y = TO_M.transform(pt[..., 0].ravel(), pt[..., 1].ravel()); lon, lat = TO_LL.transform(pt[..., 0].ravel(), pt[..., 1].ravel())
            v = np.full(len(X), np.nan); qk = np.array([quadkey(a, b, zoom) for a, b in zip(lon, lat)])
            for q in np.unique(qk):
                t, m = tile(q), qk == q
                if t is None: continue
                w = from_bounds(X[m].min() - 3, Y[m].min() - 3, X[m].max() + 3, Y[m].max() + 3, t.transform).round_offsets().round_lengths(); a = t.read(1, window=w, boundless=True, fill_value=0).astype(float); tr = t.window_transform(w)
                co, ro = ~tr * (X[m], Y[m]); ro, co = np.clip(np.floor(ro).astype(int), 0, a.shape[0] - 1), np.clip(np.floor(co).astype(int), 0, a.shape[1] - 1); v[m] = a[ro, co]
            v = v.reshape(len(s), 12); v[v > 60] = 0; rows.append(pd.DataFrame(dict(chain=i, side=sd, s=s, **{f'c{h}': (v >= h).sum(1) for h in (2, 3, 5)}, missing=np.isnan(v).sum(1))))
    C = pd.concat(rows, ignore_index=True); C.to_csv(p('canopy.csv.gz'), index=False); log(f'canopy read at zoom {zoom}: {len(C)} street positions, mean share over 3 m {C.c3.mean() / 12:.3f}, missing {C.missing.mean() / 12:.3f}'); save_info(canopy_zoom=zoom, canopy_tiles=[q for q in tiles if tiles[q] is not None])
except Exception as e: log('canopy comparison skipped:', repr(e)[:300]); save_info(canopy_error=repr(e)[:300])

# ================================================================ 6. depth network on trees whose surveyed distance is known
try:
    log('depth network'); trees = tree_states(reg, fel, ph[['x', 'y']].values, ph.date.values); B = Q.bearing_pairs(ph, det[det.role == 'test'], trees); B = B[B.survey_m.between(3, 20)]
    B = B.sample(frac=1, random_state=20261225).drop_duplicates('tree').head(4000).sort_values('pid')
    if not os.environ.get('AMS_TEST'): subprocess.run('pip install -q -U transformers accelerate', shell=True)
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    mid = 'depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf'; proc = AutoImageProcessor.from_pretrained(mid); cuda = torch.cuda.is_available(); kw = dict(device='cuda', dtype=torch.float16) if cuda else dict(device='cpu', dtype=torch.float32)
    net_d = AutoModelForDepthEstimation.from_pretrained(mid).to(**kw).eval(); mean, std = (torch.tensor(v).view(1, 3, 1, 1).to(**kw) for v in (proc.image_mean, proc.image_std))
    N, NV = 518, 8; F = (N / 2) / math.tan(math.radians(45)); c0 = (N - 1) / 2; gx, gy = np.meshgrid(np.arange(N, dtype=np.float32), np.arange(N, dtype=np.float32)); dx, dy = (gx - c0) / F, (gy - c0) / F
    MX0, MY = (np.arctan2(dx, 1.0) / (2 * np.pi) * L.W).astype(np.float32), (L.H / 2 + np.arctan2(dy, np.hypot(dx, 1.0)) / np.pi * L.H).astype(np.float32); rows, jobs = [], []

    def flush():
        if not jobs: return
        x = torch.from_numpy(np.stack([v for v, *_ in jobs])[..., ::-1].copy()).permute(0, 3, 1, 2).to(**kw) / 255.0
        with torch.no_grad(): D = net_d(pixel_values=(x - mean) / std).predicted_depth
        if D.shape[-2:] != (N, N): D = torch.nn.functional.interpolate(D.unsqueeze(1).float(), size=(N, N), mode='bilinear', align_corners=False)[:, 0]
        for dm, (_, i, qx, qy) in zip(D.float().cpu().numpy(), jobs):
            a, b = int(round(qx)), int(round(qy)); rows.append((i, float(np.median(dm[b - 2:b + 3, a - 2:a + 3])) * math.sqrt(1 + ((qx - c0) / F) ** 2)))
        jobs.clear()
    for pid, g in B.groupby('pid'):
        a = cv2.imread(os.path.join(TMP, f'{pid}.jpg'))
        if a is None: continue
        a = np.roll(cv2.resize(a, (L.W, L.H), interpolation=cv2.INTER_AREA), int(PH['shift'][pid]), axis=1)
        for i in g.det:                                                              # same read-out as in Pasadena: 5 x 5 pixels at the box bottom
            u, v = (det.x0[i] + det.x1[i]) / 2, det.y1[i]; j = int(round(u / (L.W / NV))) % NV; daz = ((u - j * L.W / NV + L.W / 2) % L.W - L.W / 2) / L.W * 2 * np.pi; e = (L.H / 2 - v) / L.H * np.pi
            qx, qy = c0 + F * math.tan(daz), c0 - F * math.tan(e) / math.cos(daz)
            if 2 <= qx <= N - 3 and 2 <= qy <= N - 3: jobs.append((cv2.remap(a, ((MX0 + j * L.W / NV) % L.W).astype(np.float32), MY, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), i, qx, qy))
            if len(jobs) >= 16: flush()
    flush(); pd.DataFrame(rows, columns=['det', 'depth_m']).round(3).to_csv(p('depth.csv.gz'), index=False); log(f'depth read for {len(rows)} trees'); save_info(depth_model=mid, depth_trees=len(rows))
except Exception as e: log('depth comparison skipped:', repr(e)[:300]); save_info(depth_error=repr(e)[:300])

# ================================================================ 7. twelve test photos drawn at random, for a figure (CC BY 4.0, Gemeente Amsterdam)
n_box = det[(det.role == 'test') & (det.score >= .25)].groupby('pid').size(); pick = np.random.default_rng(20261225).permutation(np.sort(n_box.index[n_box >= 2].values))[:12]
os.makedirs(p('samples'), exist_ok=True)
for i in pick:
    a = cv2.imread(os.path.join(TMP, f'{i}.jpg'))
    if a is not None: cv2.imwrite(p(f'samples/{i}.jpg'), np.roll(cv2.resize(a, (L.W, L.H), interpolation=cv2.INTER_AREA), int(PH['shift'][i]), axis=1), [cv2.IMWRITE_JPEG_QUALITY, 90])

# ================================================================ 8. scores (rules fixed in advance)
log('scoring')
try:
    R = Q.score(OUT); print('\n' + Q.summary(R) + '\n', flush=True); save_info(scored=True)
except Exception:                                                                    # keep the tables even if the scoring fails
    import traceback; t = traceback.format_exc(); open(p('score_error.txt'), 'w').write(t); print(t, flush=True); save_info(scored=False)
save_info(finished=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), minutes=round((time.time() - T0) / 60, 1)); log('DONE')
