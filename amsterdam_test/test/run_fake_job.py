"""Runs the whole Kaggle script against a made-up city: fake web services, fake detector, fake canopy tile, fake depth model.
The answers are known, so this checks addresses, paging, coordinates, turning of the images, drives, merging and scoring."""
import io, json, math, os, shutil, sys, types, urllib.parse as up
import numpy as np, pandas as pd, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'job'), os.path.join(HERE, '..', 'src')]
import make_fake, build_job
from pyproj import Transformer
from scipy.spatial import cKDTree
W = '/tmp/fakejob'; shutil.rmtree(W, ignore_errors=True); os.makedirs(W + '/out'); os.makedirs(W + '/tmp'); os.makedirs(W + '/chm')
LL, RD = Transformer.from_crs(28992, 4326, always_xy=True), Transformer.from_crs(4326, 28992, always_xy=True)
P, T = make_fake.make(W + '/city', n_test=8); CH = json.load(open(W + '/city/chains.json')); FEL = pd.read_csv(W + '/city/felling.csv.gz'); rng = np.random.default_rng(5)
codes = {r: sorted(P.nb[P.role == r].unique()) for r in ('test', 'setup', 'train')}; allnb = sum(codes.values(), []); ID = {c: f'0363{i:06d}' for i, c in enumerate(allnb)}
build_job.build(W + '/job', codes)
def poly(nb, m=30):
    q = np.vstack([c['xy'] for c in CH if c['nb'] == nb]); a, b = q.min(0) - m, q.max(0) + m; return [[[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]], [a[0], a[1]]]]
box_ = {nb: (np.array(poly(nb)[0]).min(0), np.array(poly(nb)[0]).max(0)) for nb in allnb}
inside = lambda x, y: next((nb for nb in allnb if (box_[nb][0] <= (x, y)).all() and ((x, y) <= box_[nb][1]).all()), None)
# streets as road sections in pieces, plus sections that must be ignored
F = []
for c in CH:
    xy = c['xy']; k = len(xy) // 2; parts = [xy[:k + 1], xy[k:][::-1]]
    for q in parts: F.append(dict(properties=dict(wegbehsrt='G', bst_code='RB', stt_naam=c['name']), geometry=dict(type='MultiLineString', coordinates=[q])))
    F.append(dict(properties=dict(wegbehsrt='G', bst_code='FP', stt_naam=c['name']), geometry=dict(type='MultiLineString', coordinates=[(np.array(xy) + 3).tolist()])))
rng.shuffle(F)
# photos every 5 m along each street, in drives, true positions in degrees; the image carries its number and a north mark
M = []
for c in CH:
    xy = np.array(c['xy']); L_ = 10.0 * (len(xy) - 1); u = (xy[1] - xy[0]) / 10; nrm = np.array([-u[1], u[0]]); q0 = P[P.nb == c['nb']]; veh = q0.vehicle.iloc[0]; d0 = pd.Timestamp('2025-06-10') + pd.Timedelta(days=int(rng.integers(0, 110)))
    drv = ('recording_2025-07-15_%02d-%02d-%02d' % (c['cid'] // 3600, c['cid'] // 60 % 60, c['cid'] % 60)) if veh == 'A' else ('2025_09_12_%02d_%02d_%02d' % (c['cid'] // 3600, c['cid'] // 60 % 60, c['cid'] % 60))
    for n, s in enumerate(np.arange(1.0, L_, 5.0)): p = xy[0] + u * s + nrm * rng.normal(.4, .2); M.append((f'{drv}_{n:05d}', str(d0.date()), p[0], p[1], veh))
M = pd.DataFrame(M, columns=['pano', 'date', 'x', 'y', 'veh']); M['lon'], M['lat'] = LL.transform(M.x.values, M.y.values); NUM = {k: i for i, k in enumerate(M.pano)}
a, b = np.array(RD.transform(M.lon.values, M.lat.values + 1e-4)), np.array(RD.transform(M.lon.values, M.lat.values)); M['north'] = np.degrees(np.arctan2(a[0] - b[0], a[1] - b[1]))
T['lon'], T['lat'] = LL.transform(T.x.values, T.y.values); T['nb'] = [inside(x, y) for x, y in zip(T.x, T.y)]; FEL['lon'], FEL['lat'] = LL.transform(FEL.x.values, FEL.y.values)
CALLS = {}; rng2 = np.random.default_rng(6)
class R:
    def __init__(s, js=None, content=None, code=200, text=None): s.status_code, s._j, s.content, s.text = code, js, content, text
    def json(s): return json.loads(json.dumps(s._j) if s.text is None else s.text)
def fake_get(self, url, timeout=None, params=None, headers=None):
    u = up.urlsplit(url); q = {k: v[0] for k, v in up.parse_qs(u.query).items()}; q.update({k: str(v) for k, v in (params or {}).items()}); key = u.netloc + '/'.join(u.path.split('/')[:5]); CALLS[key] = CALLS.get(key, 0) + 1
    if rng.random() < 0.01: return R(code=503)                                       # a server that sometimes fails
    if u.netloc.startswith('api.') and rng2.random() < 0.05: CALLS['broken replies'] = CALLS.get('broken replies', 0) + 1; return R(content=b'x', text='/* Aborted by OperationalError during rendering! */')
    if 'gebieden/buurten' in u.path: return R({'_embedded': {'buurten': [dict(code=c, identificatie=ID[c], naam=c, geometrie=dict(type='Polygon', coordinates=poly(c))) for c in allnb]}})
    if 'wegvakken' in u.path:
        assert q['gme_naam'] == 'Amsterdam' and q['crs'].endswith('28992'); k = int(q.get('cursor', 0)); nx = k + 700
        return R(dict(features=F[k:nx], links=[dict(rel='self', href='x')] + ([dict(rel='next', href=f'https://api.pdok.nl{u.path}?f=json&gme_naam=Amsterdam&crs=http%3A%2F%2Fwww.opengis.net%2Fdef%2Fcrs%2FEPSG%2F0%2F28992&cursor={nx}')] if nx < len(F) else [])))
    if u.path.endswith('/panoramas/'):
        assert q['srid'] == '4326' and q['tags'] == 'mission-2025,surface-land'; a, b, c, d = map(float, q['bbox'].split(',')); m = M[M.lon.between(a, c) & M.lat.between(b, d)]; k = int(q.get('page', 1)); e = m.iloc[(k - 1) * 900:k * 900]
        nx = f'https://api.data.amsterdam.nl{u.path}?' + up.urlencode({**q, 'page': k + 1}) if k * 900 < len(m) else None
        return R({'_links': dict(next=dict(href=nx)), 'count': len(m), '_embedded': dict(panoramas=[dict(pano_id=r.pano, timestamp=r.date + 'T10:00:00Z', geometry=dict(type='Point', coordinates=[r.lon, r.lat, 0.0]), heading=0.0, pitch=0.0, roll=0.0, _links=dict(equirectangular_small=dict(href=f'https://t1.data.amsterdam.nl/panorama/2025/{r.pano}/panorama_2000.jpg'))) for r in e.itertuples()])})
    if 'stamgegevens' in u.path:
        assert headers['Accept-Crs'] == 'EPSG:4326'; c = next(k for k in ID if ID[k] == q['gbdBuurtId']); m = T[T.nb == c]; k = int(q['page'])
        if c == allnb[0]: m = pd.concat([m] * (1000 // len(m) + 1)).iloc[:1000]                # exactly one full page, as in neighbourhood TJ01
        e = m.iloc[(k - 1) * 1000:k * 1000]
        if k > 1 and len(e) == 0: return R({'title': 'Not found.', 'detail': 'Invalid page.', 'status': 404}, code=404)
        return R({'_links': {'self': {'href': 'x'}, **({'next': {'href': 'x'}} if k * 1000 < len(m) else {})}, '_embedded': dict(stamgegevens=[dict(id=int(r.id), geometrie=dict(type='Point', coordinates=[r.lon, r.lat]), typeObject=r.kind, jaarVanAanleg=int(r.year), boomhoogteklasseActueel=r.height, soortnaam='Ulmus', stamdiameterklasse=None, standplaats=None) for r in e.itertuples()])})
    if 'kapenherplant' in u.path:
        k = int(q['page']); e = FEL.iloc[(k - 1) * 1000:k * 1000]; z = lambda v: None if pd.isna(v) else v
        return R({'_links': {'self': {'href': 'x'}, **({'next': {'href': 'x'}} if k * 1000 < len(FEL) else {})}, '_embedded': dict(kapenherplant=[dict(id=9, geometrie=dict(type='Point', coordinates=[r.lon, r.lat]), boomId=int(r.boomId), boomNieuwId=None, boommaatregelBesluit=r.decision, kapmaatregelDatumUitgevoerd=z(r.kapmaatregelDatumUitgevoerd), kapDatumToezicht=None, plantmaatregelDatumUitgevoerd=None, plantenDatumToezicht=None) for r in e.itertuples()])})
    if u.netloc == 't1.data.amsterdam.nl':
        if rng2.random() < 0.005: CALLS['empty photos'] = CALLS.get('empty photos', 0) + 1; return R(content=b'')
        n = NUM[u.path.split('/')[-2]]; im = np.full((1000, 2000, 3), 90, np.uint8); im[:60] = [20 + 8 * (n // 27 ** 2 % 27), 20 + 8 * (n // 27 % 27), 20 + 8 * (n % 27)]; im[80:140, 990:1010] = 255; return R(content=cv2.imencode('.jpg', im, [1, 95])[1].tobytes())
    if u.netloc == 'github.com': return R(content=open(os.path.join(HERE, '..', 'weights', 'pasadena_retrained_student.pt'), 'rb').read())
    raise AssertionError('unexpected address ' + url)
import requests; requests.Session.get = fake_get
X = T[T.stood][['x', 'y']].values; OK = T[T.stood].found.values; KD = cKDTree(X)
class Arr:
    def __init__(s, a): s.a = np.asarray(a, np.float32)
    def cpu(s): return s
    def numpy(s): return s.a
def number(im): v = np.rint((np.median(im[8:40].reshape(-1, 3).astype(float), 0) - 20) / 8).astype(int); return int(v[0] * 729 + v[1] * 27 + v[2])
def centre(im):                                                                      # bearing of the centre column, from the north mark
    row = im[90].astype(float).mean(1); col = np.where(row > 200)[0]; col = np.unwrap(col / 1664 * 2 * np.pi).mean() / (2 * np.pi) * 1664 if len(col) else 0; return -((col - 832) / 1664 * 360)
class YOLO:
    def __init__(s, f): assert os.path.getsize(f) > 1e6; s.better, s.f, s.cb = 'student' in f and 'amsterdam' in f, f, []
    def add_callback(s, n, g): assert n == 'on_train_epoch_end'; s.cb.append(g)
    def train(s, data, imgsz, epochs, patience, batch, seed, project, name, **k):
        """Checks the training set against the made-up city: right photo behind every number, boxes on trees, roles kept apart."""
        assert (imgsz, epochs, patience, batch, seed) == (1280, 40, 10, 8, 0); D = os.path.dirname(data); q = pd.read_csv(W + '/out/photos.csv.gz', dtype={'pano': str}).set_index('pid'); near = tot = 0
        for part, role in (('train', 'train'), ('val', 'setup')):
            fs = sorted(os.listdir(f'{D}/images/{part}')); assert len(fs) > 50 and len(fs) == len(os.listdir(f'{D}/labels/{part}'))
            for f in fs[::7]:
                i = int(f[:-4]); im = cv2.imread(f'{D}/images/{part}/{f}'); assert im.shape == (832, 1664, 3) and q.role[i] == role; n = number(im); assert M.pano[n] == q.pano[i]
                assert abs((centre(im) - q.yaw[i] + 180) % 360 - 180) < 1.0
                for l in open(f'{D}/labels/{part}/{i}.txt'):
                    c, x, y, w, h = map(float, l.split()); az = (x - .5) * 360 + q.yaw[i] + q.north[i]; d = X[KD.query_ball_point((q.x[i], q.y[i]), 24.0)] - (q.x[i], q.y[i]); tot += 1
                    near += bool(len(d)) and bool((np.abs((np.degrees(np.arctan2(d[:, 0], d[:, 1])) - az + 180) % 360 - 180) < 4).any())
        CALLS['training'] = dict(train=len(os.listdir(f'{D}/images/train')), val=len(os.listdir(f'{D}/images/val')), boxes_checked=tot, on_a_tree=round(near / tot, 3)); assert near / tot > .97
        for e in range(5):
            t = types.SimpleNamespace(epoch=e, stop=False); [g(t) for g in s.cb]; assert not t.stop
        os.makedirs(f'{project}/{name}/weights', exist_ok=True); shutil.copy(s.f, f'{project}/{name}/weights/best.pt'); open(f'{project}/{name}/results.csv', 'w').write('epoch\n')
    def predict(s, ims, imgsz, conf, iou, device, verbose):
        out = []
        for im in ims:
            assert im.shape == (832, 1664, 3) and imgsz == 1280 and conf == 0.05 and iou == 0.5; n = number(im); q = M.iloc[n]; yaw = centre(im)
            h = 2.2 if q.veh == 'A' else 2.7; B, C = [], []
            for j in KD.query_ball_point((q.x, q.y), 24.0):
                if not (OK[j] or s.better) or rng.random() > .85: continue             # the retrained detector recognises every kind of tree
                d = X[j] - (q.x, q.y); D = np.hypot(*d); az = math.degrees(math.atan2(*d)) - q.north - yaw + 180 + rng.normal(0, .4); x = (az % 360) / 360 * 1664; y = 416 + math.atan(h / D) * 832 / math.pi + rng.normal(0, 2.5); B.append((x - 60, 100, x + 60, y)); C.append(rng.uniform(.15, .9))
            out.append(types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=Arr(np.array(B).reshape(-1, 4)), conf=Arr(C))))
        return out
import ultralytics; fake = types.ModuleType('ultralytics'); fake.YOLO, fake.__version__ = YOLO, 'fake'; sys.modules['ultralytics'] = fake
import torch
tr = types.ModuleType('transformers')
class Pr:
    image_mean, image_std = [.485, .456, .406], [.229, .224, .225]
    @classmethod
    def from_pretrained(c, m): return c()
class De(torch.nn.Module):
    @classmethod
    def from_pretrained(c, m): return c()
    def forward(s, pixel_values):
        N = 518; g = (torch.arange(N).float() - (N - 1) / 2) / (N / 2); z = torch.where(g > .02, 2.25 * 2.2 / g.clamp(min=.02), torch.tensor(80.)); return types.SimpleNamespace(predicted_depth=z.view(1, N, 1).expand(len(pixel_values), N, N))
tr.AutoImageProcessor, tr.AutoModelForDepthEstimation = Pr, De; sys.modules['transformers'] = tr
# canopy tile: 1.19 m pixels in web mercator over the city, crowns of 3 m, named by its zoom-10 key
import rasterio
from rasterio.transform import from_origin
MC = Transformer.from_crs(28992, 3857, always_xy=True); big = T[T.stood & ~T.small]; bx, by = MC.transform(big.x.values, big.y.values); x0, y1 = bx.min() - 200, by.max() + 200; r_ = 1.194; nx, ny = int((bx.max() - x0 + 200) / r_), int((y1 - by.min() + 200) / r_); im = np.zeros((ny, nx), np.uint8)
for a, b in zip(bx, by): cv2.circle(im, (int((a - x0) / r_), int((y1 - b) / r_)), 4, 11, -1)
exec(open(W + '/job/train.py').read().split("def quadkey")[1].join(['def quadkey', '']).split('\n\n')[0]); keys = {quadkey(a, b, 10) for a, b in zip(T.lon, T.lat)} | {quadkey(4.9, 52.37, 10)}
for k in keys:
    with rasterio.open(f'{W}/chm/{k}.tif', 'w', driver='GTiff', width=nx, height=ny, count=1, dtype='uint8', crs='EPSG:3857', transform=from_origin(x0, y1, r_, r_)) as d: d.write(im, 1)
os.environ.update(AMS_OUT=W + '/out', AMS_TMP=W + '/tmp', AMS_TEST='1', AMS_CHM=W + '/chm/')
print('made-up city:', len(M), 'photos,', len(T), 'trees; true share recognisable among standing trees', round(float(T[T.stood & (T.true_state == 'present')].found.mean()), 3), flush=True)
exec(compile(open(W + '/job/train.py').read(), 'train.py', 'exec'), {'__name__': '__main__'})
print('requests:', CALLS); print(sorted(os.listdir(W + '/out')))
# second job, with the output of the first as its input
build_job.build_b(W + '/job_b'); os.makedirs(W + '/out_b'); os.makedirs(W + '/tmp_b'); os.environ.update(AMS_IN=W + '/out', AMS_OUT=W + '/out_b', AMS_TMP=W + '/tmp_b')
exec(compile(open(W + '/job_b/retrain.py').read(), 'retrain.py', 'exec'), {'__name__': '__main__'})
print('training set:', CALLS['training']); print(sorted(os.listdir(W + '/out_b')), sorted(os.listdir(W + '/out_b/B')))
