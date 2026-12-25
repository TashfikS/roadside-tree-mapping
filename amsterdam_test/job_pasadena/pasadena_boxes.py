"""Boxes of the released detector on the Pasadena validation and test panoramas, and canopy heights beside the streets of
both cities. Nothing is trained and nothing is scored here; the tables are read by the layer code (src/).

Attach: the Kaggle copy of the Pasadena Urban Trees benchmark (folder pasadena-urban-trees with streetview/, panos.json,
rois.json, detection_datasets.json) and the output of the notebook rt-amsterdam-transfer (chains.json). GPU and internet on."""
import glob, gzip, hashlib, json, math, os, subprocess, time, urllib.request
subprocess.run('pip install -q ultralytics rasterio pyproj', shell=True)
import numpy as np
T0 = time.time(); OUT = '/kaggle/working'; INFO = {}
log = lambda *a: print(f'[{(time.time() - T0) / 60:5.1f} min]', *a, flush=True)
ROOT = os.path.dirname(glob.glob('/kaggle/input/**/panos.json', recursive=True)[0]); SV = ROOT + '/streetview'
WEIGHTS = 'https://github.com/TashfikS/roadside-tree-mapping/releases/download/v1.0/pasadena_retrained_student.pt'
SHA = '570bb3301579b4b1265d6923389344d5bc9823d9ff8b3cd2eea4ae19ec8edfb2'
CHM = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/'

panos = json.load(open(ROOT + '/panos.json')); rois = json.load(open(ROOT + '/rois.json')); dd = json.load(open(ROOT + '/detection_datasets.json'))


def tvt(la, lo):
    for r in rois:
        a, b, c, d = r['roi']
        if min(a, c) <= la <= max(a, c) and min(b, d) <= lo <= max(b, d): return r['train_val_test']


def light(v):
    if isinstance(v, dict): return {k: light(x) for k, x in v.items() if not (isinstance(x, str) and len(x) > 500)}
    if isinstance(v, list): return [light(x) for x in v] if len(v) <= 200 else None
    return v


def save(name, o):
    with gzip.open(os.path.join(OUT, name), 'wt') as f: json.dump(o, f)


area = {k: (tvt(float(v['Location']['original_lat']), float(v['Location']['original_lng'])), tvt(float(v['Location']['lat']), float(v['Location']['lng']))) for k, v in panos.items()}
keep = [k for k, a in area.items() if a[0] in (1, 2) or a[1] in (1, 2)]
save('panos_val_test.json.gz', {k: light(panos[k]) for k in keep}); save('rois.json.gz', rois); save('trees_val_test.json.gz', {k: dd[k] for k in ('val', 'test')})
ids = [k for k in panos if area[k][0] in (1, 2) and os.path.exists(f'{SV}/{k}_z2.jpg')]
log(len(panos), 'panoramas,', len(keep), 'in the validation and test areas,', len(ids), 'with an image; example record:', json.dumps(light(panos[keep[0]]))[:900])

# ---- boxes, same settings as kaggle_jobs/templates/pasadena_student.py
f = '/kaggle/temp/detector.pt'; os.makedirs('/kaggle/temp', exist_ok=True); urllib.request.urlretrieve(WEIGHTS, f)
assert hashlib.sha256(open(f, 'rb').read()).hexdigest() == SHA
import torch, ultralytics
from ultralytics import YOLO
m = YOLO(f); INFO.update(torch=torch.__version__, ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0), photos=len(ids))
import collections, concurrent.futures as cf, cv2
cv2.setNumThreads(1); sizes = collections.Counter()
with open(OUT + '/student_raw_dets.csv', 'w') as fo, cf.ThreadPoolExecutor(16) as ex:   # photos are read ahead; same images, same settings
    fo.write('pano,x0,y0,x1,y1,score\n'); q = collections.deque(); it = iter(ids); n = 0
    while True:
        while len(q) < 256:
            k = next(it, None)
            if k is None: break
            q.append((k, ex.submit(cv2.imread, f'{SV}/{k}_z2.jpg')))
        if not q: break
        part = [(k, r.result()) for k, r in (q.popleft() for _ in range(min(32, len(q))))]
        for shape in sorted({a.shape for _, a in part}):
            g = [(k, a) for k, a in part if a.shape == shape]; sizes[str(shape)] += len(g)
            for (k, a), r in zip(g, m.predict([a for _, a in g], imgsz=1280, conf=0.05, iou=0.5, device=0, verbose=False)):
                sx, sy = 1664 / shape[1], 832 / shape[0]
                for (x0, y0, x1, y1), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()): fo.write(f'{k},{x0*sx:.1f},{y0*sy:.1f},{x1*sx:.1f},{y1*sy:.1f},{s:.4f}\n')
        n += len(part)
        if n % 1280 == 0: log(n, 'of', len(ids), 'photos')
INFO['sizes'] = dict(sizes)
json.dump(dict(photos=ids), open(OUT + '/photos_used.json', 'w')); log('boxes done')

# ---- canopy heights (Meta/WRI global canopy height map, version 2)
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='2')


def quadkey(lon, lat, z):
    n = 2 ** z; x = int((lon + 180) / 360 * n); y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return ''.join(str((x >> b & 1) + 2 * (y >> b & 1)) for b in range(z - 1, -1, -1))


tiles = {}
def tile(q):
    if q not in tiles:
        try: tiles[q] = rasterio.open('/vsicurl/' + CHM + q + '.tif')
        except Exception as e: tiles[q] = None; log('no tile', q, repr(e)[:120])
    return tiles[q]


M = Transformer.from_crs(4326, 3857, always_xy=True); R = []
for r in rois:                                                                      # Pasadena: one crop per validation or test area
    if r['train_val_test'] not in (1, 2): continue
    a, b, c, d = r['roi']; la0, la1, lo0, lo1 = min(a, c) - 6e-4, max(a, c) + 6e-4, min(b, d) - 7e-4, max(b, d) + 7e-4
    parts = {}
    for q in {quadkey(lo, la, 10) for lo in (lo0, lo1) for la in (la0, la1)}:
        t = tile(q)
        if t is None: continue
        (x0, x1), (y0, y1) = M.transform([lo0, lo1], [la0, la1]); w = from_bounds(x0, y0, x1, y1, t.transform).round_offsets().round_lengths()
        v = t.read(1, window=w, boundless=True, fill_value=0); parts[q] = (v, tuple(t.window_transform(w))[:6])
    R.append((r, parts))
np.savez_compressed(OUT + '/pasadena_canopy.npz', **{f'{i}|{q}': np.clip(np.nan_to_num(v), 0, 255).astype(np.uint8) for i, (r, ps) in enumerate(R) for q, (v, t) in ps.items()})
json.dump([dict(roi=r, crops={q: list(t) for q, (v, t) in ps.items()}) for r, ps in R], open(OUT + '/pasadena_canopy.json', 'w')); log('Pasadena canopy', [(r['train_val_test'], {q: v.shape for q, (v, t) in ps.items()}) for r, ps in R])

chf = glob.glob('/kaggle/input/**/chains.json', recursive=True)
if chf:                                                                              # Amsterdam: heights at 1-12 m beside the street, per metre and side
    ch = json.load(open(chf[0])); T3 = Transformer.from_crs(28992, 3857, always_xy=True); T4 = Transformer.from_crs(28992, 4326, always_xy=True); arr, idx = [], []
    for c in ch:
        if c['role'] not in ('test', 'setup', 'train'): continue
        P = np.array(c['xy'], float); dl = np.linalg.norm(np.diff(P, axis=0), axis=1); s0 = np.r_[0, np.cumsum(dl)]
        s = np.arange(0, s0[-1] + 1e-6, 1.0); j = np.clip(np.searchsorted(s0, s, 'right') - 1, 0, len(dl) - 1); u = (P[1:] - P[:-1])[j] / np.maximum(dl[j], 1e-9)[:, None]; xy = P[j] + u * (s - s0[j])[:, None]; nrm = np.stack([-u[:, 1], u[:, 0]], -1)
        for sd in (1, -1):
            pt = xy[:, None] + np.arange(1, 13)[None, :, None] * sd * nrm[:, None]; X, Y = T3.transform(pt[..., 0].ravel(), pt[..., 1].ravel()); lon, lat = T4.transform(pt[..., 0].ravel(), pt[..., 1].ravel())
            v = np.full(len(X), 255, np.uint8); qk = np.array([quadkey(a, b, 10) for a, b in zip(lon, lat)])
            for q in np.unique(qk):
                t, k = tile(q), qk == q
                if t is None: continue
                w = from_bounds(X[k].min() - 3, Y[k].min() - 3, X[k].max() + 3, Y[k].max() + 3, t.transform).round_offsets().round_lengths(); a = t.read(1, window=w, boundless=True, fill_value=0); tr = t.window_transform(w)
                co, ro = ~tr * (X[k], Y[k]); v[k] = a[np.clip(np.floor(ro).astype(int), 0, a.shape[0] - 1), np.clip(np.floor(co).astype(int), 0, a.shape[1] - 1)]
            arr.append(v.reshape(len(s), 12)); idx.append((c['cid'], sd, len(s)))
    np.savez_compressed(OUT + '/amsterdam_canopy_strips.npz', heights=np.concatenate(arr), index=np.array(idx)); log('Amsterdam canopy strips', sum(i[2] for i in idx))
INFO.update(minutes=round((time.time() - T0) / 60, 1), tiles=[q for q in tiles if tiles[q] is not None]); json.dump(INFO, open(OUT + '/info_pasadena.json', 'w'), indent=1); log('DONE', INFO)
