"""Amsterdam, map B: the released Pasadena detector, trained further on Amsterdam photos whose trees the register confirms
(rules: RULES.md, section 10). Written and published before any result of map A had been looked at.

Input: the tables of the first job (amsterdam_transfer.py), attached as the output of that notebook. No box is drawn by hand.
Labels come from the training neighbourhoods, the choice of the model from the setup neighbourhoods; photos of the test
neighbourhoods are opened only after the training has ended, and the map is scored once.
Needs a GPU and internet access. Photos are not kept. Panoramas: Gemeente Amsterdam, CC BY 4.0."""
import collections, concurrent.futures as cf, glob, hashlib, json, os, shutil, subprocess, sys, time
if not os.environ.get('AMS_TEST'): subprocess.run('pip install -q ultralytics pyproj', shell=True)
import cv2, numpy as np, pandas as pd, requests
from scipy.spatial import cKDTree

OUT = os.environ.get('AMS_OUT', '/kaggle/working'); TMP = os.environ.get('AMS_TMP', '/kaggle/temp/amsb'); os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
SRC = __SRC__
for n, t in SRC.items(): open(os.path.join(OUT, n), 'w').write(t)
sys.path.insert(0, OUT)
import ams_lib as L, ams_score as Q
from ams_state import tree_states
WEIGHTS = 'https://github.com/TashfikS/roadside-tree-mapping/releases/download/v1.0/pasadena_retrained_student.pt'
SHA = '570bb3301579b4b1265d6923389344d5bc9823d9ff8b3cd2eea4ae19ec8edfb2'
PHOTOS = 'https://api.data.amsterdam.nl/panorama/panoramas/'
MIN_SCORE, SURE, NEAR, FAR, RADII, ENOUGH = 0.10, 0.60, 4.0, 20.0, (15.0, 12.0, 10.0), 1500     # section 10
EPOCHS, PATIENCE, TRAIN_H = 40, 10, 8.0
WORKERS, STOP_H = 12, 11.0
T0 = time.time(); INFO = dict(started=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()))
p = lambda n: os.path.join(OUT, n)


def log(*a): print(f'[{(time.time() - T0) / 60:6.1f} min]', *a, flush=True)


def save_info(**k): INFO.update(k); json.dump(INFO, open(p('info_B.json'), 'w'), indent=1, default=str)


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


# ================================================================ 1. tables of map A
IN = os.environ.get('AMS_IN') or os.path.dirname(sorted(glob.glob('/kaggle/input/**/detections.csv.gz', recursive=True))[0]); log('tables of map A:', IN)
ph, det, ch, reg, fel = Q.load(IN); trees = tree_states(reg, fel, ph[['x', 'y']].values, ph.date.values); H, _ = Q.drive_heights(ph, det)
log('photos', ph.role.value_counts().to_dict(), '| boxes', det.role.value_counts().to_dict(), '| trees', trees.state.value_counts().to_dict())

# ================================================================ 2. labels from the register, no box drawn by hand
r = L.ground_range(det.dep.values, det.drive.map(H.set_index('drive').height).values); xy = L.place(det[['cx', 'cy']].values, det.az.values, np.where(np.isfinite(r), r, 1e6))
P, U = trees.loc[trees.state == 'present', ['x', 'y']].values, trees.loc[trees.state == 'unknown', ['x', 'y']].values; kp, ku = cKDTree(P), cKDTree(U if len(U) else np.full((1, 2), 1e9))
d, j = kp.query(xy); on_tree = (d <= NEAR) & (np.nan_to_num(r, nan=1e6) <= FAR) & (det.score.values >= MIN_SCORE); det['label'] = on_tree | (det.score.values >= SURE); det['tree'] = np.where(on_tree, j, -1)
FOUND = det[on_tree].groupby('pid').tree.agg(set).to_dict()


def usable(role, radius):
    """Photos of a role whose register trees within `radius` are all matched by a label, with no tree of unknown state that near."""
    q = ph[ph.role == role]; near, unk = kp.query_ball_point(q[['x', 'y']].values, radius), ku.query_ball_point(q[['x', 'y']].values, radius)
    return [i for i, a, b in zip(q.pid.values, near, unk) if len(b) == 0 and set(a) <= FOUND.get(i, set())]


for radius in RADII:
    USE = {role: usable(role, radius) for role in ('train', 'setup')}; log(f'photos whose trees within {radius:.0f} m are all found:', {k: len(v) for k, v in USE.items()})
    if len(USE['train']) >= ENOUGH: break
LAB = det[det.label & det.pid.isin(USE['train'] + USE['setup'])]; assert not (LAB.role == 'test').any()
LAB[['pid', 'x0', 'y0', 'x1', 'y1', 'score', 'tree', 'role']].to_csv(p('labels_B.csv.gz'), index=False)
save_info(radius=radius, photos={k: len(v) for k, v in USE.items()}, boxes=LAB.role.value_counts().to_dict(), boxes_on_register_tree=int((LAB.tree >= 0).sum()), photos_without_box={k: int(len(v) - LAB.pid[LAB.role == k].nunique()) for k, v in USE.items()})
log('labels:', INFO['boxes'], '| of them on a register tree', INFO['boxes_on_register_tree'], '| photos without a box', INFO['photos_without_box'])

# ================================================================ 3. addresses of the photos
from pyproj import Transformer
TO_LL = Transformer.from_crs(28992, 4326, always_xy=True)


def addresses(nb):
    q = ph[ph.nb == nb]; lo, hi = q[['x', 'y']].min().values - 15, q[['x', 'y']].max().values + 15; lon, lat = TO_LL.transform([lo[0], lo[0], hi[0], hi[0]], [lo[1], hi[1], lo[1], hi[1]]); want = set(q.pano)
    url, par, out = PHOTOS, dict(bbox=f'{min(lon):.6f},{min(lat):.6f},{max(lon):.6f},{max(lat):.6f}', srid=4326, tags='mission-2025,surface-land', page_size=5000), {}
    while url:
        g = get_json(url, params=par); par = None; out.update({a['pano_id']: a['_links']['equirectangular_small']['href'] for a in g['_embedded']['panoramas'] if a['pano_id'] in want}); url = (g['_links'].get('next') or {}).get('href')
    return out


URL = {}
for a in many(addresses, sorted(ph.nb.unique()), 4): URL.update(a)
ph['url'] = ph.pano.map(URL); lost = int(ph.url.isna().sum()); log('addresses found for', len(ph) - lost, 'of', len(ph), 'photos'); assert lost <= 0.01 * len(ph), 'too many photos are no longer offered'
PH = ph.set_index('pid'); SHIFT = np.rint(-PH.yaw / 360.0 * L.W).astype(int) % L.W                 # the turn to the driving direction, as in map A


def photo(i):
    """One panorama as in map A: size the detector was trained on, turned to the driving direction; None if it cannot be had."""
    if not isinstance(PH.url[i], str): return None
    for _ in range(2):
        try:
            b = get(PH.url[i], tries=5).content; a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) if b else None
            if a is not None and a.shape[1] == 2 * a.shape[0]: return np.roll(cv2.resize(a, (L.W, L.H), interpolation=cv2.INTER_AREA), int(SHIFT[i]), axis=1)
        except RuntimeError: pass
    return None


# ================================================================ 4. training set on disk
D = os.path.join(TMP, 'set'); BOX = {i: g[['x0', 'y0', 'x1', 'y1']].values for i, g in LAB.groupby('pid')}; cv2.setNumThreads(1)


def store(i):
    a = photo(i); s = 'train' if PH.role[i] == 'train' else 'val'
    if a is None: return 0
    b = np.clip(BOX.get(i, np.zeros((0, 4))), 0, [L.W, L.H, L.W, L.H]) / [L.W, L.H, L.W, L.H]; cv2.imwrite(f'{D}/images/{s}/{i}.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, 95])
    open(f'{D}/labels/{s}/{i}.txt', 'w').write(''.join(f'0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n' for x0, y0, x1, y1 in b)); return 1


for s in ('train', 'val'): os.makedirs(f'{D}/images/{s}', exist_ok=True); os.makedirs(f'{D}/labels/{s}', exist_ok=True)
ids = USE['train'] + USE['setup']; n = sum(many(store, ids, WORKERS)); log(f'{n} of {len(ids)} photos stored for training and model choice'); assert n >= 0.9 * len(ids), 'too many photos could not be downloaded'
open(f'{D}/data.yaml', 'w').write(f'path: {D}\ntrain: images/train\nval: images/val\nnames:\n  0: tree\n')

# ================================================================ 5. training, from the released detector
f = os.path.join(TMP, 'detector.pt'); open(f, 'wb').write(get(WEIGHTS).content); assert hashlib.sha256(open(f, 'rb').read()).hexdigest() == SHA, 'detector file differs from the released one'
from ultralytics import YOLO
import torch, ultralytics
dev = 0 if torch.cuda.is_available() else 'cpu'; save_info(torch=torch.__version__, ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0) if dev == 0 else 'none'); t1 = time.time(); ENDS = [t1]


def clock(trainer):
    """Stops before an epoch that would end after the time limit."""
    ENDS.append(time.time()); log(f'  epoch {len(ENDS) - 1} done')
    if ENDS[-1] - t1 + (ENDS[-1] - ENDS[-2]) > TRAIN_H * 3600: trainer.stop = True; log('  time limit of the training reached')


net_b = YOLO(f); net_b.add_callback('on_train_epoch_end', clock); log('training')
net_b.train(data=f'{D}/data.yaml', imgsz=1280, epochs=EPOCHS, patience=PATIENCE, batch=8, seed=0, deterministic=True, fliplr=0.5, device=dev, workers=4, project=os.path.join(TMP, 'runs'), name='b', exist_ok=True, plots=False, verbose=False)
RUN = os.path.join(TMP, 'runs', 'b'); shutil.copy(f'{RUN}/weights/best.pt', p('amsterdam_student.pt')); shutil.copy(f'{RUN}/results.csv', p('training_B.csv'))
save_info(epochs=len(ENDS) - 1, train_minutes=round((time.time() - t1) / 60, 1), student_sha256=hashlib.sha256(open(p('amsterdam_student.pt'), 'rb').read()).hexdigest()); log('training ended after', len(ENDS) - 1, 'epochs')

# ================================================================ 6. the test photos, opened for the first time here
model = YOLO(p('amsterdam_student.pt')); B = p('B'); os.makedirs(B, exist_ok=True)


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


fo = open(p('detections_B.csv'), 'w'); fo.write('pid,x0,y0,x1,y1,score\n'); ids = PH.index[PH.role == 'test'].tolist(); log(f'detecting trees: test, {len(ids)} photos'); BAD = detect(ids, fo); fo.close(); save_info(missing_test=len(BAD))
assert len(BAD) <= 0.1 * len(ids), f'{len(BAD)} of {len(ids)} photos could not be downloaded'

# ================================================================ 7. map B, scored once on the test neighbourhoods (outcomes 1 to 3)
ph[(ph.role == 'test') & ~ph.pid.isin(BAD)].drop(columns='url').to_csv(f'{B}/photos.csv.gz', index=False); pd.read_csv(p('detections_B.csv')).to_csv(f'{B}/detections_B.csv.gz', index=False); os.remove(p('detections_B.csv'))
for n in ('chains.json', 'register.csv.gz', 'felling.csv.gz'): shutil.copy(os.path.join(IN, n), f'{B}/{n}')
log('scoring')
try: R = Q.score(B, 'detections_B.csv.gz', 'B'); print('\n' + Q.summary(R) + '\n', flush=True); save_info(scored=True)
except Exception:                                                                    # keep the tables even if the scoring fails
    import traceback; t = traceback.format_exc(); open(p('score_error_B.txt'), 'w').write(t); print(t, flush=True); save_info(scored=False)
save_info(finished=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), minutes=round((time.time() - T0) / 60, 1)); log('DONE')
