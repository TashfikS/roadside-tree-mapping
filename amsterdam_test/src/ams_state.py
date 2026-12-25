"""Which register trees stood on the photo days? (rules: protocols/ams_prereg.md, section 6)

The register is a snapshot of December 2026; the photos are from June to October 2025. The city's felling and replanting
file dates most of the changes in between. d0 and d1 are the first and last day of the used photos within 20 m of a tree
(of the nearest used photo if there is none). Every record gets one state:
  present   the tree stood there on every one of these days
  later     the tree was planted after the last of them
  vacant    the tree had been felled before the first of them and was not yet replaced
  unknown   anything else (a date is missing or falls between them)
"""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

FELL = ['kapmaatregelDatumUitgevoerd', 'kapDatumToezicht']            # work done, else inspected
PLANT = ['plantmaatregelDatumUitgevoerd', 'plantenDatumToezicht']


def photo_days(photo_xy, photo_date, xy, near=20.0):
    """First and last photo day around each point."""
    t = pd.to_datetime(pd.Series(np.asarray(photo_date))).values.astype('datetime64[D]').astype('int64')
    kd = cKDTree(np.asarray(photo_xy, float)); xy = np.asarray(xy, float).reshape(-1, 2)
    j = kd.query(xy)[1] if len(xy) else np.zeros(0, int); lo, hi = t[j].copy(), t[j].copy()
    for i, c in enumerate(kd.query_ball_point(xy, near) if len(xy) else []):
        if c: lo[i], hi[i] = t[c].min(), t[c].max()
    f = lambda v: pd.Series(v.astype('datetime64[D]').astype('datetime64[ns]'))
    return f(lo), f(hi)


def first_date(df, cols):
    out = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    for c in cols:
        if c in df:                                                                  # a year such as 0024 is a typing error: no date
            t = pd.to_datetime(df[c].astype('string').str[:10], errors='coerce'); out = out.fillna(t.where((t.dt.year >= 1900) & (t.dt.year <= 2100)).astype('datetime64[ns]'))
    return out


def ids(s):
    return pd.to_numeric(s, errors='coerce').astype('float').round().astype('Int64')


def look_up(key, table):
    d = {int(k): v for k, v in table.items() if pd.notna(v)}
    return pd.Series(pd.to_datetime([d.get(int(k), pd.NaT) if pd.notna(k) else pd.NaT for k in key]), index=key.index).astype('datetime64[ns]')


def tree_states(reg, fel, photo_xy, photo_date):
    """reg: id, x, y, kind (typeObject), year (jaarVanAanleg), height. fel: id, x, y, boomId, boomNieuwId, decision
    (boommaatregelBesluit) and the date columns above. Returns src, id, x, y, state, why, year, height."""
    reg, fel = reg.reset_index(drop=True).copy(), fel.reset_index(drop=True).copy()
    fel['F'], fel['P'] = first_date(fel, FELL), first_date(fel, PLANT)
    fel['boomId'], fel['boomNieuwId'], reg['id'] = ids(fel.boomId), ids(fel.boomNieuwId), ids(reg.id)
    cut = fel.F.notna() | fel.decision.astype('string').str.contains('Vellen').fillna(False).astype(bool)
    felled = fel[cut & fel.boomId.notna()].sort_values('F').drop_duplicates('boomId', keep='last').set_index('boomId').F
    planted = fel[fel.boomNieuwId.notna() & fel.P.notna()].sort_values('P').drop_duplicates('boomNieuwId', keep='last').set_index('boomNieuwId').P
    a, b = photo_days(photo_xy, photo_date, reg[['x', 'y']].values); year = pd.to_numeric(reg.year, errors='coerce')
    F, P = look_up(reg.id, felled), look_up(reg.id, planted)
    stump = reg.kind.eq('Stobbe').fillna(False).astype(bool)
    state, why = pd.Series('unknown', index=reg.index), pd.Series('', index=reg.index)

    def put(m, s, w):
        m = m.fillna(False).astype(bool) & why.eq(''); state[m] = s; why[m] = w
    # stumps: the tree is gone by the end of 2026; the felling date tells whether it still stood
    put(stump & (F < a), 'vacant', 'felled before the photos, not yet replaced')
    put(stump & (F > b), 'present', 'felled after the photos')
    put(stump, 'unknown', 'stump without a usable felling date')
    # standing trees
    put(P > b, 'later', 'planted after the photos')
    put(P >= a, 'unknown', 'planted between the first and the last photo day')
    put((F < a) & P.isna(), 'unknown', 'felling date before the photos, but recorded as standing')
    put(P.notna(), 'present', 'planted before the photos')
    put(year >= 2026, 'later', 'planting year 2026 or later')
    put(year == 2025, 'unknown', 'planting year 2025, date missing')
    put((year > 0) & (year <= 2024), 'present', 'planting year 2024 or earlier')
    tall = reg.height.astype('string').str[:2].isin(['b.', 'c.', 'd.', 'e.', 'f.', 'g.'])
    put(tall, 'present', 'planting year missing, but over 6 m tall')
    put(pd.Series(True, index=reg.index), 'unknown', 'planting year missing')
    R = pd.DataFrame(dict(src='register', id=reg.id, x=reg.x, y=reg.y, state=state, why=why, year=year, height=reg.height))
    # felled trees whose record has left the register
    G = fel[cut & fel.boomId.notna() & ~fel.boomId.isin(set(reg.id.dropna()))].reset_index(drop=True)
    a, b = photo_days(photo_xy, photo_date, G[['x', 'y']].values)
    gs, gw = pd.Series('unknown', index=G.index), pd.Series('felled tree, date missing', index=G.index)
    m = (G.F > b).fillna(False); gs[m], gw[m] = 'present', 'felled after the photos'
    done = ((G.F < a) | (G.F.isna() & (G.P < a))).fillna(False); refilled = (G.P < a).fillna(False)
    m = done & ~refilled; gs[m], gw[m] = 'vacant', 'felled before the photos, not yet replaced'
    m = done & refilled; gs[m], gw[m] = 'gone', 'felled and replaced before the photos'
    X = pd.DataFrame(dict(src='felling', id=G.boomId, x=G.x, y=G.y, state=gs, why=gw, year=np.nan, height=pd.Series([None] * len(G), dtype=object)))
    out = pd.concat([R, X[X.state != 'gone']], ignore_index=True)
    return out[np.isfinite(out.x.astype(float)) & np.isfinite(out.y.astype(float))].reset_index(drop=True)
