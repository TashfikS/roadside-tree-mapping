"""Canopy beside the streets of all 88 neighbourhoods of the first run, in the form that second_witness.py reads.
The first run wrote it for its test and setup streets only; job_pasadena/pasadena_boxes.py read the heights again for all three roles.
Usage: python canopy_table.py amsterdam_canopy_strips.npz canopy_88.csv.gz"""
import sys
import numpy as np, pandas as pd

Z = np.load(sys.argv[1]); H, rows, a = Z['heights'], [], 0                                       # H: one row per metre and side, heights at 1 to 12 m
for c, sd, n in Z['index']:
    v = H[a:a + n]; a += n; v = np.where(v > 60, 0, v); rows.append(pd.DataFrame(dict(chain=c, side=sd, s=np.arange(n, dtype=float), **{f'c{h}': (v >= h).sum(1) for h in (2, 3, 5)})))
assert a == len(H); T = pd.concat(rows, ignore_index=True); T.to_csv(sys.argv[2], index=False); print(len(T), 'rows,', T.chain.nunique(), 'streets')
