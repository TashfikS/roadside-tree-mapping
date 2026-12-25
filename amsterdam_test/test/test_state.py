"""Each rule of the tree-state table once, with the answer worked out by hand."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from ams_state import tree_states
photo_xy = np.array([[0, 0], [10, 0], [500, 0]]); photo_date = ['2025-06-10', '2025-07-20', '2025-09-01']   # days near x=0..10: 10 Jun - 20 Jul; near x=500: 1 Sep
S, B = 'Stobbe', 'Boom vrij uitgroeiend'; T = 'd. 12 tot 15 m.'; A = 'a. tot 6 m.'
reg = [(1, 5, B, 1980, T, 'present'), (2, 5, B, 2026, A, 'later'), (3, 5, B, 2025, A, 'unknown'), (4, 5, B, 0, T, 'present'), (5, 5, B, None, A, 'unknown'), (6, 5, S, 1970, T, 'vacant'),
       (7, 5, S, 1970, T, 'present'), (8, 5, S, 1970, T, 'unknown'), (9, 5, S, 1970, T, 'unknown'), (10, 5, B, 2025, A, 'present'), (11, 5, B, 2025, A, 'later'), (12, 5, B, 2025, A, 'unknown'),
       (13, 500, B, 2025, A, 'present'), (14, 5, B, 1980, T, 'unknown'), (15, 5, B, 1980, T, 'present')]
V = 'Vellen (boom verwijderen)'
fel = [(6, None, V, '2025-06-01', None, 5), (7, None, V, '2025-08-01', None, 5), (8, None, V, '2025-06-20', None, 5), (9, None, V, None, None, 5), (90, 10, V, '2024-01-01', '2025-03-01', 5), (91, 11, V, '2024-01-01', '2025-11-20', 5),
       (92, 12, V, '2024-01-01', '2025-07-01', 5), (93, 13, V, '2024-01-01', '2025-07-01', 500), (14, None, V, '2025-01-01', None, 5), (15, None, V, None, None, 5),
       (94, None, V, '2025-12-01', None, 5), (95, None, V, '2025-01-01', None, 5), (96, None, V, None, None, 5), (97, None, None, None, None, 5)]
R = pd.DataFrame([(i, x, 0.0, k, y, h) for i, x, k, y, h, _ in reg], columns=['id', 'x', 'y', 'kind', 'year', 'height'])
F = pd.DataFrame([(1000 + n, x, 0.0, a, b, d, f, p) for n, (a, b, d, f, p, x) in enumerate(fel)], columns=['id', 'x', 'y', 'boomId', 'boomNieuwId', 'decision', 'kapmaatregelDatumUitgevoerd', 'plantmaatregelDatumUitgevoerd'])
out = tree_states(R, F, photo_xy, photo_date).set_index('id'); bad = [(i, w, out.state[i], out.why[i]) for i, *_, w in reg if out.state[i] != w]
more = {90: None, 91: 'vacant', 92: 'vacant', 93: None, 94: 'present', 95: 'vacant', 96: 'unknown', 97: None}
bad += [(i, w, out.state.get(i)) for i, w in more.items() if out.state.get(i) != w]
print('state rules:', 'all correct' if not bad else bad, '|', len(reg) + len(more), 'cases'); sys.exit(bool(bad))
