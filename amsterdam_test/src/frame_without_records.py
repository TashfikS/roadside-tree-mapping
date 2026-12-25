"""Does the result lean on the register through the choice of street sides?

The test examines street sides with at least one recorded tree. A city without records cannot choose them. Here the sides are
chosen in two other ways that need no record: sides with at least one tree on the photo map (seen in two or more photos), and
all photographed sides. The labels are the same; the register only checks them. A side without any recorded tree counts as
truly empty; "mapped and recorded tree" leaves such sides out. "Recorded but no mapped tree" are the sides on which the photo
map found nothing. Written after the second test; no rule and no result of the test is changed.

Usage: python frame_without_records.py NEW_OUTPUT FIRST_OUTPUT CANOPY_88.csv.gz PASADENA_OUTPUT OUT.json"""
import json, os, sys, warnings
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ams_lib as L, pasadena_witness as PW, second_witness as W

warnings.filterwarnings('ignore', 'All-NaN slice')
S = W.S_MAIN
KEYS = ('km', 'by_chance', 'old_kerb', 'old_truly_empty', 'old_found', 'empty_kerb', 'empty_truly_empty', 'empty_found', 'unsure_kerb', 'unsure_truly_empty', 'tree_truly_empty', 'gain')


def sides(K, T):
    """True for every metre of kerb whose street side holds at least one entry of T."""
    T = T[T.chain >= 0]; return pd.MultiIndex.from_frame(K[['chain', 'side']]).isin(pd.MultiIndex.from_frame(T[['chain', 'side']].drop_duplicates()))


def frames(D, trees, unknown=None):
    """trees: recorded trees that stood there on the photo days; unknown: records of unknown state."""
    K = D['K']; A = W.labels(K, D['trees'], D['boxes'], D['C'], S); A['y'], A['unit'] = W.nearest(K, trees) >= S, K.unit.values
    ok = W.nearest(K, unknown) >= S if unknown is not None and len(unknown) else pd.Series(True, index=K.index).values
    rec, mapped = sides(K, trees), sides(K, D['trees'][D['trees'].n_views >= L.VIEWS_GAP]); out = {}
    for name, m in (('recorded tree on the side', rec), ('mapped tree on the side', mapped), ('mapped and recorded tree', mapped & rec), ('recorded but no mapped tree', rec & ~mapped), ('every photographed side', rec | True)):
        r, _ = W.check(A[m & ok]); out[name] = {k: r[k] for k in KEYS} | {'ci95': {k: r['ci95'][k] for k in KEYS}, 'share_of_kerb_on_sides_without_a_recorded_tree': float((~rec[m & ok]).mean())}
    return out


def clean(v):
    """No number where there is no such kerb (a side without a mapped tree has no kerb labelled tree)."""
    return {k: clean(x) for k, x in v.items()} if isinstance(v, dict) else [clean(x) for x in v] if isinstance(v, list) else None if v != v else v


if __name__ == '__main__':
    new, first, can, pas, dst = sys.argv[1:6]; out = {}
    for name, D in (('Amsterdam, 40 new', W.amsterdam(new, 'test')), ('Amsterdam, first 40', W.amsterdam(first, 'test', can)), ('Amsterdam, further 40', W.amsterdam(first, 'train', can)), ('Amsterdam, setup 8', W.amsterdam(first, 'setup', can))):
        t = D['states']; t = t[t.chain >= 0]; out[name] = frames(D, t[t.state == 'present'], t[t.state == 'unknown'])
    for role, D in PW.inputs(pas).items(): out[f'Pasadena, {role} area'] = frames(D, D['inv'][D['inv'].tree])
    json.dump(clean(out), open(dst, 'w'), indent=1, default=float)
    for name, f in out.items():
        for k, r in f.items(): print(f"{name:22s} {k:28s} {r['km']:6.1f} km  chance {100 * r['by_chance']:3.0f}  photo map {100 * r['old_truly_empty']:3.0f}  empty {100 * r['empty_truly_empty']:4.1f} ({100 * r['ci95']['empty_truly_empty'][0]:.0f}-{100 * r['ci95']['empty_truly_empty'][1]:.0f})  holds {100 * r['empty_found']:3.0f}  kerb {100 * r['empty_kerb']:3.0f}  unsure {100 * r['unsure_truly_empty']:3.0f}  tree {100 * r['tree_truly_empty']:3.0f}  no record {100 * r['share_of_kerb_on_sides_without_a_recorded_tree']:3.0f}")
