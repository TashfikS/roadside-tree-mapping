"""Check of Eq. (2): share of a fully planted kerb that a map shows as empty when trees are missed at random.
Trees stand every d metres; each is found with probability r; a point is shown as empty at spacing S if no found tree lies within S of it."""
import math
import numpy as np

def eq2(r, d, S):
    n = math.floor(2*S/d + 1e-9); phi = 2*S/d - n
    return (1-phi)*(1-r)**n + phi*(1-r)**(n+1)

def simulate(r, d, S, rng, length=400_000, points=400_000):
    pos = np.arange(int(length/d))*float(d); found = pos[rng.random(len(pos)) < r]
    x = rng.uniform(100, length-100-d, points); i = np.searchsorted(found, x)
    left = np.where(i > 0, x-found[np.maximum(i-1, 0)], np.inf); right = np.where(i < len(found), found[np.minimum(i, len(found)-1)]-x, np.inf)
    return float((np.minimum(left, right) > S).mean())

if __name__ == '__main__':
    rng = np.random.default_rng(20261225); worst = 0
    print('  S   d     r    Eq.(2)  simulated')
    for S in (10, 12, 15):
        for d in (12, 17, 24):
            if d > 2*S: continue            # some kerb would be truly empty
            for r in (0.40, 0.59, 0.70, 0.90):
                a, b = eq2(r, d, S), simulate(r, d, S, rng); worst = max(worst, abs(a-b)); print(f'{S:3d} {d:3d}  {r:.2f}   {a:.3f}   {b:.3f}')
    print(f'largest difference: {worst:.4f}')
