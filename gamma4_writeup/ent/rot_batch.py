"""Batch: for each N, many random starts + basin hopping, for target R = 2^(N-1)-1 (beat orbital) and the control
R = 2^(N-1) (re-find the orbital rank from random starts)."""
import sys, json, time, numpy as np
from scipy.optimize import minimize
import rot_search as rs

def search(N, R, starts, hops, seed, maxiter=4000):
    s = N - 1
    f, g, W, L = rs.make_obj(N, s, R)
    F = lambda p: float(f(p)); G = lambda p: np.asarray(g(p))
    opt = lambda p0: minimize(F, p0, jac=G, method='L-BFGS-B', options={'maxiter': maxiter, 'ftol': 1e-18, 'gtol': 1e-13})
    rng = np.random.default_rng(seed)
    vals, best = [], None; t0 = time.time()
    for st in range(starts):
        r = opt(rng.normal(size=2 * L * L) * rng.choice([0.3, 1.0, 3.0]))
        vals.append(r.fun)
        if best is None or r.fun < best.fun: best = r
    for h in range(hops):                               # basin hopping from the best point
        r = opt(best.x + rng.normal(scale=0.2, size=best.x.size))
        vals.append(r.fun)
        if r.fun < best.fun: best = r
    w = np.asarray(W(best.x))
    return {'N': N, 'R': R, 'runs': len(vals), 'min_tail': float(best.fun), 'median_tail': float(np.median(vals)),
            'hits(<1e-12)': int(sum(v < 1e-12 for v in vals)), 'rank_at_best(1e-10)': int((w > 1e-10).sum()),
            'orbital_tail': float(f(np.zeros(2 * L * L))), 'sec': round(time.time() - t0, 1),
            'best_weights_top': [float(x) for x in w[:R + 3]]}

if __name__ == '__main__':
    N, starts, hops = map(int, sys.argv[1:4])
    for R in (2 ** (N - 1), 2 ** (N - 1) - 1):
        print(json.dumps(search(N, R, starts, hops, seed=N * 1000 + R)), flush=True)
