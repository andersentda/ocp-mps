import json, sympy
from math import factorial, prod
P = json.load(open('ocp/direct/P_polys.json')); V = {int(n): int(c[0]) for n, c in P.items()}
for k, v in json.load(open('ocp/mps/G_Gamma4.json'))['values'].items(): V[int(k)] = int(v)
out = {}
for N in sorted(V):
    if N < 2: continue
    g2 = factorial(N) * prod(k ** (N - k) for k in range(1, N))
    q = V[N] // g2; assert V[N] % g2 == 0
    f = sympy.factorint(q, limit=10**6)
    small = {p: e for p, e in f.items() if p < 10**6}
    cof = q
    for p, e in small.items(): cof //= p ** e
    out[N] = dict(q=str(q), small={str(p): e for p, e in small.items()}, cof_digits=len(str(cof)) if cof > 1 else 0)
    mx = max(small) if small else 1
    print(f'N={N:2d} Q digits {len(str(q)):3d} | largest small prime {mx:>6} | cofactor {out[N]["cof_digits"]:3d} digits | ' + ' '.join(f'{p}^{e}' for p, e in sorted(small.items())))
json.dump(out, open('/tmp/qsmooth.json', 'w'))
