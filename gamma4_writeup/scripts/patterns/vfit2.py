import json, sympy, numpy as np, itertools
from math import factorial, prod
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json')); V = {int(n): int(c[0]) for n, c in P.items()}
for k, v in json.load(open('/home/claude/work/ocp/mps/G_Gamma4.json'))['values'].items(): V[int(k)] = int(v)
sf = lambda n: prod(factorial(k) for k in range(1, n + 1))
ok = True; R = {}
for N in sorted(V):
    g2 = factorial(N) * sf(N - 1)
    d = g2 * g2 // factorial(N)
    if V[N] % d: ok = False; print('NOT divisible at N =', N)
    else: R[N] = V[N] // d
print('G4 divisible by G2^2/N! = N! (prod_{k<N} k!)^2 for all N in', min(V), '..', max(V), ':', ok)
print('R_N = G4 / (N! sf(N-1)^2):', [str(R[N]) for N in range(1, 9)])
# factor the residual over small primes
out = {}
for N in sorted(R):
    f = sympy.factorint(R[N], limit=10**5)
    small = {p: e for p, e in f.items() if p < 10**5}
    out[N] = small
    if N >= 6: print(f'N={N:2d} R digits {len(str(R[N])):3d}: ' + ' '.join(f'{p}^{e}' for p, e in sorted(small.items()) if p < 100))
json.dump({str(k): str(v) for k, v in R.items()}, open('/tmp/RN.json', 'w'))
json.dump({str(k): {str(p): e for p, e in v.items()} for k, v in out.items()}, open('/tmp/RN_small.json', 'w'))
