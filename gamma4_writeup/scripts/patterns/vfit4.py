import json
from math import factorial, prod, gcd
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json'))
cands = {
 'N! prod(k+s)!^2 / (s!)^N': lambda N, s: factorial(N) * prod(factorial(k + s) for k in range(N)) ** 2 // factorial(s) ** N,
 'N! prod(k+s)! * prod_{k<N} k!': lambda N, s: factorial(N) * prod(factorial(k + s) for k in range(N)) * prod(factorial(k) for k in range(N)),
}
for name, f in cands.items():
    fails = []; t = 0
    for n, coeffs in P.items():
        N = int(n)
        if N < 1: continue
        for s in range(0, 41):
            G4 = factorial(s) ** N * sum(int(c) * s**i for i, c in enumerate(coeffs))
            t += 1
            if G4 % f(N, s): fails.append((N, s))
    print(f'{name}: {t} cases, failures {len(fails)}', fails[:8])
