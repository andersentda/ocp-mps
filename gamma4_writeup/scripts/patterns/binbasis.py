import json
from math import factorial, prod, gcd, comb
from functools import reduce
import sympy
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json'))
res = {}
for n in sorted(P, key=int):
    N = int(n)
    if N < 2: continue
    s = sympy.symbols('s')
    Ppoly = sum(int(c) * s**i for i, c in enumerate(P[n]))
    pre = factorial(N) * prod((s + k) ** (N - k) for k in range(1, N))
    Q = sympy.Poly(sympy.cancel(Ppoly / pre), s)
    deg = Q.degree()
    vals = [int(Q.eval(t)) for t in range(deg + 1)]
    # binomial-basis coefficients = forward differences at 0
    d = []; row = vals[:]
    for j in range(deg + 1):
        d.append(row[0]); row = [row[i + 1] - row[i] for i in range(len(row) - 1)]
    g = reduce(gcd, d); sf = prod(factorial(k) for k in range(N))
    pos = all(x > 0 for x in d)
    res[N] = dict(d=[str(x) for x in d], gcd=str(g))
    print(f'N={N:2d} deg {deg:3d}  gcd of binomial coeffs / sf(N-1) = {g // sf if g % sf == 0 else "NOT a multiple"}  '
          f'({sympy.factorint(g // sf) if g % sf == 0 else ""})  all positive: {pos}   d_top/((2N-1)!! * deg!) = {sympy.Rational(d[-1], prod(range(1, 2*N, 2)) * factorial(deg))}')
json.dump(res, open('/tmp/binbasis.json', 'w'))
