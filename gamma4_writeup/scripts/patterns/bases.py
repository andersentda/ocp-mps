import json, sympy
from math import factorial, prod, comb
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json'))
s = sympy.symbols('s')
for n in sorted(P, key=int):
    N = int(n)
    if N < 2: continue
    Ppoly = sum(int(c) * s**i for i, c in enumerate(P[n]))
    Q = sympy.Poly(sympy.cancel(Ppoly / (factorial(N) * prod((s + k) ** (N - k) for k in range(1, N)))), s)
    mon = Q.all_coeffs()[::-1]; deg = Q.degree()
    # falling-factorial-shift basis C(s+j, j)?? use rising basis: Q(s) = sum e_j * C(s + j, j) solved by values at s = -1, -2, ...? use linear algebra
    M = sympy.Matrix([[sympy.binomial(t + j, j) for j in range(deg + 1)] for t in range(deg + 1)])
    vals = sympy.Matrix([Q.eval(t) for t in range(deg + 1)])
    e = M.LUsolve(vals)
    # Ehrhart-type h* basis: Q(s) = sum h_j C(s + deg - j, deg)
    H = sympy.Matrix([[sympy.binomial(t + deg - j, deg) for j in range(deg + 1)] for t in range(deg + 1)])
    h = H.LUsolve(vals)
    print(f'N={N:2d}: monomial coeffs all positive: {all(bool(c > 0) for c in mon)} (negatives: {sum(1 for c in mon if c < 0)}) | '
          f'C(s+j,j) basis: {sum(1 for x in e if x < 0)} negative of {deg+1} | h* basis: {sum(1 for x in h if x < 0)} negative, h*_0 = {h[0]}')
    if N > 8: break
