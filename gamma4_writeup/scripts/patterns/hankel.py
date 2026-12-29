import json, sympy
from math import factorial, prod
from fractions import Fraction
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json')); V = {int(n): int(c[0]) for n, c in P.items()}
for k, v in json.load(open('/home/claude/work/ocp/mps/G_Gamma4.json'))['values'].items(): V[int(k)] = int(v)
sf = lambda n: prod(factorial(k) for k in range(n))
R = {0: 1}; Q = {0: 1}
for N in range(1, 21):
    R[N] = V[N] // (factorial(N) * sf(N) ** 2); Q[N] = V[N] // (factorial(N) * sf(N))
def hankel(seq, n):
    return sympy.Matrix(n, n, lambda i, j: seq[i + j]).det()
for name, seq in (('R', R), ('Q(0)', Q)):
    print(f'Hankel transform of {name}_N (N=0..):')
    for n in range(1, 8):
        h = hankel(seq, n); f = sympy.factorint(abs(h), limit=10**5)
        big = [p for p in f if p > 10**5]
        print(f'   n={n}: {"-" if h < 0 else "+"}{len(str(abs(h)))} digits, primes > 1e5 present: {bool(big)}, largest small prime: {max([p for p in f if p <= 10**5], default=1)}')
# is R_N = det[b_{i+j}]_{i,j<N} for an even moment sequence b (odd moments 0)?
b = {0: Fraction(1)}
for N in range(2, 12):
    k = 2 * (N - 1)
    # det is linear in the new entry b_k (it appears once, at the bottom-right corner); odd ones are zero
    def det_with(x):
        bb = dict(b); bb[k] = x
        M = sympy.Matrix(N, N, lambda i, j: sympy.Rational(bb.get(i + j, 0)) if (i + j) % 2 == 0 else 0)
        return M.det()
    d0, d1 = det_with(0), det_with(1)
    if d1 == d0: print('   degenerate at N', N); break
    x = (sympy.Rational(R[N - 1 + 1]) - d0) / (d1 - d0) if False else (sympy.Rational(R[N]) - d0) / (d1 - d0)
    b[k] = Fraction(int(x.p), int(x.q))
print('even-moment Hankel representation R_N = det[b_{i+j}] (N=1..11), moments b_0, b_2, ...:')
print('   ', [str(b[k]) for k in sorted(b)])
