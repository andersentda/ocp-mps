"""Worked example of the mirrored orbital-MPS algorithm, exact integers, using the production routines
(exact_mps.trans for T-hat, kmat.jobs/kmat.block for K), with brute-force polynomial checks of every step."""
import sys, itertools, json
from math import factorial, comb
from fractions import Fraction
sys.path.insert(0, '/home/claude/work/mps_big')
from exact_mps import trans
import kmat
import sympy as sp

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
L = 2 * N - 1
w = lambda v, n: Fraction(factorial(v) ** n, factorial(n))       # w_v(n) = (v!)^n / n!
out = {'N': N}

def bases(l, M): return list(itertools.combinations(range(l), M))
def setstr(S): return '{' + ','.join(map(str, S)) + '}' if S else '∅'

# ---------- the transfer tensors T-hat_{M,n}^{(l)} : rows S subset [0,l+1), cols S' subset [0,l) ----------
def That(l, M, n):
    rows, cols = bases(l + 1, M), bases(l, M - n)
    ci = {s: j for j, s in enumerate(cols)}
    T = sp.zeros(len(rows), len(cols))
    for i, S in enumerate(rows):
        for Sp, c in trans(l, S, n).items():
            if Sp in ci: T[i, ci[Sp]] = c
    return rows, cols, T

# ---------- sweep (left: weights of orbital l; mirrored: weights of orbital 2N-2-l) ----------
def sweep(upto, mirrored, log):
    G = {0: sp.Matrix([[1]])}
    for l in range(upto):
        v = 2 * N - 2 - l if mirrored else l
        new = {}
        for M in range(0, min(l + 1, N) + 1):
            rows = bases(l + 1, M)
            acc = sp.zeros(len(rows), len(rows)); terms = []
            for n in range(0, M + 1):
                if (M - n) not in G or M - n > l: continue
                r, c, T = That(l, M, n)
                if T.is_zero_matrix: continue
                acc += sp.Rational(w(v, n).numerator, w(v, n).denominator) * T * G[M - n] * T.T
                terms.append({'n': n, 'w': str(w(v, n)), 'rows': [setstr(s) for s in r], 'cols': [setstr(s) for s in c],
                              'That': [[int(x) for x in T.row(i)] for i in range(T.rows)]})
            new[M] = acc
            log.append({'cut': l + 1, 'orbital': l, 'weight_orbital': v, 'M': M, 'basis': [setstr(s) for s in rows],
                        'terms': terms, 'G': [[str(x) for x in acc.row(i)] for i in range(acc.rows)]})
        G = new
    return G

logL, logR = [], []
GL = sweep(N - 1, False, logL)
GR = sweep(N, True, logR)

# ---------- K from the production code ----------
K = {M: sp.zeros(comb(N - 1, M), comb(N, N - M)) for M in range(N)}
for job in kmat.jobs(N):
    ri, ci, v, b = kmat.block(job)
    for a, bb, c in zip(ri, ci, v): K[job[1]][int(a), int(bb)] += int(c)

# ---------- contraction ----------
total = 0; parts = []
for M in range(N):
    c = sum((K[M] * GR[N - M] * K[M].T)[i, j] * GL[M][i, j] for i in range(GL[M].rows) for j in range(GL[M].cols))
    parts.append(c); total += c
out['parts'] = [str(x) for x in parts]; out['G_over_Nfact'] = str(total); out['G'] = str(total * factorial(N))

# ---------- brute-force checks ----------
x = sp.symbols(f'x0:{N}')
Delta2 = sp.expand(sp.prod([(x[i] - x[j]) ** 2 for i in range(N) for j in range(i + 1, N)]))
P = sp.Poly(Delta2, *x)
direct = Fraction(0)
for mon, c in P.terms():
    occ = [mon.count(v) for v in range(L)]
    if list(mon) == sorted(mon, reverse=True):         # one representative per orbit: c_n is the m_lambda coefficient
        direct += Fraction(int(c) ** 2) * sp.prod([w(v, occ[v]) for v in range(L)])
out['direct_G_over_Nfact'] = str(direct)

def Lpoly(S, l):           # L_S = P_l(a_delta a_S), M = |S| variables, keep monomials with all exponents < l
    M = len(S); y = sp.symbols(f'y0:{M}') if M else ()
    if M == 0: return sp.Integer(1), y
    ad = sp.Matrix(M, M, lambda i, j: y[i] ** (M - 1 - j)).det()
    aS = sp.Matrix(M, M, lambda i, j: y[i] ** S[M - 1 - j]).det()
    poly = sp.Poly(sp.expand(ad * aS), *y)
    kept = sum(c * sp.prod([y[i] ** e for i, e in enumerate(mon)]) for mon, c in poly.terms() if max(mon) < l)
    return sp.expand(kept), y

def gram_direct(l, M, mirrored):
    Ss = bases(l, M); polys = [Lpoly(S, l)[0] for S in Ss]; y = sp.symbols(f'y0:{M}') if M else ()
    def ip(f, g):
        if M == 0: return Fraction(int(f * g))
        pf, pg = sp.Poly(f, *y), sp.Poly(g, *y); s = Fraction(0)
        dg = dict(pg.terms())
        for mon, c in pf.terms():
            if list(mon) != sorted(mon, reverse=True) or mon not in dg: continue
            occ = [mon.count(v) for v in range(l)]
            s += Fraction(int(c) * int(dg[mon])) * sp.prod([w((2 * N - 2 - v) if mirrored else v, occ[v]) for v in range(l)])
        return s
    return sp.Matrix(len(Ss), len(Ss), lambda i, j: sp.Rational(*(lambda q: (q.numerator, q.denominator))(ip(polys[i], polys[j]))))

out['check_GL'] = all(gram_direct(N - 1, M, False) == GL[M] for M in GL)
out['check_GR'] = all(gram_direct(N, M, True) == GR[M] for M in GR)
out['check_total'] = (direct == Fraction(str(total)))
out['L_polys'] = {f'cut{l}': {setstr(S): str(Lpoly(S, l)[0]) for M in range(0, min(l, N) + 1) for S in bases(l, M)} for l in range(1, N + 1)}
out['K'] = {M: {'rows': [setstr(s) for s in bases(N - 1, M)], 'cols': [setstr(t) for t in bases(N, N - M)],
                'K': [[int(v) for v in K[M].row(i)] for i in range(K[M].rows)]} for M in range(N)}
out['GL'] = {M: [[str(v) for v in GL[M].row(i)] for i in range(GL[M].rows)] for M in GL}
out['GR'] = {M: [[str(v) for v in GR[M].row(i)] for i in range(GR[M].rows)] for M in GR}
out['logL'] = logL; out['logR'] = logR
out['Delta2'] = str(Delta2)
json.dump(out, open(f'/home/claude/work/example/example_N{N}.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('N', 'parts', 'G_over_Nfact', 'G', 'direct_G_over_Nfact', 'check_GL', 'check_GR', 'check_total')}))
