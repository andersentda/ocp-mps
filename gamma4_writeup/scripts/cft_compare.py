"""Compare the U(1)-CFT orbital MPS (Estienne et al. PRB 87 161112(R), Eqs. (5)-(8); Zaletel-Mong PRB 86 245305,
Eqs. (17),(18a),(A1)) with our exact Γ=4 orbital MPS, exactly over the integers.

(1) Contraction check: with beta = sqrt(q), q = 2, the creation part of :e^{i beta phi(z)}: is exp(beta sum_n a_{-n} z^n / n)
    (Eq. 5), so V(z_M)..V(z_1)|0> = Delta_M^2 * sum_mu beta^{l(mu)} p_mu(z)/z_mu a_{-mu}|M beta>. The right side carries
    (-beta)^{l(mu)} p_mu(1/z). With the Fock norm <mu|mu> = z_mu (Eq. 7) the contraction is
    c(lamL, lamR) = sum_mu (-2)^{l(mu)}/z_mu [x^lamL](Delta_L^2 p_mu(x)) [y^lamR](Delta_R^2 prod y^{2M} p_mu(1/y)).
    We check this equals the coefficient of x^lamL y^lamR in Delta_N^2.
(2) Bond-space counts at cut l with M particles on the left: Fock states up to level M(l-M); those with <= M rows;
    rank of the CFT left vectors (exact null directions removed); rank of the left/right coefficient matrix
    (true Schmidt rank); and C(l, M) (the theorem).
"""
import itertools, sys
from math import comb, factorial
from fractions import Fraction
from collections import Counter, defaultdict
import sympy

def perm_sign(p):
    s, p = 1, list(p)
    for i in range(len(p)):
        while p[i] != i:
            j = p[i]; p[i], p[j] = p[j], p[i]; s = -s
    return s

def alternant(exps, M):
    out = defaultdict(int)
    for pi in itertools.permutations(range(M)):
        out[tuple(exps[pi[i]] for i in range(M))] += perm_sign(pi)
    return out

def mul(A, B):
    out = defaultdict(int)
    for a, x in A.items():
        for b, y in B.items():
            out[tuple(i + j for i, j in zip(a, b))] += x * y
    return {k: v for k, v in out.items() if v}

def delta2(M):
    d = alternant(list(range(M - 1, -1, -1)), M)
    return mul(d, d)

def power_sum_prod(mu, M, inv=False):
    P = {tuple([0] * M): 1}
    for n in mu:
        pn = {tuple((-n if inv else n) if i == j else 0 for i in range(M)): 1 for j in range(M)}
        P = mul(P, pn)
    return P

def partitions_upto(P, maxrows=None):
    for n in range(P + 1):
        for mu in sympy.utilities.iterables.partitions(n):
            lam = sorted([k for k, m in mu.items() for _ in range(m)], reverse=True)
            if maxrows is None or len(lam) <= maxrows: yield tuple(lam)

def zee(mu):
    c = Counter(mu); r = 1
    for k, m in c.items(): r *= k ** m * factorial(m)
    return r

def contraction_check(N, M):
    """all monomials of Delta_N^2 split as first M variables | last N-M variables"""
    full = delta2(N)
    DL, DR = delta2(M), delta2(N - M)
    shiftR = {tuple([2 * M] * (N - M)): 1}
    Pmax = M * (2 * (N - 1)) + 1     # generous
    acc = defaultdict(Fraction)
    for mu in partitions_upto(2 * M * (N - M)):
        L = mul(DL, power_sum_prod(mu, M)); R = mul(mul(DR, shiftR), power_sum_prod(mu, N - M, inv=True))
        w = Fraction((-2) ** len(mu), zee(mu))
        for a, x in L.items():
            for b, y in R.items():
                acc[a + b] += w * x * y
    acc = {k: v for k, v in acc.items() if v}
    return acc == {k: Fraction(v) for k, v in full.items()}

def counts(l, M, Nright):
    """left vectors at cut l (M particles in orbitals < l), for the state Delta_N^2 with N = M + Nright"""
    Pmax = M * (l - M)
    D = delta2(M)
    lams = [lam for lam in itertools.combinations_with_replacement(range(l), M)]
    lams = [tuple(sorted(x, reverse=True)) for x in lams]
    # CFT left vectors in the power-sum Fock basis, all levels <= Pmax
    fock = list(partitions_upto(Pmax))
    fockM = [mu for mu in fock if len(mu) <= M]
    rows = []
    for mu in fock:
        poly = mul(D, power_sum_prod(mu, M))
        rows.append([poly.get(lam, 0) for lam in lams])
    Vrank = sympy.Matrix(rows).rank() if rows else 0
    return len(fock), len(fockM), Vrank, comb(l, M)

if __name__ == '__main__':
    print('(1) contraction identity (CFT Fock pairing reproduces Delta_N^2):')
    for N in range(2, 6):
        print('   N=%d:' % N, all(contraction_check(N, M) for M in range(1, N)))
    print('(2) cut l, M left particles: Fock states <= level M(l-M) | with <= M rows | rank of CFT left vectors | C(l,M)')
    for l in range(2, 8):
        for M in range(1, min(l, 5) + 1):
            if M * (l - M) > 12: continue
            f, fM, r, c = counts(l, M, None)
            print(f'   l={l} M={M}: {f:5d} | {fM:4d} | {r:4d} | {c:4d}', '' if r == c else '  <-- differs')

def schur_rows(l, M):
    """rows P_l(Delta^2 s_sigma) = P_l(a_delta a_{sigma+delta}) for sigma in the M x (l-M) box, and for sigma outside"""
    lams = sorted({tuple(sorted(x, reverse=True)) for x in itertools.combinations_with_replacement(range(l), M)})
    ad = alternant(list(range(M - 1, -1, -1)), M)
    box, out = [], []
    for sig in partitions_upto(M * (l - M), maxrows=M):
        s = list(sig) + [0] * (M - len(sig))
        poly = mul(ad, alternant([s[i] + M - 1 - i for i in range(M)], M))
        row = [poly.get(lam, 0) for lam in lams]
        (box if (not sig or sig[0] <= l - M) else out).append(row)
    return box, out

def schur_check():
    print('(3) Schur basis: rank of box states alone | rank of box + out-of-box states | C(l,M)')
    for l in range(2, 8):
        for M in range(1, min(l, 5) + 1):
            if M * (l - M) > 12: continue
            box, out = schur_rows(l, M)
            rb = sympy.Matrix(box).rank(); ra = sympy.Matrix(box + out).rank()
            print(f'   l={l} M={M}: {len(box):3d} box states, rank {rb:3d} | {len(out):3d} outside, total rank {ra:3d} | {comb(l, M):3d}')
