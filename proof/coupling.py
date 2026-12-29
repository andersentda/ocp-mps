"""Check the coupling-matrix factorisation used in the lower-bound proof.
Sector: M particles in orbitals < l, N-M in orbitals >= l (l <= N-1).
Claim 1: C[alpha,beta] (coeffs of Delta^2) = sum_{S,T} U[alpha,S] K[S,T] U'[mirror(beta),T]  (up to one global sign)
   U[alpha,S]  = coeff of x^alpha in L_S  = trunc_{<l}(a_S a_delta_M)
   U'[gamma,T] = coeff of y^gamma in L'_T = trunc_{<l'}(a_T a_delta_{N-M}),  l' = 2N-1-l
   K[S,T] = sum_{A,B subset [0,N), |A|=|B|=M} (-1)^{|A|+|B|} c^{S-d}_{A-d,B-d} c^{T-d'}_{A'-d',B'-d'},  A' = N-1-A^c
Claim 2: K[sigma,tau] = (+-)(-1)^{|sigma|} sum_{alpha,beta in M x (N-M) box} c^sigma_{alpha beta} c^{tau^T}_{alpha beta}
Claim 3: the square block tau = sigma'^T is a positive-definite Gram matrix, so rank K = C(l,M)."""
import sys, itertools, lrcalc
from fractions import Fraction
from flint import fmpz_mat
N = int(sys.argv[1])
c = {}
for line in open(f'parts_{N}.txt'):
    v = list(map(int, line.split())); c[tuple(v[:-1])] = v[-1]
def part(S):            # increasing set -> partition (decreasing)
    k = len(S); return tuple(x for x in sorted((S[i] - i for i in range(k)), reverse=True) if x)
def conj(p):
    return tuple(sum(1 for x in p if x > j) for j in range(p[0])) if p else ()
def sgnperm(p):
    s = 1; p = list(p)
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]: s = -s
    return s
def trunc_prod(S, k, l):  # coefficients of sorted monomials in trunc_{<l}(a_S a_delta_k)
    out = {}
    perms = [(p, sgnperm(p)) for p in itertools.permutations(range(k))]
    for p, sp in perms:
        for q, sq in perms:
            e = tuple(S[p[i]] + q[i] for i in range(k))
            if max(e, default=0) >= l: continue
            if list(e) != sorted(e): continue           # coefficient of the sorted monomial only
            out[e] = out.get(e, 0) + sp * sq
    return {e: v for e, v in out.items() if v}
def lr(a, b): return lrcalc.mult(list(a), list(b))
def multisets(k, lo, hi):
    return list(itertools.combinations_with_replacement(range(lo, hi), k))
ok1 = ok2 = ok3 = True
for l in range(1, N):
    lp = 2 * N - 1 - l
    for M in range(0, l + 1):
        Mr = N - M
        Ss = list(itertools.combinations(range(l), M)); Ts = list(itertools.combinations(range(lp), Mr))
        Sidx = {part(S): i for i, S in enumerate(Ss)}; Tidx = {part(T): j for j, T in enumerate(Ts)}
        # K by its definition
        K = [[0] * len(Ts) for _ in Ss]
        subsets = list(itertools.combinations(range(N), M))
        for A in subsets:
            Ap = tuple(sorted(N - 1 - x for x in range(N) if x not in A))
            for B in subsets:
                Bp = tuple(sorted(N - 1 - x for x in range(N) if x not in B))
                sg = (-1) ** (sum(A) + sum(B))
                L1 = lr(part(A), part(B)); L2 = lr(part(Ap), part(Bp))
                for s, cs in L1.items():
                    i = Sidx.get(tuple(s));
                    if i is None: continue
                    for t, ct in L2.items():
                        j = Tidx.get(tuple(t))
                        if j is not None: K[i][j] += sg * cs * ct
        # claim 2
        box = [part(A) for A in subsets]
        for S in Ss:
            sig = part(S); i = Sidx[sig]
            for T in Ts:
                tau = part(T); rho = conj(tau)
                g = sum(lr(a, b).get(sig, 0) * lr(a, b).get(rho, 0) for a in box for b in box) if True else 0
                if K[i][Tidx[tau]] != (-1) ** sum(sig) * g: ok2 = False
        # claim 3: rank of K
        Km = fmpz_mat(K) if Ss and Ts else None
        r = Km.rank() if Km is not None else 0
        if r != len(Ss): ok3 = False; print("rank fail", l, M, r, len(Ss))
        # claim 1: factorisation against Delta^2 coefficients
        lefts = multisets(M, 0, l); rights = multisets(Mr, l, 2 * N - 1)
        U = [[trunc_prod(S, M, l).get(a, 0) for S in Ss] for a in lefts]
        Up = {}
        for j, T in enumerate(Ts):
            for e, v in trunc_prod(T, Mr, lp).items(): Up[(e, j)] = v
        gsign = None
        for a in lefts:
            for b in rights:
                lhs = c.get(tuple(sorted(a + b)), 0)
                bm = tuple(sorted(2 * N - 2 - x for x in b))
                rhs = sum(U[lefts.index(a)][i] * K[i][j] * Up.get((bm, j), 0) for i in range(len(Ss)) for j in range(len(Ts)))
                if lhs == 0 and rhs == 0: continue
                if lhs == 0 or rhs == 0 or abs(lhs) != abs(rhs): ok1 = False; continue
                s = 1 if lhs == rhs else -1
                if gsign is None: gsign = s
                elif s != gsign: ok1 = False
print(f"N={N}: factorisation C = U K U'^T: {ok1};  K = signed coproduct Gram formula: {ok2};  rank K = C(l,M) for all l<=N-1, M: {ok3}")
