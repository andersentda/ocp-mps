# K[sigma,tau] from its Laplace/LR definition vs the closed form (-1)^|sigma| <s_sigma, s_{tau^T}>_(2),
# with <s_a,s_b>_(2) = sum over the full coproduct (no box restriction).
import sys, itertools, lrcalc
N = int(sys.argv[1])
def part(S):
    k = len(S); return tuple(x for x in sorted((S[i] - i for i in range(k)), reverse=True) if x)
def conj(p): return tuple(sum(1 for x in p if x > j) for j in range(p[0])) if p else ()
def cop(p):
    d = {}
    for (a, b), v in lrcalc.coprod(list(p)).items():
        a, b = tuple(a), tuple(b); d[(a, b)] = v
        if a != b: d[(b, a)] = v          # lrcalc.coprod lists each unordered pair once
    return d
ok = True; n = 0
for l in range(1, N):
    lp = 2 * N - 1 - l
    for M in range(0, l + 1):
        subsets = list(itertools.combinations(range(N), M))
        for S in itertools.combinations(range(l), M):
            sig = part(S); cs = cop(sig)
            for T in itertools.combinations(range(lp), N - M):
                tau = part(T)
                Kdef = 0
                for A in subsets:
                    Ap = tuple(sorted(N - 1 - x for x in range(N) if x not in A))
                    for B in subsets:
                        Bp = tuple(sorted(N - 1 - x for x in range(N) if x not in B))
                        c1 = lrcalc.lrcoef(list(sig), list(part(A)), list(part(B))) if sum(sig) == sum(part(A)) + sum(part(B)) else 0
                        if not c1: continue
                        Kdef += (-1) ** (sum(A) + sum(B)) * c1 * lrcalc.lrcoef(list(tau), list(part(Ap)), list(part(Bp)))
                ct = cop(conj(tau)) if sum(tau) == sum(sig) else {}
                Kcf = (-1) ** sum(sig) * sum(v * ct.get(k, 0) for k, v in cs.items())
                n += 1
                if Kdef != Kcf: ok = False
print(f"N={N}: closed form matches definition on all {n} entries: {ok}")
