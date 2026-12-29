"""Mode-bipartition Schmidt ranks of Delta^2 in the orbital basis for every subset A of orbitals (not just prefixes)."""
import sys, itertools
from math import comb
from flint import nmod_mat, fmpz_mpoly_ctx
p = 2147483629
for N in range(3, int(sys.argv[1]) + 1):
    L = 2 * N - 1
    ctx = fmpz_mpoly_ctx.get(tuple(f'x{i}' for i in range(N)), 'lex'); xs = ctx.gens()
    D = ctx.from_dict({(0,) * N: 1})
    for i in range(N):
        for j in range(i + 1, N): D *= (xs[i] - xs[j]) ** 2
    occ = {}
    for e, c in D.to_dict().items():
        if list(e) == sorted(e, reverse=True):
            o = tuple(e.count(v) for v in range(L)); occ[o] = int(c) % p
    res = []
    for s in range(1, L // 2 + 1):
        best = None; prefix = None; worst = 0
        for A in itertools.combinations(range(L), s):
            B = [v for v in range(L) if v not in A]
            ri, ci, ent = {}, {}, []
            for o, c in occ.items():
                a = tuple(o[v] for v in A); b = tuple(o[v] for v in B)
                ent.append((ri.setdefault(a, len(ri)), ci.setdefault(b, len(ci)), c))
            M = nmod_mat(len(ri), len(ci), p)
            for i, j, c in ent: M[i, j] = c
            r = M.rank()
            if best is None or r < best[0]: best = (r, A)
            worst = max(worst, r)
            if A == tuple(range(s)): prefix = r
            if A == tuple(range(L - s, L)): suffix = r
        res.append((s, prefix, suffix, best, worst))
    print(f'N={N}:', '; '.join(f'|A|={s}: prefix {pr}, suffix {su}, min {b[0]} at {b[1]}, max {w}' for s, pr, su, b, w in res), flush=True)
