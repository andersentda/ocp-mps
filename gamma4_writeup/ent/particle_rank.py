"""Schmidt rank of Delta^2 under a particle partition (first k variables | last N-k), computed mod a prime."""
import sys, itertools
from math import comb
from flint import nmod_mat, fmpz_mpoly_ctx
p = 2147483629
for N in range(3, int(sys.argv[1]) + 1):
    ctx = fmpz_mpoly_ctx.get(tuple(f'x{i}' for i in range(N)), 'lex')
    xs = ctx.gens(); D = ctx.from_dict({(0,) * N: 1})
    for i in range(N):
        for j in range(i + 1, N): D *= (xs[i] - xs[j]) ** 2
    terms = D.to_dict()
    row = []
    for k in range(1, N // 2 + 1):
        ri, ci, ent = {}, {}, {}
        for e, c in terms.items():
            a, b = e[:k], e[k:]
            i = ri.setdefault(a, len(ri)); j = ci.setdefault(b, len(ci))
            ent[(i, j)] = int(c) % p
        Mx = nmod_mat(len(ri), len(ci), p)
        for (i, j), v in ent.items(): Mx[i, j] = v
        row.append((k, Mx.rank(), comb(2 * N - k, k)))
    print(f'N={N}: orbital-cut max rank 2^(N-1)={2**(N-1)}; particle cut (k, rank, C(2N-k,k)):', row, flush=True)
