import sys; sys.argv = ['x', '3']
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__), 'worked_example.py')).read().split('# ---------- brute-force checks')[0])
# v4: mirrored sweep only to cut N-1; last mirrored step (orbital N-1, which is real orbital N-1) folded into Q = K T-hat
GR2 = sweep(N - 1, True, [])
tot4 = 0; rows = []
for M in range(N):
    k = N - M; part = 0
    for n in range(0, k + 1):
        if (k - n) not in GR2 or k - n > N - 1: continue
        r, c, T = That(N - 1, k, n)          # rows: T subset [0,N) |T|=k ; cols subset [0,N-1)
        Q = K[M] * T
        wt = sp.Rational(w(N - 1, n).numerator, w(N - 1, n).denominator)
        A = Q * GR2[k - n] * Q.T
        term = wt * sum(A[i, j] * GL[M][i, j] for i in range(A.rows) for j in range(A.cols))
        if term: rows.append((M, n, [[int(v) for v in Q.row(i)] for i in range(Q.rows)], str(wt), str(term)))
        part += term
    tot4 += part
print('v4 total', tot4, 'rows', rows)
print('GR at mirrored cut 2', {M: [[str(v) for v in GR2[M].row(i)] for i in range(GR2[M].rows)] for M in GR2})
