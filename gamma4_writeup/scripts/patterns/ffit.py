import json, mpmath as mp
mp.mp.dps = 60
P = json.load(open('/home/claude/work/ocp/direct/P_polys.json')); V = {int(n): int(c[0]) for n, c in P.items()}
for k, v in json.load(open('/home/claude/work/ocp/mps/G_Gamma4.json'))['values'].items(): V[int(k)] = int(v)
F = {}
for N in range(2, 21):
    logZ = mp.mpf(3) * N**2 / 2 - N**2 * mp.log(2 * N) + N * mp.log(mp.pi) + mp.log(V[N]) - mp.log(mp.factorial(N))
    F[N] = -logZ
print('beta F_N, N=3..10 (compare TF1999 Table 5):', ', '.join(mp.nstr(F[N], 12) for N in (3, 10)))
def solve(Ns, basis):
    A = mp.matrix([[b(N) for b in basis] for N in Ns]); y = mp.matrix([F[N] for N in Ns])
    return mp.lu_solve(A, y)
sq = lambda N: mp.sqrt(N); lg = lambda N: mp.log(N); one = lambda N: mp.mpf(1); inv = lambda N: mp.mpf(1) / N; isq = lambda N: 1 / mp.sqrt(N)
f4 = mp.mpf('-2.449884')
print('\n(a) TF ansatz (3.15), f fixed at -2.449884: unknowns B, K, C, D over 4 consecutive N')
for N0 in range(8, 18):
    B, K, C, D = solve(range(N0, N0 + 4), [sq, lg, one, inv]) if False else (None,) * 4
    Fs = {N: F[N] - f4 * N for N in range(N0, N0 + 4)}
    A = mp.matrix([[sq(N), lg(N), one(N), inv(N)] for N in range(N0, N0 + 4)]); y = mp.matrix([Fs[N] for N in range(N0, N0 + 4)])
    B, K, C, D = mp.lu_solve(A, y)
    print(f'  N={N0}..{N0+3}: K = {mp.nstr(K, 7)}  B = {mp.nstr(B, 7)}  C = {mp.nstr(C, 7)}  D = {mp.nstr(D, 6)}')
print('\n(b) f free; unknowns f, B, K, C, D (+E/N^2 in second column) over consecutive N')
for N0 in range(8, 17):
    f, B, K, C, D = solve(range(N0, N0 + 5), [lambda N: N, sq, lg, one, inv])
    f2, B2, K2, C2, D2, E2 = solve(range(N0 - 1, N0 + 5), [lambda N: N, sq, lg, one, inv, lambda N: mp.mpf(1) / N**2]) if N0 + 4 <= 20 else [None] * 6
    print(f'  N={N0}..{N0+4}: f = {mp.nstr(f, 9)}  B = {mp.nstr(B, 6)}  K = {mp.nstr(K, 6)}  |  with 1/N^2 (N={N0-1}..{N0+4}): f = {mp.nstr(f2, 9)}  K = {mp.nstr(K2, 6)}')
json.dump({str(N): mp.nstr(F[N], 40) for N in F}, open('/tmp/betaF.json', 'w'))
