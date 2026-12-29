import json, mpmath as mp
mp.mp.dps = 60
F = {int(k): mp.mpf(v) for k, v in json.load(open('/tmp/betaF.json')).items()}
f4 = mp.mpf('-2.449884')
def fit(Ns, basis, fixf=True):
    A = mp.matrix([[b(N) for b in basis] for N in Ns]); y = mp.matrix([F[N] - (f4 * N if fixf else 0) for N in Ns])
    return mp.lu_solve(A, y)
sq = lambda N: mp.sqrt(N); lg = lambda N: mp.log(N); one = lambda N: mp.mpf(1); inv = lambda N: mp.mpf(1) / N
isq = lambda N: 1 / mp.sqrt(N); inv2 = lambda N: mp.mpf(1) / N**2; i32 = lambda N: N ** mp.mpf(-1.5)
for name, basis in [('+ N^-1/2', [sq, lg, one, isq, inv]), ('+ 1/N^2', [sq, lg, one, inv, inv2]), ('+ N^-1/2 + N^-3/2', [sq, lg, one, isq, inv, i32])]:
    print(name, '(f fixed): K by window')
    k = len(basis)
    for N0 in range(8, 21 - k + 1):
        sol = fit(range(N0, N0 + k), basis)
        print(f'   N={N0}..{N0+k-1}: K = {mp.nstr(sol[1], 7)}   B = {mp.nstr(sol[0], 7)}')
# K with log coefficient fixed at 1/12: residual check of the TF ansatz
print('K fixed at 1/12, TF ansatz otherwise: fit B, C, D on N=14..20 by least squares; max residual')
Ns = list(range(14, 21)); basis = [sq, one, inv]
A = mp.matrix([[b(N) for b in basis] for N in Ns]); y = mp.matrix([F[N] - f4 * N - mp.log(N) / 12 for N in Ns])
sol = mp.lu_solve(A.T * A, A.T * y); r = y - A * sol
print('   B, C, D =', [mp.nstr(x, 7) for x in sol], ' max |res| =', mp.nstr(max(abs(x) for x in r), 3))
basis = [sq, lg, one, inv]; A = mp.matrix([[b(N) for b in basis] for N in Ns]); y = mp.matrix([F[N] - f4 * N for N in Ns])
sol = mp.lu_solve(A.T * A, A.T * y); r = y - A * sol
print('   K free (same N):  K =', mp.nstr(sol[1], 7), ' max |res| =', mp.nstr(max(abs(x) for x in r), 3))
