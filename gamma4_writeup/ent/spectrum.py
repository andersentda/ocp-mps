"""Entanglement spectrum of Delta^2 (Gaussian-normalised orbitals) at the middle cut l=N-1, from the exact Gram
matrices and K: per sector M the Schmidt weights are the eigenvalues of G_L[M] * (K_M G_R[N-M] K_M^T), normalised by G/N!."""
import sys, os, json, numpy as np, mpmath as mp
from math import factorial, comb
sys.path.insert(0, '/home/claude/work/mps_big')
import mps_big2 as mb, scipy.sparse as sp
from concurrent.futures import ProcessPoolExecutor
mp.mp.dps = 60

def gram_sweep(N, d, upto, mirrored):
    G = {0: np.array([[1]], dtype=object)}
    for l in range(upto):
        path = os.path.join(d, f'left_{l:03d}')
        sizes = json.load(open(path + '.json'))['sizes']
        new = {int(M): np.zeros((s, s), dtype=object) for M, s in sizes.items()}
        v = 2 * N - 2 - l if mirrored else l
        for m, T in mb._iter_mats(path):
            M, n = m['M'], m['n']
            if M - n not in G: continue
            Td = T.toarray().astype(object)
            new[M] = new[M] + (factorial(v) ** n * factorial(n)) * Td.dot(G[M - n]).dot(Td.T)
        G = new
    return G

def run(N):
    d = f'/tmp/ent/N{N}/plan'
    if not os.path.exists(os.path.join(d, 'kmat_done.json')):
        os.makedirs(d, exist_ok=True)
        with ProcessPoolExecutor(2) as ex: mb.build_plan(N, d, 2, mirror=True, kworkers=2)
    GL = gram_sweep(N, d, N - 1, False); GR = gram_sweep(N, d, N, True)
    weights, total = [], 0
    for M in range(N):
        K = sp.load_npz(os.path.join(d, f'kmat_{M:02d}.npz')).toarray().astype(object)
        A = K.dot(GR[N - M]).dot(K.T); B = GL[M]
        total += int((A * B).sum())
        Bm = mp.matrix(B.tolist()); Am = mp.matrix(A.tolist())
        C = mp.cholesky(Bm)
        H = C.T * Am * C
        ev = mp.eigsy(H, eigvals_only=True)
        weights += [(M, x) for x in ev]
    p = sorted([mp.mpf(x) / total for _, x in weights], reverse=True)
    S = -sum(x * mp.log(x) for x in p if x > 0)
    cum = mp.mpf(0); need = {}
    for k, x in enumerate(p, 1):
        cum += x
        for eps in (1e-3, 1e-6, 1e-12):
            if eps not in need and 1 - cum < eps: need[eps] = k
    return {'N': N, 'rank': len(p), 'nonzero>1e-40': sum(1 for x in p if x > mp.mpf('1e-40')), 'S': float(S),
            'S_max=ln rank': float(mp.log(len(p))), 'chi(1e-3)': need.get(1e-3), 'chi(1e-6)': need.get(1e-6),
            'chi(1e-12)': need.get(1e-12), 'p_min': mp.nstr(p[-1], 3), 'G_over_Nfact_ok': None, 'total': str(total)}

if __name__ == '__main__':
    for N in range(3, int(sys.argv[1]) + 1):
        r = run(N); print(json.dumps(r), flush=True)
