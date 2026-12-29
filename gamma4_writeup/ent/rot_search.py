"""Search over single-particle unitaries U in U(2N-1) for a mode bipartition (first s rotated modes | rest)
with Schmidt rank <= R. Objective: Schmidt weight outside the R largest weights (state normalised).
U(L) is compact, so the infimum is attained: a run that reaches ~0 exhibits an exact rank-<=R basis."""
import sys, json, time, itertools
from math import comb, factorial
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from scipy.optimize import minimize
from flint import fmpz_mpoly_ctx

def psi_tensor(N):
    L = 2 * N - 1
    ctx = fmpz_mpoly_ctx.get(tuple(f'x{i}' for i in range(N)), 'lex'); xs = ctx.gens()
    D = ctx.from_dict({(0,) * N: 1})
    for i in range(N):
        for j in range(i + 1, N): D *= (xs[i] - xs[j]) ** 2
    T = np.zeros((L,) * N)
    for e, c in D.to_dict().items():
        T[e] = int(c) * np.sqrt(float(np.prod([factorial(v) for v in e])))
    return T / np.linalg.norm(T)

def make_obj(N, s, R):
    L = 2 * N - 1
    psi = jnp.asarray(psi_tensor(N), dtype=jnp.complex128)
    def weights(params):
        X = (params[:L * L] + 1j * params[L * L:]).reshape(L, L)
        U = jax.scipy.linalg.expm(X - X.conj().T)
        t = psi
        for _ in range(N):                       # apply U to every index (cyclic)
            t = jnp.tensordot(t, U, axes=([0], [1]))
        ws = []
        for k in range(N + 1):
            if k > 0 and s == 0: continue
            idx = tuple([slice(0, s)] * k + [slice(s, L)] * (N - k))
            M = t[idx].reshape(s ** k, (L - s) ** (N - k))
            ws.append(comb(N, k) * jnp.linalg.svd(M, compute_uv=False) ** 2)
        return jnp.sort(jnp.concatenate(ws))[::-1]
    f = jax.jit(lambda p: jnp.sum(weights(p)[R:]))
    g = jax.jit(jax.grad(f))
    return f, g, jax.jit(weights), L

def run(N, s, R, starts, seed=0, init_scale=1.0, maxiter=3000):
    f, g, W, L = make_obj(N, s, R)
    rng = np.random.default_rng(seed); out = []
    for st in range(starts):
        p0 = np.zeros(2 * L * L) if st == 0 else rng.normal(scale=init_scale, size=2 * L * L)
        t0 = time.time()
        r = minimize(lambda p: float(f(p)), p0, jac=lambda p: np.asarray(g(p)), method='L-BFGS-B',
                     options={'maxiter': maxiter, 'ftol': 1e-16, 'gtol': 1e-12})
        w = np.asarray(W(r.x)); f0 = float(f(p0))
        out.append({'start': 'orbital' if st == 0 else f'random{st}', 'f_start': f0, 'f_min': float(r.fun),
                    'numerical_rank(1e-10)': int((w > 1e-10).sum()), 'iters': r.nit, 'sec': round(time.time() - t0, 1)})
        print(json.dumps(out[-1]), flush=True)
    return out

if __name__ == '__main__':
    N, s, R, starts = map(int, sys.argv[1:5])
    print(f'# N={N} L={2*N-1} s={s} target rank <= {R}', flush=True)
    run(N, s, R, starts, init_scale=float(sys.argv[5]) if len(sys.argv) > 5 else 1.0)
