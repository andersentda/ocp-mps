"""Exact Gamma=4 partition function G_N = sum_lambda orbit * c_lambda^2 * prod lambda_i!  (Delta^2 = sum c m_lambda)
via an exact matrix product state in the basis  L_S^{(l)} = trunc_{<l}( a_S(z) a_{delta_M}(z) ),  S subset [0,l).

Transfer (cut l+1 -> cut l, n particles in orbital l):
  [z_{M-n+1}^l ... z_M^l] a_S a_delta_M
     = n! (-1)^{n(n-1)/2} sum_{X subset S, l-X subset [0,M)} (-1)^{pos_S(X) + pos(l-X)} a_{S\\X}(z') a_{[0,M)\\(l-X)}(z')
  and a_R a_C = a_delta * sum_nu c^nu_{rho,gamma} a_{nu+delta}   (Littlewood-Richardson),
  keeping nu + delta inside [0, l).
Norm: G/N! = sum_n prod_v w_v(n_v) c_n^2,  w_v(n) = (v!)^n / n!.
Bottom-up Gram up to cut m, top-down environment from cut 2N-1 (state delta_N), contracted at m.
All arithmetic mod several 61-bit primes; CRT at the end."""
import sys, time, itertools, json
from math import factorial, comb
from functools import lru_cache
import lrcalc
from flint import nmod_mat, fmpz

PRIMES = [int(x) for x in open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'primes.txt')).read().split()]

def part_of(S):
    M = len(S)
    return tuple(x for x in (S[M - 1 - i] - (M - 1 - i) for i in range(M)) if x > 0)

@lru_cache(maxsize=1 << 20)
def set_of(nu, M):
    nu = list(nu) + [0] * (M - len(nu))
    return tuple(nu[M - 1 - k] + k for k in range(M))

@lru_cache(maxsize=None)
def lr(rho, gam, rows, cols=-1):
    """s_rho * s_gam, keeping only nu with at most `rows` rows (and, if cols >= 0, nu_1 <= cols)."""
    if cols >= 0 and ((rho and rho[0] > cols) or (gam and gam[0] > cols)): return {}
    if not rho: return {gam: 1}
    if not gam: return {rho: 1}
    return {tuple(k): v for k, v in lrcalc.mult(list(rho), list(gam), rows, cols).items()}

@lru_cache(maxsize=None)
def trans(l, S, n):
    """dict S' -> integer coefficient, for S subset [0, l+1), n particles at orbital l."""
    M = len(S); Mp = M - n
    out = {}
    if n == 0:
        if not S or S[-1] < l: out[S] = 1
        return out
    window = [i for i, x in enumerate(S) if l - M + 1 <= x <= l]
    pref = factorial(n) * (-1) ** (n * (n - 1) // 2)
    for Xi in itertools.combinations(window, n):
        X = [S[i] for i in Xi]
        Y = sorted(l - x for x in X)
        R = tuple(x for i, x in enumerate(S) if i not in Xi)
        Yset = set(Y)
        C = tuple(c for c in range(M) if c not in Yset)
        sgn = (-1) ** (sum(i + 1 for i in Xi) + sum(y + 1 for y in Y))
        for nu, c in lr(part_of(R), part_of(C), Mp, l - Mp).items():   # nu_1 <= l-Mp: nu+delta inside [0,l)
            if nu and nu[0] + Mp - 1 >= l: continue
            Sp = set_of(nu, Mp)
            out[Sp] = out.get(Sp, 0) + pref * sgn * c
    return {k: v for k, v in out.items() if v}

def weights(l, nmax, p):
    f = factorial(l) % p
    return [pow(f, n, p) * pow(factorial(n) % p, p - 2, p) % p for n in range(nmax + 1)]

def run(N, p, m=None, verbose=False):
    L = 2 * N - 1
    if m is None: m = N
    # bottom-up Gram: GL[M] = (basis list, nmod_mat)
    GL = {0: ([()], nmod_mat([[1]], p))}
    for l in range(m):                     # build cut l+1 from cut l
        w = weights(l, N, p)
        new = {}
        for M in range(0, min(l + 1, N) + 1):
            basis = list(itertools.combinations(range(l + 1), M))
            idx = None
            acc = nmod_mat(len(basis), len(basis), p)
            for n in range(0, M + 1):
                Mp = M - n
                if Mp not in GL: continue
                ob, G0 = GL[Mp]; oidx = {s: i for i, s in enumerate(ob)}
                T = nmod_mat(len(basis), len(ob), p); nz = False
                for i, S in enumerate(basis):
                    for Sp, c in trans(l, S, n).items():
                        j = oidx.get(Sp)
                        if j is not None: T[i, j] = c % p; nz = True
                if nz: acc += (T * G0 * T.transpose()) * w[n]
            new[M] = (basis, acc)
        GL = new
    # top-down environment from cut L (state delta_N) to cut m
    E = {N: ([tuple(range(N))], nmod_mat([[1]], p))}
    for l in range(L - 1, m - 1, -1):      # cut l+1 -> cut l
        w = weights(l, N, p)
        new = {}
        for M, (basis, E0) in E.items():
            for n in range(0, M + 1):
                rows = [trans(l, S, n) for S in basis]
                cols = sorted({Sp for r in rows for Sp in r})
                if not cols: continue
                cidx = {s: j for j, s in enumerate(cols)}
                T = nmod_mat(len(basis), len(cols), p)
                for i, r in enumerate(rows):
                    for Sp, c in r.items(): T[i, cidx[Sp]] = c % p
                contrib = (T.transpose() * E0 * T) * w[n]
                Mp = M - n
                if Mp in new:   # merge bases
                    ob, Eo = new[Mp]
                    allb = sorted(set(ob) | set(cols)); ai = {s: i for i, s in enumerate(allb)}
                    Z = nmod_mat(len(allb), len(allb), p)
                    for a, s in enumerate(ob):
                        for b, t in enumerate(ob): Z[ai[s], ai[t]] += Eo[a, b]
                    for a, s in enumerate(cols):
                        for b, t in enumerate(cols): Z[ai[s], ai[t]] += contrib[a, b]
                    new[Mp] = (allb, Z)
                else:
                    new[Mp] = (cols, contrib)
        E = new
        if verbose: print(f"   cut {l}: env basis sizes {{M: size}} = {{{', '.join(f'{M}: {len(b)}' for M, (b, _) in sorted(E.items()))}}}", flush=True)
    total = 0
    for M, (eb, E0) in E.items():
        if M not in GL: continue
        gb, G0 = GL[M]; gi = {s: i for i, s in enumerate(gb)}
        for a, s in enumerate(eb):
            ia = gi.get(s)
            if ia is None: continue
            for b, t in enumerate(eb):
                ib = gi.get(t)
                if ib is None: continue
                total = (total + int(E0[a, b]) * int(G0[ia, ib])) % p
    return total * (factorial(N) % p) % p

def crt(res, mods):
    x, Mprod = 0, 1
    for r, q in zip(res, mods):
        t = ((r - x) * pow(Mprod, -1, q)) % q
        x += Mprod * t; Mprod *= q
    return x, Mprod

if __name__ == '__main__':
    P = json.load(open('/home/claude/work/indep/P_polys.json'))
    Ns = list(map(int, sys.argv[1].split(',')))
    for N in Ns:
        t = time.time()
        # bound: G_N <= (2N)!/2^N * (2N-2)!^N  (Dyson sum times max weight)
        bound_bits = int(sum(__import__('math').log2(k) for k in range(1, 2 * N + 1)) + N * sum(__import__('math').log2(k) for k in range(1, 2 * N - 1))) + 4
        nprimes = bound_bits // 60 + 1
        assert nprimes <= len(PRIMES)
        res = [run(N, q) for q in PRIMES[:nprimes]]
        G, Mprod = crt(res, PRIMES[:nprimes])
        known = int(P[str(N)][0]) if str(N) in P else None
        print(f"N={N}: G = {G}\n      {'matches exact value' if known == G else ('NO REFERENCE' if known is None else 'MISMATCH, ref ' + str(known))}  [{time.time() - t:.1f}s, {nprimes} primes]", flush=True)
