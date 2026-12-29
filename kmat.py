"""Closed-form coupling matrix at cut l = N-1 (rank theorem, Prop. 10):

    K_M[S, T] = (-1)^{|sigma|} * sum_{alpha,beta} c^sigma_{alpha beta} c^{rho}_{alpha beta},
    sigma = part(S), S subset [0,N-1), |S| = M;   rho = part(T)',  T subset [0,N), |T| = N-M.

K is block-diagonal in d = |sigma| = |rho|. For each (M, d) we build sparse X[sigma, key] and Y[rho, key], where
key is an unordered pair {alpha, beta} encoded as two bitmasks, and set K_d = X diag(mult) Y^T.
mult = 2 when alpha != beta and 1 otherwise; it accounts for the ordered sum.
Only keys with alpha, beta inside sigma's box matter, because c^sigma_{alpha beta} != 0 forces alpha, beta in sigma.
"""
import itertools, os, json
from array import array

COLCHUNK = 64       # columns of Y built at a time (memory control for N >= 17)
import numpy as np, scipy.sparse as sp, lrcalc

def part_of(S):
    M = len(S)
    return tuple(x for x in (S[M - 1 - i] - (M - 1 - i) for i in range(M)) if x > 0)

def conj(p):
    return tuple(sum(1 for x in p if x > j) for j in range(p[0])) if p else ()

def mask(p, M):
    """bitmask of the set p + delta_M (partition with <= M rows)."""
    p = list(p) + [0] * (M - len(p)); m = 0
    for i in range(M): m |= 1 << (p[i] + M - 1 - i)
    return m

def _keys_vals(p, M):
    ks, vs = [], []
    for (a, b), v in lrcalc.coprod(list(p)).items():
        if len(a) > M or len(b) > M: continue
        ma, mb = mask(a, M), mask(b, M)
        if ma > mb: ma, mb = mb, ma
        ks.append((ma << 32) | mb); vs.append(v * (1 if ma == mb else 2))
    return ks, vs

def block(args):
    """K for one (N, M, d): returns (row ids, col ids, values) in the sector's S / T numbering."""
    N, M, d, rows, cols = args          # rows: [(i, sigma)], cols: [(j, rho)], all of size d
    xi, xk, xv = array('q'), array('q'), array('q')
    for r, (i, s) in enumerate(rows):
        ks, vs = _keys_vals(s, M)
        xi.extend([r] * len(ks)); xk.extend(ks); xv.extend(vs)
    if not len(xk): return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), 0
    xk = np.frombuffer(xk, dtype=np.int64); keys, xcol = np.unique(xk, return_inverse=True)
    X = sp.csr_matrix((np.frombuffer(xv, dtype=np.int64), (np.frombuffer(xi, dtype=np.int64), xcol)), shape=(len(rows), len(keys)))
    del xk, xi, xv, xcol
    # columns in chunks: memory is X plus one chunk of Y
    bnd = 0; pieces = []
    xmax = int(abs(X.data).max()); xrow = max(1, int(X.getnnz(axis=1).max()))
    for c0 in range(0, len(cols), COLCHUNK):
        chunk = cols[c0:c0 + COLCHUNK]
        yi, yk, yv = array('q'), array('q'), array('q')
        for c, (j, rho) in enumerate(chunk):
            for (a, b), v in lrcalc.coprod(list(rho)).items():
                if len(a) > M or len(b) > M: continue
                ma, mb = mask(a, M), mask(b, M)
                if ma > mb: ma, mb = mb, ma
                yi.append(c); yk.append((ma << 32) | mb); yv.append(v)
        if not len(yk): continue
        yk = np.frombuffer(yk, dtype=np.int64)
        pos = np.searchsorted(keys, yk); pos[pos == len(keys)] = 0
        keep = keys[pos] == yk
        Y = sp.csr_matrix((np.frombuffer(yv, dtype=np.int64)[keep], (np.frombuffer(yi, dtype=np.int64)[keep], pos[keep])),
                          shape=(len(chunk), len(keys)))
        del yk, yi, yv, pos, keep
        if Y.nnz == 0: continue
        b = xmax * int(abs(Y.data).max()) * xrow
        if b >= 1 << 62: raise OverflowError(f"K block N={N} M={M} d={d}: bound {b}")
        bnd = max(bnd, b)
        P = (X @ Y.T).tocoo(); P.col += c0
        pieces.append(P); del Y
    if not pieces: return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), bnd
    Kd = sp.coo_matrix((np.concatenate([q.data for q in pieces]), (np.concatenate([q.row for q in pieces]), np.concatenate([q.col for q in pieces]))),
                       shape=(len(rows), len(cols)))
    sgn = -1 if d % 2 else 1
    ri = np.array([rows[r][0] for r in Kd.row], dtype=np.int64)
    ci = np.array([cols[c][0] for c in Kd.col], dtype=np.int64)
    return ri, ci, sgn * Kd.data.astype(np.int64), bnd

def jobs(N):
    out = []
    for M in range(0, N):
        Ss = list(itertools.combinations(range(N - 1), M)); Ts = list(itertools.combinations(range(N), N - M))
        rows, cols = {}, {}
        for i, S in enumerate(Ss):
            s = part_of(S); rows.setdefault(sum(s), []).append((i, s))
        for j, T in enumerate(Ts):
            r = conj(part_of(T)); cols.setdefault(sum(r), []).append((j, r))
        for dd in sorted(rows):
            if dd in cols: out.append((N, M, dd, rows[dd], cols[dd]))
    # biggest first, for load balance
    out.sort(key=lambda a: -len(a[3]) * len(a[4]))
    return out

def build_old(N, d, pool):
    """Compute and save K_M (M = 0..N-1) as kmat_MM.npz in plan directory d. Returns max bound."""
    if os.path.exists(os.path.join(d, 'kmat_done.json')):
        return json.load(open(os.path.join(d, 'kmat_done.json')))['bound']
    J = jobs(N); acc = {M: ([], [], []) for M in range(N)}; bmax = 0
    pdir = os.path.join(d, 'kparts'); os.makedirs(pdir, exist_ok=True)      # finished blocks: a crash resumes here
    part = lambda i: os.path.join(pdir, f'job_{i:05d}.npz')
    todo = [i for i in range(len(J)) if not os.path.exists(part(i))]
    if len(todo) < len(J): print(f'  K: {len(J) - len(todo)} of {len(J)} blocks already done', flush=True)
    for i, (ri, ci, v, b) in zip(todo, pool.map(block, [J[i] for i in todo])):
        with open(part(i) + '.tmp', 'wb') as f: np.savez(f, ri=ri, ci=ci, v=v, b=np.array(str(b)))
        os.replace(part(i) + '.tmp', part(i))
    for i, (NN, M, dd, rows, cols) in enumerate(J):
        z = np.load(part(i))
        acc[M][0].append(z['ri']); acc[M][1].append(z['ci']); acc[M][2].append(z['v']); bmax = max(bmax, int(str(z['b'])))
    for M in range(N):
        nS = len(list(itertools.combinations(range(N - 1), M))) if M <= N - 1 else 0
        nT = len(list(itertools.combinations(range(N), N - M)))
        ri, ci, v = (np.concatenate(x) if x else np.zeros(0, np.int64) for x in acc[M])
        K = sp.csr_matrix((v, (ri, ci)), shape=(nS, nT))
        sp.save_npz(os.path.join(d, f'kmat_{M:02d}.npz'), K)
    kb = max((int(abs(sp.load_npz(os.path.join(d, f'kmat_{M:02d}.npz')).data).max(initial=0)) for M in range(N)), default=0)
    json.dump({'bound': bmax, 'kmax': kb}, open(os.path.join(d, 'kmat_done.json'), 'w'))
    import shutil; shutil.rmtree(pdir, ignore_errors=True)
    return bmax


# ======================================================================================================
# v6 builder: each distinct partition's coproduct is computed once per degree (not once per sector M),
# keys are canonical (sector-independent) and memoised, and X diag(mult) Y^T is formed out of memory in
# key-range buckets. Output: the same job_NNNNN.npz parts as build_old, so a partially built kparts/ resumes.
# ======================================================================================================
import time, shutil, glob as glob_

_MASK = {}
def cmask(p):
    """canonical bitmask of a partition: bits p_i + l - 1 - i (l = number of parts). Injective; < 2^N for
    partitions inside an M x (N-M) box, so a pair (min<<32)|max fits in int64 for N <= 31."""
    m = _MASK.get(p)
    if m is None:
        l = len(p); m = 0
        for i, x in enumerate(p): m |= 1 << (x + l - 1 - i)
        _MASK[p] = m
    return m


# ---------- optional C encoder (kcoprod.c), compiled on first use ----------
_CLIB = None
_K3 = None          # v6.4: kcoprod3 (one pass, C-grown buffers, optional split over the left factor)
def _k3_call(p, conj):
    """run kcoprod3; returns (n, pk, pkc, pv) with C-owned buffers (free with _k3_free)"""
    import ctypes
    P = ctypes.POINTER(ctypes.c_int64)
    a = np.array(list(p) or [0], dtype=np.int32); pk, pkc, pv = P(), P(), P()
    split = 0 if os.environ.get('KMAT_SPLIT') == '0' else 1
    n = _K3(a.ctypes.data, len(p), split, int(bool(conj)), ctypes.byref(pk), ctypes.byref(pkc), ctypes.byref(pv))
    if n == -1: _k3_free(pk, pkc, pv); raise OverflowError(f'partition {p}: mask exceeds 32 bits')
    if n < 0: _k3_free(pk, pkc, pv); raise MemoryError(f'partition {p}: out of memory in kcoprod3')
    return n, pk, pkc, pv
def _k3_free(*ptrs):
    import ctypes
    for x in ptrs:
        if x: _K3_FREE(ctypes.cast(x, ctypes.c_void_p))
def _k3_views(n, pk, pkc, pv, conj):
    z = np.zeros(0, np.int64)
    k = np.ctypeslib.as_array(pk, (n,)) if n else z
    v = np.ctypeslib.as_array(pv, (n,)) if n else z
    kc = (np.ctypeslib.as_array(pkc, (n,)) if n else z) if conj else None
    return k, v, kc

def _ccoprod():
    """ctypes handle to kcoprod() or False. Loads the liblrcalc that the lrcalc Python package uses (RTLD_GLOBAL),
    compiles kcoprod.c with gcc next to this file (or in /tmp) if needed. Set KMAT_NO_C=1 to disable."""
    global _CLIB
    if _CLIB is not None: return _CLIB
    _CLIB = False
    if os.environ.get('KMAT_NO_C'): return _CLIB
    try:
        import ctypes, ctypes.util, glob, subprocess, sys
        here = os.path.dirname(os.path.abspath(__file__))
        cands = glob.glob(os.path.join(os.path.dirname(lrcalc.__file__), 'lrcalc.libs', 'liblrcalc*.so*'))
        cands += [x for x in [ctypes.util.find_library('lrcalc')] if x]
        if not cands: return _CLIB
        ctypes.CDLL(cands[0], mode=ctypes.RTLD_GLOBAL)
        src = os.path.join(here, 'kcoprod.c')
        for out in (os.path.join(here, 'kcoprod.so'), f'/tmp/kcoprod_{os.getuid()}.so'):
            try:
                if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
                    subprocess.run(['gcc', '-O2', '-shared', '-fPIC', src, '-o', out + '.tmp'], check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    os.replace(out + '.tmp', out)
                lib = ctypes.CDLL(out); break
            except Exception:
                continue
        else:
            return _CLIB
        f = lib.kcoprod2
        f.restype = ctypes.c_int64
        f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        _CLIB = f
        global _K3, _K3_FREE
        try:
            g = lib.kcoprod3; P = ctypes.POINTER(ctypes.c_int64)
            g.restype = ctypes.c_int64
            g.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(P), ctypes.POINTER(P), ctypes.POINTER(P)]
            _K3_FREE = lib.kfree; _K3_FREE.argtypes = [ctypes.c_void_p]; _K3 = g
        except AttributeError:
            _K3 = None
        # self-test against lrcalc's own Python output; any mismatch disables the C path
        for q in [(1,), (2, 1), (3, 2, 1), (4, 4, 2, 1), (5, 3, 3, 1, 1), (6, 5, 3, 2, 2, 1), (7, 7, 5, 4, 2)]:
            k, v, kc = coprod_arrays(q, with_conj=True)
            ks, vs, kcs = [], [], []
            for (a, b), val in lrcalc.coprod(list(q)).items():
                ma, mb = cmask(a), cmask(b); ks.append((ma << 32) | mb if ma <= mb else (mb << 32) | ma); vs.append(val)
                ma, mb = cmask(conj_part(a)), cmask(conj_part(b)); kcs.append((ma << 32) | mb if ma <= mb else (mb << 32) | ma)
            o, o2 = np.argsort(k), np.argsort(ks)
            if not (np.array_equal(k[o], np.array(ks, dtype=np.int64)[o2]) and np.array_equal(v[o], np.array(vs)[o2])
                    and np.array_equal(np.sort(kc), np.sort(np.array(kcs, dtype=np.int64)))):
                _CLIB = False; _K3 = None; break
    except Exception:
        _CLIB = False; _K3 = None
    return _CLIB

def conj_part(p):
    return tuple(sum(1 for x in p if x > j) for j in range(p[0])) if p else ()

def coprod_arrays(p, with_conj=False):
    """(keys, vals[, keys of conj(p)]) of the coproduct of s_p with canonical pair keys. The conjugate's keys come
    from the same coproduct (c^{p'}_{a'b'} = c^p_{ab}); values are shared. C path if available, else Python."""
    f = _ccoprod()
    if f and _K3:
        n, pk, pkc, pv = _k3_call(p, with_conj)
        try:
            k, v, kc = _k3_views(n, pk, pkc, pv, with_conj)
            k, v = k.copy(), v.copy(); kc = kc.copy() if with_conj else None
        finally:
            _k3_free(pk, pkc, pv)
        return (k, v, kc) if with_conj else (k, v)
    if f:
        a = np.array(list(p) or [0], dtype=np.int32); cap = 1 << 12
        while True:
            k = np.empty(cap, dtype=np.int64); v = np.empty(cap, dtype=np.int64)
            kc = np.empty(cap, dtype=np.int64) if with_conj else None
            n = f(a.ctypes.data, len(p), k.ctypes.data, kc.ctypes.data if with_conj else None, v.ctypes.data, cap)
            if n == -1: raise OverflowError(f'partition {p}: mask exceeds 32 bits')
            if n >= 0: return (k[:n], v[:n], kc[:n]) if with_conj else (k[:n], v[:n])
            cap = -n
    ks, vs, kcs = [], [], []
    for (a, b), v in lrcalc.coprod(list(p)).items():
        ma, mb = cmask(a), cmask(b)
        ks.append((ma << 32) | mb if ma <= mb else (mb << 32) | ma); vs.append(v)
        if with_conj:
            ma, mb = cmask(conj_part(a)), cmask(conj_part(b))
            kcs.append((ma << 32) | mb if ma <= mb else (mb << 32) | ma)
    k, v = np.array(ks, dtype=np.int64), np.array(vs, dtype=np.int64)
    return (k, v, np.array(kcs, dtype=np.int64)) if with_conj else (k, v)

def _save_sorted(k, v, out):
    o = np.argsort(k, kind='stable'); k = k[o]; v = v[o]
    np.save(out + '_k.npy', k); np.save(out + '_v.npy', v)
    vmax = int(v.max()) if len(v) else 0
    mult = 1 + ((k >> 32) != (k & 0xFFFFFFFF)) if len(k) else np.zeros(0, np.int64)
    xsum = int((v * mult).sum()) if len(v) else 0              # row-side sum (bound for overflow check)
    smp = k[::max(1, len(k) // 64)].tolist() if len(k) else []
    return len(k), vmax, xsum, smp

_LIBC = None
def _trim():
    """return freed heap memory to the OS (glibc); lrcalc's many small allocations otherwise stay in each worker"""
    global _LIBC
    try:
        if _LIBC is None:
            import ctypes; _LIBC = ctypes.CDLL('libc.so.6')
        _LIBC.malloc_trim(0)
    except Exception: pass

def _enc_task(args):
    try: return _enc_task0(args)
    finally: _trim()

def _enc_task0(args):
    """phase A: coproduct of one partition (and, if requested, of its conjugate from the same call)
    -> sorted int64 keys and values in .npy files."""
    p, out, outc = args
    if _ccoprod() and _K3:                       # v6.4: sort straight from the C buffers (no intermediate copy)
        n, pk, pkc, pv = _k3_call(p, outc is not None)
        try:
            k, v, kc = _k3_views(n, pk, pkc, pv, outc is not None)
            st = _save_sorted(k, v, out)
            stc = _save_sorted(kc, v, outc) if outc is not None else None
        finally:
            del k, v, kc; _k3_free(pk, pkc, pv)
        return st, stc
    if outc is None:
        k, v = coprod_arrays(p); return _save_sorted(k, v, out), None
    k, v, kc = coprod_arrays(p, with_conj=True)
    return _save_sorted(k, v, out), _save_sorted(kc, v.copy(), outc)

def _rss():
    try: return int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, IndexError): return 0

def _bucket_group_task(args):
    """phase B (v6.3): sum the products of several buckets inside one worker; one dense block per group.
    v6.7.2: returns (sum, info) with the worker's real peak memory, its largest bucket and its waits for memory."""
    group, shape = args[0], args[1]
    gate = args[2] if len(args) > 2 else None
    try: return _bucket_group0(group, gate)
    finally: _trim()

def _mem_wait(need, floor, info):
    """v6.7.2: before loading a bucket, wait (with random jitter, so waiting workers don't all start together)
    until MemAvailable - need >= floor. Gives up after KMAT_MEM_WAIT_S (default 1800 s) and goes ahead."""
    import random
    t0 = time.time(); waited = False; lim = float(os.environ.get('KMAT_MEM_WAIT_S', 1800))
    while True:
        ma = _meminfo('MemAvailable')
        if ma is None or ma - need >= floor or time.time() - t0 > lim: break
        waited = True; time.sleep(random.uniform(5, 30))
    if waited: info['waits'] += 1; info['wait_s'] += time.time() - t0

def _bucket_group0(group, gate=None):
    acc = None; info = {'peak': 0, 'maxterms': 0, 'waits': 0, 'wait_s': 0.0}
    for a in group:
        if gate is not None: _mem_wait(gate[0] * (a[7] if len(a) > 7 else 0) + gate[1], gate[2], info)
        P = _bucket_task(a, info)
        info['peak'] = max(info['peak'], _rss())
        if P is None: continue
        if acc is None: acc = P
        else:
            for x, y in zip(acc, P): x += y
        del P
    info['peak'] = max(info['peak'], _rss())
    return acc, info

_KD = None
def _kdense():
    """v6.7: C kernel D += X * Yt (CSR x CSR -> dense int64), compiled from kdense.c next to this file; False if unavailable"""
    global _KD
    if _KD is not None: return _KD
    _KD = False
    if os.environ.get('KMAT_NO_C'): return _KD
    import ctypes, subprocess
    here = os.path.dirname(os.path.abspath(__file__)); src = os.path.join(here, 'kdense.c')
    if not os.path.exists(src): return _KD
    for out in (os.path.join(here, 'kdense.so'), os.path.join(os.path.expanduser('~'), f'.kdense_{os.getuid()}.so')):
        try:
            if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
                subprocess.run(['gcc', '-O3', '-shared', '-fPIC', src, '-o', out + f'.{os.getpid()}.tmp'], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.replace(out + f'.{os.getpid()}.tmp', out)
            lib = ctypes.CDLL(out); P = ctypes.c_void_p
            lib.kdense.argtypes = [ctypes.c_int64, P, P, P, P, P, P, ctypes.c_int64, P]; lib.kdense.restype = None
            lib.kdense_mask.argtypes = [ctypes.c_int64, P, P, P, P, P, P, ctypes.c_int64, P, P]; lib.kdense_mask.restype = None
            # self-test against scipy
            rng = np.random.default_rng(0)
            A = sp.random(37, 50, density=0.2, format='csr', random_state=1); A.data = rng.integers(1, 9, A.nnz).astype(np.int64)
            B = sp.random(41, 50, density=0.2, format='csr', random_state=2); B.data = rng.integers(1, 9, B.nnz).astype(np.int64)
            D = np.zeros((37, 41), np.int64); _kd_call(lib, A, B.T.tocsr(), D)
            sk = (np.arange(50) % 3 == 0); E = np.zeros((37, 41), np.int64); _kd_call(lib, A, B.tocsc(), E, sk)
            lk = np.nonzero(~sk)[0]
            if np.array_equal(D, (A @ B.T).toarray()) and np.array_equal(E, (A[:, lk] @ B[:, lk].T).toarray()): _KD = lib; break
        except Exception:
            continue
    return _KD

def _kd_call(lib, X, Yt, D, skip=None):
    """Yt: CSR of Y transposed (equivalently the CSC arrays of Y). No copies when dtypes already match."""
    a = [np.ascontiguousarray(X.indptr, dtype=np.int64), np.ascontiguousarray(X.indices, dtype=np.int32), np.ascontiguousarray(X.data, dtype=np.int64),
         np.ascontiguousarray(Yt.indptr, dtype=np.int64), np.ascontiguousarray(Yt.indices, dtype=np.int32), np.ascontiguousarray(Yt.data, dtype=np.int64)]
    if skip is None: lib.kdense(X.shape[0], *[x.ctypes.data for x in a], D.shape[1], D.ctypes.data)
    else:
        sk = np.ascontiguousarray(skip, dtype=np.uint8)         # keep a reference: the C call reads it
        lib.kdense_mask(X.shape[0], *[x.ctypes.data for x in a], D.shape[1], D.ctypes.data, sk.ctypes.data)
        del sk

def _block_product(Xs, Ys, dense_ok, rho, chunk=None):
    """X_M diag Y_M^T for one sector (v6.7.1, low-memory). Keys used by many rows and columns -> float64 BLAS
    (exact: all terms are non-negative integers and the degree's bound on entries is < 2^53); the rest -> C kernel.
    Memory: one CSC copy of X_M and of Y_M, the int64 output, one float64 accumulator and one chunk of each side."""
    R, C = Xs.shape[0], Ys.shape[0]
    chunk = chunk or int(os.environ.get('KMAT_DENSE_CHUNK', 1024))
    lib = _kdense()
    Ysc = Ys.tocsc()                                   # CSC of Y = CSR of Y^T: used by the C kernel and for dense chunks
    if dense_ok and R and C:
        rk = np.bincount(Xs.indices, minlength=Xs.shape[1]); ck = np.diff(Ysc.indptr)
        heavy = (rk / R) * (ck / C) >= rho
    else:
        heavy = np.zeros(Xs.shape[1], dtype=bool)
    hk = np.nonzero(heavy)[0]
    out = np.zeros((R, C), np.int64)
    if lib:
        _kd_call(lib, Xs, Ysc, out, heavy if len(hk) else None)
    else:
        lk = np.nonzero(~heavy)[0]
        out += ((Xs[:, lk] @ Ys[:, lk].T).toarray() if len(hk) else (Xs @ Ys.T).toarray())
    if len(hk):
        from scipy.linalg.blas import dgemm
        Xsc = Xs.tocsc(); accT = np.zeros((C, R), order='F')   # acc^T, Fortran-ordered so BLAS can update it in place
        for b in range(0, len(hk), chunk):
            cols_ = hk[b:b + chunk]; w = len(cols_)
            A = np.zeros((R, w), order='F'); B = np.zeros((C, w), order='F')
            for t, k in enumerate(cols_):
                a0, a1 = Xsc.indptr[k], Xsc.indptr[k + 1]; A[Xsc.indices[a0:a1], t] = Xsc.data[a0:a1]
                b0, b1 = Ysc.indptr[k], Ysc.indptr[k + 1]; B[Ysc.indices[b0:b1], t] = Ysc.data[b0:b1]
            # acc^T (C x R) += B A^T, accumulated in place by BLAS (no temporary result)
            accT = dgemm(1.0, B, A, beta=1.0, c=accT, trans_b=True, overwrite_c=True)   # use the result: in place when possible
            del A, B
        out += accT.T.astype(np.int64); del accT, Xsc
    return out

def _bucket_task(args, info=None):
    """phase B: X_b diag(mult) Y_b^T for one key range [k0, k1), restricted to the sectors (v6.6).
    Returns one dense int64 block per sector, in the order of `blocks` (row and column index lists)."""
    wdir, rows, cols, k0, k1, blocks, dense_ok = args[:7]    # rows / cols: lists of (local index, partition file id)
    def load(items):
        I, K, V = [], [], []
        for li, fid in items:
            k = np.load(os.path.join(wdir, f'{fid}_k.npy'), mmap_mode='r')
            a = np.searchsorted(k, k0, side='left'); b = np.searchsorted(k, k1, side='left')
            if b > a:
                K.append(np.array(k[a:b])); V.append(np.array(np.load(os.path.join(wdir, f'{fid}_v.npy'), mmap_mode='r')[a:b]))
                I.append(np.full(b - a, li, dtype=np.int64))
        if not K: return None
        return np.concatenate(I), np.concatenate(K), np.concatenate(V)
    X = load(rows); Y = load(cols)
    if info is not None:
        info['maxterms'] = max(info['maxterms'], (len(X[1]) if X else 0) + (len(Y[1]) if Y else 0)); info['peak'] = max(info['peak'], _rss())
    if X is None or Y is None: return None
    xi, xk, xv = X; yi, yk, yv = Y
    keys, xc = np.unique(xk, return_inverse=True)
    pos = np.searchsorted(keys, yk); pos[pos == len(keys)] = 0; keep = keys[pos] == yk
    if not keep.any(): return None
    xv = xv * (1 + ((xk >> 32) != (xk & 0xFFFFFFFF)))
    Xm = sp.csr_matrix((xv, (xi, xc)), shape=(len(rows), len(keys)))
    Ym = sp.csr_matrix((yv[keep], (yi[keep], pos[keep])), shape=(len(cols), len(keys)))
    del xi, xk, xv, yi, yk, yv, pos, keep, xc
    out = []
    rho = float(os.environ.get('KMAT_DENSE_RHO', 0.03))
    for rM, cM in blocks:                       # only pairs that share a sector are ever used in K
        out.append(_block_product(Xm[rM], Ym[cM], dense_ok, rho))
        if info is not None: info['peak'] = max(info['peak'], _rss())
    return out

def _meminfo0(key):
    try:
        for line in open('/proc/meminfo'):
            if line.startswith(key + ':'): return int(line.split()[1]) * 1024
    except OSError: pass
    return None

def _cgroup_room():
    """(limit, available) of this process's memory cgroup, if it is limited (Slurm, containers); else None (v6.6)"""
    for lim_f, use_f in (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
                         ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes')):
        try:
            lim = open(lim_f).read().strip()
            if lim == 'max' or int(lim) >= 1 << 60: continue
            lim = int(lim); use = int(open(use_f).read().strip())
            return lim, max(0, lim - use)
        except (OSError, ValueError):
            continue
    return None

def _meminfo(key):
    v = _meminfo0(key)
    cg = _cgroup_room()
    if cg is not None and v is not None:
        if key == 'MemAvailable': v = min(v, cg[1])
        elif key == 'MemTotal': v = min(v, cg[0])
    return v

def _kill_pool(pool):
    """stop all worker processes now, so none keeps writing after a failure (v6.3.1)"""
    for pr in list((getattr(pool, '_processes', None) or {}).values()):
        try: pr.terminate()
        except Exception: pass
    try: pool.shutdown(wait=False, cancel_futures=True)
    except Exception: pass

def build(N, d, pool, budget_terms=None, log=print):
    try:
        return _build(N, d, pool, budget_terms, log)
    except BaseException:
        _kill_pool(pool); raise

def _build(N, d, pool, budget_terms=None, log=print):
    """Compute and save K_M (M = 0..N-1) as kmat_MM.npz in plan directory d (v6 builder). Returns max bound."""
    if os.path.exists(os.path.join(d, 'kmat_done.json')):
        return json.load(open(os.path.join(d, 'kmat_done.json')))['bound']
    budget_terms = budget_terms or int(os.environ.get('KMAT_BUDGET_TERMS', 1 << 26))   # caps memory per bucket task (~3 GB)
    nw = getattr(pool, '_max_workers', 4)
    J = jobs(N)
    pdir = os.path.join(d, 'kparts'); os.makedirs(pdir, exist_ok=True)
    part = lambda i: os.path.join(pdir, f'job_{i:05d}.npz')
    todo = [i for i in range(len(J)) if not os.path.exists(part(i))]
    if len(todo) < len(J): log(f'  K: {len(J) - len(todo)} of {len(J)} blocks already done', flush=True)
    roots = [os.path.abspath(r) for r in (os.environ.get('KMAT_WORK') or os.path.join(d, 'kwork')).split(',') if r]   # v6.7.2: absolute (relative paths were joined twice)   # v6.6: several drives allowed
    for r in roots: os.makedirs(r, exist_ok=True)
    root = roots[0]
    tfile = os.path.join(pdir, 'terms.json'); afile = os.path.join(pdir, 'amem.json'); bfile = os.path.join(pdir, 'bmem.json')
    bmem = json.load(open(bfile)) if os.path.exists(bfile) else {}
    amem = json.load(open(afile)) if os.path.exists(afile) else {}
    seen = json.load(open(tfile)) if os.path.exists(tfile) else {}
    for r in roots: log(f"  K work directory: {os.path.abspath(r)} ({shutil.disk_usage(r).free / 1e12:.2f} TB free)", flush=True)
    _c = _ccoprod()
    mode = 'OFF (pure Python, slower)' if not _c else ('on, split one-pass' if _K3 and os.environ.get('KMAT_SPLIT') != '0' else ('on, one-pass' if _K3 else 'on'))
    log(f"  K builder v6.7.2 (per-sector phase B, BLAS for heavy keys, memory checked before every bucket): C coproduct encoder {mode}", flush=True)
    bydeg = {}
    for i in todo: bydeg.setdefault(J[i][2], []).append(i)
    _pp = {}
    for j in J: _pp.setdefault(j[2], set()).update(s for _, s in j[3]); _pp[j[2]].update(r for _, r in j[4])
    npart_all = {k: len(v) for k, v in _pp.items()}; del _pp
    t0 = time.time()
    # biggest degrees first
    order = sorted(bydeg, key=lambda dd: -sum(len(J[i][3]) * len(J[i][4]) for i in bydeg[dd]))
    for dd in order:
        ids = bydeg[dd]
        rows = sorted({s for i in ids for _, s in J[i][3]}); cols = sorted({r for i in ids for _, r in J[i][4]})
        rix = {s: a for a, s in enumerate(rows)}; cix = {r: a for a, r in enumerate(cols)}
        parts_ = sorted(set(rows) | set(cols))
        tdeg = time.time()
        for r in roots:
            for x in glob_.glob(os.path.join(r, f'N{N}_d{dd:03d}*')): shutil.rmtree(x, ignore_errors=True)
        wdirs = [os.path.join(r, f'N{N}_d{dd:03d}_{os.getpid()}') for r in roots]   # one folder per attempt and drive
        for w in wdirs: os.makedirs(w, exist_ok=True)
        wdir = wdirs[0]
        fid = {q: os.path.join(wdirs[a % len(wdirs)], f'p{a}') for a, q in enumerate(parts_)}     # files spread round-robin
        free = min(shutil.disk_usage(r).free for r in roots) * len(roots)
        need = int(16 * 1.35 * max(seen.values(), default=0))          # 16 bytes per term; next degree <= 1.35x the largest so far
        if need > free and not os.environ.get('KMAT_SKIP_SPACE_CHECK'):
            raise RuntimeError(f'K degree {dd}: about {need / 1e12:.2f} TB needed in {",".join(roots)}, only {free / 1e12:.2f} TB usable '
                               f'(add a drive to KMAT_WORK as a comma-separated list, or KMAT_SKIP_SPACE_CHECK=1 to try anyway)')
        # phase A
        stats = {}; pset = set(parts_); tasks = []; tq = []
        for q in parts_:                         # one lrcalc call per conjugate pair (c^{q'}_{a'b'} = c^q_{ab})
            qc = conj_part(q)
            if qc != q and qc in pset:
                if qc < q: continue
                tasks.append((q, os.path.join(wdir, fid[q]), os.path.join(wdir, fid[qc]))); tq.append((q, qc))
            else:
                tasks.append((q, os.path.join(wdir, fid[q]), None)); tq.append((q, None))
        # v6.3.3: coproducts in flight are capped by memory. A coproduct needs ~150 B per term at its peak (measured);
        # its size is predicted from the nearest finished degree (terms.json), growing 12% per degree.
        bpt = float(os.environ.get('KMAT_A_BYTES_PER_TERM', 100 if _K3 else 250)) * float(os.environ.get('KMAT_A_SAFETY', 1.3))
        # v6.4: learn from the memory actually used in recent degrees (lowest MemAvailable seen during phase A)
        recent = [x for e, x in amem.items() if abs(int(e) - dd) <= 4]       # nearby degrees only
        if recent and not os.environ.get('KMAT_A_BYTES_PER_TERM'): bpt = max(bpt, 1.25 * max(recent))
        near = [(abs(int(e) - dd), int(e)) for e in seen if abs(int(e) - dd) <= 3 and int(e) in npart_all]
        tpc = None
        if near:
            gap, e = min(near); tpc = seen[str(e)] / npart_all[e] * 1.12 ** gap
        availA = float(os.environ['KMAT_A_MEM_GB']) * 2**30 if os.environ.get('KMAT_A_MEM_GB') else 0.8 * (_meminfo('MemAvailable') or 64 * 2**30)
        nA = nw if tpc is None else max(2, min(nw, int(availA // (bpt * tpc))))
        floor_ = 0.05 * (_meminfo('MemTotal') or 0)
        from concurrent.futures import wait, FIRST_COMPLETED
        ma0 = _meminfo('MemAvailable'); mamin = ma0
        res = [None] * len(tasks); fut = {}; it = iter(range(len(tasks)))
        def submit_next():
            i = next(it, None)
            if i is None: return False
            fut[pool.submit(_enc_task, tasks[i])] = i; return True
        more = True
        while more and len(fut) < nA: more = submit_next()
        while fut:
            done, _ = wait(list(fut), return_when=FIRST_COMPLETED)
            for f in done: res[fut.pop(f)] = f.result()
            m_ = _meminfo('MemAvailable')
            if m_ is not None and mamin is not None: mamin = min(mamin, m_)
            while more and len(fut) < nA:
                ma = _meminfo('MemAvailable')
                if ma is not None and ma < floor_ and fut: break          # memory low: wait for running coproducts to finish
                more = submit_next()
        for (q, qc), (st, stc) in zip(tq, res):
            stats[q] = st
            if qc is not None: stats[qc] = stc
        tot = sum(stats[q][0] for q in parts_)
        if ma0 is not None and mamin is not None and len(tasks) >= 8 and tot:
            used = ma0 - mamin; conc = min(nA, len(tasks)); tpc_act = tot / len(parts_)
            big = conc * tpc_act * 100 >= max(4 * 2**30, 0.03 * (_meminfo('MemTotal') or 0))   # ignore small degrees (noise)
            if used > 0 and big:
                amem[str(dd)] = used / (conc * tpc_act)
                json.dump(amem, open(afile + '.tmp', 'w')); os.replace(afile + '.tmp', afile)
        ymax = max((stats[r][1] for r in cols), default=0); xs = max((stats[s][2] for s in rows), default=0)
        bnd = ymax * xs
        if bnd >= 1 << 62: raise OverflowError(f'K degree {dd}: bound {bnd}')
        # phase B: key-range buckets from the sampled keys
        nb = max(nw, -(-tot // budget_terms))
        # v6.7.2: weight each sample by the terms it stands for (and by how many sides load that partition),
        # so buckets hold about equal numbers of loaded terms; before, every partition counted the same.
        rset = set(rows); cset = set(cols)
        sk_, sw_ = [], []
        for q in parts_:
            sq = stats[q][3]
            if sq:
                sk_.extend(sq); sw_.extend([stats[q][0] * ((q in rset) + (q in cset)) / len(sq)] * len(sq))
        smp = np.array(sk_, dtype=np.int64); smw = np.array(sw_, dtype=np.float64); del sk_, sw_
        if len(smp) == 0: edges = [0, 1 << 62]; bterms = [float(tot)]
        else:
            o = np.argsort(smp, kind='stable'); smp = smp[o]; smw = smw[o]; cw = np.cumsum(smw)
            qi = np.searchsorted(cw, cw[-1] * np.arange(1, nb) / nb)
            qs = np.unique(smp[np.minimum(qi, len(smp) - 1)])
            edges = [-(1 << 62)] + [int(x) for x in qs if x > smp[0]] + [1 << 62]
            c0 = np.concatenate([[0.0], cw]); bterms = np.diff(c0[np.searchsorted(smp, edges, side='left')]).tolist()   # loaded terms per bucket (estimate)
            del o, cw
        del smw
        R = [(rix[s], fid[s]) for s in rows]; C = [(cix[r], fid[r]) for r in cols]
        # v6.6: per-sector blocks instead of the full rows x cols union (only ~1/4 of union pairs share a sector)
        blocks = [(np.array([rix[s] for _, s in J[i][3]], dtype=np.int64), np.array([cix[r] for _, r in J[i][4]], dtype=np.int64)) for i in ids]
        G2 = [np.zeros((len(b[0]), len(b[1])), dtype=np.int64) for b in blocks]
        # v6.3: buckets are dealt round-robin into groups; each group is summed inside one worker, so at most
        # one dense (rows x cols) accumulator per running group, and nothing waits in the parent.
        # KMAT_PB_GB bounds 2 dense blocks (accumulator + current product) per running group.
        # v6.3.1: memory per running group, measured: ~70 B per loaded term (80 used) plus the dense accumulator,
        # the sparse product and its dense copy (~3.5 dense); the parent holds G2 and arriving results (~1 dense each).
        dense = 8 * sum(len(b[0]) * len(b[1]) for b in blocks); mblk = 8 * max(len(b[0]) * len(b[1]) for b in blocks)
        tpb_mean = sum(bterms) / max(1, len(bterms)); tpb_max = max(bterms) if bterms else 0.0
        tpb = tot / max(1, len(edges) - 1) * (tpb_max / tpb_mean if tpb_mean else 1.0)   # v6.7.2: sized for the largest bucket, not the mean
        per = 2.5 * dense + 3.5 * mblk + 80 * tpb + 8 * 1024 * (len(rows) + len(cols))   # v6.7: + float accumulator, key chunks
        nearb = [x for e, x in bmem.items() if abs(int(e) - dd) <= 4]
        if nearb: per *= max(1.0, 1.2 * max(nearb))                    # v6.7.1: learned from nearby degrees (v6.7.2: real worker peaks)
        budget = float(os.environ['KMAT_PB_GB']) * 2**30 if os.environ.get('KMAT_PB_GB') else 0.75 * (_meminfo('MemAvailable') or 64 * 2**30)
        ng = max(1, min(nw, len(edges) - 1, int((budget - dense) // per)))
        dense_ok = 2 * bnd < (1 << 53) and os.environ.get('KMAT_DENSE', '1') != '0'  # entries <= 2*bnd (multiplicity 2); float64 exact below 2^53
        args_b = [(wdir, R, C, edges[b], edges[b + 1], blocks, dense_ok, bterms[b] if b < len(bterms) else tpb_mean) for b in range(len(edges) - 1)]
        perm = np.random.RandomState(dd).permutation(len(args_b)); args_b = [args_b[b] for b in perm]
        mtot = _meminfo('MemTotal') or 0; floor_b = 0.08 * mtot          # v6.7.2: 8% of RAM (40 GB at 500 GB); no fixed minimum, so small machines don't stall
        gate = (float(os.environ.get('KMAT_B_BYTES_PER_TERM', 80)) * max(1.0, max(bmem.get(str(e), 1.0) for e in range(dd - 4, dd + 5))), 3.5 * mblk, floor_b)
        groups = [(args_b[g::ng], (len(rows), len(cols)), gate) for g in range(ng)]
        tA = time.time() - tdeg
        # v6.7.1: start groups gradually when the plan is close to the budget, measure what they really use,
        # and start another only while MemAvailable stays above a floor. A low estimate can no longer cause a crash.
        from concurrent.futures import wait, FIRST_COMPLETED
        ma0b = _meminfo('MemAvailable'); per_est = per; mamin_b = ma0b; maxrun = 0
        tight = ma0b is not None and ng * per > 0.5 * (ma0b - floor_b)
        ramp = float(os.environ.get('KMAT_PB_RAMP_S', 15)) if tight else 0.0
        pending = list(groups); fut = set(); binfo = {'peak': 0, 'maxterms': 0, 'waits': 0, 'wait_s': 0.0}
        def collect(done):
            for f in done:
                fut.discard(f); P, inf = f.result()
                binfo['peak'] = max(binfo['peak'], inf['peak']); binfo['maxterms'] = max(binfo['maxterms'], inf['maxterms'])
                binfo['waits'] += inf['waits']; binfo['wait_s'] += inf['wait_s']
                if P is not None:
                    for x, y in zip(G2, P): x += y
                del P
        while pending or fut:
            while pending:
                ma = _meminfo('MemAvailable')
                if fut and ma is not None and ma - per_est < floor_b: break
                fut.add(pool.submit(_bucket_group_task, pending.pop(0))); maxrun = max(maxrun, len(fut))
                if ramp and pending:
                    d_, _ = wait(fut, timeout=ramp, return_when=FIRST_COMPLETED); collect(d_)
                    ma = _meminfo('MemAvailable')
                    if ma is not None and fut: per_est = max(per_est, 1.3 * (ma0b - ma) / len(fut))
            if fut:
                d_, _ = wait(fut, timeout=10, return_when=FIRST_COMPLETED); collect(d_)
                ma = _meminfo('MemAvailable')
                if ma is not None and mamin_b is not None: mamin_b = min(mamin_b, ma)
        if binfo['peak'] and maxrun and tot and maxrun * per > 4 * 2**30:
            bmem[str(dd)] = binfo['peak'] / per                             # v6.7.2: largest real worker peak / modelled bytes per group
            json.dump(bmem, open(bfile + '.tmp', 'w')); os.replace(bfile + '.tmp', bfile)
        tB = time.time() - tdeg - tA
        # phase C: write the old-format parts
        sgn = -1 if dd % 2 else 1
        for bi, i in enumerate(ids):
            _, M, _, jr, jc = J[i]
            ri_s = np.array([a for a, _ in jr], dtype=np.int64); ci_s = np.array([a for a, _ in jc], dtype=np.int64)
            sub = G2[bi]
            nzr, nzc = np.nonzero(sub)
            with open(part(i) + '.tmp', 'wb') as f:
                np.savez(f, ri=ri_s[nzr], ci=ci_s[nzc], v=sgn * sub[nzr, nzc], b=np.array(str(bnd)))
            os.replace(part(i) + '.tmp', part(i))
        for w in wdirs: shutil.rmtree(w, ignore_errors=True)
        seen[str(dd)] = tot; json.dump(seen, open(tfile + '.tmp', 'w')); os.replace(tfile + '.tmp', tfile)
        tpc_s = '' if tpc is None else ' (~%.0fM terms each)' % (tpc / 1e6)
        bm_s = ', at most %d at once' % maxrun
        if binfo['peak']: bm_s += ', worker peak %.1f GB vs %.1f GB est.' % (binfo['peak'] / 2**30, per / 2**30)
        if tpb_mean: bm_s += ', largest bucket %.2fx mean' % (binfo['maxterms'] / max(1.0, tpb_mean))
        if binfo['waits']: bm_s += ', %d waits for memory (%.0f s)' % (binfo['waits'], binfo['wait_s'])
        amem_s = (', measured %.0f B/term' % amem[str(dd)]) if str(dd) in amem else ''
        log(f'  K degree {dd}: {len(ids)} blocks, {len(rows)} x {len(cols)}, {len(parts_)} coproducts, '
            f'{tot:,} terms, {len(edges) - 1} buckets in {ng} groups ({ng * per / 2**30:.0f} GB est.{bm_s}); A with {nA} at once{tpc_s}{amem_s}; A {tA:.0f}s B {tB:.0f}s C {time.time() - tdeg - tA - tB:.0f}s [{time.time() - t0:.0f}s]', flush=True)
    # assemble exactly as before
    acc = {M: ([], [], []) for M in range(N)}; bmax = 0
    for i, (NN, M, dd, rows, cols) in enumerate(J):
        z = np.load(part(i))
        acc[M][0].append(z['ri']); acc[M][1].append(z['ci']); acc[M][2].append(z['v']); bmax = max(bmax, int(str(z['b'])))
    for M in range(N):
        nS = comb_(N - 1, M); nT = comb_(N, N - M)
        ri, ci, v = (np.concatenate(x) if x else np.zeros(0, np.int64) for x in acc[M])
        K = sp.csr_matrix((v, (ri, ci)), shape=(nS, nT))
        sp.save_npz(os.path.join(d, f'kmat_{M:02d}.npz'), K)
    kb = max((int(abs(sp.load_npz(os.path.join(d, f'kmat_{M:02d}.npz')).data).max(initial=0)) for M in range(N)), default=0)
    json.dump({'bound': bmax, 'kmax': kb}, open(os.path.join(d, 'kmat_done.json'), 'w'))
    shutil.rmtree(pdir, ignore_errors=True); shutil.rmtree(os.path.join(d, 'kwork'), ignore_errors=True)
    for r in roots:
        for x in glob_.glob(os.path.join(r, f'N{N}_d*')): shutil.rmtree(x, ignore_errors=True)
    return bmax

def comb_(n, k):
    from math import comb
    return comb(n, k) if 0 <= k <= n else 0
