"""Exact Gamma=4 partition function G_N = int |Delta|^4 prod e^{-|z_i|^2} d^2z_i / pi^N  (sparse, disk-streamed).

Usage (Linux/WSL; pip install python-flint lrcalc numpy scipy):
    python3 mps_big2.py N --workers W [--extra 2] [--outdir results] [--classic]

Default method ("mirror", December 2026):
  Phase 1 builds the left transfer matrices (cuts 0..N) in parallel, and the closed-form coupling matrix
    K[S,T] = (-1)^|sigma| <s_sigma, s_tau'>_(2)  at cut N-1  (rank theorem, Prop. 10; kmat.py).
  Phase 2, per prime:
    - Gram of the left basis up to cut N-1;
    - Gram of the mirrored basis (same transfer matrices, orbital v weighted as orbital 2N-2-v) up to cut N;
    - G/N! = sum_M sum((K GR K^T) * GL).
  Every matrix has the size of the true Schmidt rank, so memory is about 20-70x lower than --classic.
--classic: the earlier top-down right environment (kept for cross-checks; needs far more memory).
Residues go to results/N<N>/primes_mirror/ (or primes/ for --classic) as they finish.
Both phases resume where they stopped: rerun the identical command.
Checks at the end: CRT stable without the last --extra primes; Gamma=2 factor N! prod k^(N-k) divides G.
Result: results/G_N<N>.json
"""
import os, sys, time, json, math, argparse, itertools, re
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):   # v6.7: BLAS is used inside many workers
    os.environ.setdefault(_v, '1')
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import factorial, comb
from array import array
import numpy as np
import scipy.sparse as sp

# ---------- primes ----------
def is_prime(n):
    if n < 2: return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0: return n == q
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else: return False
    return True

def primes_below(start, k):
    out, q = [], start
    while len(out) < k:
        if is_prime(q): out.append(q)
        q -= 1
    return out

# ---------- plan (phase 1) ----------
def _trans_rows(args):
    from exact_mps import trans, lr
    l, rows, n = args
    out = [trans(l, S, n) for S in rows]
    trans.cache_clear(); lr.cache_clear()
    return out

def _save_step(path, mats, meta):
    arrs = {}
    for k, T in enumerate(mats):
        arrs[f'd{k}'] = T.data; arrs[f'i{k}'] = T.indices; arrs[f'p{k}'] = T.indptr
    np.savez(path + '.tmp.npz', **arrs)
    json.dump(meta, open(path + '.tmp.json', 'w'))
    os.replace(path + '.tmp.npz', path + '.npz'); os.replace(path + '.tmp.json', path + '.json')

def _load_step(path):
    meta = json.load(open(path + '.json')); z = np.load(path + '.npz')
    mats = []
    for k, m in enumerate(meta['mats']):
        mats.append(sp.csr_matrix((z[f'd{k}'], z[f'i{k}'], z[f'p{k}']), shape=tuple(m['shape'])))
    return meta, mats

def _bound(T):
    if T.nnz == 0: return 0
    return int(abs(T.data).max()) * max(int(T.getnnz(axis=0).max()), int(T.getnnz(axis=1).max()))

def _left_step(args):
    N, l, d = args
    from exact_mps import trans, lr
    path = os.path.join(d, f'left_{l:03d}')
    if os.path.exists(path + '.json'): return l
    mats, meta = [], {'mats': [], 'sizes': {}}
    for M in range(0, min(l + 1, N) + 1):
        basis = list(itertools.combinations(range(l + 1), M))
        meta['sizes'][str(M)] = len(basis)
        for n in range(0, M + 1):
            Mp = M - n
            if Mp > l: continue
            ob = list(itertools.combinations(range(l), Mp)); oi = {s: j for j, s in enumerate(ob)}
            f = factorial(n); I, J, C = [], [], []
            for i, S in enumerate(basis):
                for Sp, c in trans(l, S, n).items():
                    j = oi.get(Sp)
                    if j is not None: I.append(i); J.append(j); C.append(c // f)
            if I:
                T = sp.csr_matrix((np.array(C, dtype=np.int64), (np.array(I), np.array(J))), shape=(len(basis), len(ob)))
                mats.append(T); meta['mats'].append({'M': M, 'n': n, 'shape': [len(basis), len(ob)], 'bound': _bound(T)})
        trans.cache_clear(); lr.cache_clear()
    _save_step(path, mats, meta)
    return l

_OI = {}
def _trans_rows_arr(args):
    """Worker: transfer-matrix rows as compact arrays (local row, column, value). The column lookup and the
    division by n! happen here, in parallel, instead of in the main process."""
    from exact_mps import trans, lr
    l, rows, n, Mp, f = args
    key = (l, Mp)
    if key not in _OI:
        _OI.clear(); _OI[key] = {s: j for j, s in enumerate(itertools.combinations(range(l), Mp))}
    oi = _OI[key]
    I, J, C = array('i'), array('i'), array('q')
    for r, S in enumerate(rows):
        for Sp, c in trans(l, S, n).items():
            j = oi.get(Sp)
            if j is not None: I.append(r); J.append(j); C.append(c // f)
    trans.cache_clear(); lr.cache_clear()
    return (np.frombuffer(I, dtype=np.int32).copy(), np.frombuffer(J, dtype=np.int32).copy(),
            np.frombuffer(C, dtype=np.int64).copy())

def _left_step_par(N, l, d, pool, workers):
    """One cut. Rows are split across all workers; at most 2*workers results are held at a time; each (M,n)
    matrix is written into the step file as soon as it is complete (the file is a standard .npz)."""
    import zipfile
    path = os.path.join(d, f'left_{l:03d}')
    if os.path.exists(path + '.json'): return False
    meta = {'mats': [], 'sizes': {}}
    zf = zipfile.ZipFile(path + '.tmp.npz', 'w', zipfile.ZIP_STORED, allowZip64=True)
    k = 0
    for M in range(0, min(l + 1, N) + 1):
        basis = list(itertools.combinations(range(l + 1), M))
        meta['sizes'][str(M)] = len(basis)
        for n in range(0, M + 1):
            Mp = M - n
            if Mp > l: continue
            nob = comb(l, Mp)
            f = factorial(n)
            chunk = max(1, len(basis) // (4 * workers))
            starts = list(range(0, len(basis), chunk))
            Is, Js, Cs = [], [], []
            for g in range(0, len(starts), 2 * workers):        # bounded number of results in flight
                grp = starts[g:g + 2 * workers]
                futs = [pool.submit(_trans_rows_arr, (l, basis[a:a + chunk], n, Mp, f)) for a in grp]
                for a, fu in zip(grp, futs):
                    I, J, C = fu.result()
                    if len(I): Is.append(I.astype(np.int64) + a); Js.append(J); Cs.append(C)
                del futs
            if Is:
                I = np.concatenate(Is); J = np.concatenate(Js); C = np.concatenate(Cs); del Is, Js, Cs
                T = sp.csr_matrix((C, (I, J)), shape=(len(basis), nob)); del I, J, C
                T.sum_duplicates()
                meta['mats'].append({'M': M, 'n': n, 'shape': [len(basis), nob], 'bound': _bound(T)})
                for name, arr in (('d', T.data), ('i', T.indices), ('p', T.indptr)):
                    with zf.open(f'{name}{k}.npy', 'w', force_zip64=True) as fh:
                        np.lib.format.write_array(fh, np.ascontiguousarray(arr), allow_pickle=False)
                k += 1; del T
    zf.close()
    json.dump(meta, open(path + '.tmp.json', 'w'))
    os.replace(path + '.tmp.npz', path + '.npz'); os.replace(path + '.tmp.json', path + '.json')
    return True

def build_plan(N, d, workers, mirror=True, kworkers=None):
    os.makedirs(d, exist_ok=True)
    L = 2 * N - 1
    t = time.time()
    ctx = mp.get_context('fork')
    # ProcessPoolExecutor (not Pool): if a worker is killed (e.g. out of memory) the run stops with an
    # error instead of hanging; finished steps are on disk, so rerunning the same command resumes.
    # Left steps one cut at a time, each split into row chunks across all workers. (Parallelising over
    # cuts left one worker busy for most of the time: the cost doubles with each cut.)
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for l in range(N):
            if _left_step_par(N, l, d, pool, workers):
                print(f"  left step {l} done [{time.time() - t:.0f}s]", flush=True)
    print(f"  left steps done [{time.time() - t:.0f}s]", flush=True)
    if mirror:
        import kmat
        with ProcessPoolExecutor(kworkers or workers, mp_context=ctx) as pool:
            kb = kmat.build(N, d, pool)
        info = json.load(open(os.path.join(d, 'kmat_done.json')))
        print(f"  coupling matrix K done [{time.time() - t:.0f}s], max |K| {info['kmax']}", flush=True)
        bound = 0
        for l in range(N):
            for m in json.load(open(os.path.join(d, f'left_{l:03d}.json')))['mats']: bound = max(bound, m['bound'])
        json.dump({'bound': bound, 'done': True}, open(os.path.join(d, 'plan_mirror_done.json'), 'w'))
        print(f"  plan complete [{time.time() - t:.0f}s], product bound {bound}", flush=True)
        return
    # right steps: sequential in l, parallel over basis rows
    bpath = os.path.join(d, 'right_bases.json')
    state = json.load(open(bpath)) if os.path.exists(bpath) else {'next_l': L - 1, 'eb': {str(N): [list(range(N))]}}
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        while state['next_l'] >= N:
            l = state['next_l']
            eb = {int(M): [tuple(s) for s in b] for M, b in state['eb'].items()}
            jobs, keys = [], []
            for M, basis in eb.items():
                for n in range(0, M + 1):
                    chunk = max(1, len(basis) // (4 * workers))
                    for a in range(0, len(basis), chunk):
                        jobs.append((l, basis[a:a + chunk], n)); keys.append((M, n, a))
            res = {}
            for k, r in zip(keys, pool.map(_trans_rows, jobs)):
                res[k] = r
            colsets = {}
            for (M, n, a), rows in res.items():
                for dct in rows: colsets.setdefault(M - n, set()).update(dct.keys())
            newb = {Mp: sorted(cs) for Mp, cs in colsets.items() if cs}
            mats, meta = [], {'mats': [], 'sizes': {str(Mp): len(b) for Mp, b in newb.items()}}
            for Mp, cols in newb.items():
                ci = {s: j for j, s in enumerate(cols)}
                for M, basis in eb.items():
                    n = M - Mp
                    if n < 0: continue
                    f = factorial(n); I, J, C = [], [], []
                    chunk = max(1, len(basis) // (4 * workers))
                    for a in range(0, len(basis), chunk):
                        for di, dct in enumerate(res[(M, n, a)]):
                            for Sp, c in dct.items():
                                I.append(a + di); J.append(ci[Sp]); C.append(c // f)
                    if I:
                        T = sp.csr_matrix((np.array(C, dtype=np.int64), (np.array(I), np.array(J))), shape=(len(basis), len(cols)))
                        mats.append(T); meta['mats'].append({'Mp': Mp, 'M': M, 'n': n, 'shape': [len(basis), len(cols)], 'bound': _bound(T)})
            _save_step(os.path.join(d, f'right_{l:03d}'), mats, meta)
            state = {'next_l': l - 1, 'eb': {str(Mp): [list(s) for s in b] for Mp, b in newb.items()}}
            json.dump(state, open(bpath + '.tmp', 'w')); os.replace(bpath + '.tmp', bpath)
            print(f"  right step {l} done, basis {sum(len(b) for b in newb.values())} [{time.time() - t:.0f}s]", flush=True)
    # final positions
    eb = {int(M): [tuple(s) for s in b] for M, b in state['eb'].items()}
    final = {}
    for M, b in eb.items():
        if M > N: continue
        gi = {s: i for i, s in enumerate(itertools.combinations(range(N), M))}
        final[str(M)] = [gi.get(s, -1) for s in b]
    json.dump(final, open(os.path.join(d, 'final.json'), 'w'))
    bound = 0
    for f in os.listdir(d):
        if f.endswith('.json') and (f.startswith('left_') or f.startswith('right_')) and f[-8:-5].isdigit():
            for m in json.load(open(os.path.join(d, f)))['mats']: bound = max(bound, m['bound'])
    json.dump({'bound': bound, 'done': True}, open(os.path.join(d, 'plan_done.json'), 'w'))
    print(f"  plan complete [{time.time() - t:.0f}s], product bound {bound}", flush=True)

# ---------- one prime (phase 2) ----------
def _sweep(N, p, d, upto, mirrored):
    """Bottom-up Gram of the basis L_S up to cut `upto`. Mirrored: orbital v carries the weight of orbital 2N-2-v."""
    G = {0: np.ones((1, 1), dtype=np.int64)}
    for l in range(upto):
        meta, mats = _load_step(os.path.join(d, f'left_{l:03d}'))
        new = {int(M): np.zeros((s, s), dtype=np.int64) for M, s in meta['sizes'].items()}
        v = 2 * N - 2 - l if mirrored else l
        for m, T in zip(meta['mats'], mats):
            M, n = m['M'], m['n']
            if M - n not in G: continue
            wt = (factorial(v) ** n * factorial(n)) % p
            A = (T @ G[M - n]) % p
            B = (T @ A.T) % p
            new[M] = (new[M] + B * wt) % p
            del A, B
        G = new
    return G

def _spmm_mod(K, D, p):
    """(K @ D) mod p for sparse integer K and dense D with entries in [0,p): K is split into 16-bit digits so that
    every int64 partial sum stays exact."""
    Km = K.copy(); Km.data = Km.data % p
    lo = Km.copy(); lo.data = lo.data & 0xFFFF
    hi = Km.copy(); hi.data = hi.data >> 16
    if max(int(K.getnnz(axis=1).max(initial=0)), 1) >= 1 << 15:
        raise OverflowError('row of K too long for the 16-bit split')
    r = (lo @ D) % p
    r = (r + ((hi @ D) % p) * (1 << 16)) % p
    return r

# ---------- low-memory mirrored run (v4) ----------
def _iter_mats(path):
    """Yield (meta entry, CSR matrix) one at a time, so only one transfer matrix is in memory."""
    meta = json.load(open(path + '.json')); z = np.load(path + '.npz')
    for k, m in enumerate(meta['mats']):
        yield m, sp.csr_matrix((z[f'd{k}'], z[f'i{k}'], z[f'p{k}']), shape=tuple(m['shape']))

class _Store:
    """Sector Gram matrices (int64, symmetric). In RAM by default; with a directory, as memory-mapped .npy files."""
    def __init__(self, root=None):
        self.root = root; self.gen = 0
        if root: os.makedirs(root, exist_ok=True)
    def zeros(self, tag, M, n):
        if not self.root: return np.zeros((n, n), dtype=np.int64)
        return np.lib.format.open_memmap(os.path.join(self.root, f'{tag}_{M}.npy'), mode='w+', dtype=np.int64, shape=(n, n))
    def release(self, tag, G):
        for M in list(G): del G[M]
        if self.root:
            for f in os.listdir(self.root):
                if f.startswith(tag + '_'): os.remove(os.path.join(self.root, f))

_BLOCK = 1 << 25          # entries per dense block (256 MB of int64)

def _nblocks_rb(nrows, width, pool):
    rb = max(64, _BLOCK // max(width, 1))
    if pool is not None:                        # enough blocks to keep every thread busy
        rb = max(16, min(rb, -(-nrows // (2 * pool._max_workers))))
    return rb

def _sym_update(acc, T, G, w, p, pool=None):
    """acc += w * T G T^T (mod p), for symmetric G, in row blocks: never forms T G or T G T^T in full.
    Row blocks write disjoint rows of acc, so they run in parallel threads (SciPy/NumPy release the GIL)."""
    n_new, m = T.shape
    rb = _nblocks_rb(n_new, max(m, n_new), pool)
    def blk(r0):
        r1 = min(n_new, r0 + rb)
        A = (T[r0:r1] @ G) % p                      # (rb x m)  = rows r0:r1 of T G
        B = (T @ np.ascontiguousarray(A.T)) % p     # (n_new x rb) = columns r0:r1 of T G T^T
        acc[r0:r1] = (acc[r0:r1] + (B.T * w) % p) % p
    starts = range(0, n_new, rb)
    if pool is None:
        for r0 in starts: blk(r0)
    else:
        for _ in pool.map(blk, starts): pass

def _atomic_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def _sweep_lm(N, p, d, upto, mirrored, store, tag, pool=None, log=None):
    """Bottom-up Gram sweep. With a scratch store, every completed cut is checkpointed: the sector files of cut k
    plus the marker {tag}_done.json = {"cut": k}. A restarted prime resumes from the last completed cut."""
    G = {0: np.ones((1, 1), dtype=np.int64)}; prev_tag = None; l0 = 0
    if store.root:
        mk = os.path.join(store.root, f'{tag}_done.json')
        if os.path.exists(mk):
            k = json.load(open(mk))['cut']
            if k > 0:
                sizes = json.load(open(os.path.join(d, f'left_{k - 1:03d}.json')))['sizes']
                G = {int(M): np.load(os.path.join(store.root, f'{tag}{k}_{M}.npy'), mmap_mode='r') for M in sizes}
                prev_tag = f'{tag}{k}'; l0 = k
                for f in os.listdir(store.root):            # leftovers of an interrupted cut
                    if f.startswith(f'{tag}{k + 1}_'): os.remove(os.path.join(store.root, f))
    for l in range(l0, upto):
        t0 = time.time()
        path = os.path.join(d, f'left_{l:03d}')
        sizes = json.load(open(path + '.json'))['sizes']
        v = 2 * N - 2 - l if mirrored else l
        cur_tag = f'{tag}{l + 1}'
        new = {}
        for m, T in _iter_mats(path):
            M, n = m['M'], m['n']
            if M - n not in G: continue
            if M not in new: new[M] = store.zeros(cur_tag, M, int(sizes[str(M)]))
            _sym_update(new[M], T, G[M - n], (factorial(v) ** n * factorial(n)) % p, p, pool)
        for M, sz in sizes.items():
            if int(M) not in new: new[int(M)] = store.zeros(cur_tag, int(M), int(sz))
        if store.root:
            for a in new.values():
                if isinstance(a, np.memmap): a.flush()
            _atomic_json(os.path.join(store.root, f'{tag}_done.json'), {'cut': l + 1})
        if prev_tag: store.release(prev_tag, G)
        G, prev_tag = new, cur_tag
        if log: log(f'{tag} cut {l + 1}/{upto} {time.time() - t0:.0f}s')
    return G

def _split_mod(S, p):
    """sparse S (entries reduced mod p) as 16-bit digits (lo, hi) so that products with dense < 2^31 stay exact."""
    S = S.copy(); S.data = S.data % p
    lo = S.copy(); lo.data = lo.data & 0xFFFF
    hi = S.copy(); hi.data = hi.data >> 16
    if max(int(S.getnnz(axis=1).max(initial=0)), 1) >= 1 << 15: raise OverflowError('row too long for 16-bit split')
    return lo, hi

def _mul_split(lohi, D, p):
    lo, hi = lohi
    return ((lo @ D) % p + ((hi @ D) % p) * (1 << 16)) % p

def scratch_root(scratch, N, p, idx):
    """Per-prime scratch directory. Several comma-separated directories (e.g. one per NVMe drive) are used
    round-robin by the prime's index in the (fixed) prime list, so a restart finds its checkpoint again.
    Keep the same --scratch list when restarting."""
    if not scratch: return None
    dirs = [x for x in scratch.split(',') if x]
    return os.path.join(dirs[idx % len(dirs)], f'N{N}', str(p))

def thread_speedup(k):
    """Quick test that sparse products run in parallel threads with this NumPy/SciPy."""
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(0)
    T = sp.random(3000, 3000, density=0.02, format='csr', random_state=1); T.data = np.round(T.data * 100); T = T.astype(np.int64)
    G = rng.integers(0, 2**31, size=(3000, 800), dtype=np.int64)
    job = lambda _: (T @ G) % 2147483629
    t = time.time(); [job(i) for i in range(2 * k)]; t1 = time.time() - t
    with ThreadPoolExecutor(k) as ex:
        t = time.time(); list(ex.map(job, range(2 * k))); t2 = time.time() - t
    return t1 / t2

def run_prime_mirror_lm(args):
    """G/N! = sum_M sum_n w_n sum( (Q GR' Q^T) * GL[M] ),  Q = K_M T_n: the last mirrored step is folded into the
    contraction, so no Gram matrix at cut N (size C(N, N/2)) is ever formed.
    With --scratch: checkpointed after every cut of both sweeps and after every contraction term (resumable).
    With --threads > 1: row blocks run in a thread pool inside this prime."""
    from concurrent.futures import ThreadPoolExecutor
    N, p, d, scratch, threads, idx = args
    t = time.time()
    root = scratch_root(scratch, N, p, idx)
    store = _Store(root)
    if root and os.path.exists(os.path.join(root, 'result.json')):
        r = json.load(open(os.path.join(root, 'result.json')))
        return p, r['residue'], r['seconds']
    def log(msg):
        if root:
            with open(os.path.join(root, 'progress.log'), 'a') as f: f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')
    pool = ThreadPoolExecutor(threads) if threads > 1 else None
    try:
        prev = 0.0
        if root and os.path.exists(os.path.join(root, 'elapsed.json')): prev = json.load(open(os.path.join(root, 'elapsed.json')))['s']
        GL = _sweep_lm(N, p, d, N - 1, False, store, 'L', pool, log)    # left basis, cut N-1
        GR = _sweep_lm(N, p, d, N - 1, True, store, 'R', pool, log)     # mirrored basis, cut N-1
        w0 = factorial(N - 1)                                           # mirrored orbital N-1 is real orbital N-1
        tot, i0 = 0, 0
        cpath = os.path.join(root, 'contract.json') if root else None
        if cpath and os.path.exists(cpath):
            c = json.load(open(cpath)); tot, i0 = c['tot'], c['next']
        Kc = {}
        for idx, (m, T) in enumerate(_iter_mats(os.path.join(d, f'left_{N - 1:03d}'))):
            if idx < i0: continue
            k, n = m['M'], m['n']                                       # cut N sector k = N-M  ->  cut N-1 sector k-n
            M = N - k
            if not (M < 0 or M > N - 1 or (k - n) not in GR or M not in GL):
                if M not in Kc: Kc = {M: sp.load_npz(os.path.join(d, f'kmat_{M:02d}.npz')).tocsr()}
                K = Kc[M]
                if K.nnz:
                    lo, hi = _split_mod(K, p)                           # Q = K @ T mod p, exact
                    Qm = (lo @ T).tocsr(); Qm.data = Qm.data % p
                    Qh = (hi @ T).tocsr(); Qh.data = (Qh.data % p) * (1 << 16) % p
                    Q = (Qm + Qh).tocsr(); Q.data %= p; Q.eliminate_zeros()
                    if Q.nnz:
                        Qs = _split_mod(Q, p)
                        Gp = GR[k - n]; GLM = GL[M]
                        wt = (w0 ** n * factorial(n)) % p
                        nS, mprime = Q.shape
                        rb = _nblocks_rb(nS, max(mprime, nS), pool)
                        def blk(r0):
                            r1 = min(nS, r0 + rb)
                            A = _mul_split((Qs[0][r0:r1], Qs[1][r0:r1]), Gp, p)        # rows r0:r1 of Q GR'
                            C = _mul_split(Qs, np.ascontiguousarray(A.T), p)           # columns r0:r1 of Q GR' Q^T
                            return int(((C.T * GLM[r0:r1]) % p).sum(dtype=object)) % p
                        parts = list(pool.map(blk, range(0, nS, rb))) if pool else [blk(r0) for r0 in range(0, nS, rb)]
                        tot = (tot + wt * (sum(parts) % p)) % p
            if cpath: _atomic_json(cpath, {'tot': tot, 'next': idx + 1})
        log('contraction done')
        res = tot * (factorial(N) % p) % p
        secs = prev + time.time() - t
        if root: _atomic_json(os.path.join(root, 'result.json'), {'residue': res, 'seconds': secs})
        GL.clear(); GR.clear(); Kc.clear()
        return p, res, secs
    except BaseException:
        if root: _atomic_json(os.path.join(root, 'elapsed.json'), {'s': prev + time.time() - t})
        raise
    finally:
        if pool: pool.shutdown()

# ---------- degree-blocked run (v5) ----------
# Every basis polynomial L_S is homogeneous of degree |delta_M| + sum(S), and the orbital weights are diagonal in
# monomials, so <L_S, L_S'> = 0 unless sum(S) = sum(S'): each Gram sector is block-diagonal by key = sum(S).
# Transfer matrices and K respect this grading, so every product below is done block by block.
_KEYS = {}

def _keys(l, M):
    """(order, blocks, bid, loc, bkeys) for the bases combinations(range(l), M) in lexicographic order:
    order sorts them by key = sum(S); blocks maps key -> (start, stop) in the sorted order; bid[i] / loc[i] give the
    block number (index into bkeys) and the position inside its block of basis element i."""
    kk = (l, M)
    if kk not in _KEYS:
        n = comb(l, M) if 0 <= M <= l else 0
        s = np.fromiter((sum(S) for S in itertools.combinations(range(l), M)), dtype=np.int64, count=n)
        order = np.argsort(s, kind='stable'); sk = s[order]
        u, st = np.unique(sk, return_index=True); bd = list(st) + [n]
        blocks = {int(u[i]): (int(bd[i]), int(bd[i + 1])) for i in range(len(u))}
        bkeys = [int(x) for x in u]
        bid = np.empty(n, dtype=np.int64); loc = np.empty(n, dtype=np.int64)
        for b, key in enumerate(bkeys):
            a, e = blocks[key]; idx = order[a:e]
            bid[idx] = b; loc[idx] = np.arange(e - a)
        _KEYS[kk] = (order, blocks, bid, loc, bkeys)
    return _KEYS[kk]

def _split_blocks(T, lr, Mr, lc, Mc, check_owner=True):
    """Split sparse T (rows: bases (lr, Mr); cols: bases (lc, Mc)) into its nonzero degree blocks in one pass:
    returns [(row key, col key, CSR block)]. With check_owner, raises if a column block feeds two row blocks
    (T G T^T would then leave the block-diagonal form)."""
    _, rbk, rbid, rloc, rkeys = _keys(lr, Mr); _, cbk, cbid, cloc, ckeys = _keys(lc, Mc)
    C = T.tocoo()
    if C.nnz == 0: return []
    br = rbid[C.row]; bc = cbid[C.col]
    pair = br * (len(ckeys) + 1) + bc
    o = np.argsort(pair, kind='stable'); pair = pair[o]
    cut = np.flatnonzero(np.diff(pair)) + 1
    starts = np.concatenate(([0], cut)); ends = np.concatenate((cut, [len(pair)]))
    out, owner = [], {}
    for a, e in zip(starts, ends):
        sel = o[a:e]; r = int(br[sel[0]]); c = int(bc[sel[0]])
        kr, kc = rkeys[r], ckeys[c]
        if check_owner and owner.setdefault(kc, kr) != kr: raise AssertionError('degree grading violated')
        nr = rbk[kr][1] - rbk[kr][0]; nc = cbk[kc][1] - cbk[kc][0]
        blk = sp.csr_matrix((C.data[sel], (rloc[C.row[sel]], cloc[C.col[sel]])), shape=(nr, nc))
        blk.sum_duplicates()
        if blk.nnz: out.append((kr, kc, blk))
    return out

class _BStore:
    """Block-diagonal sector Gram matrices: one flat int64 buffer per sector (RAM, or a memory-mapped .npy file
    under the scratch root), viewed as square blocks in increasing key order."""
    def __init__(self, root=None):
        self.root = root
        if root: os.makedirs(root, exist_ok=True)
    @staticmethod
    def _views(buf, blocks):
        out, off = {}, 0
        for key in sorted(blocks):
            a, b = blocks[key]; m = b - a
            out[key] = buf[off:off + m * m].reshape(m, m); off += m * m
        return out
    def zeros(self, tag, l, M):
        blocks = _keys(l, M)[1]; tot = sum((b - a) ** 2 for a, b in blocks.values())
        if self.root:
            buf = np.lib.format.open_memmap(os.path.join(self.root, f'{tag}_{M}.npy'), mode='w+', dtype=np.int64, shape=(max(tot, 1),))
        else:
            buf = np.zeros(max(tot, 1), dtype=np.int64)
        return {'buf': buf, 'b': self._views(buf, blocks)}
    def load(self, tag, l, M):
        buf = np.load(os.path.join(self.root, f'{tag}_{M}.npy'), mmap_mode='r')
        return {'buf': buf, 'b': self._views(buf, _keys(l, M)[1])}
    def release(self, tag, G):
        for M in list(G): del G[M]
        if self.root:
            for f in os.listdir(self.root):
                if f.startswith(tag + '_'): os.remove(os.path.join(self.root, f))

def _sweep_blocked(N, p, d, upto, mirrored, store, tag, pool=None, log=None):
    """Bottom-up Gram sweep with block-diagonal sectors. Checkpointed like _sweep_lm, under its own file names."""
    G = {0: {'buf': None, 'b': {0: np.ones((1, 1), dtype=np.int64)}}}; prev_tag = None; l0 = 0
    if store.root:
        mk = os.path.join(store.root, f'{tag}_done.json')
        if os.path.exists(mk):
            k = json.load(open(mk))['cut']
            if k > 0:
                sizes = json.load(open(os.path.join(d, f'left_{k - 1:03d}.json')))['sizes']
                G = {int(M): store.load(f'{tag}{k}', k, int(M)) for M in sizes}
                prev_tag = f'{tag}{k}'; l0 = k
                for f in os.listdir(store.root):
                    if f.startswith(f'{tag}{k + 1}_'): os.remove(os.path.join(store.root, f))
    for l in range(l0, upto):
        t0 = time.time()
        path = os.path.join(d, f'left_{l:03d}')
        sizes = json.load(open(path + '.json'))['sizes']
        v = 2 * N - 2 - l if mirrored else l
        cur_tag = f'{tag}{l + 1}'
        new = {int(M): store.zeros(cur_tag, l + 1, int(M)) for M in sizes}
        for m, T in _iter_mats(path):
            M, n = m['M'], m['n']
            if M - n not in G: continue
            w = (factorial(v) ** n * factorial(n)) % p
            Gb = G[M - n]['b']; acc = new[M]['b']
            def job(t):
                kr, kc, Trc = t
                A = (Trc @ Gb[kc]) % p
                B = (Trc @ np.ascontiguousarray(A.T)) % p
                acc[kr][...] = (acc[kr] + (B * w) % p) % p
            pairs = _split_blocks(T, l + 1, M, l, M - n)
            # row blocks are disjoint, but one row block can receive several column blocks: group by row key
            groups = {}
            for t in pairs: groups.setdefault(t[0], []).append(t)
            run = lambda g: [job(t) for t in g]
            if pool is None:
                for g in groups.values(): run(g)
            else:
                for _ in pool.map(run, list(groups.values())): pass
        if store.root:
            for a in new.values():
                if isinstance(a['buf'], np.memmap): a['buf'].flush()
            _atomic_json(os.path.join(store.root, f'{tag}_done.json'), {'cut': l + 1})
        if prev_tag: store.release(prev_tag, G)
        G, prev_tag = new, cur_tag
        if log: log(f'{tag} cut {l + 1}/{upto} {time.time() - t0:.0f}s')
    return G


# ---------- K as shared memory-mapped CSR (v5.1) ----------
def _kcsr_files(d, M):
    return [os.path.join(d, f'kcsr_{M:02d}_{x}.npy') for x in ('indptr', 'indices', 'data', 'shape')]

def ensure_kcsr(d, N):
    """Write each K_M (kmat_MM.npz) as plain .npy CSR arrays once, so prime workers can memory-map them and
    share one copy in the page cache instead of each loading (and copying) the whole matrix."""
    for M in range(N):
        fs = _kcsr_files(d, M)
        if all(os.path.exists(f) for f in fs): continue
        K = sp.load_npz(os.path.join(d, f'kmat_{M:02d}.npz')).tocsr(); K.sort_indices()
        for f, a in zip(fs, (K.indptr.astype(np.int64), K.indices.astype(np.int32), K.data.astype(np.int64),
                             np.array(K.shape, dtype=np.int64))):
            tmp = f'{f}.{os.getpid()}.tmp.npy'; np.save(tmp, a); os.replace(tmp, f)
        del K

def _kcsr_open(d, M):
    ip, ix, dt, shp = (np.load(f, mmap_mode='r') for f in _kcsr_files(d, M))
    return ip, ix, dt, (int(shp[0]), int(shp[1]))

def _csr_rows(K, rows):
    """rows (original indices) of a memory-mapped CSR as a small private CSR matrix."""
    ip, ix, dt, (nr, nc) = K
    st = np.asarray(ip[rows]); ln = np.asarray(ip[rows + 1]) - st
    ptr = np.concatenate(([0], np.cumsum(ln))); tot = int(ptr[-1])
    if tot == 0: return sp.csr_matrix((len(rows), nc), dtype=np.int64)
    idx = np.repeat(st - ptr[:-1], ln) + np.arange(tot)
    return sp.csr_matrix((np.asarray(dt[idx]), np.asarray(ix[idx]), ptr), shape=(len(rows), nc))

def run_prime_blocked(args):
    """v5: as run_prime_mirror_lm (v4 contraction, Q = K_M T folded), with block-diagonal Gram sectors."""
    from concurrent.futures import ThreadPoolExecutor
    N, p, d, scratch, threads, idx = args
    t = time.time()
    root = scratch_root(scratch, N, p, idx)
    store = _BStore(root)
    if root and os.path.exists(os.path.join(root, 'result.json')):
        r = json.load(open(os.path.join(root, 'result.json')))
        return p, r['residue'], r['seconds']
    def log(msg):
        if root:
            with open(os.path.join(root, 'progress.log'), 'a') as f: f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')
    if root:                                            # dense (v4.x) checkpoints of this prime are not used by v5
        stale = [f for f in os.listdir(root) if re.match(r'^(L|R)(\d+_|_done\.json)', f) or f in ('contract.json', 'elapsed.json')]
        for f in stale: os.remove(os.path.join(root, f))
        if stale: log(f'removed {len(stale)} dense v4 checkpoint files')
    pool = ThreadPoolExecutor(threads) if threads > 1 else None
    try:
        prev = 0.0
        ep = os.path.join(root, 'b_elapsed.json') if root else None
        if ep and os.path.exists(ep): prev = json.load(open(ep))['s']
        GL = _sweep_blocked(N, p, d, N - 1, False, store, 'BL', pool, log)
        GR = _sweep_blocked(N, p, d, N - 1, True, store, 'BR', pool, log)
        w0 = factorial(N - 1)
        tot, i0 = 0, 0
        cpath = os.path.join(root, 'b_contract.json') if root else None
        if cpath and os.path.exists(cpath):
            c = json.load(open(cpath)); tot, i0 = c['tot'], c['next']
        ensure_kcsr(d, N)
        Kc = {}
        for ix, (m, T) in enumerate(_iter_mats(os.path.join(d, f'left_{N - 1:03d}'))):
            if ix < i0: continue
            k, n = m['M'], m['n']
            M = N - k
            if not (M < 0 or M > N - 1 or (k - n) not in GR or M not in GL):
                if M not in Kc: Kc = {M: _kcsr_open(d, M)}
                Kmm = Kc[M]
                GRb = GR[k - n]['b']; GLb = GL[M]['b']
                wt = (w0 ** n * factorial(n)) % p
                ro, rb, _, _, _ = _keys(N - 1, M)
                _, cbk, cbid, cloc, ckeys = _keys(N - 1, k - n)
                T = T.tocsr()
                # one left degree block r at a time: only the rows of K_M in that block are ever copied
                def rowblock(kr):
                    a, b = rb[kr]
                    Kr = _csr_rows(Kmm, np.asarray(ro[a:b], dtype=np.int64))
                    if Kr.nnz == 0: return 0
                    lo, hi = _split_mod(Kr, p)                       # Q_r = K_r T mod p, exact
                    Qm = (lo @ T).tocsr(); Qm.data = Qm.data % p
                    Qh = (hi @ T).tocsr(); Qh.data = (Qh.data % p) * (1 << 16) % p
                    Q = (Qm + Qh).tocoo(); Q.data %= p
                    nzm = Q.data != 0
                    if not nzm.any(): return 0
                    qr, qc, qd = Q.row[nzm], Q.col[nzm], Q.data[nzm]
                    bc = cbid[qc]; out = 0
                    for ci in np.unique(bc):
                        sel = bc == ci; kc = ckeys[int(ci)]; ca, cb_ = cbk[kc]
                        blk = sp.csr_matrix((qd[sel], (qr[sel], cloc[qc[sel]])), shape=(b - a, cb_ - ca))
                        Qs = _split_mod(blk, p)
                        A = _mul_split(Qs, GRb[kc], p)                    # Q_rc GR_c
                        C = _mul_split(Qs, np.ascontiguousarray(A.T), p)  # Q_rc GR_c Q_rc^T
                        out = (out + int(((C * GLb[kr]) % p).sum(dtype=object))) % p
                    return out
                keys_r = [kr for kr in sorted(rb) if kr in GLb]
                parts = list(pool.map(rowblock, keys_r)) if pool else [rowblock(kr) for kr in keys_r]
                tot = (tot + wt * (sum(parts) % p)) % p
            if cpath: _atomic_json(cpath, {'tot': tot, 'next': ix + 1})
        log('contraction done')
        res = tot * (factorial(N) % p) % p
        secs = prev + time.time() - t
        if root: _atomic_json(os.path.join(root, 'result.json'), {'residue': res, 'seconds': secs})
        GL.clear(); GR.clear(); Kc.clear()
        return p, res, secs
    except BaseException:
        if root: _atomic_json(ep, {'s': prev + time.time() - t})
        raise
    finally:
        if pool: pool.shutdown()

def run_prime_mirror(args):
    N, p, d = args
    t = time.time()
    GL = _sweep(N, p, d, N - 1, False)              # left basis at cut N-1, sectors M <= N-1
    GR = _sweep(N, p, d, N, True)                   # mirrored basis at cut N, sectors N-M
    tot = 0
    for M in range(0, N):
        K = sp.load_npz(os.path.join(d, f'kmat_{M:02d}.npz')).tocsr()
        if K.nnz == 0 or M not in GL or (N - M) not in GR: continue
        C1 = _spmm_mod(K, GR[N - M], p)              # K GR        (nS x nT)
        C2 = _spmm_mod(K, np.ascontiguousarray(C1.T), p)   # K (K GR)^T = K GR K^T   (nS x nS)
        tot = (tot + int(((C2 * GL[M]) % p).sum(dtype=object))) % p
        del C1, C2
    return p, tot * (factorial(N) % p) % p, time.time() - t

def run_prime(args):
    N, p, d = args
    t = time.time()
    GL = {0: np.ones((1, 1), dtype=np.int64)}
    for l in range(N):
        meta, mats = _load_step(os.path.join(d, f'left_{l:03d}'))
        new = {int(M): np.zeros((s, s), dtype=np.int64) for M, s in meta['sizes'].items()}
        for m, T in zip(meta['mats'], mats):
            M, n = m['M'], m['n']
            wt = (factorial(l) ** n * factorial(n)) % p
            A = (T @ GL[M - n]) % p
            B = (T @ A.T) % p
            new[M] = (new[M] + B * wt) % p
        GL = new
    E = {N: np.ones((1, 1), dtype=np.int64)}
    for l in range(2 * N - 2, N - 1, -1):
        meta, mats = _load_step(os.path.join(d, f'right_{l:03d}'))
        new = {int(Mp): np.zeros((s, s), dtype=np.int64) for Mp, s in meta['sizes'].items()}
        for m, T in zip(meta['mats'], mats):
            Mp, M, n = m['Mp'], m['M'], m['n']
            wt = (factorial(l) ** n * factorial(n)) % p
            Tt = T.T.tocsr()
            A = (Tt @ E[M]) % p
            B = (Tt @ A.T) % p
            new[Mp] = (new[Mp] + B * wt) % p
        E = new
    final = json.load(open(os.path.join(d, 'final.json')))
    tot = 0
    for M, pos in final.items():
        M = int(M); pos = np.array(pos, dtype=np.int64)
        if M not in E or M not in GL: continue
        keep = np.nonzero(pos >= 0)[0]
        if len(keep) == 0: continue
        Es = E[M][np.ix_(keep, keep)]; Gs = GL[M][np.ix_(pos[keep], pos[keep])]
        tot = (tot + int(((Es * Gs) % p).sum(dtype=object))) % p
    return p, tot * (factorial(N) % p) % p, time.time() - t

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('N', type=int)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--extra', type=int, default=2)
    ap.add_argument('--old-bound', action='store_true',
                    help='size the prime set from the old bound ((2N-2)!)^N (2N)!/2^N on G_N instead of the tight bound on R_N')
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--plan-only', action='store_true', help='build the transfer matrices and stop (cluster step 1)')
    ap.add_argument('--task', type=int, default=None, help='this job does primes i with i %% ntasks == task (cluster array jobs)')
    ap.add_argument('--ntasks', type=int, default=1)
    ap.add_argument('--dense', action='store_true', help='v4.2 dense Gram sectors instead of the v5 degree-blocked ones')
    ap.add_argument('--classic', action='store_true', help='old method: top-down right environment (much more memory)')
    ap.add_argument('--scratch', default=None, help='directory on fast disk (NVMe): Gram sectors are kept there as memory-mapped files, so RAM per worker drops to a few GB')
    ap.add_argument('--inram-v3', action='store_true', help='use the v3 per-prime routine (for cross-checks)')
    ap.add_argument('--kworkers', type=int, default=None, help='workers for building K (default: --workers); K blocks at N=18 need several GB each')
    ap.add_argument('--threads', type=int, default=1, help='threads inside each prime (v4 routine); use workers*threads <= cores')
    ap.add_argument('--block-mb', type=int, default=256, help='size of the dense working blocks; larger = fewer re-reads of scratch files')
    a = ap.parse_args(); N = a.N
    mirror = not a.classic
    global _BLOCK
    _BLOCK = max(1 << 16, (a.block_mb << 20) // 8)
    if a.threads > 1 and not a.plan_only:
        print(f"thread check: {thread_speedup(min(a.threads, 4)):.2f}x with {min(a.threads, 4)} threads "
              f"(close to 1.0 means this SciPy does not release the GIL: use more --workers instead of --threads)", flush=True)
    base = os.path.join(a.outdir, f'N{N}'); pdir = os.path.join(base, 'plan')
    rdir = os.path.join(base, 'primes_mirror' if mirror else 'primes')
    done_file = os.path.join(pdir, 'plan_mirror_done.json' if mirror else 'plan_done.json')
    os.makedirs(rdir, exist_ok=True)
    t = time.time()
    if not os.path.exists(done_file):
        if a.task is not None: sys.exit(f"N={N}: the plan is not built yet; run with --plan-only first")
        print(f"N={N}: building transfer matrices with {a.workers} workers ({'mirrored' if mirror else 'classic'} method)", flush=True)
        build_plan(N, pdir, a.workers, mirror, a.kworkers or a.workers)
    if a.plan_only:
        print(f"N={N}: plan complete [{time.time() - t:.0f}s]; now run the prime jobs", flush=True); return
    bound = json.load(open(done_file))['bound']
    pbits = min(31, 62 - math.ceil(math.log2(max(bound, 2))))
    # v6.5: reconstruct R_N = G_N / (N! (prod_{k<N} k!)^2), an integer (Lemma 1), bounded by
    # R_N <= (2N-1)!! prod_{k<N} binom(2k,k) (majorisation by 2*delta + Dyson's constant term)
    den2 = math.factorial(N) * math.prod(math.factorial(k) for k in range(N)) ** 2
    rbound = math.prod(range(1, 2 * N, 2)) * math.prod(math.comb(2 * k, k) for k in range(N))
    if a.old_bound:
        bits = sum(math.log2(k) for k in range(1, 2 * N + 1)) + N * sum(math.log2(k) for k in range(1, 2 * N - 1)) + 4
    else:
        bits = math.log2(rbound) + 4
    npr = int(bits // (pbits - 1)) + 1 + a.extra
    primes = primes_below((1 << pbits) - 1, npr)
    done = {}
    for f in os.listdir(rdir):
        if f.endswith('.txt'): done[int(f[:-4])] = int(open(os.path.join(rdir, f)).read())
    pidx = {q: i for i, q in enumerate(primes)}
    todo = [q for i, q in enumerate(primes) if q not in done and (a.task is None or i % a.ntasks == a.task)]
    print(f"N={N}: {npr} primes of {pbits} bits ({npr - a.extra} needed + {a.extra} check); {len(done)} done, {len(todo)} to go", flush=True)
    if todo:
        ctx = mp.get_context('fork')
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as pool:
            if not mirror: fn, args = run_prime, [(N, q, pdir) for q in todo]
            elif a.inram_v3: fn, args = run_prime_mirror, [(N, q, pdir) for q in todo]
            else:
                if not a.dense: ensure_kcsr(pdir, N)
                fn = run_prime_mirror_lm if a.dense else run_prime_blocked
                args = [(N, q, pdir, a.scratch, a.threads, pidx[q]) for q in todo]
            futs = [pool.submit(fn, x) for x in args]
            for fu in as_completed(futs):
                q, r, dt = fu.result()
                tmp = os.path.join(rdir, f'{q}.tmp'); open(tmp, 'w').write(str(r)); os.replace(tmp, os.path.join(rdir, f'{q}.txt'))
                sr = scratch_root(a.scratch, N, q, pidx[q]) if (mirror and not a.inram_v3) else None
                if sr:
                    import shutil; shutil.rmtree(sr, ignore_errors=True)
                done[q] = r
                print(f"  prime {len(done)}/{npr} done ({dt:.0f}s) [{time.time() - t:.0f}s total]", flush=True)
    for f in os.listdir(rdir):           # other jobs may have finished primes meanwhile
        if f.endswith('.txt'): done[int(f[:-4])] = int(open(os.path.join(rdir, f)).read())
    if any(q not in done for q in primes):
        print(f"N={N}: {sum(q in done for q in primes)}/{npr} primes done; rerun (any task, or without --task) to combine when all are in", flush=True)
        return
    def crt(ps):
        x, M = 0, 1
        for q in ps: x += M * (((done[q] - x) * pow(M, -1, q)) % q); M *= q
        return x
    den = math.factorial(N) * math.prod(k ** (N - k) for k in range(1, N))
    if a.old_bound:
        G = crt(primes); G2 = crt(primes[:-a.extra]) if a.extra else G
    else:
        res = {q: done[q] * pow(den2 % q, -1, q) % q for q in primes}        # R_N mod q
        def crt_r(ps):
            x, M = 0, 1
            for q in ps: x += M * (((res[q] - x) * pow(M, -1, q)) % q); M *= q
            return x
        R = crt_r(primes); R2 = crt_r(primes[:-a.extra]) if a.extra else R
        if R > rbound: print(f"  WARNING: reconstructed R_N exceeds its bound; something is wrong", flush=True)
        G, G2 = R * den2, R2 * den2
    known = {12: '368594149675613086013505992615795059899155313687845214520130721160874079468204001748571874323647692800000000000000000000',
             13: '20258173353017507330982688749587927507913373030964224771148940264193631082762024979397334514285804914825497891611154055168000000000000000000000000',
             14: '812400267778344114688244737034555794891425530449686882169724992966570476473829504710218159462749096613343325703566840040135816687034771136200048640000000000000000000000000000',
             15: '27422619096660166101202680760409680232037142678102270158491168528147205895862350282324190063900556170942534892223013619862522005151872606195909898157021954252052741960499200000000000000000000000000000000000'}
    print(f"N={N}: G = {G}", flush=True)
    print(f"  CRT stable without the last {a.extra} primes: {G == G2}", flush=True)
    print(f"  Gamma=2 factor N! prod k^(N-k) divides G: {G % den == 0}", flush=True)
    if not a.old_bound: print(f"  R_N = G/(N! (prod k!)^2) within its bound: {G // den2 <= rbound}", flush=True)
    if N in known: print(f"  matches the value computed earlier: {str(G) == known[N]}", flush=True)
    json.dump({'N': N, 'G': str(G), 'checks': {'crt_stable': G == G2, 'gamma2_factor_divides': G % den == 0},
               'primes_used': len(primes), 'prime_bits': pbits, 'bound': 'old' if a.old_bound else 'tight R_N',
               'method': 'mirror' if mirror else 'classic'}, open(os.path.join(a.outdir, f'G_N{N}.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
