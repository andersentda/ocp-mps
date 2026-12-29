"""Benchmark phase-B products on one real bucket of the K degree in progress.

Run while the K builder is in phase B of some degree (its coproduct files must exist), e.g.
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 bench_b.py 21 /mnt/nvme1/ocp_scratch/kwork,/mnt/nvme2/ocp_scratch/kwork,/mnt/nvme3/ocp_scratch/kwork
Uses one core and a few GB. Reads files only; writes nothing to the work directories.
Times, for the largest sector block and a key range of about 2^24 terms:
  (1) SciPy sparse product (what v6.6 does), (2) a C kernel accumulating into a dense block,
  (3) hybrid: float64 BLAS on keys used by many rows and columns, sparse on the rest.
All three must agree exactly; float64 is exact because every term is a non-negative integer and
the block entries are far below 2^53 (checked).
"""
import os, sys
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
import glob, time, ctypes, subprocess, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kmat

N = int(sys.argv[1]); roots = sys.argv[2].split(',')
target = int(float(sys.argv[3])) if len(sys.argv) > 3 else 1 << 24
wd = sorted({os.path.basename(x) for r in roots for x in glob.glob(os.path.join(r, f'N{N}_d*'))})
if not wd: sys.exit('no degree in progress found in ' + ', '.join(roots))
name = wd[-1]; dd = int(name.split('_d')[1].split('_')[0])
wdirs = [os.path.join(r, name) for r in roots]
print(f'degree {dd} ({name}); building the job list for N={N} ...', flush=True)
J = kmat.jobs(N); ids = [i for i, j in enumerate(J) if j[2] == dd]
rows = sorted({s for i in ids for _, s in J[i][3]}); cols = sorted({r for i in ids for _, r in J[i][4]})
parts_ = sorted(set(rows) | set(cols))
fid = {q: os.path.join(wdirs[a % len(wdirs)], f'p{a}') for a, q in enumerate(parts_)}
missing = [q for q in parts_ if not os.path.exists(fid[q] + '_k.npy')]
if missing: sys.exit(f'{len(missing)} coproduct files missing: is this degree still in phase A?')
big = max(ids, key=lambda i: len(J[i][3]) * len(J[i][4])); _, M, _, jr, jc = J[big]
srows = [s for _, s in jr]; scols = [r for _, r in jc]
print(f'sector M={M}: {len(srows)} rows x {len(scols)} cols', flush=True)
# key range with about `target` terms in this sector: estimate the key distribution from a sample of files
rng = np.random.default_rng(1); smp = []; tot = 0
for q in rng.choice(len(srows + scols), size=min(400, len(srows + scols)), replace=False):
    q = (srows + scols)[q]; k = np.load(fid[q] + '_k.npy', mmap_mode='r'); tot += len(k)
    smp.append(np.array(k[:: max(1, len(k) // 200)]))
smp = np.sort(np.concatenate(smp)); est = tot / min(400, len(srows + scols)) * (len(srows) + len(scols))
frac = min(1.0, target / est); k0 = smp[len(smp) // 3]; k1 = smp[min(len(smp) - 1, len(smp) // 3 + max(1, int(frac * len(smp))))]
def load(items):
    I, K, V = [], [], []
    for li, q in enumerate(items):
        k = np.load(fid[q] + '_k.npy', mmap_mode='r'); a = np.searchsorted(k, k0); b = np.searchsorted(k, k1)
        if b > a:
            K.append(np.array(k[a:b])); V.append(np.array(np.load(fid[q] + '_v.npy', mmap_mode='r')[a:b])); I.append(np.full(b - a, li))
    return np.concatenate(I), np.concatenate(K), np.concatenate(V)
t = time.time(); xi, xk, xv = load(srows); yi, yk, yv = load(scols)
keys, xc = np.unique(xk, return_inverse=True); pos = np.searchsorted(keys, yk); pos[pos == len(keys)] = 0; keep = keys[pos] == yk
xv = xv * (1 + ((xk >> 32) != (xk & 0xFFFFFFFF)))
X = sp.csr_matrix((xv, (xi, xc)), shape=(len(srows), len(keys))); Y = sp.csr_matrix((yv[keep], (yi[keep], pos[keep])), shape=(len(scols), len(keys)))
rk = np.bincount(X.indices, minlength=len(keys)); ck = np.bincount(Y.indices, minlength=len(keys)); flops = int((rk * ck).sum())
print(f'bucket: {len(xk) + len(yk):.3e} terms loaded in {time.time() - t:.0f}s, {len(keys)} keys, {flops:.3e} multiply-adds', flush=True)
t = time.time(); S = (X @ Y.T).toarray(); ts = time.time() - t
print(f'(1) SciPy:    {ts:8.2f}s  {ts / flops * 1e9:6.2f} ns per multiply-add', flush=True)
if S.max() >= 2 ** 50: print('  WARNING: block entries are near 2^53; the float64 path would not be exact here')
here = os.path.dirname(os.path.abspath(__file__)); src = os.path.join(here, 'kdense.c'); lib = None
for dd_ in (here, os.getcwd(), os.path.expanduser('~')):        # not /tmp: it is often mounted noexec
    so = os.path.join(dd_, f'kdense_{os.getpid()}.so')
    try:
        subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', src, '-o', so], check=True)
        lib = ctypes.CDLL(so); break
    except (OSError, subprocess.CalledProcessError) as e:
        print(f'  (could not build or load the C kernel in {dd_}: {e})')
        if os.path.exists(so): os.remove(so)
if lib is None: sys.exit('C kernel unavailable')
P = ctypes.c_void_p; lib.kdense.argtypes = [ctypes.c_int64, P, P, P, P, P, P, ctypes.c_int64, P]
t = time.time(); Yt = Y.T.tocsr(); D = np.zeros_like(S)
a = [X.indptr.astype(np.int64), X.indices.astype(np.int32), X.data.astype(np.int64), Yt.indptr.astype(np.int64), Yt.indices.astype(np.int32), Yt.data.astype(np.int64)]
lib.kdense(X.shape[0], *[x.ctypes.data for x in a], D.shape[1], D.ctypes.data); tc = time.time() - t
print(f'(2) C kernel: {tc:8.2f}s  {tc / flops * 1e9:6.2f} ns per multiply-add  -> {ts / tc:.1f}x   identical: {np.array_equal(S, D)}', flush=True)
R, C = X.shape[0], Y.shape[0]
for rho in (0.001, 0.003, 0.01, 0.03):
    t = time.time(); heavy = (rk / R) * (ck / C) >= rho; hk = np.nonzero(heavy)[0]; lk = np.nonzero(~heavy)[0]
    out = (X[:, lk] @ Y[:, lk].T).toarray() if len(lk) else np.zeros((R, C), np.int64)
    Xh = X[:, hk].tocsc(); Yh = Y[:, hk].tocsc(); acc = np.zeros((R, C))
    for b in range(0, len(hk), 2048):
        acc += Xh[:, b:b + 2048].toarray().astype(np.float64) @ Yh[:, b:b + 2048].toarray().astype(np.float64).T
    H = out + acc.astype(np.int64); th = time.time() - t
    print(f'(3) hybrid rho={rho}: {th:8.2f}s -> {ts / th:.1f}x   heavy keys {len(hk)} of {len(keys)} carrying {(rk * ck)[heavy].sum() / flops:.1%} of the work   identical: {np.array_equal(S, H)}', flush=True)
os.remove(so)

print('--- the v6.7 production path (kmat._block_product: BLAS for heavy keys, C kernel for the rest) ---', flush=True)
for rho in (0.02, 0.03, 0.05, 0.1, 0.2):
    os.environ['KMAT_DENSE_RHO'] = str(rho)
    t = time.time(); H = kmat._block_product(X, Y, True, rho); th = time.time() - t
    print(f'(4) v6.7 rho={rho}: {th:8.2f}s -> {ts / th:.1f}x vs SciPy   identical: {np.array_equal(S, H)}', flush=True)
