"""Build K for the given N with the old builder (build_old) and the new one (build); check they are identical.
usage: python3 tests/k_compare.py 13 14 [--workers 4]"""
import sys, os, time, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import kmat, scipy.sparse as sp, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
args = sys.argv[1:]; w = 2
if '--workers' in args: i = args.index('--workers'); w = int(args[i + 1]); del args[i:i + 2]
for N in map(int, args):
    base = tempfile.mkdtemp(); a, b = os.path.join(base, 'old'), os.path.join(base, 'new'); os.makedirs(a); os.makedirs(b)
    with ProcessPoolExecutor(w, mp_context=mp.get_context('fork')) as pool:
        t = time.time(); kmat.build_old(N, a, pool); t1 = time.time() - t
        t = time.time(); kmat.build(N, b, pool, log=lambda *x, **k: None); t2 = time.time() - t
    same = all((sp.load_npz(f'{a}/kmat_{M:02d}.npz') != sp.load_npz(f'{b}/kmat_{M:02d}.npz')).nnz == 0 for M in range(N))
    print(f'N={N}: old {t1:.1f}s, new {t2:.1f}s ({t1/t2:.1f}x), identical: {same}', flush=True)
    shutil.rmtree(base)
