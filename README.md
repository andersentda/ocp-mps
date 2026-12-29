# Exact partition functions of the 2D one-component plasma at Γ = 4

This code computes the partition function of the two-dimensional one-component plasma (2D OCP) at coupling Γ = 4 **exactly**, as an integer, for N particles. It uses a matrix product state (MPS) over angular-momentum orbitals. All arithmetic is done modulo word-sized primes, and the integer is reconstructed with the Chinese remainder theorem.

Exact values have been computed for every N up to **N = 20**. G₂₀ has 409 decimal digits. All values are in [`data/gamma4_values.json`](data/gamma4_values.json).

## What is computed

With the Vandermonde product Δ(z) = ∏_{i<j} (z_i − z_j),

$$
G_N \;=\; \frac{1}{\pi^N}\int_{\mathbb{C}^N} |\Delta(z)|^{4}\,\prod_{i=1}^{N} e^{-|z_i|^2}\, d^2 z_i .
$$

This is the Γ = 4 OCP partition function with a Gaussian ("soft disk") background, up to an explicit rescaling of lengths and an overall constant. Equivalently, expand Δ(z)² = Σ_a C_a z^a. Because ∫|z|^{2a} e^{−|z|²} d²z/π = a!,

$$
G_N \;=\; \sum_{a} C_a^{\,2}\,\prod_i a_i!\, .
$$

For example, Δ² = z₁² − 2z₁z₂ + z₂² for N = 2, so G₂ = 2 + 4 + 2 = 8.

Computing G_N directly from this sum is hopeless beyond small N, because the number of monomials grows super-exponentially. The MPS sweep is far cheaper. Its cost is set by the Schmidt rank of Δ², which is at most 2^l at cut l.

### Structural facts used by the code

1. **Schmidt rank.** Cut the 2N − 1 orbitals into [0, l) and [l, 2N − 1). In the sector with M particles on the left, the Schmidt rank of Δ² is exactly C(l, M), so the total rank is 2^min(l, 2N−1−l).
   - The proof is in [`proof/rank_proof.md`](proof/rank_proof.md), with two machine checks.
   - This is the m = 2 case of the counting conjectured by Hermanns, Chandran, Regnault and Bernevig (PRB 84, 121309 (2011), arXiv:1009.4199).
2. **Divisibility.** R_N = G_N / (N! (∏_{k<N} k!)²) is an integer.
3. **Bound.** G_N ≤ ∏_{k<N}(2k)! · (2N)!/2^N, which gives R_N ≤ (2N − 1)!! · ∏_{k<N} C(2k, k).
   - The code reconstructs R_N rather than G_N, so the number of primes is set by this bound on R_N.
   - At N = 20 that is 18 primes instead of 119.

## Results

| N | G_N | R_N = G_N / (N! (∏_{k<N} k!)²) |
|---|-----|------|
| 1 | 1 | 1 |
| 2 | 8 | 4 |
| 3 | 1584 | 66 |
| 4 | 15289344 | 4424 |
| 5 | 11932191129600 | 1198820 |
| 6 | 1126688234202464256000 | 1310158368 |
| 7 | 17989826525910007482522009600000 | 5764796466576 |
| 8 | (44 digits) | 102000627969098112 |

For N = 9 … 20, G_N has 59, 77, 97, 120, 146, 174, 206, 240, 278, 319, 362 and 409 digits. G₂₀ = 7.3433207814554712455… × 10⁴⁰⁸. Full values of G_N and R_N for N = 1 … 20 are in [`data/gamma4_values.json`](data/gamma4_values.json).

Each value has passed every check the program runs (see [Checks](#checks)):

- the result is stable when the last primes are dropped;
- the known Γ = 2 factor divides it;
- R_N is within its bound.

N = 12–15 also match values computed earlier by an independent route.

## How it works

1. **Transfer matrices.** The orbitals v = 0 … 2N − 2 are swept from left to right.
   - At cut l, the states with M particles on the left are indexed by M-subsets S ⊂ [0, l). The basis is L_S = (truncation to exponents < l) of a_S · a_{δ_M}.
   - The transfer matrices come from a Laplace expansion of the Vandermonde determinant combined with Littlewood–Richardson coefficients (via `lrcalc`).
   - They are integers and are built once per N (`exact_mps.py`, phase 1 of `mps_big2.py`).
2. **Mirrored contraction.** For each prime, two sweeps use the same transfer matrices:
   - one over the left basis up to cut N − 1;
   - one over the mirrored basis (orbital v weighted as orbital 2N − 2 − v) up to cut N.

   They are joined at the middle by a closed-form coupling matrix,

   $$K_M[S,T] = (-1)^{|\sigma|}\,\langle s_\sigma, s_{\tau'}\rangle_{(2)} = (-1)^{|\sigma|}\sum_{\alpha,\beta} c^{\sigma}_{\alpha\beta}\, c^{\tau'}_{\alpha\beta},$$

   where σ, τ are the partitions of S, T and c are Littlewood–Richardson coefficients. Every matrix in the sweep therefore has the size of the true Schmidt rank. G_N / N! = Σ_M Σ (K G_R Kᵀ) ∘ G_L.
3. **The K builder** (`kmat.py`, with C kernels `kcoprod.c` and `kdense.c`) computes K exactly in int64 with an overflow check. It builds K once per N, by degree, in three phases:
   - **A:** Schur coproducts Δs_λ = Σ s_α ⊗ s_{λ/α}, written to disk as sorted key/value files.
   - **B:** bucketed sparse products X · diag · Yᵀ per sector. Keys shared by many rows and columns go through float64 BLAS, which is exact because every term is a non-negative integer and the entries stay below 2⁵³. The rest go through a C kernel.
   - **C:** writes the finished blocks.

   At large N, K is the most expensive part of the run: about 3.5 × 10¹² coproduct terms at N = 20.
4. **Modular arithmetic.** Each prime is an independent job (python-flint `nmod_mat` plus sparse/dense NumPy kernels).
   - Residues are saved as they finish.
   - R_N mod p is obtained by multiplying by the inverse of N!(∏k!)², and R_N is reconstructed by CRT.
   - Two extra primes are used as a stability check (`--extra`).

## Requirements

- Linux or WSL2. The code uses `fork`, `/proc/meminfo` and glibc's `malloc_trim`.
- Python ≥ 3.9 with `numpy`, `scipy`, `python-flint` and `lrcalc` (the Python bindings):

      pip install numpy scipy python-flint lrcalc

- `gcc` is optional but strongly recommended. The C kernels are compiled automatically on first use, next to `kmat.py`. Without a compiler the K builder falls back to pure Python and is much slower.

## Quick start

    git clone <this repository> && cd <repository>
    python3 mps_big2.py 12 --workers 4

This takes under a minute on a laptop. It should end with:

    N=12: G = 3685941496756130860135...
      CRT stable without the last 2 primes: True
      Gamma=2 factor N! prod k^(N-k) divides G: True
      R_N = G/(N! (prod k!)^2) within its bound: True
      matches the value computed earlier: True

The result is written to `results/G_N12.json`. Any N ≥ 2 works; N = 12–15 are checked against stored values.

## Running larger N

    python3 mps_big2.py N --workers W [--kworkers WK] [--scratch DIR[,DIR...]] [--threads T] [--outdir results]

- **Resuming.** Every stage resumes where it stopped: transfer matrices, each K degree, each prime's sweeps and each finished residue. After a crash or a kill, rerun the identical command. The degree of K in progress at the time of a crash is redone from its start.
- **Where K's scratch files go.** Set `KMAT_WORK` before starting; this matters for N ≥ 19. Use a comma-separated list to spread the files across several drives:

      export KMAT_WORK=/mnt/nvme1/kwork,/mnt/nvme2/kwork,/mnt/nvme3/kwork

  If it is unset, K's work files go under the output directory. Before each degree the builder checks that there is enough free space.
- **Prime-phase memory.** `--scratch` keeps each prime's Gram sectors as memory-mapped files on fast disk, so RAM per prime worker drops to a few GB. Several directories may be given, comma-separated.
- **Workers and threads.** `--kworkers` sets the number of workers for the K builder separately from `--workers`, which is used for the transfer matrices and the primes. Keep `workers × threads ≤ physical cores`. At start-up the program measures whether SciPy releases the GIL for `--threads`.
- **Monitoring.** Each K degree logs one line with its size, phase timings, memory estimate and the measured peak memory per worker.
- **Clusters.** `--plan-only` builds the transfer matrices and K, then stops. `--task i --ntasks n` then runs every n-th prime, for array jobs. Run the command once more without `--task` to combine the residues. [`pace/`](pace/) has Slurm scripts written for Georgia Tech's PACE Phoenix cluster; adapt the account, QOS and memory lines for your site:

      bash pace/submit.sh N ACCOUNT [QOS] [TASKS] [CPUS_PER_TASK] [MEM_PER_TASK] [HOURS]

### Command-line options (`mps_big2.py`)

| option | default | meaning |
|---|---|---|
| `N` | | number of particles |
| `--workers W` | 1 | worker processes for the transfer matrices and the primes |
| `--kworkers WK` | `--workers` | worker processes for building K |
| `--threads T` | 1 | threads inside each prime |
| `--scratch DIR[,DIR]` | none | keep each prime's Gram sectors on fast disk |
| `--block-mb MB` | 256 | size of dense working blocks; larger means fewer re-reads of scratch |
| `--outdir DIR` | `results` | where the plan, residues and results go |
| `--extra E` | 2 | extra primes, used for the CRT stability check |
| `--plan-only` | | build transfer matrices and K, then stop |
| `--task i --ntasks n` | | run only primes with index ≡ i (mod n) |
| `--old-bound` | | size the prime set from the bound on G_N instead of the tight bound on R_N |
| `--classic` | | the earlier top-down right environment (far more memory; for cross-checks) |
| `--dense`, `--inram-v3` | | older per-prime routines (for cross-checks) |

### Environment variables (K builder)

Only `KMAT_WORK` normally needs setting. The others are for tuning or debugging.

| variable | default | meaning |
|---|---|---|
| `KMAT_WORK` | `<outdir>/N<N>/plan/kwork` | scratch directories for phase A (comma-separated) |
| `KMAT_PB_GB` | 75% of available RAM | memory budget used to size the number of phase-B groups |
| `KMAT_A_MEM_GB` | 80% of available RAM | memory budget for phase-A coproducts in flight |
| `KMAT_BUDGET_TERMS` | 2²⁶ | terms per phase-B bucket |
| `KMAT_MEM_WAIT_S` | 1800 | longest a phase-B worker waits for memory before loading a bucket anyway |
| `KMAT_DENSE` | 1 | `0` disables the BLAS path in phase B |
| `KMAT_DENSE_RHO` | 0.03 | density threshold for sending a key to BLAS |
| `KMAT_DENSE_CHUNK` | 1024 | keys per BLAS chunk |
| `KMAT_NO_C` | unset | `1` disables the C kernels (pure Python/SciPy) |
| `KMAT_SKIP_SPACE_CHECK` | unset | `1` skips the free-disk check before each degree |

Memory control in the K builder is automatic:

- Phase A limits the number of coproducts in flight using measured bytes per term.
- In phase B, every worker checks available memory before loading each bucket. It waits if loading would leave less than 8% of RAM free.
- Measurements are stored in `kparts/amem.json` and `kparts/bmem.json` and reused for nearby degrees.

## Output files

    results/
      G_N<N>.json             final value and checks
      N<N>/plan/              transfer matrices, K blocks (kparts/, kmat_MM.npz), K in CSR form
      N<N>/primes_mirror/     one residue per prime, <p>.txt

`G_N<N>.json` contains `N`, `G` (a decimal string), the checks, the number and size of primes, and the method.

## Resources

These were measured on one machine with 128 physical cores, 500 GB of RAM and three 14 TB NVMe drives. The code changed between runs, so treat the numbers as orders of magnitude.

| N | measured |
|---|---|
| ≤ 15 | minutes on a laptop |
| 16 | about 20 minutes in total, 32 workers (older version) |
| 19 | prime phase about 65 minutes (95 primes, 32 workers × 2 threads) |
| 20 | K builder: several days, 3.5 × 10¹² coproduct terms. Primes: 17 h for 119 primes; the current version needs only 18. |
| 21 | in progress. Projected: about 1.5 × 10¹³ coproduct terms, about 10 TB of scratch at the largest degree, and on the order of a week or more for K. |

Growth per step in N is roughly 4–10× for the K builder. Phase-A scratch is about 16 bytes per coproduct term of the largest degree. Phase B needs roughly 10 GB per running group at N = 20–21.

## Checks

Every run ends with these checks:

- **CRT stability:** the result is unchanged without the last `--extra` primes.
- **Γ = 2 factor:** N! ∏_k k^(N−k) divides G_N.
- **Bound:** R_N is within (2N − 1)!! ∏ C(2k, k).
- **Stored values:** for N = 12–15, the result is compared with values stored in the code.

Additional tests:

- `tests/k_compare.py N ...` builds K with the original builder and the current one and checks that they are identical:

      python3 tests/k_compare.py 12 13 14 --workers 4

- `tests/kill_resume.sh`, `tests/kill_contract.sh`: kill a run with SIGKILL at a chosen point and check that it resumes to the same answer. They write under `/tmp`.
- In `proof/`, `python3 coupling.py 6` and `python3 gram_check.py 5` check the rank factorisation and the closed form of K against brute force for small N. Run them from inside `proof/`; they read the bundled `parts_N.txt` files.
- `bench_b.py N KMAT_WORK_DIRS` benchmarks the phase-B kernels (SciPy, C kernel, BLAS hybrid) on one real bucket. It runs while a K build is in phase B and only reads its files.

## Repository layout

| path | contents |
|---|---|
| `mps_big2.py` | main program: plan, per-prime sweeps, CRT, checks |
| `exact_mps.py` | transfer tensors (Laplace expansion plus Littlewood–Richardson) |
| `kmat.py` | builder for the coupling matrix K |
| `kcoprod.c`, `kdense.c` | C kernels for Schur coproducts and phase-B products (compiled automatically) |
| `primes.txt` | prime list used by `exact_mps.py` |
| `bench_b.py` | phase-B benchmark |
| `data/gamma4_values.json` | G_N and R_N for N = 1 … 20 |
| `proof/` | proof of the Schmidt-rank theorem and checking scripts |
| `tests/` | K comparison and kill-and-resume tests |
| `pace/` | Slurm scripts (PACE Phoenix) |
| `CHANGELOG.md` | version history |

## Author

Timothy D. Andersen.
