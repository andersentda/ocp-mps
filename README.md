# Exact Γ=4 partition function, version 6.7.2

## v6.7.2 (December 26): memory checked before every phase-B bucket (kmat.py)
**Why v6.7.1 wasn't enough.** v6.7.1 checked memory only when a phase-B group started. A group then runs about 100 buckets over several hours, so if its real use later exceeds the estimate, nothing stops it. That design flaw is why v6.7.1 crashed in degree 59 just like v6.7.

**Changes:**
- **Every worker checks MemAvailable before loading each bucket.** It goes ahead only if what the bucket needs (80 B per loaded term, scaled up by measured peaks of nearby degrees, plus the dense temporaries) leaves at least 8% of RAM free, which is 40 GB on a 500 GB machine. Otherwise it waits 5–30 s (random, so waiting workers don't all start together) and checks again. After 30 minutes (`KMAT_MEM_WAIT_S`) it goes ahead anyway, so it can never hang. Running buckets finish and free their memory, so a wait only slows things down; it never loses work.
- **Buckets are dealt to groups in a fixed shuffled order**, so the groups no longer walk through neighbouring key ranges together.
- **Bucket edges are weighted by term count.** At N=15 the largest bucket stays about 2× the mean, so this mainly helps future sizes.
- **New log information** on each phase-B line:
  - `worker peak X GB vs Y GB est.`: the largest real resident memory of any worker, against the estimate;
  - `largest bucket Z× mean`;
  - `N waits for memory (T s)`, only if any worker waited.

  The ratio of peak to estimate is stored in `bmem.json` and used for nearby degrees.
- **Tests.** K is identical to the original builder for N=12–15, including all-dense and small-bucket settings. End-to-end N=13 run with worker processes matches the earlier value.

**Installing.** Copy `kmat.py` over the old one; `kdense.c` and `mps_big2.py` are unchanged from v6.7.1. A run in progress is not affected (it has already loaded the old code). The next start says `K builder v6.7.2`.

## v6.7.1 (December 25): fix for the phase-B out-of-memory crash in v6.7 (kmat.py, kdense.c)
**What happened.** v6.7 made phase B 2× faster on your run: degree 58 took 68 ns/term, against 134 for degree 57 under v6.6. But its dense path kept large temporaries that the per-group memory estimate didn't count: copies of each sector's X and Y from splitting heavy and light keys, int64→float64 copies of every chunk, the float64 result of each BLAS call, and a float accumulator. With 35 groups that was enough to run out of memory in degree 59.

**Fixes:**
- **Less memory.** The light keys now go through a C kernel that skips the heavy keys via a mask, instead of a copied matrix. One column-major copy of each matrix serves both the kernel and the dense chunks, which are built directly as float64. BLAS (`dgemm`, β=1) accumulates in place, and chunks are 1024 keys (`KMAT_DENSE_CHUNK`). Measured on a real N=16 bucket, the dense path's extra memory fell from 1.6× to 1.15× the size of the sector's matrices, and the C-only path now uses the same as SciPy. Speed is unchanged or slightly better.
- **Groups gated by measured memory.** When the planned total is near the budget, phase-B groups start one at a time, 15 s apart (`KMAT_PB_RAMP_S`). After each start the code measures what the running groups use and raises its per-group estimate if needed. It starts another group only while MemAvailable stays above max(8% of RAM, 16 GB). Groups that can't start yet run later; no work is lost.
- **Calibration.** The measured/estimated ratio is stored in `plan/kparts/bmem.json`, and nearby degrees use 1.2× that. The log line shows `at most N at once, measured X.XXx est.`.
- **Tests.** K is identical to the original builder for N=12–15 under the default, all keys dense, small buckets with tiny chunks, C kernel only, and pure SciPy. The builder's start-up self-test now also checks the masked kernel. (During development the masked kernel read a freed temporary; that's fixed, and v6.7, which computed your degree 58, never used the mask, so that degree is correct.)

**Restarting.** Copy `kmat.py` and `kdense.c` over the old ones and rerun the same command. Degrees up to 58 and 44 are kept, and degree 59 restarts.

## v6.7 (December 23): BLAS for phase B (kmat.py, new kdense.c, mps_big2.py, bench_b.py)
At N=21, phase B is ~95% of each K degree: ~160 ns/term, ~660 multiply-adds per loaded term, SciPy at ~1.9–2.1 ns each.
- **Heavy keys go to dense float64 BLAS.** These are the keys (α, β) used by many rows and columns of a sector: (rows using it / R)·(cols using it / C) ≥ ρ, default `KMAT_DENSE_RHO=0.03`. Keys are processed in chunks of 2048.
- **Exactness.** Every term is a non-negative integer, so all partial sums are bounded by the final entry. The dense path is used only when 2·bound < 2^53, where float64 arithmetic is exact; otherwise it falls back to integers.
- **The other keys** go to a small C kernel, `kdense.c`, that accumulates straight into the dense block (1.6× faster than SciPy on your data). It is compiled next to `kmat.py` on first use, never in /tmp. If it can't be compiled, SciPy is used.
- **BLAS threads.** The driver pins BLAS to one thread per process, so 36–60 workers don't each start 128 threads.
- **Measured on your live N=21 run** (degree 57, sector M=10, one bucket of 2.8×10⁷ terms): SciPy 34.8 s; C kernel 22.3 s; hybrid at ρ=0.03 10.7 s (3.3×), all identical.
- **Tests here:** K identical to the original builder for N=12–15 with the default; all keys dense (ρ=0); C kernel only (`KMAT_DENSE=0`); small buckets; pure SciPy (`KMAT_NO_C=1`).
- **Expected effect on the remaining N=21 K:** phase B ~2.5–3.3× faster, so about 5–6 days instead of ~12.
- **Switching.** Copy all four files. Stop the run right after any `K degree ...` line and restart with the same command; finished degrees are kept. The log's K builder line should say `v6.7`.
- **Tuning (optional).** `bench_b.py` now also times the production path for ρ = 0.02–0.2 on a live bucket. If a larger ρ is clearly faster, set `KMAT_DENSE_RHO` on the command line at a later restart.

## v6.6 (December 21): per-sector phase B, several work drives (only `kmat.py` changed)
- **Per-sector products.** Phase B used to multiply all rows by all columns of a degree, but K only uses pairs that share a sector M. Only about 26% of those pairs are useful at N=20, weighted by work. Each bucket now loads its terms once and multiplies each sector's rows by that sector's columns, accumulating straight into the K_M blocks.
  - Measured on a real N=16 bucket: 1.5× faster, identical blocks, half the dense memory. Expected 1.5–2× on phase B at N=20, and more groups now fit in memory.
  - K is identical to the original builder for N=12–15, and with small buckets in one or two groups.
- **Several work drives.** Set `KMAT_WORK=/mnt/nvme1/kwork,/mnt/nvme2/kwork`. Each degree's files are spread round-robin; tested with two directories, the reads split 2,986 to 2,880. The free-space check uses the combined room.
- **Memory under Slurm or containers.** The memory checks now take the cgroup limit into account (cgroup v1 or v2), not just `/proc/meminfo`.

## N=21 on a 128-core, 500 GB machine (projection)
| | N=20 (measured) | N=21 (estimate) |
|---|---|---|
| coproduct terms in K | 3.46×10¹² | ~2.2×10¹³ (×6.4; growth factor 5.76→5.97 for N=12→15, averaging 6.18 to N=20) |
| largest degree | 1.53×10¹¹ terms, ~2.4 TB work files | ~0.9×10¹² terms, **~14.5 TB**, needs two NVMe drives in `KMAT_WORK` |
| K time | ~36 h (v6.4 from scratch) | ~6–12 days with v6.6 |
| K as CSR (shared) | 18 GB | ~64 GB |
| primes | 18 (16 + 2), 28-bit | ~21 |
| Gram per prime (scratch) | ~15 GB | ~55 GB (×3.6), ~1.2 TB for 21 at once |
| per prime, uncontended, 2 threads | ~11,000 s | ~15–20 h (Gram flops ×6.5, K ×3.6) |
| prime phase | ~3 h (one round) | ~1–2 days (all at once, ~6 threads each) |
| left steps (transfer matrices) | 32 min | ~2–3 h |

Total: roughly 8–14 days. Everything checkpoints, so interruptions cost at most one K degree or one partial prime.

## v6.5 (December 21): 7× fewer primes
**What changed (only `mps_big2.py`).** The driver now reconstructs R_N = G_N / (N! (∏_{k<N} k!)²), which is an integer by the divisibility theorem (Lemma 1 of the algorithms write-up), and multiplies back.
- **Residues.** R_N mod p = (G_N mod p) · (N! (∏k!)²)⁻¹ mod p; every prime is far larger than N, so the inverse exists.
- **Tight bound.** The prime count comes from R_N ≤ (2N−1)!! ∏_{k<N} C(2k, k) (Lemma 4). Every exponent vector λ = π+ρ is majorized by 2δ, so ∏λ_i! ≤ ∏(2k)!. This is within 30 bits of the true size for N ≤ 20.
- **Effect.** N=20 needs 18 primes (16 + 2 check) instead of 119, and N=19 needs 15 instead of 95.
- **Compatibility.** Primes are still taken downwards from 2^bits, so the new set is a prefix of the old one, and finished residues are reused.
- **Old behaviour.** `--old-bound` sizes the prime set as before.

**Checks.** Fresh runs for N=12, 13, 14 with 8–9 primes reproduce the known values, the CRT is stable without the 2 check primes, and R_N lies within its bound. The log has a new line, `R_N = G/(N! (prod k!)^2) within its bound`.

**Free test on your N=20 run.** Rerun the same N=20 command in the same `--outdir`. The plan and all 119 residues are already there, so it only recombines, using the first 18 residues. It should print the same G as before. It rewrites `G_N20.json` with `primes_used: 18`.

## v6.4 (December 19): faster, low-memory coproducts
**What the degree-67 crash showed.** Degree 66 survived 120 coproducts at once at 16M terms each; degree 67 failed at about 109 at 18M. So each coproduct really needed about 250 bytes per term, not the 150 I measured.

**Root cause.** The C driver allocated room for 4,096 terms. When a coproduct was larger, which at N=20 is always, it computed the whole coproduct again at full size. So every coproduct was computed twice, and both passes built lrcalc's complete table.

**The fix (kcoprod3 in `kcoprod.c`):**
- **One pass,** with buffers grown in C.
- **Split over the left factor.** The coproduct is built as Δs_λ = Σ_α s_α ⊗ s_{λ/α} with `schur_skew`, one α at a time. Each unordered pair {α, β} is produced once: |α| > d/2, or |α| = d/2 with mask(α) ≤ mask(β). So lrcalc holds only one small skew at a time.
- **No copy before sorting.** Keys are sorted straight from the C buffers.

**Measured here:**
- **Exactness:** identical to lrcalc's coproduct (keys, values, conjugate keys) on 307 random partitions. K is identical to the original builder for N=12–15, both with the split and with `KMAT_SPLIT=0`.
- **Speed:** a 1.4M-term coproduct takes 1.4 s, against 5.4 s for one lrcalc pass, which was done twice before. That is about 7–8× faster in phase A.
- **Memory:** a full phase-A task peaks at 68–69 B/term and returns all of it afterwards (malloc_trim).

**Memory self-calibration.** Phase A records the lowest MemAvailable during each large degree and stores the measured bytes per term in `plan/kparts/amem.json`. Later nearby degrees use at least 1.25 × that measurement. Small degrees are ignored, because noise dominates them. The default is 100 B/term × 1.3.

**Expected at N=20 with `--kworkers 120`:** all 120 coproducts at once through about degree 75, and about 70 or more after that. The rest of K should take roughly 1–1.5 days, mostly phase B.

**Switching.** Copy both `kmat.py` and `kcoprod.c`; the C library recompiles itself on first use. The log should say `K builder v6.4: C coproduct encoder on, split one-pass`. `KMAT_SPLIT=0` switches back to one lrcalc call per coproduct, still in one pass.

## v6.3.3 (December 18): phase A sized by memory
**Problem.** With `--kworkers 120` at degree 66, memory reached 473 GB used, 29 GB available.
- **Size per worker.** A coproduct needs about 150 bytes per term at its peak (measured), and the average coproduct grows from 14.5M terms at degree 65 to 42M at degree 81. That's about 2.4 GB per worker at degree 66, rising to 6 GB.
- **Memory not released.** Most of that memory is lrcalc's many small allocations. On Linux, Python's allocator usually keeps such memory after it's freed, so each worker grows to the size of the largest coproduct it has handled so far.

**Fix.** K is identical for N=12–14; the throttle was checked by forcing a cap of 2.
- **Memory released.** Every worker returns freed memory to the system (`malloc_trim`) after every task.
- **Fewer coproducts at once when memory is short.** The number running at once is set per degree: 0.8 × MemAvailable / (195 B × predicted terms per coproduct). The prediction comes from the nearest finished degree in `terms.json`, plus 12% per degree. On a 500 GB machine with `--kworkers 120` that gives about 115 workers at degree 66, about 85 at 70, about 60 at 75 and about 48 at 80.
- **Backstop.** If MemAvailable drops below 5% of RAM, no new coproduct starts until a running one finishes.
- **Overrides:** `KMAT_A_MEM_GB` sets phase A's memory budget, `KMAT_A_BYTES_PER_TERM` the bytes per term (default 150), `KMAT_A_SAFETY` the safety factor (1.3).
- **Log.** The degree line now says how many coproducts ran at once and the predicted terms for each.

## v6.3.2 (December 18): phase A scheduling
At N=20, phase A (coproducts) is now about 70% of each degree's time, and its cost per term rises with degree.
- **One task at a time.** Coproducts are handed to workers one at a time instead of 8 at a time. Coproduct times vary by about 5× (mean to max, timed at N=17), so chunks of 8 left workers idle at the end of each degree. A simulation of the timed costs puts the loss at 4–7% of phase A. K is identical for N=12–14.
- **More K workers.** Since v6.3.1, phase B sets its concurrency from free memory, so `--kworkers` mainly speeds up phase A now. If the machine has spare physical cores and phase A's memory allows it, raise `--kworkers`. Check first:
  - `lscpu | grep -E "^CPU\(s\)|Thread|Core|Socket"` for physical versus logical cores;
  - `free -g` during a phase A for the memory currently in use.
- **When to restart.** Right after a high-degree `K degree ...` line; the low degree that follows takes only seconds. Only the degree in progress is lost.

## v6.3.1 (December 15): fixes for the N=20 crashes
**What went wrong with v6.3.** Its phase B ran one bucket group on every K worker at once. Each running group needs about 9 GB at N=20: about 70 bytes per loaded term (measured) × 67M terms per bucket, plus the dense blocks. With 54–64 workers that comes to 500–600 GB, so Linux killed a worker (`BrokenProcessPool`). When a run died, its workers kept running and writing into the degree's work folder, which made the next restart fail with `FileExistsError`. Leftover workers writing into a work folder on the home partition (when `KMAT_WORK` wasn't set) are the most likely cause of the `No space left` error as well.

**Changes.** K is identical to before for N=12–14.
- **Groups sized by memory.** Concurrent groups = (0.75 × MemAvailable) / (4.5 × dense block + 80 B × bucket terms). At N=20 that is roughly 35–40 groups on a 500 GB machine (v6.2 ran about 25). `KMAT_PB_GB` sets the memory budget explicitly. The log line shows the number of groups and the memory estimate.
- **Workers stopped on failure.** If anything fails during the K build, all workers are terminated before the error is reported. This was tested with a simulated disk-full error, and no processes were left.
- **One work folder per attempt.** Folders are named `N20_d056_<pid>`. Older attempts' folders for that degree are removed first, so a straggler can't collide with a restart.
- **Disk check.** At startup the log shows the work folder and its free space. Before each degree, the run stops with a clear message if there is less than 1.35 × 16 bytes × the largest degree so far. `KMAT_SKIP_SPACE_CHECK=1` overrides it.

**Before restarting:**
1. Make sure nothing from the old runs is still alive: `pgrep -af "mps_big2|kmat"`. If anything shows, run `pkill -f mps_big2` and check again.
2. Remove the work folders from earlier attempts: `rm -rf /mnt/nvme1/ocp_scratch/kwork/N20_d*` and `/mnt/nvme1/ocp_results/N20/plan/kwork`.
3. Start with the variable on the same line:
   `KMAT_WORK=/mnt/nvme1/ocp_scratch/kwork python3 mps_big2.py 20 --outdir /mnt/nvme1/ocp_results ...`
4. Watch `free -g` during the first degree's phase B. If it gets tight, set `KMAT_PB_GB=250` (or lower) on the same line.

## v6.3 (December 15): K builder keeps all K workers busy in phase B
**What your N=20 log showed.** The builder takes degrees outward from the middle (46, 47, 45, 48, 44, …), so every other degree is one step higher, and terms per coproduct grow about 17–25% per step on the upper side. Time is close to linear in terms: 180–200 ns per term (wall clock) for degrees 46–54.

**The problem I introduced in v6.2.** The 48 GB cap on dense bucket results allowed only about 24–26 buckets in flight at N=20, because each result is about 1 GB, counted twice. So in phase B only about 25 of your 64 K workers were busy.

**The fix.** Buckets are now dealt round-robin into groups, one group per worker. Each worker sums its group's products locally and returns a single dense block, so all K workers run at once. That is 64 transfers per degree instead of hundreds, with nothing queued in the parent.
- Memory: at most about 3 dense blocks per group, plus each bucket's own working arrays. At N=20 that is about 1 GB per block, so roughly 200 GB for 64 groups, plus the bucket arrays.
- `KMAT_PB_GB` (new default 200) caps the number of groups at KMAT_PB_GB / (2 × dense block size). To use fewer groups, lower it; for example, 95 gives about 48 groups at N=20.

**New log line format:** `... buckets in G groups; A 1234s B 5678s C 12s [cumulative]`. A is the coproducts, B the bucket products, C writing the blocks.

**Validated here.** K is identical to the original builder's for N=12, 13 and 14. That holds with default settings, with forced tiny buckets (many buckets per group) summed in 1 group, and with them summed in 2 groups. The output format is unchanged, so a run resumes from the finished blocks of a v6.2 run.

**Switching the running N=20.** The degree in progress is lost on a restart, because its coproducts are recomputed. Finished degrees are kept.
1. Wait for the next `K degree ...` line to appear, then stop the run right away.
2. Copy `kmat.py` over the old one.
3. Restart with the same command. Watch `free -g` through the first degree's phase B, and lower `KMAT_PB_GB` if memory gets tight.

**Correction to my v6.2 disk estimate.** The K work directory holds 16 bytes per term (key and value), so degree 54 used about 0.9 TB. Projected peak: about 2.3–2.6 TB around degrees 66–69. The directory is emptied after each degree.

**Projection for the rest of N=20** (fit to your 17 logged degrees; the fit reproduces them to 0.1%):

| | terms |
|---|---|
| done (17 degrees) | 0.32 × 10¹² |
| remaining, degrees 55–90 | 2.9–3.3 × 10¹² (largest around degrees 63–72, ~130–150 × 10⁹ each) |
| remaining, degrees 0–37 | 0.003 × 10¹² (minutes) |

At the v6.2 rate (190–200 ns/term), the rest takes about 6.5–7.5 days. How much v6.3 saves depends on the A/B split, which the new log line shows. If phase B is most of the time, up to roughly 2.5× on that part.

## N=20 (December 14)
**What changed since v6.1.** Only `kmat.py`. At N=20 the largest degree block in the K builder is 8,610 × 16,036, which is 1.1 GB dense (at N=19 it was 4,667 × 8,629, 0.32 GB). In phase B, each finished bucket returns a dense block of that size. With 64–96 K workers, the parent could have held over 200 GB of these at once. The builder now keeps at most `KMAT_PB_GB` gigabytes of bucket results in flight (default 48, counting both the worker's and the parent's copy). The result is unchanged. With the cap forced down to 1 MB, K is identical to the old builder's for N = 12, 13 and 14.

**Sizes at N=20** (computed from the plan structure, not measured):

| item | N=19 | N=20 |
|---|---|---|
| primes (incl. 2 check) | 95 | 107 |
| Gram scratch per prime in flight | 4.1 GB | ~15 GB |
| shared K (`plan/kcsr_*`) | ~5 GB | 17.7 GB (largest K_M 4.3 GB) |
| largest Gram degree block (cut N−1) | 1,667 | 2,934 |
| contraction RAM per thread | ~0.5 GB (est.) | ~1 GB (est.) |
| K builder work directory, largest degree | — | up to ~500 GB (est.) |

**Disk.** Put everything on NVMe. The plan directory lives under `--outdir`, and K's temporary files go to `KMAT_WORK` (default `<plan>/kwork`). Both are deleted when K is finished.

**Suggested command:**

    export KMAT_WORK=/nvme1/ocp/kwork
    python3 mps_big2.py 20 --outdir /nvme1/ocp/results --workers 54 --threads 2 \
            --kworkers 64 --scratch /nvme1/ocp --block-mb 256

- `--kworkers 64`: each K worker holds up to ~3 GB of terms (`KMAT_BUDGET_TERMS`) plus one 1.1 GB dense block. Add the 48 GB in-flight cap, and the peak should be about 350 GB. If `free -g` shows lots of headroom during the first degrees, you can restart with more K workers, since K resumes block by block.
- `--workers 54 --threads 2`: 107 primes in two rounds on 108 threads. Scratch is 54 × 15 GB ≈ 0.8 TB. RAM should be well under 200 GB plus the shared page cache. With 1–2 TB of NVMe free, `--workers 107 --threads 1` (one round) is also reasonable.
- **Time.** The per-prime cost grew 2.8× from N=14 to 15 on the small machine. If it grows 3–4× from N=19 to 20, expect about 1–1.5 h per prime with 2 threads, so roughly 2–3 h for the prime phase. K is now the larger unknown, because your N=19 log did not report its time. If you send that line (or the time between the `K builder v6` line and the first prime), I can scale it.
- Everything checkpoints. If memory gets tight, kill the run and restart with fewer workers; nothing finished is lost.

## v6.1 (December 14): fixes the out-of-memory crash at the start of the N=19 prime phase
**Cause.** In the final contraction, each prime worker loaded its own full copy of K_M. It then made several more temporary copies of comparable size: the 16-bit digit splits, Q = K·T, its parts, and a COO copy. K is 98% dense within its degree blocks. The largest K_M at N=19 is 1.2 GB, so this came to roughly 15–20 GB per worker, which at 48 workers is far more than 500 GB.

**Fix.**
- K_M is written once as plain .npy CSR arrays (`plan/kcsr_MM_*.npy`, about 5 GB in total at N=19). This happens automatically in the parent before the primes start. All workers memory-map the same files, so there is one shared copy in the page cache.
- The contraction now runs one left degree block at a time. Only that block's rows of K_M are copied, and Q is formed per block. With `--threads`, the threads split the blocks.

**Measured** (one prime; process peak including ~50 MB of Python and libraries):

| N | v6 | v6.1 |
|---|---|---|
| 13 | 61 MB | 55 MB |
| 14 | 85 MB | 63 MB |
| 15 | 164 MB | 90 MB |

The contraction's own share drops from about 110 MB to about 38 MB at N=15, and grows more slowly. From the largest blocks at N=19 (K rows ~1,700 × ~3,100, dense 1,700 × 1,700 products), I estimate the contraction needs roughly 0.5 GB per thread, so about 1–2 GB per worker in total. This is a calculation, not a measurement.

**Cost.** About 10–25% slower per prime at N ≤ 15, because K's rows are re-read for each transfer matrix. This is negligible next to the rest of the run.

**Validated.**
- Residues are identical to v4.2 for N = 5, 8, 11–15, with 1 and 2 threads.
- The driver reproduces the stored values for N = 12–14.
- SIGKILL during the contraction followed by a restart gives the exact result.
- The contraction checkpoint format (`b_contract.json`) is unchanged, so primes that were in their contraction when v6 crashed resume from where they were.

**Restarting your N=19.** Copy `mps_big2.py` over the old one and rerun. The finished K is reused; the parent first writes the kcsr files, which takes a few minutes. To be safe, watch memory through the first primes' contractions (the progress log shows `BR cut 18/18`, then the contraction):

    python3 mps_big2.py 19 --workers 32 --threads 2 --scratch /nvme1/ocp --block-mb 256

If memory stays comfortable, stop and restart with more workers, for example `--workers 48`. Checkpoints make this cheap.


## v6 (December 12): K builder rewritten (`kmat.py` + `kcoprod.c`)
With v5, the per-prime work is small, so building the coupling matrix K became the bottleneck. A profile showed that about 90% of the old builder's time was Python bookkeeping, not mathematics: encoding each coproduct term as a bitmask, and per-term loops. It also computed each partition's coproduct about 3 times, once per particle-number sector M it appears in. The new builder changes four things:
1. Each distinct partition's coproduct is computed once per degree, for all sectors together. Keys are canonical and independent of the sector.
2. A pair of conjugate partitions shares one lrcalc call, since c^{σ′}_{α′β′} = c^σ_{αβ}.
3. A small C driver (`kcoprod.c`, compiled with gcc on first use) calls liblrcalc directly and writes the keys as arrays, without creating Python objects per term. It runs a self-test against lrcalc's Python output at load time. If gcc or the library is missing, or the self-test fails, the builder falls back to pure Python automatically (correct, about 2× slower). The log line `K builder v6: C coproduct encoder on/OFF` says which path is in use.
4. X·diag(mult)·Yᵀ is formed out of memory, in key-range buckets, from per-partition files. Memory per K worker is capped by `KMAT_BUDGET_TERMS` (default 2^26 terms, about 3 GB) and no longer grows with N.

The output is the same `kparts/job_NNNNN.npz` files as before, so a partly built `kparts/` from the old builder is resumed: finished blocks are kept and only the rest is computed.

**Measured here** (2 workers; the old builder at 0.41 GB per worker, the new one at 1.04 GB at N=15):

| N | old K | new K | speedup | identical |
|---|---|---|---|---|
| 13 | 21.2 s | 4.3 s | 4.9× | yes |
| 14 | 136.3 s | 22.8 s | 6.0× | yes |
| 15 | 979.5 s | 191.4 s | 5.1× | yes |

**Also validated:**
- K is identical to the old builder's for N = 5, 8 and 11–15, with both the C path and the pure-Python path.
- Resume: the old builder finished 151 of 378 N=14 blocks, the new builder did the rest, and the final K is identical. A stale work directory was also removed.
- The full pipeline from scratch (plan with the new K, then the primes) reproduces the stored values for N = 12–14.
- `tests/k_compare.py N ...` repeats the comparison with the old builder on your machine.

**Switching your running N=19 (if it is still in the K phase):**
1. Stop the run.
2. Copy `kmat.py` and `kcoprod.c` next to `mps_big2.py`. `mps_big2.py` is unchanged from v5 apart from this note.
3. Rerun the same command with more K workers, and with the work directory on NVMe:

       KMAT_WORK=/nvme1/ocp/kwork python3 mps_big2.py 19 --workers 48 --threads 2 --kworkers 96 --scratch /nvme1/ocp --block-mb 256

   - Memory per K worker is now capped at about 3–4 GB (`KMAT_BUDGET_TERMS`), so 64–96 K workers should fit in 500 GB. The old builder needed about 20 GB per worker at N=19.
   - `KMAT_WORK` needs free space for one degree at a time: roughly 100–200 GB at N=19 (an estimate), and several times that at N=20.
   - Check that the log says `C coproduct encoder on`.
4. Expected effect: about 5× less CPU for K, and several times more K workers. The K phase should drop from the projected ~4 days to well under a day. This is a rough estimate from N ≤ 15 measurements.

If the run is already past K (in the primes), nothing changes.

## v5 (December 11): degree-blocked Gram matrices — details

Each basis polynomial L_S is homogeneous of degree |δ_M| + ΣS. The orbital weights are diagonal in monomials, so basis polynomials of different degree are exactly orthogonal. Every Gram sector is therefore block-diagonal by the key ΣS, and the transfer matrices and K respect these blocks. v5 stores only the diagonal blocks and does every product block by block. The modular arithmetic inside each block is the same as before.

**What changes.**
- The run is the same command as before; v5 is the default. `--dense` selects the v4.2 code.
- The plan (left steps and K) is unchanged, so an existing plan directory, including a K build that is still in progress, is reused.
- Finished primes in `primes_mirror/` are reused, because the residues are identical.
- When v5 resumes a prime that was in progress under v4.2, it deletes that prime's dense checkpoint files and restarts it in blocked form (logged in `progress.log`).
- Checkpointing, `--threads` and several `--scratch` drives work as in v4.2.
- A built-in check raises an error if a transfer matrix ever breaks the block structure.

**Measured here** (one prime, 1 thread; 2-core sandbox):

| N | v4.2 | v5 | speedup |
|---|---|---|---|
| 13 | 3.2 s | 1.2 s | 2.7× |
| 14 | 17.2 s | 2.1 s | 8× |
| 15 | 113.6 s | 5.9 s | 19× |
| 16 (sweeps only) | 127 s | 4.3 s | 30× |
| 17 (sweeps only) | — | 11.4 s | |

The v4.2 time at N=15 here is close to what your machine measured for v3 at N=15 (~115 s/prime), so these per-prime times should transfer roughly.

**Gram storage per prime** (exact, from the block sizes):

| N | v4.2 | v5 | reduction |
|---|---|---|---|
| 18 | 42 GB | 1.2 GB | 37× |
| 19 | 164 GB | 4.1 GB | 40× |
| 20 | 638 GB | 15 GB | 43× |

**Validation.**
- Residues are identical to v4.2 for N = 5, 8, 11–15, with 1 and 2 threads.
- The driver reproduces the stored values for N = 12–15.
- `tests/kill_resume_v5.sh`: SIGKILL during the mirrored sweep, and during the contraction, followed by a restart. Exact result, no leftover scratch.
- `tests/v42_to_v5.sh`: a v4.2 run is killed mid-sweep, then restarted with v5. Exact result; the stale dense files are removed.

**N=19 projection.**
- Extrapolating the per-prime times (sweeps grow about 2–2.7× per N, the contraction about 3.5–4×) gives roughly 15–40 minutes per prime on one core at N=19. v4.2 was projected at 3–5 days. Treat this as uncertain to a factor of a few.
- The prime phase should take hours rather than more than a week.
- The K build (unchanged, projected at about 4 days with 16 workers) is now the bottleneck.
- RAM per prime worker is dominated by the loaded K_M and the products with it, as before; the Gram blocks add at most about 4 GB, or almost nothing with `--scratch`.

**Restarting your N=19 run.**
1. Stop the running job.
2. Replace `mps_big2.py` with this version.
3. Rerun exactly the same command. K resumes from `plan/kparts/`; finished primes are kept; primes in progress restart in blocked form.

With v5's small memory footprint you can use more prime workers once K is done, e.g. `--workers 48 --threads 2`, keeping `--scratch`.

**Optional check first.** If the N=17 plan directory from the earlier run still exists, `python3 mps_big2.py 17 --workers 32 --scratch /nvme1/ocp` (K is already built) should finish in minutes and reproduce G_17 exactly. That is an end-to-end check of v5 at a size this sandbox could not reach.


## v4.2 (December 7): checkpoints and threads, for N=19
- **A killed run resumes where it stopped.** Rerun the same command with the same `--scratch` list and `--outdir`.
  - Finished primes are skipped, as before.
  - With `--scratch`, a prime that was killed partway resumes from its last completed sweep cut, or from its last completed contraction term. It does not start from zero.
  - K is now saved block by block in `plan/kparts/`, so a crash during the multi-day K build at N=19 loses only the blocks that were running.
  - Each prime's scratch folder is deleted only after its residue is saved in `primes_mirror/`.
- **`--threads T`** runs T threads inside each prime.
  - This works because SciPy/NumPy release the GIL during the sparse×dense products.
  - At startup the program prints a `thread check` speedup. If it is close to 1.0, your SciPy does not release the GIL: use more `--workers` and `--threads 1` instead.
  - Keep `workers × threads ≤ cores`.
- **Several scratch drives.** Use `--scratch /nvme1/s,/nvme2/s,/nvme3/s`. Primes are assigned to the drives round-robin, and each prime always goes to the same drive.
- **Progress log.** Each prime's progress is in `<scratch>/N<N>/<prime>/progress.log`, with one line per completed sweep cut and a timestamp.
- **Tested here:**
  - N=11–14 are exact, with 1, 2 and 4 threads, and the residues are identical.
  - Ran N=14 and killed the whole run with SIGKILL, once during the sweeps and once during the contraction, then restarted it. Both times the result matched the known value, and no scratch files were left behind.
  - A K build was interrupted at 40% and resumed. The K matrices were identical.
  - The code runs on Python 3.8 or later.

## N=19 on the 128-core / 500 GB machine
These numbers are extrapolated from N=16–18, so treat them as good to a factor of about 2:
- 95 primes.
- About 3–5 days per prime on 1 thread.
- About 190 GB of scratch per prime.
- About 8–12 GB of RAM per worker.
- K: about 1,500 core-hours at about 20 GB per K worker.

**1. Calibrate on N=17 first, with the same flags (a few hours):**

    python3 mps_big2.py 17 --workers 32 --threads 4 --kworkers 16 --scratch /nvme1/ocp --block-mb 256

- Check the `thread check` line.
- Note the per-prime time. N=19 will be roughly 30–50 times longer per prime.
- Check the result against `G_N17.json`.

**2. Run N=19:**

    python3 mps_big2.py 19 --workers 32 --threads 4 --kworkers 16 --scratch /nvme1/ocp,/nvme2/ocp,/nvme3/ocp --block-mb 256

- **K**, built with 16 workers (about 320 GB): roughly 4 days. It is resumable.
- **Primes**, run 32 at a time:
  - Peak scratch is about 32 × 190 GB ≈ 6 TB. That fits on one 14 TB drive.
  - A second or third drive spreads the I/O, so only add drives that are formatted and mounted.
  - RAM: about 32 × 12 GB ≈ 400 GB.
  - Time: three rounds of about 1–2.5 days each, depending on the thread speedup.
- **Total:** roughly 1–2 weeks.
- **If the machine reboots or anything dies:** rerun the same line.
- **If the thread check is below about 1.3:** use `--workers 40 --threads 1`. RAM is the limit, not cores.


## Measured at N=18 (v4.1, 128 cores / 500 GB / NVMe)
`python3 mps_big2.py 18 --workers 87 --kworkers 40 --scratch <nvme dir> --block-mb 512`
- Setup step 17: 62 s.
- K: 4.9 h, peaking at about 220 GB RAM.
- 84 primes, all running at once: about 14.5–15.4 h each, peaking at about 352 GB RAM (about 4.2 GB per worker).
- Total: 20.3 h.
- Result checks: the CRT is stable and the Γ=2 factor divides G.

## v4.1 (December 5, evening): setup fix for N=18
- **Box-restricted LR products.** The Littlewood–Richardson products in the transfer matrices are now restricted to the box while lrcalc computes them. Before, most terms were computed and then thrown away.
- **Compact worker results.** Workers return compact arrays, at most 2×workers results are in flight at once, and each matrix is written to disk as soon as it is complete.
- **Measured, N=15 setup:** 260 s → 27 s, and peak memory per worker 1.53 GB → 0.09 GB. The transfer matrices are byte-identical, so existing plan folders stay valid.
- **The N=18 crash:** at the last setup step, worker LR caches reached about 500 GB in total. That is now fixed.

## What's new in v4 (December 5)
- **No cut-N matrices.** The mirrored sweep's last step is folded into the contraction with K, so no Gram matrix of size C(N, N/2)² is ever formed. At N=18 that matrix would be 19 GB.
- **Blocked products.** The T·G·Tᵀ products run in row blocks (`--block-mb`, default 256), with no full-size temporaries.
- **`--scratch DIR`** keeps each prime's Gram sectors as memory-mapped files on fast disk; RAM then holds only the working blocks.
- **K in column chunks,** with a separate `--kworkers` setting for the K phase.
- **Measured at N=15, one prime, same speed as v3:**

| routine | anonymous memory per worker |
|---|---|
| v3 | 2.93 GB |
| v4 in RAM | 1.16 GB |
| v4 with `--scratch` | 0.53 GB |

- **Validated** exact at N=5, 8, 11, 12, 13, 14 (in RAM and with scratch), and at N=15 (one prime, all three routines agree).
- **Compatible.** v3 and v4 produce identical residues and share the plan and K files, so a run started with v3 can be stopped and resumed with v4 without losing finished primes.


`mps_big2.py` now uses the **mirrored method** by default, which comes out of the rank proof.
- Each prime runs two bottom-up sweeps that use the same transfer matrices:
  - one over the left basis, up to cut N−1;
  - one over the mirrored basis (orbital v weighted as orbital 2N−2−v), up to cut N.
- The two sweeps are joined by the closed-form coupling matrix K = (−1)^|σ| ⟨s_σ, s_τ′⟩₍₂₎, built once per N in `kmat.py`.
- Every matrix then has the size of the true Schmidt rank, at most C(N, N/2). The old top-down right environment grew to about 130,000 at N=16, about 20× larger.
- `--classic` keeps the old method for cross-checks.
- Validated: exact G_N for N = 5, 8, 11, 12, 13, 14 and 15 (all known values).
- Measured on a 2-core cloud box:

| N | method | time per prime | memory per prime worker |
|---|--------|----------------|-------------------------|
| 14 | classic | 85 s | 2.6 GB |
| 14 | mirror | 16 s | 0.97 GB |
| 15 | mirror | ~115 s | 3.2 GB (peak) |

Reusing an existing plan directory: the left transfer matrices are shared by both methods. A plan built by
version 2 (for example your N=16 run) is reused, and only K is added. The `right_*` files are not used by the
mirrored method and can be deleted.

## Setup (Linux / WSL2)
    pip install python-flint lrcalc numpy scipy        # add --user on a cluster, --break-system-packages on recent Ubuntu
Keep `mps_big2.py`, `exact_mps.py` and `primes.txt` together.

## Test (under a minute)
    python3 mps_big2.py 12 --workers 4
It must print three lines ending in `True`:
- `CRT stable ...`
- `Gamma=2 factor ... divides G`
- `matches the value computed earlier` (printed for N=12, 13, 14)

## One machine
    python3 mps_big2.py N --workers W
The result is written to `results/G_N<N>.json`.

## PACE Phoenix (Slurm)
    bash pace/submit.sh N ACCOUNT [QOS] [TASKS] [CPUS_PER_TASK] [MEM_PER_TASK] [HOURS]
This submits two jobs:
- **Plan job** (one node) builds the transfer matrices.
- **Array job** of TASKS tasks starts after the plan finishes. Each task runs CPUS_PER_TASK primes at a time.

The last task to finish combines the residues and writes `results/G_N<N>.json`.
- If any task dies, is preempted or times out, rerun the submit line. Finished primes are skipped, and the plan is reused because it is on disk.
- QOS `inferno` is charged to the account; `embers` is free backfill but preemptible.
- The plan step for N ≥ 16 needs a big-memory node, so edit `--mem` in `pace/plan.sbatch` (see the table).
- Example for N=16: `bash pace/submit.sh 16 <your gts-/gtris- account> inferno 16 4 128G 24`.

## Estimated cost (v4)

These are extrapolated from N=13–16. Time per prime has grown about 7× per step in N; your N=16 run took about 362 s per prime. Treat them as estimates to within a factor of 2.

| N  | primes | K, once (core-hours) | per prime (1 core) | RAM per worker, in RAM | RAM per worker, `--scratch` | scratch disk per worker |
|----|--------|----------------------|--------------------|------------------------|-----------------------------|-------------------------|
| 17 | 74     | ~25                  | ~45 min            | ~14 GB                 | ~1–2 GB                     | ~13 GB                  |
| 18 | 87     | ~190                 | ~5 h               | ~50 GB                 | ~2–5 GB                     | ~50 GB                  |

On the 128-core / 500 GB machine with NVMe:
- **N=17:**
  - In RAM: `--workers 32` (about 450 GB, tight).
  - Better: `--workers 74 --scratch /nvme/ocp_scratch`, so every prime runs at once in about an hour.
- **N=18:**
  - Run `python3 mps_big2.py 18 --workers 100 --kworkers 40 --scratch /nvme/ocp_scratch --block-mb 1024`.
  - K is built with 40 workers; each K worker may need about 8 GB.
  - All 87 primes then run at once, using about 4.4 TB of scratch.
  - Expect roughly half a day for the primes. They contend for memory bandwidth, so it will be slower than 5 h.
  - Larger `--block-mb` means fewer re-reads of the scratch files, at the cost of a few GB more RAM per worker.

## Files
- `mps_big2.py`: the program.
- `kmat.py`: the closed-form coupling matrix K (Littlewood–Richardson coproducts, exact int64 with an overflow check).
- `exact_mps.py`: transfer tensors (Laplace + Littlewood–Richardson).
- `primes.txt`: prime list used by `exact_mps.py`.
- `pace/`: Slurm scripts.
- `tests/`: the two kill-and-resume tests (`kill_resume.sh N PATTERN`, `kill_contract.sh`). They use paths under /tmp; edit the `cd` line for your copy.
- `proof/`: the proof that the Schmidt rank is C(l,M), with two checking scripts.
  - `cd proof; python3 coupling.py 6` checks the factorisation against the coefficients of Δ², using the bundled `parts_N.txt`.
  - `python3 gram_check.py 5` checks the closed form of the coupling matrix.
