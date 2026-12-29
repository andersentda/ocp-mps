# Changelog

Dates are December 2026. "K" is the coupling matrix built by `kmat.py`.

- **6.7.2** Phase B checks available memory in every worker before each bucket and waits if needed. Buckets are dealt to groups in shuffled order, and bucket edges are weighted by term count. The log reports real per-worker peak memory.
- **6.7.1** Lower phase-B memory: a masked C kernel, one shared CSC copy, and in-place BLAS accumulation.
- **6.7** Phase B sends heavy keys through float64 BLAS (exact below 2⁵³) and the rest through a C kernel (`kdense.c`). About 2× faster phase B at N = 21.
- **6.6** Phase B computes only the sector blocks K needs (about 26% of the union at N = 20). K scratch can span several drives (`KMAT_WORK` list). Memory limits are cgroup-aware.
- **6.5** Reconstructs R_N = G_N / (N!(∏k!)²) under its tight bound, so about 7× fewer primes (18 instead of 119 at N = 20). `--old-bound` restores the old sizing.
- **6.4** Split one-pass Schur coproducts via skew Schur functions; each coproduct is computed once instead of twice.
- **6.3–6.3.3** Phase-B groups with local accumulation keep all K workers busy. Phase A is sized by memory and self-calibrating. Leftover workers are stopped after a failure. Python 3.9 fixes.
- **6.1–6.2** K is shared between prime workers, and phase-B results in flight are capped (the N = 19 and N = 20 memory fixes).
- **6** K builder rewritten: phase A coproducts on disk, phase B bucketed sparse products, C coproduct encoder (`kcoprod.c`).
- **5** Degree-blocked Gram matrices, 2.7–19× faster per prime at N = 13–15.
- **4–4.2** No cut-N matrices, blocked products, `--scratch` memory-mapped Gram sectors, checkpoints after SIGKILL, `--threads`.
- **3** Mirrored method from the Schmidt-rank theorem: every matrix has the size of the true rank, about 20× smaller than the old right environment at N = 16. `--classic` keeps the old method.
