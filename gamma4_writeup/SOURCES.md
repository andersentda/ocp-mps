# How each citation was checked (December 7, 2026; CFT-MPS section added December 8)

Status labels:
- **V (primary)**: checked against the source text itself, online.
- **V (secondary)**: checked through another publication's citation of the same item.
- **M**: from memory, not checked. Please confirm these against your copy before submission.

## Macdonald, *Symmetric Functions and Hall Polynomials*, 2nd ed. (1995) — V (primary)
Checked against a scan of the 2nd edition (math.berkeley.edu/~corteel/MATH249/macdonald.pdf). Page numbers are the printed page headers.

| item | location |
|---|---|
| complement identity (λ_i+n−i, n−1+j−λ'_j) | Ch. I, eq. (1.7), p. 3 |
| s_λ = a_{λ+δ}/a_δ | Ch. I, eq. (3.1), p. 40 |
| ω(s_λ) = s_λ' | Ch. I, eq. (3.8), p. 42 (the scan's OCR drops the prime; standard statement) |
| z_λ = ∏ i^{m_i} m_i! | Ch. I, p. 24, just before (2.14) |
| ⟨p_λ,p_μ⟩ = δ z_λ | Ch. I, eq. (4.7), p. 64 |
| s_λ orthonormal | Ch. I, eq. (4.8), p. 64 |
| ω is an isometry | Ch. I, eq. (4.10), p. 64 |
| §4 starts p. 62, §5 starts p. 69, §9 starts p. 142 | contents and headers |
| definition of s_{λ/μ} and c^λ_{μν} | Ch. I, eqs. (5.1)–(5.3), p. 70 |
| ω(s_{λ/μ}) = s_{λ'/μ'} | Ch. I, eq. (5.6), p. 71 |
| s_{λ/μ} = 0 unless μ ⊂ λ | Ch. I, eq. (5.7), p. 71 |
| s_λ(x,y) = Σ s_{λ/μ}(x)s_μ(y); skew version | Ch. I, eqs. (5.9), (5.10), p. 72 |
| Littlewood–Richardson rule | Ch. I, eq. (9.2), p. 143 |

The conjugation identity c^{ν'}_{α'β'} = c^ν_{αβ} is not stated explicitly in the book. The papers derive it from (3.8), (4.10) and (5.6).

## Physics and combinatorics

**Téllez & Forrester, J. Stat. Phys. 97, 489–521 (1999)** — V (primary, arXiv:cond-mat/9904388)
- Monomial expansion: eqs. (2.4)–(2.7).
- Soft-disk Γ=4 partition function: eq. (2.26).
- Normalisation Z = (1/N!)∫e^{−βU}: §2.3.
- Table 5 (§3.2): free energies for N=3..10, 32 digits.
- **Our exact G_N reproduce all of Table 5's soft-disk Γ=4 column.**

**Téllez & Forrester (2012), doi:10.1007/s10955-012-0551-5, arXiv:1204.6003** — V (primary)
- N ≤ 14 at Γ=4,6,8 (abstract).
- They tabulate moments (Tables 3.1–5.1) but no partition functions or free energies.
- Journal volume and pages not checked; cited by DOI.

**Dyson 1962, J. Math. Phys. 3, 140–156**
- Conjecture C on p. 152 — V (secondary: Sills, citing Dyson p. 152).
- Gunson, J. Math. Phys. 3, 752 and Wilson, J. Math. Phys. 3, 1040 — V (secondary: Good's reference list).

**Good 1970, J. Math. Phys. 11, 1884** — V (primary PDF header).

**Hardy, Littlewood & Pólya, *Inequalities*, Theorem 368, p. 261** — V (secondary: Chong 1998; Day 1972).

**Horn & Johnson, *Matrix Analysis*, 2nd ed., Theorem 7.2.10, p. 441** (Gram matrix positive definite ⇔ vectors independent) — V (secondary: the Wikipedia "Gram matrix" footnote cites HJ 2013, p. 441, Thm 7.2.10).

**Nielsen & Chuang, Theorem 2.7 (Schmidt decomposition), §2.5** — V (secondary). The page is not given.

**Brualdi & Schneider, "Determinantal identities…"** — V (primary)
- §5 "Binet, Cauchy, and Laplace" begins on p. 775, confirmed from the page headers.
- Volume 52/53 and the page range 769–791 are M.

**Brent & Zimmermann, *Modern Computer Arithmetic*, §2.7 "Chinese Remainder Theorem"** — V (arXiv:1004.4710 contents).

**Saad, *Iterative Methods for Sparse Linear Systems*, §3.4 "Storage Schemes"** — V (contents). The page is 84 in the 1st edition; the 2nd-edition page was not checked.

**Schollwöck, Ann. Phys. 326, 96–192 (2011)** — V (journal header and arXiv contents)
- §4.1.1 "Singular value decomposition (SVD) and Schmidt decomposition".
- §4.2 "Overlaps, expectation values and matrix elements".

**Remaining entries, with checks:**
- Hermanns, Chandran, Regnault & Bernevig, PRB 84, 121309 (2011), title — V (APS accepted manuscript).
- Iblisdir, Latorre & Orús, PRL 98, 060402 (2007), title — V (ADS).
- Li & Haldane, PRL 101, 010504 (2008) — V (secondary: reference lists).
- Jancovici, PRL 46, 386 (1981) — V (secondary: Springer reference list).
- Ginibre, J. Math. Phys. 6, 440 (1965) — M.
- Vidal, PRL 91, 147902 (2003) — M.
- NumPy (Nature 585, 357–362, 2020) and SciPy (Nature Methods 17, 261–272, 2020) — M.
- lrcalc 2.1, Buch — V (author's site and PyPI).
- liblrcalc `schur_coprod` (C API of the same package, called by `kcoprod.c` in the v6 K builder) — V (function used directly; its output is checked against the Python `lrcalc.coprod` at load time, and K matches the old builder for N=5,8,11–15).
- liblrcalc `schur_skew` (same C API; signature checked against `liblrcalc.pxd` in the lrcalc 2.1 sdist, `schur_skew(outer, inner, rows, partsz)`), used by the v6.4 split coproduct — V (output checked against `lrcalc.coprod` on 307 random partitions; K identical for N=12–15).
- Split identity Δs_λ = Σ_α s_α⊗s_{λ/α} in §4.8: cited as Macdonald Ch. I eq. (5.9), p. 72, with (5.1)–(5.3), p. 70 — the same locations already verified for §3–4 above.
- Lean 4: de Moura & Ullrich, CADE-28, LNCS 12699, pp. 625–635 — V.
- mathlib: CPP 2020, doi:10.1145/3372885.3373830 — V (DOI). Pages not given.

## Added December 8: CFT matrix-product states (§5 of the algorithms write-up, §7 of the rank note)

**How the locations were checked.** The two browsers could not be reached, so I could not view the PDFs page by page. Each location below was cross-checked from two text sources:
- *Equation text and numbers:* ar5iv's HTML rendering of the arXiv LaTeX source, and the arXiv PDF text.
- *Zaletel–Mong pages:* the published PRB text (core.ac.uk/download/216168621.pdf), whose running footers 245305-1 … 245305-14 place each equation on a printed page.
- *Estienne et al. pages:* the arXiv v2 PDF text ("published version", 5 pp.). Page breaks were inferred from stray page numbers in the extracted text, so **each Estienne page number could be off by one**.

**Zaletel & Mong, PRB 86, 245305 (2012), arXiv:1208.4862** — V (primary text; printed pages from the published footers)

| item | location |
|---|---|
| per-particle MPS of Iblisdir et al. "results in a complexity b^N" | §I, p. 245305-2 |
| Laughlin state as CFT correlator | Eq. (6), p. 245305-3 |
| orbital-coefficient extraction | Eqs. (9)–(10), p. 245305-3 |
| unit cell of the MPS | Eq. (12), p. 245305-4 |
| zero mode V̂₀ = ∮ dw/(2πi) w⁻¹ V(w) | unnumbered, after Eq. (12), p. 245305-4 |
| U(δτ) = e^{−δτH} | Eq. (13), p. 245305-4 |
| B^m = U(δτ/2) e^{−i√ν φ₀/2} (V̂₀)^m/√(m!) e^{−i√ν φ₀/2} U(δτ/2) | Eq. (17), p. 245305-4 (text checked on ar5iv and the arXiv PDF) |
| V(w) = :e^{i√q φ(w)}: (Laughlin) | Eq. (18a), p. 245305-4 |
| finite cylinders: "truncate … using the vacuum of the CFT as a boundary condition" | §II.A, p. 245305-4 |
| "keeping only the χ most important states" | §III, p. 245305-5 |
| cost "scales exponentially only in the circumference" | §III, p. 245305-5 |
| χ ∼ e^{αcL/v}(cL/v)^{−1/2} | Eq. (31), p. 245305-6 |
| orbital and real-space counting "1, 1, 2, 3, 5, 7, 11" | §VI, Fig. 7 caption, p. 245305-8 |
| boson mode expansion and commutators | App. A, Eq. (A1), p. 245305-10 (oscillators normalised so that [a_n, a_m] = δ_{n+m}, with 1/√\|n\| in φ) |
| T^m, ⟨P,N\|V̂₀\|P′,N′⟩, A^n_{PP′} | Eqs. (A6), (A7), (A9), (A10), p. 245305-10 |
| T⁰, T¹ | Eqs. (A11a,b), p. 245305-11 |

**Estienne, Papić, Regnault & Bernevig, PRB 87, 161112(R) (2013), arXiv:1211.3353** — V (primary text); pages from arXiv v2, possibly ±1

| item | location |
|---|---|
| ⟨N_e√q\|V(z_{N_e})…V(z₁)\|0⟩ = Σ c_λ m_λ | Eq. (1), p. 1 |
| c_λ as a product of matrix elements ⟨α_j\|V(z_j)\|α_{j−1}⟩ | Eq. (2), p. 2 |
| ⟨α′\|V₀\|α⟩ = (1/2πi)∮(dz/z)⟨α′\|V(z)\|α⟩ | Eq. (3), p. 2 |
| φ(w) = φ₀ − i a₀ log w + i Σ_{n≠0} (1/n) a_n w^{−n}; [a_n, a_m] = n δ_{n+m,0}; [a_m, :e^{iβφ(z)}:] = β z^m :e^{iβφ(z)}: | Eq. (5) and surrounding text, p. 2 |
| \|Q,μ⟩ = ∏ a_{−μ_j}\|Q⟩ | Eq. (6), p. 2 |
| ⟨Q,μ\|Q′,μ′⟩ = z_μ δ δ | Eq. (7), p. 2 |
| ⟨Q′,μ′\| :e^{iβφ(z)}: \|Q,μ⟩ = z^{…} A_{μ′μ} δ_{Q′,Q+β} and A_{μ′μ} | Eqs. (8)–(9), p. 2 |
| B̃^m[j] = (B̃¹[j])^m/√(m!); site-independent B^m = e^{−iφ₀/(2√q)} V₀^m e^{−iφ₀/(2√q)}/√(m!) | unnumbered, p. 2 |
| "detect and drop all null-vectors before performing the Gram-Schmidt process" (Virasoro) | p. 3 |
| sphere and plane: B^{m_i}[i] = B^{m_i}/N(i), with N_i the norm of z^i | p. 4 |
| "So far the MPS description we have provided is exact." | p. 4 |
| P_max = "the maximum allowed value of P = \|λ\|+\|μ\|" | p. 4 |
| N = 24, P_max = 10 "only gives 40% of the" 6.2×10⁷ components; sphere convergence "strikingly slower" | Fig. 1 and text, p. 4 |

**Macdonald, additions** — V (primary, same 2nd-edition scan, printed page headers)
- Ch. I, eq. (4.1), p. 62: ∏(1−x_iy_j)^{−1} = Σ z_λ^{−1}p_λ(x)p_λ(y).
- Ch. I, eq. (4.3), p. 63: ∏(1−x_iy_j)^{−1} = Σ s_λ(x)s_λ(y).
- Ch. I, eq. (4.6), p. 63: dual bases ⇔ Σ u_λ(x)v_λ(y) = ∏(1−x_iy_j)^{−1}.
- Ch. VI, §10 ("Jack's symmetric functions"): begins p. 376. The α-scalar product ⟨p_λ,p_μ⟩_α = δ_{λμ} α^{ℓ(λ)} z_λ is displayed on p. 377 without an equation number, as the limit of Ch. VI, (1.4).

**Claims that are mine, not in either paper.**
- The isometry p_μ ↦ q^{ℓ(μ)/2} a_{−μ}\|Q⟩.
- The identification of our L_S, K and T̂ with the CFT left states, the Fock pairing and the site operators.
- The finite-size null-vector count.

These are proved in §7 of the rank note (Lemma 11, Proposition 12) from the cited equations. The conventions were checked exactly by `proof/cft_compare.py`.

**To confirm with the PDFs in hand before submission:**
- every Estienne et al. page number;
- whether the printed PRB 87, 161112(R) pagination (161112-1 … -5) matches arXiv v2, so that "p. 2" can become "p. 161112-2";
- the exact typography of Zaletel–Mong Eq. (A1), which the text extraction garbled.

## Added December 8: tensor-network (graphical) notation

**Penrose, "Applications of negative dimensional tensors"**, in *Combinatorial Mathematics and its Applications*, ed. D. J. A. Welsh, Academic Press, 1971, pp. 221–244 — V (bibliographic details from J. Baez's page hosting the paper, math.ucr.edu/home/baez/penrose/). This is the origin of the notation; we cite the paper as a whole, not a specific page.

**Orús, Ann. Phys. 349, 117–158 (2014), arXiv:1306.2164** — V (primary: ar5iv text and arXiv table of contents). Section, figure and page numbers refer to arXiv pages.

| item | location |
|---|---|
| tensors drawn as shapes with legs (scalar, vector, matrix, rank-3) | §4.1, Fig. 5 (§4.1 starts p. 8) |
| contraction by joining legs (matrix product, closed networks) | §4.1, Fig. 6, Eqs. (1)–(4) |
| trace of a product of 6 matrices | §4.1, Fig. 7 |
| MPS with open boundary conditions | §5.1, Fig. 11 (§5.1 starts p. 14; the figure's own page was not checked) |
| order of contractions for the scalar product of a finite MPS, starting from the left | §5.1.1, Fig. 17 |

**Schollwöck, Ann. Phys. 326, 96–192 (2011), arXiv:1008.3477** — V (primary: ar5iv)

| item | location |
|---|---|
| graphical representation of the A-matrices (ends and bulk of the chain) | §4.1, Fig. 6 |
| overlap ⟨φ\|ψ⟩, "running like a zipper through the chain" | §4.2, Fig. 21 |
| recursion C^[ℓ] = Σ_σ M̃^{σ†} C^[ℓ−1] M^σ | §4.2, Eq. (98) |

**The figures (TikZ sources in `figs/`) and where they appear.**
- *Algorithms write-up:*
  - Fig. 1: Δ² as an orbital MPS, with bond dimensions from the rank theorem.
  - Fig. 2: the Gram recursion as a weighted zipper (Schollwöck Eq. (98) with w_l(n) inserted).
  - Fig. 3: the v3 and v4 contractions, with the fold Q = K T̂ in v4.
  - Fig. 4: CFT bond (Fock space) compared with our box bond followed by the isometry J.
- *Rank note:*
  - Fig. 1(a): Proposition 8 (factorisation).
  - Fig. 1(b): K = D · (Fock pairing through J) · ω (Propositions 10 and 12).
- The shapes and colours are our own conventions, stated in the "Graphical notation" paragraph. The notation itself (shapes are tensors, lines are indices, joined lines are summed) is the cited one.

## Added December 11: entanglement section (§6 of the algorithms write-up)

**Haque, Zozulya & Schoutens, PRL 98, 060401 (2007), arXiv:cond-mat/0609263** — V (arXiv PDF text; locations given by section, since the extracted text had no page numbers)

| item | location |
|---|---|
| scaling law S_A = αL − γ + O(L⁻¹) | introduction, inline (not numbered) |
| "corresponds approximately to choosing a disk-shaped A block" (orbital block of the first l_A orbitals) | section "Orbital versus particle entanglement" |
| γ extracted from orbital partitions (m=3: −0.60 ± 0.13, against theory −0.55) | section "Extracting the topological entropy" |
| naive particle bound S_A ≤ log C(N_φ+1, n_A) | Eq. (1) |
| improved particle bound S_A ≤ log C(N_φ+1−(m−1)(n_A−1), n_A), "rigorously established" | Eq. (2). With m=2, N_φ=2(N−1), n_A=k this is log C(2N−k, k), exactly the particle-cut rank we computed (our observation). |

**Sterdyniak, Regnault & Bernevig, PRL 106, 100405 (2011), arXiv:1006.5435** — V (ar5iv)

| item | location |
|---|---|
| orbital-spectrum counting matches edge-mode counting, shown "on a case by case basis" in Li–Haldane 2008 and Regnault–Bernevig–Haldane 2009 | introduction, third paragraph |
| "The PES provides us with both the correct counting of, and the actual, quasihole eigenstates" | introduction, fourth paragraph |

**Li & Haldane, PRL 101, 010504 (2008), arXiv:0805.0332** — B (bibliographic). Cited only as the origin of the entanglement spectrum, through Sterdyniak et al.'s summary above.

**Bernevig & Haldane, PRL 100, 246802 (2008), arXiv:0707.3637** — V (arXiv text). Eq. (2): ψ_L^{(r)} = ∏(z_i−z_j)^r = J^{α_{1,r}}_{λ⁰(1,r)}. The text right after Eq. (2) defines "(k,r,N)-admissible" partitions (the generalized Pauli principle). For r=2, k=1 this means at most one particle in any two consecutive orbitals.

**JAX** (version 0.12.1) and **SciPy** L-BFGS-B, software citations.

**Results that are ours (scripts in `ent/`):**
- the exact middle-cut spectra for N=3–10 (Table 2);
- the orbital-subset ranks for N ≤ 6;
- the particle-cut ranks C(2N−k, k) for N ≤ 7;
- the rotation search (Table 4);
- the identity P(t) = N!·det[√((a+b)!) t_{a+b}], checked numerically for N ≤ 4 and derived by relabelling the double sum over permutations.

## Correction to an earlier statement
The program's check "N!∏k^{N−k} divides G" and the check "G(Γ=4)/G(Γ=2) is an integer" are the same statement, because ∏_{k=1}^{N−1} k! = ∏_{k=1}^{N−1} k^{N−k}. I earlier reported the second as an additional, stronger check; it is not. Lemma 1 of `gamma4_algorithms.tex` proves the divisibility, so it is a necessary condition, not an independent test.
