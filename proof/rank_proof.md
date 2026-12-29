# Proof of the orbital Schmidt-rank formula for Δ² (Γ=4 / bosonic Laughlin ν=1/2)

Status: complete proof, December 2026. Every identity used below was also checked by machine: `ocp/proof/coupling.py` (N=3..6) and `ocp/proof/gram_check.py` (N=3..5).

## Statement

Let ψ_N = ∏_{i<j}(z_i − z_j)², a symmetric polynomial whose orbitals (exponents) run over 0..2N−2, so L = 2N−1 orbitals. Cut the orbitals into [0,l) and [l,L). In the sector with M particles on the left, the Schmidt rank is the rank of ψ_N as a tensor in (symmetric polynomials in M variables) ⊗ (symmetric polynomials in N−M variables). Equivalently, it is the rank of the matrix C[α,β] = c_{α∪β}, where Δ² = Σ c_λ m_λ. Positive orbital normalisations (disk, sphere, our Γ=4 weights) multiply rows and columns by nonzero numbers, so they do not change the rank.

**Theorem.** For 1 ≤ l ≤ N−1 and 0 ≤ M ≤ l, the Schmidt rank in sector M is C(l, M). Sectors with M > l are empty. The total rank is therefore 2^l, and by mirror symmetry it is 2^{L−l} for l ≥ N, so rank = 2^{min(l, L−l)}. Because the explicit basis below is homogeneous, the number of Schmidt vectors at fixed angular momentum is the coefficient of the Gaussian binomial [l choose M]_q.

This is the m=2 case of the counting conjectured by Hermanns, Chandran, Regnault and Bernevig (PRB 84, 121309 (2011), arXiv:1009.4199), which had been checked numerically but not proved.

## Notation

- x = (x_1..x_M) are the left particles and y = (y_1..y_{N−M}) the right particles.
- For a set S = {s_1 < … < s_k}, a_S = det[x_j^{s_i}]. δ_k = {0,…,k−1}, so a_{δ_k} is the Vandermonde determinant.
- σ(S) = (s_k − (k−1), …, s_1 − 0) is the partition of S. It is a bijection from k-subsets of [0,n) to partitions in the k × (n−k) box, and s_σ = a_{σ+δ}/a_δ.
- P_l keeps the monomials whose exponents are all < l. Q_l keeps the monomials whose exponents are all ≥ l.
- The sector-M state is ψ_{l,M}(x;y) = (P_l ⊗ Q_l) Δ²(x,y).
- c^ν_{αβ} are Littlewood–Richardson coefficients.

## Step 0: Laplace expansion

Expanding the N×N Vandermonde determinant along the M columns belonging to x gives
a_{δ_N}(x,y) = Σ_{A ⊂ [0,N), |A|=M} ε_A · a_A(x) · a_{A^c}(y), with ε_A = ε_0 (−1)^{|σ(A)|}.
Hence
Δ² = Σ_{A,B} ε_A ε_B · [a_A a_B](x) · [a_{A^c} a_{B^c}](y).

## Step 1: left side

Multiply s_α s_β = Σ_ν c^ν_{αβ} s_ν through by a_δ² to get a_A a_B = a_{δ_M} Σ_ν c^ν_{σ(A)σ(B)} a_{ν+δ_M}.

Every monomial of a_{δ_M} a_K contains some x_j^{max K + d} with d ≥ 0. So P_l(a_{δ_M} a_K) = 0 unless K ⊂ [0,l).

Define L_S = P_l(a_{δ_M} a_S) for S ⊂ [0,l), |S| = M. Then
P_l(a_A a_B) = Σ_S c^{σ(S)}_{σ(A)σ(B)} L_S.
This already proves the upper bound rank ≤ C(l,M).

## Step 2: right side, by mirroring

Let ι act on each y-variable by y^d ↦ y^{2N−2−d}.
- ι is multiplicative across the two factors: ι(fg) = ι′(f) ι′(g), where ι′ sends y^d ↦ y^{N−1−d}.
- ι′(a_K) = ± a_{N−1−K}, with a sign that depends only on |K|.
- ι ∘ Q_l = P_{l′} ∘ ι, with l′ = L − l = 2N−1−l.

Put A′ = N−1−A^c. The boundary path of σ(A), read backwards with its steps swapped, gives the transpose, so σ(A′) = σ(A)^T. Then
ι Q_l(a_{A^c} a_{B^c}) = ± P_{l′}(a_{A′} a_{B′}) = ± Σ_T c^{σ(T)}_{σ(A)^T σ(B)^T} L′_T,
where L′_T = P_{l′}(a_{δ_{N−M}} a_T) for T ⊂ [0,l′), |T| = N−M. The L′_T are the left basis of the same problem with N−M particles at cut l′.

Combining Steps 0–2, (1⊗ι) ψ_{l,M} = ± Σ_{S,T} K[S,T] L_S(x) L′_T(y), with
K[S,T] = Σ_{A,B} (−1)^{|σ(A)|+|σ(B)|} c^{σ(S)}_{σ(A)σ(B)} c^{σ(T)}_{σ(A)^T σ(B)^T}.
`coupling.py` checks this factorisation C = U K U′ᵀ against the actual coefficients c_λ of Δ² for every cut and sector at N = 3..6.

## Step 3: independence lemma

**Lemma.** For any n, k, the polynomials L_S = P_n(a_{δ_k} a_S), over S ⊂ [0,n) with |S| = k, are linearly independent.

**Proof.**
1. Let e(S) be the anti-aligned sum, e_i = s_i + (k − i): the i-th smallest element of S is paired with the i-th largest element of δ_k. Then e is nondecreasing, and S can be read back from it (s_i = e_i − k + i), so S ↦ e(S) is injective. Since s_i ≤ n−1−(k−i), every e_i ≤ n−1, so P_n keeps this monomial.
2. Every monomial of a_S a_δ has exponent multiset {s_{π(j)} + ρ(j)}.
   - For a strictly convex f, the sum Σ f(exponents) is minimised exactly by the anti-aligned pairing: any aligned pair can be swapped to strictly lower it.
   - Equal multisets give equal Σ f. So a monomial with multiset e(S) arises only from the anti-aligned matching.
   - Its coefficient is therefore ±∏_v m_v(e)!, which is nonzero (m_v counts repeated exponents).
3. Rearrangement majorisation (a↑ + b↓ ≺ a + Pb) shows that x^{e(S)} can occur in L_{S′} only when e(S′) ≺ e(S). Degrees must also match.
4. Hence the matrix [coefficient of x^{e(S)} in L_{S′}] is triangular in a linear extension of majorisation, with nonzero diagonal. ∎

## Step 4: the coupling matrix is a Gram matrix

Write σ = σ(S) and τ = σ(T). Three facts simplify K:
- **(i) Conjugation.** ω-symmetry gives c^τ_{α^Tβ^T} = c^{τ^T}_{αβ}.
- **(ii) Constant sign.** c^σ_{αβ} ≠ 0 forces |α| + |β| = |σ|, so the sign is (−1)^{|σ|}.
- **(iii) No box restriction.** c^σ_{αβ} ≠ 0 forces α, β ⊂ σ. Also σ ⊂ M×(l−M) ⊂ M×(N−M), because l ≤ N. So summing over A, B (that is, over α, β in the M×(N−M) box) is the same as summing over all partitions.

Therefore
**K[σ,τ] = (−1)^{|σ|} Σ_{α,β} c^σ_{αβ} c^{τ^T}_{αβ} = (−1)^{|σ|} ⟨s_σ, s_{τ^T}⟩₍₂₎.**
Here ⟨f,g⟩₍₂₎ = ⟨f(x,y), g(x,y)⟩ on Λ⊗Λ, which in the power-sum basis reads ⟨p_μ, p_ν⟩₍₂₎ = δ_{μν} z_μ 2^{ℓ(μ)}. Equivalently, ⟨s_σ, s_ρ⟩₍₂₎ = Σ_{μ ⊢ d} χ^σ_μ χ^ρ_μ 2^{ℓ(μ)}/z_μ. This form is positive definite, and K is block-diagonal in degree d = |σ| = |τ|. `gram_check.py` checks the closed form against the definition entry by entry (629 entries, N=3..5).

## Step 5: conclusion

- **Rows and columns.** The rows of K are σ ⊂ M×(l−M), which gives C(l,M) of them. The columns are τ ⊂ (N−M)×(l′−N+M), that is ρ = τ^T ⊂ (N−1−l+M)×(N−M).
- **The row box fits in the column box.** For l ≤ N−1 we have M ≤ N−1−l+M and l−M ≤ N−M, so every row label σ also appears as a column label ρ.
- **Nonzero minor.** The square block K[σ, ρ = σ′] equals diag((−1)^{|σ|}) × (a principal submatrix of a positive-definite Gram matrix). It is nonsingular, so rank K = C(l,M).
- **Right functions are independent.** The L′_T are independent by the Lemma (applied with n = l′, k = N−M). So the right Schmidt functions R_S = Σ_T K[S,T] L′_T are independent.
- **Left functions are independent.** The L_S are independent by the Lemma.
- **Result.** Hence rank ψ_{l,M} = C(l,M). ∎

`coupling.py` also confirms rank K = C(l,M) for every cut l ≤ N−1 and every sector, N = 3..6.

## Remarks

- **Why l ≤ N−1 is needed.** It is exactly the condition for the row box to sit inside the column box. Past the middle the roles of the two sides swap, which is the mirror image of the same argument.
- **What failed first.** The first attempt tried to exhibit a nonsingular square submatrix of C indexed by explicit monomials, using either anti-aligned right configurations or mirrored minimal monomials. It is singular from N = 6 on (for example l=5, M=2: rank 8 < 10). Choosing single monomials on the right side does not work; the Gram structure of K is what does.
- **Momentum resolution.** L_S is homogeneous of degree |σ(S)| + M(M−1). Its momentum distribution is therefore the q-binomial, as observed numerically.
- **Algorithmic corollary.** The Schmidt decomposition is explicit: ψ = Σ_{σ,τ} (−1)^{|σ|}⟨s_σ, s_{τ^T}⟩₍₂₎ · L_σ ⊗ ι(L′_τ).
  - The current code builds the right environment top-down, in a spanning set that is about twice the rank. At N=13 the middle cut uses 7920 vectors against 2^12 = 4096.
  - A second bottom-up sweep in mirrored variables (weights v ↦ 2N−2−v), joined at cut N−1 through the closed-form K, would work at exactly the rank on both sides.
