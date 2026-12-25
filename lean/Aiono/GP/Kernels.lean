module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.Data.Nat.Choose.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Positive semidefinite kernel closure, exact binomial linear basis (`_build_linear_basis`), and exact homoscedastic diagonal-nugget split (`_sample_basis_modulated`) mirroring `aiono/offline/gp_bank.py`. -/

open Finset Matrix
open scoped Matrix

@[expose] public section

namespace Aiono.GP

/-! ## Symmetric PSD Matrix and Kernel Closure -/

/-- Sum of two positive semidefinite real matrices is positive semidefinite. -/
theorem psd_add {n : Type*} {A B : Matrix n n ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) : (A + B).PosSemidef :=
  hA.add hB

/-- Nonnegative scalar multiple of a positive semidefinite real matrix is positive semidefinite. -/
theorem psd_smul_nonneg {n : Type*} {c : ℝ} {A : Matrix n n ℝ}
    (hc : 0 ≤ c) (hA : A.PosSemidef) : (c • A).PosSemidef :=
  hA.smul hc

/-- Nonnegative linear combination of positive semidefinite real matrices is positive semidefinite. -/
theorem psd_sum_nonneg {ι n : Type*} (s : Finset ι) (w : ι → ℝ) (K : ι → Matrix n n ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hK : ∀ i ∈ s, (K i).PosSemidef) :
    (∑ i ∈ s, w i • K i).PosSemidef :=
  Matrix.posSemidef_sum s fun i hi => (hK i hi).smul (hw i hi)

/-- Schur / Hadamard product of positive semidefinite real matrices is positive semidefinite
(reusing Mathlib's `Matrix.PosSemidef.hadamard`). -/
theorem psd_hadamard {n : Type*} {A B : Matrix n n ℝ}
    (hA : A.PosSemidef) (hB : B.PosSemidef) : (A ⊙ B).PosSemidef :=
  hA.hadamard hB

/-- Real Gram matrix `Φᵀ * Φ` is always positive semidefinite. -/
theorem psd_transpose_mul_self {m n : Type*} [Fintype m] (Φ : Matrix m n ℝ) :
    (Φᵀ * Φ).PosSemidef := by
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_conjTranspose_mul_self Φ

/-- Diagonal congruence `diag(f) * K * diag(f)` preserves positive semidefiniteness. -/
theorem psd_diag_conj {n : Type*} [Fintype n] [DecidableEq n]
    {K : Matrix n n ℝ} (hK : K.PosSemidef) (f : n → ℝ) :
    (Matrix.diagonal f * K * Matrix.diagonal f).PosSemidef := by
  have h := hK.conjTranspose_mul_mul_same (Matrix.diagonal f)
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.diagonal_transpose] using h

/-- Nonnegative diagonal matrix is positive semidefinite. -/
theorem psd_diagonal_nonneg {n : Type*} [DecidableEq n] {d : n → ℝ} (hd : ∀ i, 0 ≤ d i) :
    (Matrix.diagonal d).PosSemidef :=
  Matrix.PosSemidef.diagonal hd

/-- The all-ones matrix is positive semidefinite (rank-1 Gram matrix of the all-ones row). -/
theorem psd_ones (n : Type*) : (Matrix.of (fun (_ _ : n) => (1 : ℝ))).PosSemidef := by
  have h := psd_transpose_mul_self (Matrix.of (fun (_ : Fin 1) (_ : n) => (1 : ℝ)))
  have heq :
      (Matrix.of (fun (_ : Fin 1) (_ : n) => (1 : ℝ)))ᵀ *
        Matrix.of (fun (_ : Fin 1) (_ : n) => (1 : ℝ)) =
      Matrix.of (fun (_ _ : n) => (1 : ℝ)) := by
    ext i j
    simp [Matrix.mul_apply]
  rwa [heq] at h

/-- Entrywise (Hadamard) matrix power `A^{⊙ k}` with `A^{⊙ 0} = 1 1ᵀ`. -/
def hadamardPow {n : Type*} (A : Matrix n n ℝ) : ℕ → Matrix n n ℝ
  | 0 => Matrix.of (fun _ _ => 1)
  | k + 1 => A ⊙ hadamardPow A k

@[simp]
theorem hadamardPow_apply {n : Type*} (A : Matrix n n ℝ) (k : ℕ) (i j : n) :
    hadamardPow A k i j = A i j ^ k := by
  induction k with
  | zero => simp [hadamardPow]
  | succ k ih =>
    simp [hadamardPow, Matrix.hadamard_apply, ih, pow_succ']

theorem psd_hadamardPow {n : Type*} {A : Matrix n n ℝ} (hA : A.PosSemidef) (k : ℕ) :
    (hadamardPow A k).PosSemidef := by
  induction k with
  | zero => exact psd_ones n
  | succ k ih => exact hA.hadamard ih

/-- A real kernel `k : X → X → ℝ` is positive semidefinite if every finite Gram matrix is PSD. -/
def IsPSDKernel {X : Type*} (k : X → X → ℝ) : Prop :=
  ∀ (n : ℕ) (t : Fin n → X), (Matrix.of (fun i j => k (t i) (t j))).PosSemidef

theorem isPSDKernel_const_nonneg {X : Type*} {c : ℝ} (hc : 0 ≤ c) :
    IsPSDKernel (fun (_ _ : X) => c) := by
  intro n t
  have heq : Matrix.of (fun (_ _ : Fin n) => c) = c • Matrix.of (fun (_ _ : Fin n) => (1 : ℝ)) := by
    ext i j; simp
  rw [heq]
  exact (psd_ones (Fin n)).smul hc

theorem isPSDKernel_add {X : Type*} {k₁ k₂ : X → X → ℝ}
    (h₁ : IsPSDKernel k₁) (h₂ : IsPSDKernel k₂) :
    IsPSDKernel (fun x y => k₁ x y + k₂ x y) := by
  intro n t
  exact (h₁ n t).add (h₂ n t)

theorem isPSDKernel_smul_nonneg {X : Type*} {c : ℝ} {k : X → X → ℝ}
    (hc : 0 ≤ c) (hk : IsPSDKernel k) :
    IsPSDKernel (fun x y => c * k x y) := by
  intro n t
  exact (hk n t).smul hc

theorem isPSDKernel_sum_nonneg {ι X : Type*} (s : Finset ι) (w : ι → ℝ) (k : ι → X → X → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hk : ∀ i ∈ s, IsPSDKernel (k i)) :
    IsPSDKernel (fun x y => ∑ i ∈ s, w i * k i x y) := by
  intro n t
  have heq :
      Matrix.of (fun a b => ∑ i ∈ s, w i * k i (t a) (t b)) =
        ∑ i ∈ s, w i • Matrix.of (fun a b => k i (t a) (t b)) := by
    ext a b
    simp [Matrix.sum_apply]
  rw [heq]
  exact psd_sum_nonneg s w _ hw (fun i hi => hk i hi n t)

theorem isPSDKernel_mul {X : Type*} {k₁ k₂ : X → X → ℝ}
    (h₁ : IsPSDKernel k₁) (h₂ : IsPSDKernel k₂) :
    IsPSDKernel (fun x y => k₁ x y * k₂ x y) := by
  intro n t
  exact (h₁ n t).hadamard (h₂ n t)

theorem isPSDKernel_pow {X : Type*} {k : X → X → ℝ} (hk : IsPSDKernel k) (m : ℕ) :
    IsPSDKernel (fun x y => k x y ^ m) := by
  induction m with
  | zero => simpa using isPSDKernel_const_nonneg (X := X) (c := 1) (by norm_num)
  | succ m ih =>
    simpa [pow_succ] using isPSDKernel_mul ih hk

/-! ## Exact Binomial Linear Basis (`gp_bank.py::_build_linear_basis`) -/

/-- Base linear covariance matrix `(t_i t_j + 1/4)`. -/
noncomputable def linearBaseMatrix {n : ℕ} (t : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of (fun i j => t i * t j + (1 / 4 : ℝ))

/-- Exact `m`-th power linear covariance matrix `((t_i t_j + 1/4)^m)`. -/
noncomputable def linearPowMatrix {n : ℕ} (m : ℕ) (t : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of (fun i j => (t i * t j + (1 / 4 : ℝ)) ^ m)

theorem linearPowMatrix_eq_hadamardPow {n : ℕ} (m : ℕ) (t : Fin n → ℝ) :
    linearPowMatrix m t = hadamardPow (linearBaseMatrix t) m := by
  ext i j
  simp [linearPowMatrix, linearBaseMatrix]

/-- Exact binomial factor matrix `Φ_m ∈ ℝ^{(m+1) × n}` matching `_build_linear_basis(t_norm, degree=m)`. -/
noncomputable def linearBasisMatrix {n : ℕ} (m : ℕ) (t : Fin n → ℝ) :
    Matrix (Fin (m + 1)) (Fin n) ℝ :=
  Matrix.of (fun k i =>
    Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val)) * t i ^ k.val)

/-- Exact binomial expansion of `(t_i t_j + 1/4)^m`. -/
theorem linear_base_pow_eq_binomial_sum (m : ℕ) (ti tj : ℝ) :
    (ti * tj + (1 / 4 : ℝ)) ^ m =
      ∑ k : Fin (m + 1),
        (Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val) * ti ^ k.val * tj ^ k.val := by
  rw [add_pow]
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [mul_pow]
  ring

/-- Exact Gram factorization `((t_i t_j + 1/4)^m) = Φ_mᵀ * Φ_m`. -/
theorem linearPowMatrix_eq_gram {n : ℕ} (m : ℕ) (t : Fin n → ℝ) :
    linearPowMatrix m t = (linearBasisMatrix m t)ᵀ * linearBasisMatrix m t := by
  ext i j
  simp only [linearPowMatrix, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply,
    linearBasisMatrix]
  rw [linear_base_pow_eq_binomial_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hnn : 0 ≤ (Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val) := by positivity
  have hsqrt :
      Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val)) *
        Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val)) =
      (Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val) :=
    Real.mul_self_sqrt hnn
  calc
    (Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val) * t i ^ k.val * t j ^ k.val
      = (Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val)) *
          Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val))) *
          t i ^ k.val * t j ^ k.val := by rw [hsqrt]
    _ = (Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val)) * t i ^ k.val) *
          (Real.sqrt ((Nat.choose m k.val : ℝ) * (1 / 4 : ℝ) ^ (m - k.val)) * t j ^ k.val) := by
        ring

/-- Every power `(t_i t_j + 1/4)^m` yields a positive semidefinite matrix for all `m : ℕ`. -/
theorem linearPowMatrix_posSemidef {n : ℕ} (m : ℕ) (t : Fin n → ℝ) :
    (linearPowMatrix m t).PosSemidef := by
  rw [linearPowMatrix_eq_gram]
  exact psd_transpose_mul_self (linearBasisMatrix m t)

/-- Every power `(t_i t_j + 1/4)^m` has rank at most `m + 1` for all `m : ℕ`. -/
theorem linearPowMatrix_rank_le {n : ℕ} (m : ℕ) (t : Fin n → ℝ) :
    (linearPowMatrix m t).rank ≤ m + 1 := by
  rw [linearPowMatrix_eq_gram, Matrix.rank_transpose_mul_self]
  simpa [Fintype.card_fin] using Matrix.rank_le_card_height (linearBasisMatrix m t)

/-! ## Exact Diagonal-Nugget Split (`gp_bank.py::_sample_basis_modulated`) -/

/-- Column-wise (per-time-step) squared basis norm `q_i = ∑_r F_{r, i}^2` (mirrors `q_diag = basis.square().sum(dim=0)`). -/
def basisDiagNormSq {R n : ℕ} (F : Matrix (Fin R) (Fin n) ℝ) (i : Fin n) : ℝ :=
  ∑ r : Fin R, F r i ^ 2

theorem basisDiagNormSq_nonneg {R n : ℕ} (F : Matrix (Fin R) (Fin n) ℝ) (i : Fin n) :
    0 ≤ basisDiagNormSq F i :=
  Finset.sum_nonneg fun r _ => sq_nonneg (F r i)

/-- Exact homoscedastic diagonal-nugget split identity (mirrors `gp_bank.py::_sample_basis_modulated`,
`q_diag`/`q_max`/`delta` at lines `464–466` and `resid_var` at `522–525`):
`∑_r D_r (K + δ I) D_r + diag(σ² - δ q) = (Fᵀ F) ⊙ K + σ² I` where `D_r = diag(F_{r, ·})`. -/
theorem diagonal_nugget_identity {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) (K : Matrix (Fin n) (Fin n) ℝ) (δ σsq : ℝ) :
    (∑ r : Fin R,
        Matrix.diagonal (F r) * (K + δ • (1 : Matrix (Fin n) (Fin n) ℝ)) *
          Matrix.diagonal (F r)) +
      Matrix.diagonal (fun i => σsq - δ * basisDiagNormSq F i) =
      (Fᵀ * F) ⊙ K + σsq • (1 : Matrix (Fin n) (Fin n) ℝ) := by
  ext i j
  have hterm (r : Fin R) :
      (Matrix.diagonal (F r) * (K + δ • (1 : Matrix (Fin n) (Fin n) ℝ)) *
          Matrix.diagonal (F r)) i j =
        F r i * (K i j + if i = j then δ else 0) * F r j := by
    rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
    simp [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, mul_assoc]
  simp only [Matrix.add_apply, Matrix.sum_apply, hterm, Matrix.diagonal_apply,
    Matrix.hadamard_apply, Matrix.mul_apply, Matrix.transpose_apply,
    Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte, mul_one, basisDiagNormSq]
    have hsplit :
        (∑ r : Fin R, F r i * (K i i + δ) * F r i) =
          (∑ r : Fin R, F r i * F r i) * K i i + δ * ∑ r : Fin R, F r i ^ 2 := by
      rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun r _ => ?_
      ring
    rw [hsplit]
    ring
  · simp only [hij, ↓reduceIte, add_zero, mul_zero]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun r _ => ?_
    ring

/-- Residual diagonal variance `σ² - δ q_i` is nonnegative whenever `δ q_i ≤ σ²` (including `q_i = 0`). -/
theorem residual_diag_nonneg {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) {δ σsq : ℝ}
    (hbound : ∀ i : Fin n, δ * basisDiagNormSq F i ≤ σsq) (i : Fin n) :
    0 ≤ σsq - δ * basisDiagNormSq F i :=
  sub_nonneg.mpr (hbound i)

/-- The exact zero-basis point `q_i = 0` always preserves the full noise variance `σ²`. -/
theorem residual_diag_of_zero_basis {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) (δ σsq : ℝ) {i : Fin n}
    (hq : basisDiagNormSq F i = 0) :
    σsq - δ * basisDiagNormSq F i = σsq := by
  simp [hq]

/-- Exact `δ` selection formula from `gp_bank.py::_sample_basis_modulated` (line `466`):
`delta = 0.5 * σ² / q_max` if `σ² > 0` and `q_max > 0`, else `0`. -/
noncomputable def gpBankDelta (σsq qmax : ℝ) : ℝ :=
  if 0 < σsq ∧ 0 < qmax then σsq / (2 * qmax) else 0

theorem gpBankDelta_nonneg {σsq qmax : ℝ} : 0 ≤ gpBankDelta σsq qmax := by
  unfold gpBankDelta
  split_ifs with h
  · exact div_nonneg h.1.le (by linarith [h.2])
  · exact le_rfl

/-- Under `gpBankDelta`, `δ * q_i ≤ σ² / 2` and residual variance `σ² - δ q_i ≥ σ² / 2 ≥ 0`
for all `i`, including `q_i = 0` and `qmax = 0`. -/
theorem gpBankDelta_residual_ge_half {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) {σsq qmax : ℝ}
    (hσ : 0 ≤ σsq) (hqmax : ∀ i : Fin n, basisDiagNormSq F i ≤ qmax) (i : Fin n) :
    σsq / 2 ≤ σsq - gpBankDelta σsq qmax * basisDiagNormSq F i := by
  unfold gpBankDelta
  split_ifs with h
  · have hmul : σsq / (2 * qmax) * basisDiagNormSq F i ≤ σsq / 2 := by
      calc
        σsq / (2 * qmax) * basisDiagNormSq F i
          ≤ σsq / (2 * qmax) * qmax := by
              exact mul_le_mul_of_nonneg_left (hqmax i) (div_nonneg h.1.le (by linarith [h.2]))
        _ = σsq / 2 := by
              have hne : qmax ≠ 0 := ne_of_gt h.2
              field_simp [hne]
    linarith
  · linarith

theorem gpBankDelta_mul_le {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) {σsq qmax : ℝ}
    (hσ : 0 ≤ σsq) (hqmax : ∀ i : Fin n, basisDiagNormSq F i ≤ qmax) (i : Fin n) :
    gpBankDelta σsq qmax * basisDiagNormSq F i ≤ σsq := by
  have h := gpBankDelta_residual_ge_half F hσ hqmax i
  linarith

/-- The left-hand side of `diagonal_nugget_identity` is PSD: every modulated summand
`D_r (K + δ I) D_r` is PSD and the residual diagonal `diag(σ² - δ q)` is PSD. -/
theorem diagonal_nugget_lhs_posSemidef {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) {K : Matrix (Fin n) (Fin n) ℝ} {δ σsq : ℝ}
    (hK : K.PosSemidef) (hδ : 0 ≤ δ)
    (hbound : ∀ i : Fin n, δ * basisDiagNormSq F i ≤ σsq) :
    ((∑ r : Fin R,
        Matrix.diagonal (F r) * (K + δ • (1 : Matrix (Fin n) (Fin n) ℝ)) *
          Matrix.diagonal (F r)) +
      Matrix.diagonal (fun i => σsq - δ * basisDiagNormSq F i)).PosSemidef := by
  have hKd : (K + δ • (1 : Matrix (Fin n) (Fin n) ℝ)).PosSemidef :=
    hK.add (Matrix.PosSemidef.one.smul hδ)
  have hsum :
      (∑ r : Fin R,
        Matrix.diagonal (F r) * (K + δ • (1 : Matrix (Fin n) (Fin n) ℝ)) *
          Matrix.diagonal (F r)).PosSemidef :=
    Matrix.posSemidef_sum Finset.univ fun r _ => psd_diag_conj hKd (F r)
  have hdiag : (Matrix.diagonal (fun i => σsq - δ * basisDiagNormSq F i)).PosSemidef :=
    psd_diagonal_nonneg (residual_diag_nonneg F hbound)
  exact hsum.add hdiag

/-- The right-hand side `(Fᵀ F) ⊙ K + σ² I` of `diagonal_nugget_identity` is PSD when `K` is PSD and `σ² ≥ 0`. -/
theorem diagonal_nugget_rhs_posSemidef {R n : ℕ}
    (F : Matrix (Fin R) (Fin n) ℝ) {K : Matrix (Fin n) (Fin n) ℝ} {σsq : ℝ}
    (hK : K.PosSemidef) (hσ : 0 ≤ σsq) :
    ((Fᵀ * F) ⊙ K + σsq • (1 : Matrix (Fin n) (Fin n) ℝ)).PosSemidef :=
  ((psd_transpose_mul_self F).hadamard hK).add (Matrix.PosSemidef.one.smul hσ)

end Aiono.GP
