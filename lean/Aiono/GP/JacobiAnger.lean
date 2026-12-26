module

public import Aiono.GP.Kernels
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Topology.UniformSpace.UniformConvergence
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Jacobi–Anger trigonometric identity, real Fourier feature Gram factorization (`_build_cosine_basis`), product-to-sum closure (`_periodic_product_cosine_terms`), power-series nonnegative cosine expansion with uniform convergence, and end-to-end `L∞` truncation plus dropped-mass error bounds mirroring `aiono/offline/gp_bank.py`. -/

open Finset Matrix
open scoped BigOperators Matrix

@[expose] public section

namespace Aiono.GP

/-! ## Periodic Kernel Trigonometric Identity -/

/-- Exact periodic kernel `exp(-2 sin^2(π τ / p) / l^2)` matching `gp_bank.py::_eval_kernel_from_dist`. -/
noncomputable def periodicKernel (l p τ : ℝ) : ℝ :=
  Real.exp (-2 * (Real.sin (Real.pi * τ / p)) ^ 2 / l ^ 2)

/-- Exact Jacobi–Anger exponent identity: with `z = 1 / l^2` (`l ≠ 0`),
`exp(-2 sin^2(π τ / p) / l^2) = exp(-z) * exp(z cos(2 π τ / p))`.
Note: in Python (`gp_bank.py::_eval_kernel_from_dist`, `_jacobi_anger_weights`, `_sample_gp_trajectory`) the supported domain is `p > 0` and `l > 0`;
Lean's totalized division `x / 0 = 0` makes `p = 0` degenerate to `1 = 1`. -/
theorem periodicKernel_eq_exp_cos {l : ℝ} (hl : l ≠ 0) (p τ : ℝ) :
    let z := 1 / l ^ 2
    periodicKernel l p τ = Real.exp (-z) * Real.exp (z * Real.cos (2 * Real.pi * τ / p)) := by
  intro z
  unfold periodicKernel
  rw [← Real.exp_add]
  congr 1
  have harg : 2 * Real.pi * τ / p = 2 * (Real.pi * τ / p) := by ring
  have hl2 : l ^ 2 ≠ 0 := pow_ne_zero 2 hl
  have hhl : -2 * (Real.sin (Real.pi * τ / p)) ^ 2 / l ^ 2 =
      -z + z * (1 - 2 * (Real.sin (Real.pi * τ / p)) ^ 2) := by
    simp only [z]
    field_simp [hl2]
    ring
  rw [harg, Real.cos_two_mul',
    show Real.cos (Real.pi * τ / p) ^ 2 - Real.sin (Real.pi * τ / p) ^ 2 =
      1 - 2 * Real.sin (Real.pi * τ / p) ^ 2 by
        linarith [Real.cos_sq_add_sin_sq (Real.pi * τ / p)]]
  exact hhl

/-! ## Finite Cosine Sums and Real Fourier Feature Gram Identity -/

/-- A single weighted cosine term `α * cos(ω * τ)`. -/
@[ext]
structure CosTerm where
  alpha : ℝ
  omega : ℝ

/-- Evaluate a finite cosine sum `∑_r α_r cos(ω_r τ)`. -/
noncomputable def evalCosSum (terms : List CosTerm) (τ : ℝ) : ℝ :=
  (terms.map fun term => term.alpha * Real.cos (term.omega * τ)).sum

/-- Total coefficient mass `∑_r α_r`. -/
def cosWeightSum (terms : List CosTerm) : ℝ :=
  (terms.map CosTerm.alpha).sum

/-- Scale every coefficient of a finite cosine sum by `c`. -/
def scaleCosTerms (c : ℝ) (terms : List CosTerm) : List CosTerm :=
  terms.map fun term => ⟨c * term.alpha, term.omega⟩

/-- Nonnegativity predicate for cosine term coefficients. -/
def cosTermsNonneg (terms : List CosTerm) : Prop :=
  ∀ term ∈ terms, 0 ≤ term.alpha

/-- Nonnegativity predicate for cosine term angular frequencies. -/
def cosFreqsNonneg (terms : List CosTerm) : Prop :=
  ∀ term ∈ terms, 0 ≤ term.omega

@[simp] theorem evalCosSum_nil (τ : ℝ) : evalCosSum [] τ = 0 := rfl
@[simp] theorem evalCosSum_cons (head : CosTerm) (tail : List CosTerm) (τ : ℝ) :
    evalCosSum (head :: tail) τ = head.alpha * Real.cos (head.omega * τ) + evalCosSum tail τ := rfl
@[simp] theorem evalCosSum_append (ts₁ ts₂ : List CosTerm) (τ : ℝ) :
    evalCosSum (ts₁ ++ ts₂) τ = evalCosSum ts₁ τ + evalCosSum ts₂ τ := by
  simp [evalCosSum]

@[simp] theorem cosWeightSum_nil : cosWeightSum [] = 0 := rfl
@[simp] theorem cosWeightSum_cons (head : CosTerm) (tail : List CosTerm) :
    cosWeightSum (head :: tail) = head.alpha + cosWeightSum tail := rfl
@[simp] theorem cosWeightSum_append (ts₁ ts₂ : List CosTerm) :
    cosWeightSum (ts₁ ++ ts₂) = cosWeightSum ts₁ + cosWeightSum ts₂ := by
  simp [cosWeightSum]

theorem evalCosSum_scale (c : ℝ) (terms : List CosTerm) (τ : ℝ) :
    evalCosSum (scaleCosTerms c terms) τ = c * evalCosSum terms τ := by
  induction terms with
  | nil => simp [scaleCosTerms]
  | cons head tail ih =>
    simp only [scaleCosTerms, List.map_cons, evalCosSum_cons]
    have ih' : evalCosSum (List.map (fun term => ⟨c * term.alpha, term.omega⟩) tail) τ =
        c * evalCosSum tail τ := ih
    rw [ih']
    ring

theorem cosWeightSum_scale (c : ℝ) (terms : List CosTerm) :
    cosWeightSum (scaleCosTerms c terms) = c * cosWeightSum terms := by
  induction terms with
  | nil => simp [scaleCosTerms]
  | cons head tail ih =>
    simp only [scaleCosTerms, List.map_cons, cosWeightSum_cons]
    have ih' : cosWeightSum (List.map (fun term => ⟨c * term.alpha, term.omega⟩) tail) =
        c * cosWeightSum tail := ih
    rw [ih']
    ring

theorem cosWeightSum_nonneg {terms : List CosTerm} (hnn : cosTermsNonneg terms) :
    0 ≤ cosWeightSum terms := by
  induction terms with
  | nil => simp
  | cons head tail ih =>
    simp only [cosWeightSum_cons]
    exact add_nonneg (hnn head (by simp)) (ih fun t ht => hnn t (by simp [ht]))

theorem evalCosSum_abs_le {terms : List CosTerm} (hnn : cosTermsNonneg terms) (τ : ℝ) :
    |evalCosSum terms τ| ≤ cosWeightSum terms := by
  induction terms with
  | nil => simp
  | cons head tail ih =>
    simp only [evalCosSum_cons, cosWeightSum_cons]
    have hha : 0 ≤ head.alpha := hnn head (by simp)
    calc
      |head.alpha * Real.cos (head.omega * τ) + evalCosSum tail τ|
        ≤ |head.alpha * Real.cos (head.omega * τ)| + |evalCosSum tail τ| := abs_add_le _ _
      _ = head.alpha * |Real.cos (head.omega * τ)| + |evalCosSum tail τ| := by
            rw [abs_mul, abs_of_nonneg hha]
      _ ≤ head.alpha * 1 + cosWeightSum tail := by
            exact add_le_add
              (mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) hha)
              (ih fun t ht => hnn t (by simp [ht]))
      _ = head.alpha + cosWeightSum tail := by ring

theorem evalCosSum_eq_fin_sum (terms : List CosTerm) (τ : ℝ) :
    evalCosSum terms τ =
      ∑ r : Fin terms.length, terms[r].alpha * Real.cos (terms[r].omega * τ) := by
  induction terms with
  | nil => simp
  | cons head tail ih =>
    rw [evalCosSum_cons, ih]
    symm
    refine (Fin.sum_univ_succ (n := tail.length)
      (f := fun r : Fin (tail.length + 1) =>
        (head :: tail)[r].alpha * Real.cos ((head :: tail)[r].omega * τ))).trans ?_
    rfl

/-- Real Fourier feature matrix `Ψ ∈ ℝ^{(R × 2) × n}` with rows `√α_r cos(ω_r t)` and `√α_r sin(ω_r t)`. -/
noncomputable def cosBasisMatrix {n : ℕ} (terms : List CosTerm) (t : Fin n → ℝ) :
    Matrix (Fin terms.length × Bool) (Fin n) ℝ :=
  Matrix.of fun p i =>
    let term := terms[p.1]
    if p.2 then Real.sqrt term.alpha * Real.sin (term.omega * t i)
    else Real.sqrt term.alpha * Real.cos (term.omega * t i)

/-- Exact real Fourier feature Gram identity: for `α_r ≥ 0`,
`∑_r α_r cos(ω_r (t_i - t_j)) = (Ψᵀ * Ψ)_{i, j}`. -/
theorem cosSum_eq_gram {n : ℕ} (terms : List CosTerm) (hnn : cosTermsNonneg terms)
    (t : Fin n → ℝ) (i j : Fin n) :
    evalCosSum terms (t i - t j) = ((cosBasisMatrix terms t)ᵀ * cosBasisMatrix terms t) i j := by
  rw [evalCosSum_eq_fin_sum]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, cosBasisMatrix, Matrix.of_apply,
    Fintype.sum_prod_type, Fintype.sum_bool, Bool.false_eq_true, ↓reduceIte]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hr : 0 ≤ terms[r].alpha := hnn terms[r] (List.getElem_mem r.isLt)
  have hsq : Real.sqrt terms[r].alpha * Real.sqrt terms[r].alpha = terms[r].alpha :=
    Real.mul_self_sqrt hr
  have hangle : terms[r].omega * (t i - t j) = terms[r].omega * t i - terms[r].omega * t j := by
    ring
  rw [hangle, Real.cos_sub]
  calc
    terms[r].alpha *
        (Real.cos (terms[r].omega * t i) * Real.cos (terms[r].omega * t j) +
          Real.sin (terms[r].omega * t i) * Real.sin (terms[r].omega * t j))
      = (Real.sqrt terms[r].alpha * Real.sqrt terms[r].alpha) *
          (Real.sin (terms[r].omega * t i) * Real.sin (terms[r].omega * t j) +
            Real.cos (terms[r].omega * t i) * Real.cos (terms[r].omega * t j)) := by
          rw [hsq]; ring
    _ = Real.sqrt terms[r].alpha * Real.sin (terms[r].omega * t i) *
          (Real.sqrt terms[r].alpha * Real.sin (terms[r].omega * t j)) +
        Real.sqrt terms[r].alpha * Real.cos (terms[r].omega * t i) *
          (Real.sqrt terms[r].alpha * Real.cos (terms[r].omega * t j)) := by
          ring

/-- Compact index type matching `gp_bank.py::_build_cosine_basis` (1 row for `ω = 0`, 2 rows for `ω ≠ 0`). -/
abbrev CompactCosIdx (terms : List CosTerm) :=
  { p : Fin terms.length × Bool // p.2 = false ∨ terms[p.1].omega ≠ 0 }

/-- Compact real Fourier feature matrix matching `_build_cosine_basis` (omitting zero `sin(0)` rows). -/
noncomputable def cosBasisMatrixCompact {n : ℕ} (terms : List CosTerm) (t : Fin n → ℝ) :
    Matrix (CompactCosIdx terms) (Fin n) ℝ :=
  Matrix.of fun p i =>
    let term := terms[p.val.1]
    if p.val.2 then Real.sqrt term.alpha * Real.sin (term.omega * t i)
    else Real.sqrt term.alpha * Real.cos (term.omega * t i)

theorem cosSum_eq_gram_compact {n : ℕ} (terms : List CosTerm) (hnn : cosTermsNonneg terms)
    (t : Fin n → ℝ) (i j : Fin n) :
    evalCosSum terms (t i - t j) =
      ((cosBasisMatrixCompact terms t)ᵀ * cosBasisMatrixCompact terms t) i j := by
  rw [cosSum_eq_gram terms hnn t i j]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, cosBasisMatrix, cosBasisMatrixCompact,
    Matrix.of_apply]
  let P : Fin terms.length × Bool → Prop := fun p => p.2 = false ∨ terms[p.1].omega ≠ 0
  let f : Fin terms.length × Bool → ℝ := fun p =>
    (if p.2 then Real.sqrt terms[p.1].alpha * Real.sin (terms[p.1].omega * t i)
      else Real.sqrt terms[p.1].alpha * Real.cos (terms[p.1].omega * t i)) *
    (if p.2 then Real.sqrt terms[p.1].alpha * Real.sin (terms[p.1].omega * t j)
      else Real.sqrt terms[p.1].alpha * Real.cos (terms[p.1].omega * t j))
  change (∑ p : Fin terms.length × Bool, f p) = ∑ p : { p // P p }, f p.val
  symm
  rw [show (∑ p : { p // P p }, f p.val) = ∑ p ∈ Finset.univ.filter P, f p from
    (Finset.sum_subtype (Finset.univ.filter P) (by intro p; simp) f).symm]
  refine Finset.sum_subset (Finset.filter_subset _ _) fun p _ hp => ?_
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, P, not_or, not_not] at hp
  have hb : p.2 = true := by cases h : p.2 <;> simp_all
  have hω : terms[p.1.val].omega = 0 := hp.2
  simp [f, hb, hω]

/-- Every finite nonnegative cosine sum defines a positive semidefinite covariance matrix. -/
theorem cosSum_posSemidef {n : ℕ} (terms : List CosTerm) (hnn : cosTermsNonneg terms)
    (t : Fin n → ℝ) :
    (Matrix.of fun i j => evalCosSum terms (t i - t j)).PosSemidef := by
  have heq :
      Matrix.of (fun i j => evalCosSum terms (t i - t j)) =
        (cosBasisMatrix terms t)ᵀ * cosBasisMatrix terms t := by
    ext i j
    exact cosSum_eq_gram terms hnn t i j
  rw [heq]
  exact psd_transpose_mul_self (cosBasisMatrix terms t)

/-! ## Product-to-Sum Closure (`gp_bank.py::_periodic_product_cosine_terms`) -/

/-- Exact product-to-sum identity folded to nonnegative frequency difference `|A - B|`. -/
theorem cos_mul_cos_abs (A B : ℝ) :
    Real.cos A * Real.cos B = (Real.cos (A + B) + Real.cos |A - B|) / 2 := by
  rw [Real.cos_abs, Real.cos_add, Real.cos_sub]
  ring

/-- Multiply two finite cosine term lists using product-to-sum with folded `|ω₁ - ω₂|`. -/
noncomputable def cosProd (ts₁ ts₂ : List CosTerm) : List CosTerm :=
  ts₁.flatMap fun t₁ =>
    ts₂.flatMap fun t₂ =>
      [ ⟨t₁.alpha * t₂.alpha / 2, t₁.omega + t₂.omega⟩,
        ⟨t₁.alpha * t₂.alpha / 2, |t₁.omega - t₂.omega|⟩ ]

theorem cosProd_nonneg {ts₁ ts₂ : List CosTerm}
    (h₁ : cosTermsNonneg ts₁) (h₂ : cosTermsNonneg ts₂) :
    cosTermsNonneg (cosProd ts₁ ts₂) := by
  intro term hterm
  simp only [cosProd, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hterm
  rcases hterm with ⟨t₁, ht₁, t₂, ht₂, rfl | rfl⟩ <;>
    exact div_nonneg (mul_nonneg (h₁ t₁ ht₁) (h₂ t₂ ht₂)) (by norm_num)

theorem cosProd_freqs_nonneg {ts₁ ts₂ : List CosTerm}
    (h₁ : cosFreqsNonneg ts₁) (h₂ : cosFreqsNonneg ts₂) :
    cosFreqsNonneg (cosProd ts₁ ts₂) := by
  intro term hterm
  simp only [cosProd, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hterm
  rcases hterm with ⟨t₁, ht₁, t₂, ht₂, rfl | rfl⟩
  · exact add_nonneg (h₁ t₁ ht₁) (h₂ t₂ ht₂)
  · exact abs_nonneg _

theorem evalCosSum_flatMap {α : Type*} (xs : List α) (f : α → List CosTerm) (τ : ℝ) :
    evalCosSum (xs.flatMap f) τ = (xs.map fun x => evalCosSum (f x) τ).sum := by
  induction xs with
  | nil => simp
  | cons head tail ih =>
    simp [List.flatMap_cons, evalCosSum_append, ih]

theorem cosWeightSum_flatMap {α : Type*} (xs : List α) (f : α → List CosTerm) :
    cosWeightSum (xs.flatMap f) = (xs.map fun x => cosWeightSum (f x)).sum := by
  induction xs with
  | nil => simp
  | cons head tail ih =>
    simp [List.flatMap_cons, cosWeightSum_append, ih]

private theorem evalCosSum_cosProd_single (t₁ : CosTerm) (ts₂ : List CosTerm) (τ : ℝ) :
    evalCosSum (ts₂.flatMap fun t₂ =>
        [ ⟨t₁.alpha * t₂.alpha / 2, t₁.omega + t₂.omega⟩,
          ⟨t₁.alpha * t₂.alpha / 2, |t₁.omega - t₂.omega|⟩ ]) τ =
      t₁.alpha * Real.cos (t₁.omega * τ) * evalCosSum ts₂ τ := by
  induction ts₂ with
  | nil => simp
  | cons t₂ rest₂ ih₂ =>
    rw [List.flatMap_cons, evalCosSum_append, evalCosSum_cons t₂ rest₂, mul_add, ih₂]
    congr 1
    simp only [evalCosSum_cons, evalCosSum_nil, add_zero]
    have h1 : (t₁.omega + t₂.omega) * τ = t₁.omega * τ + t₂.omega * τ := by ring
    have h2 : Real.cos (|t₁.omega - t₂.omega| * τ) = Real.cos (t₁.omega * τ - t₂.omega * τ) := by
      by_cases hτ : 0 ≤ τ
      · have : |t₁.omega - t₂.omega| * τ = |(t₁.omega - t₂.omega) * τ| := by
          rw [abs_mul, abs_of_nonneg hτ]
        rw [this, Real.cos_abs]
        congr 1; ring
      · have hτ' : τ ≤ 0 := le_of_not_ge hτ
        have : |t₁.omega - t₂.omega| * τ = -|(t₁.omega - t₂.omega) * τ| := by
          rw [abs_mul, abs_of_nonpos hτ']; ring
        rw [this, Real.cos_neg, Real.cos_abs]
        congr 1; ring
    rw [h1, h2]
    have hm := cos_mul_cos_abs (t₁.omega * τ) (t₂.omega * τ)
    rw [Real.cos_abs] at hm
    have heq_mul :
        t₁.alpha * Real.cos (t₁.omega * τ) * (t₂.alpha * Real.cos (t₂.omega * τ)) =
          t₁.alpha * t₂.alpha * (Real.cos (t₁.omega * τ) * Real.cos (t₂.omega * τ)) := by ring
    rw [heq_mul, hm]
    ring

theorem cosProd_eval (ts₁ ts₂ : List CosTerm) (τ : ℝ) :
    evalCosSum (cosProd ts₁ ts₂) τ = evalCosSum ts₁ τ * evalCosSum ts₂ τ := by
  unfold cosProd
  induction ts₁ with
  | nil => simp
  | cons t₁ rest ih =>
    rw [List.flatMap_cons, evalCosSum_append, evalCosSum_cons, add_mul,
      evalCosSum_cosProd_single, ih]

private theorem cosWeightSum_cosProd_single (t₁ : CosTerm) (ts₂ : List CosTerm) :
    cosWeightSum (ts₂.flatMap fun t₂ =>
        [ ⟨t₁.alpha * t₂.alpha / 2, t₁.omega + t₂.omega⟩,
          ⟨t₁.alpha * t₂.alpha / 2, |t₁.omega - t₂.omega|⟩ ]) =
      t₁.alpha * cosWeightSum ts₂ := by
  induction ts₂ with
  | nil => simp
  | cons t₂ rest₂ ih₂ =>
    rw [List.flatMap_cons, cosWeightSum_append, cosWeightSum_cons t₂ rest₂, mul_add, ih₂]
    congr 1
    simp only [cosWeightSum_cons, cosWeightSum_nil, add_zero]
    ring

theorem cosProd_weightSum (ts₁ ts₂ : List CosTerm) :
    cosWeightSum (cosProd ts₁ ts₂) = cosWeightSum ts₁ * cosWeightSum ts₂ := by
  unfold cosProd
  induction ts₁ with
  | nil => simp
  | cons t₁ rest ih =>
    rw [List.flatMap_cons, cosWeightSum_append, cosWeightSum_cons, add_mul,
      cosWeightSum_cosProd_single, ih]

/-- Multiply a finite list of cosine sums sequentially. -/
noncomputable def cosListProd (factors : List (List CosTerm)) : List CosTerm :=
  factors.foldr cosProd [⟨1, 0⟩]

theorem cosListProd_nonneg {factors : List (List CosTerm)}
    (h : ∀ ts ∈ factors, cosTermsNonneg ts) :
    cosTermsNonneg (cosListProd factors) := by
  induction factors with
  | nil =>
    intro term hterm
    simp [cosListProd] at hterm
    subst hterm
    norm_num
  | cons head tail ih =>
    exact cosProd_nonneg (h head (by simp)) (ih fun ts hts => h ts (by simp [hts]))

theorem cosListProd_eval (factors : List (List CosTerm)) (τ : ℝ) :
    evalCosSum (cosListProd factors) τ = (factors.map fun ts => evalCosSum ts τ).prod := by
  induction factors with
  | nil => simp [cosListProd]
  | cons head tail ih =>
    simp only [cosListProd, List.foldr_cons, cosProd_eval, List.map_cons, List.prod_cons]
    exact congrArg (evalCosSum head τ * ·) ih

theorem cosListProd_weightSum (factors : List (List CosTerm)) :
    cosWeightSum (cosListProd factors) = (factors.map cosWeightSum).prod := by
  induction factors with
  | nil => simp [cosListProd]
  | cons head tail ih =>
    simp only [cosListProd, List.foldr_cons, cosProd_weightSum, List.map_cons, List.prod_cons]
    exact congrArg (cosWeightSum head * ·) ih

/-! ## Power-Series Nonnegative Cosine Expansion of `exp(-z) * exp(z * cos(ω * τ))` -/

/-- Exact nonnegative cosine expansion of `(cos (ω τ))^n` via repeated product-to-sum. -/
noncomputable def cosPowTerms (ω : ℝ) : ℕ → List CosTerm
  | 0 => [⟨1, 0⟩]
  | n + 1 => cosProd (cosPowTerms ω n) [⟨1, ω⟩]

theorem cosPowTerms_nonneg (ω : ℝ) (n : ℕ) : cosTermsNonneg (cosPowTerms ω n) := by
  induction n with
  | zero =>
    intro term hterm
    simp [cosPowTerms] at hterm
    subst hterm; norm_num
  | succ n ih =>
    exact cosProd_nonneg ih (by intro term hterm; simp at hterm; subst hterm; norm_num)

theorem cosPowTerms_freqs_nonneg {ω : ℝ} (hω : 0 ≤ ω) (n : ℕ) :
    cosFreqsNonneg (cosPowTerms ω n) := by
  induction n with
  | zero =>
    intro term hterm
    simp [cosPowTerms] at hterm
    subst hterm; norm_num
  | succ n ih =>
    exact cosProd_freqs_nonneg ih (by intro term hterm; simp at hterm; subst hterm; exact hω)

theorem cosPowTerms_eval (ω : ℝ) (n : ℕ) (τ : ℝ) :
    evalCosSum (cosPowTerms ω n) τ = (Real.cos (ω * τ)) ^ n := by
  induction n with
  | zero => simp [cosPowTerms]
  | succ n ih =>
    simp [cosPowTerms, cosProd_eval, ih, pow_succ]

theorem cosPowTerms_weightSum (ω : ℝ) (n : ℕ) :
    cosWeightSum (cosPowTerms ω n) = 1 := by
  induction n with
  | zero => simp [cosPowTerms]
  | succ n ih =>
    simp [cosPowTerms, cosProd_weightSum, ih]

/-- `N`-th partial sum of `exp(-z) * ∑_{n=0}^N (z^n / n!) cos(ω τ)^n` as a finite cosine sum. -/
noncomputable def jacobiAngerPartialTerms (z ω : ℝ) (N : ℕ) : List CosTerm :=
  (List.range (N + 1)).flatMap fun n =>
    scaleCosTerms (Real.exp (-z) * z ^ n / (n.factorial : ℝ)) (cosPowTerms ω n)

theorem jacobiAngerPartialTerms_nonneg {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) (N : ℕ) :
    cosTermsNonneg (jacobiAngerPartialTerms z ω N) := by
  intro term hterm
  simp only [jacobiAngerPartialTerms, List.mem_flatMap, scaleCosTerms, List.mem_map] at hterm
  rcases hterm with ⟨n, _, base, hbase, rfl⟩
  have hc : 0 ≤ Real.exp (-z) * z ^ n / (n.factorial : ℝ) := by positivity
  exact mul_nonneg hc (cosPowTerms_nonneg ω n base hbase)

theorem jacobiAngerPartialTerms_freqs_nonneg (z : ℝ) {ω : ℝ} (hω : 0 ≤ ω) (N : ℕ) :
    cosFreqsNonneg (jacobiAngerPartialTerms z ω N) := by
  intro term hterm
  simp only [jacobiAngerPartialTerms, List.mem_flatMap, scaleCosTerms, List.mem_map] at hterm
  rcases hterm with ⟨n, _, base, hbase, rfl⟩
  exact cosPowTerms_freqs_nonneg hω n base hbase

private theorem list_sum_range_eq_finset_sum (N : ℕ) (f : ℕ → ℝ) :
    ((List.range N).map f).sum = ∑ n ∈ Finset.range N, f n := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]
    simp

theorem jacobiAngerPartialTerms_eval (z ω : ℝ) (N : ℕ) (τ : ℝ) :
    evalCosSum (jacobiAngerPartialTerms z ω N) τ =
      Real.exp (-z) * ∑ n ∈ Finset.range (N + 1), (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ) := by
  unfold jacobiAngerPartialTerms
  rw [evalCosSum_flatMap, list_sum_range_eq_finset_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [evalCosSum_scale, cosPowTerms_eval, mul_pow]
  ring

theorem jacobiAngerPartialTerms_weightSum (z ω : ℝ) (N : ℕ) :
    cosWeightSum (jacobiAngerPartialTerms z ω N) =
      Real.exp (-z) * ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ) := by
  unfold jacobiAngerPartialTerms
  rw [cosWeightSum_flatMap, list_sum_range_eq_finset_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [cosWeightSum_scale, cosPowTerms_weightSum]
  ring

/-- Nonnegative tail mass `1 - weightSum ≥ 0` for all `z ≥ 0` and truncation order `N`. -/
theorem jacobiAnger_tail_nonneg {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) (N : ℕ) :
    0 ≤ 1 - cosWeightSum (jacobiAngerPartialTerms z ω N) := by
  rw [jacobiAngerPartialTerms_weightSum]
  have hle : ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ) ≤ Real.exp z :=
    Real.sum_le_exp_of_nonneg hz (N + 1)
  have hmul :
      Real.exp (-z) * ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ) ≤
        Real.exp (-z) * Real.exp z :=
    mul_le_mul_of_nonneg_left hle (Real.exp_pos (-z)).le
  rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at hmul
  linarith

/-- Uniform entrywise error bound of the `N`-th Jacobi–Anger partial sum over ALL `τ ∈ ℝ`:
bounded exactly by the nonnegative tail mass `1 - cosWeightSum`. -/
theorem jacobiAnger_uniform_error_bound {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) (N : ℕ) (τ : ℝ) :
    |Real.exp (-z) * Real.exp (z * Real.cos (ω * τ)) -
        evalCosSum (jacobiAngerPartialTerms z ω N) τ| ≤
      1 - cosWeightSum (jacobiAngerPartialTerms z ω N) := by
  rw [jacobiAngerPartialTerms_eval, jacobiAngerPartialTerms_weightSum]
  have hexp_eq : Real.exp = fun x : ℝ => ∑' n : ℕ, x ^ n / (n.factorial : ℝ) := by
    rw [Real.exp_eq_exp_ℝ]
    exact NormedSpace.exp_eq_tsum_div
  have hs_z : Summable (fun n : ℕ => z ^ n / (n.factorial : ℝ)) :=
    Real.summable_pow_div_factorial z
  have hs_zc : Summable (fun n : ℕ => (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ)) :=
    Real.summable_pow_div_factorial (z * Real.cos (ω * τ))
  have htail_z :
      Real.exp z - ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ) =
        ∑' k : ℕ, z ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ) := by
    have hsplit := hs_z.sum_add_tsum_nat_add (N + 1)
    have hsum_z : ∑' n : ℕ, z ^ n / (n.factorial : ℝ) = Real.exp z := by
      exact (congrFun hexp_eq z).symm
    rw [hsum_z] at hsplit
    linarith
  have htail_zc :
      Real.exp (z * Real.cos (ω * τ)) -
          ∑ n ∈ Finset.range (N + 1), (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ) =
        ∑' k : ℕ, (z * Real.cos (ω * τ)) ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ) := by
    have hsplit := hs_zc.sum_add_tsum_nat_add (N + 1)
    have hsum_zc :
        ∑' n : ℕ, (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ) =
          Real.exp (z * Real.cos (ω * τ)) := by
      exact (congrFun hexp_eq (z * Real.cos (ω * τ))).symm
    rw [hsum_zc] at hsplit
    linarith
  have hbound_series :
      |Real.exp (z * Real.cos (ω * τ)) -
          ∑ n ∈ Finset.range (N + 1), (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ)| ≤
        Real.exp z - ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ) := by
    rw [htail_zc, htail_z]
    have hs_tail_z :
        Summable (fun k : ℕ => z ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ)) :=
      (summable_nat_add_iff (N + 1)).mpr hs_z
    have hs_tail_zc_norm :
        Summable (fun k : ℕ =>
          ‖(z * Real.cos (ω * τ)) ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ)‖) := by
      exact ((summable_nat_add_iff (N + 1)).mpr hs_zc).norm
    calc
      |∑' k : ℕ, (z * Real.cos (ω * τ)) ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ)|
        = ‖∑' k : ℕ, (z * Real.cos (ω * τ)) ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ)‖ := rfl
      _ ≤ ∑' k : ℕ,
            ‖(z * Real.cos (ω * τ)) ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ)‖ :=
            norm_tsum_le_tsum_norm hs_tail_zc_norm
      _ ≤ ∑' k : ℕ, z ^ (k + (N + 1)) / ((k + (N + 1)).factorial : ℝ) := by
            refine hs_tail_zc_norm.tsum_le_tsum (fun k => ?_) hs_tail_z
            rw [Real.norm_eq_abs, abs_div, abs_pow, abs_mul, abs_of_nonneg hz]
            rw [abs_of_nonneg (show (0 : ℝ) ≤ ((k + (N + 1)).factorial : ℝ) by positivity)]
            have hcle : z * |Real.cos (ω * τ)| ≤ z := by
              simpa using mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) hz
            exact div_le_div_of_nonneg_right
              (pow_le_pow_left₀ (by positivity) hcle _)
              (Nat.cast_nonneg _)
  have hepos : 0 < Real.exp (-z) := Real.exp_pos (-z)
  calc
    |Real.exp (-z) * Real.exp (z * Real.cos (ω * τ)) -
        Real.exp (-z) * ∑ n ∈ Finset.range (N + 1), (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ)|
      = Real.exp (-z) *
          |Real.exp (z * Real.cos (ω * τ)) -
            ∑ n ∈ Finset.range (N + 1), (z * Real.cos (ω * τ)) ^ n / (n.factorial : ℝ)| := by
          rw [← mul_sub, abs_mul, abs_of_pos hepos]
    _ ≤ Real.exp (-z) * (Real.exp z - ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ)) :=
          mul_le_mul_of_nonneg_left hbound_series hepos.le
    _ = 1 - Real.exp (-z) * ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ) := by
          rw [mul_sub, ← Real.exp_add, neg_add_cancel, Real.exp_zero]

/-- The finite nonnegative cosine partial sums converge uniformly on all of `ℝ`
to `exp(-z) * exp(z * cos(ω * τ))` for every `z ≥ 0`. -/
theorem jacobiAnger_tendstoUniformly {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) :
    TendstoUniformly
      (fun N τ => evalCosSum (jacobiAngerPartialTerms z ω N) τ)
      (fun τ => Real.exp (-z) * Real.exp (z * Real.cos (ω * τ)))
      Filter.atTop := by
  rw [Metric.tendstoUniformly_iff]
  intro ε hε
  have hs_z : Summable (fun n : ℕ => z ^ n / (n.factorial : ℝ)) :=
    Real.summable_pow_div_factorial z
  have hexp_z : ∑' n : ℕ, z ^ n / (n.factorial : ℝ) = Real.exp z := by
    have hexp_eq : Real.exp = fun x : ℝ => ∑' n : ℕ, x ^ n / (n.factorial : ℝ) := by
      rw [Real.exp_eq_exp_ℝ]
      exact NormedSpace.exp_eq_tsum_div
    exact (congrFun hexp_eq z).symm
  have htend_sum : Filter.Tendsto
      (fun N : ℕ => ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ))
      Filter.atTop (nhds (Real.exp z)) := by
    have ht := hs_z.hasSum.tendsto_sum_nat
    rw [hexp_z] at ht
    exact ht.comp (Filter.tendsto_add_atTop_nat 1)
  have htend_tail : Filter.Tendsto
      (fun N : ℕ => 1 - cosWeightSum (jacobiAngerPartialTerms z ω N))
      Filter.atTop (nhds 0) := by
    have h1 : Filter.Tendsto
        (fun N : ℕ => 1 - Real.exp (-z) * ∑ n ∈ Finset.range (N + 1), z ^ n / (n.factorial : ℝ))
        Filter.atTop (nhds (1 - Real.exp (-z) * Real.exp z)) :=
      tendsto_const_nhds.sub (tendsto_const_nhds.mul htend_sum)
    have h0 : 1 - Real.exp (-z) * Real.exp z = 0 := by
      rw [← Real.exp_add, neg_add_cancel, Real.exp_zero, sub_self]
    rw [h0] at h1
    simpa only [jacobiAngerPartialTerms_weightSum] using h1
  have hev : ∀ᶠ N in Filter.atTop, 1 - cosWeightSum (jacobiAngerPartialTerms z ω N) < ε := by
    have := (Metric.tendsto_atTop.mp htend_tail) ε hε
    rcases this with ⟨N₀, hN₀⟩
    exact Filter.eventually_atTop.mpr ⟨N₀, fun N hN => by
      have hdist := hN₀ N hN
      rw [Real.dist_eq, sub_zero, abs_of_nonneg (jacobiAnger_tail_nonneg hz ω N)] at hdist
      exact hdist⟩
  filter_upwards [hev] with N hN τ
  rw [Real.dist_eq]
  exact lt_of_le_of_lt (jacobiAnger_uniform_error_bound hz ω N τ) hN

/-! ## End-to-End `L∞` Truncation + Dropped-Mass Error Bound -/

private theorem abs_fin_prod_le_one {K : ℕ} (g : Fin K → ℝ) (hg : ∀ j, |g j| ≤ 1) :
    |∏ j : Fin K, g j| ≤ 1 := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Fin.prod_univ_succ, abs_mul]
    have hih := ih (fun j => g j.succ) (fun j => hg j.succ)
    calc
      |g 0| * |∏ j : Fin K, g j.succ| ≤ |g 0| * 1 :=
        mul_le_mul_of_nonneg_left hih (abs_nonneg _)
      _ = |g 0| := mul_one _
      _ ≤ 1 := hg 0

/-- Telescoping product error bound for factors bounded in `[-1, 1]`. -/
theorem product_error_telescope {K : ℕ} (f g ε : Fin K → ℝ)
    (hf : ∀ j, |f j| ≤ 1) (hg : ∀ j, |g j| ≤ 1) (hdiff : ∀ j, |f j - g j| ≤ ε j) :
    |(∏ j : Fin K, f j) - ∏ j : Fin K, g j| ≤ ∑ j : Fin K, ε j := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Fin.prod_univ_succ, Fin.prod_univ_succ, Fin.sum_univ_succ]
    have hprod_g : |∏ j : Fin K, g j.succ| ≤ 1 :=
      abs_fin_prod_le_one (fun j => g j.succ) (fun j => hg j.succ)
    have hstep :
        |f 0 * (∏ j : Fin K, f j.succ) - g 0 * (∏ j : Fin K, g j.succ)| ≤
          |f 0 - g 0| + |(∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ| := by
      have hrew :
          f 0 * (∏ j : Fin K, f j.succ) - g 0 * (∏ j : Fin K, g j.succ) =
            (f 0 - g 0) * (∏ j : Fin K, g j.succ) +
              f 0 * ((∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ) := by ring
      rw [hrew]
      calc
        |(f 0 - g 0) * (∏ j : Fin K, g j.succ) +
            f 0 * ((∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ)|
          ≤ |(f 0 - g 0) * (∏ j : Fin K, g j.succ)| +
              |f 0 * ((∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ)| := abs_add_le _ _
        _ = |f 0 - g 0| * |∏ j : Fin K, g j.succ| +
              |f 0| * |(∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ| := by
              rw [abs_mul, abs_mul]
        _ ≤ |f 0 - g 0| * 1 + 1 * |(∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ| :=
              add_le_add
                (mul_le_mul_of_nonneg_left hprod_g (abs_nonneg _))
                (mul_le_mul_of_nonneg_right (hf 0) (abs_nonneg _))
        _ = |f 0 - g 0| + |(∏ j : Fin K, f j.succ) - ∏ j : Fin K, g j.succ| := by ring
    exact le_trans hstep (add_le_add (hdiff 0)
      (ih (fun j => f j.succ) (fun j => g j.succ) (fun j => ε j.succ)
        (fun j => hf j.succ) (fun j => hg j.succ) (fun j => hdiff j.succ)))

/-- Iterative dropping step error bound matching `_periodic_product_cosine_terms`:
if a previous approximation has error `≤ η₁`, multiplying by a nonnegative cosine factor
with total weight `≤ 1` and dropping nonnegative mass `≤ η₂` yields total error `≤ η₁ + η₂`. -/
theorem periodic_product_step_drop_error_bound
    (prevExact prevKept nextFactor prodKept dropped : List CosTerm)
    {η₁ η₂ : ℝ}
    (hprev : ∀ τ, |evalCosSum prevExact τ - evalCosSum prevKept τ| ≤ η₁)
    (hnext_nn : cosTermsNonneg nextFactor) (hnext_w : cosWeightSum nextFactor ≤ 1)
    (hdrop_nn : cosTermsNonneg dropped) (hdrop_w : cosWeightSum dropped ≤ η₂)
    (hsplit : ∀ τ, evalCosSum (cosProd prevKept nextFactor) τ =
      evalCosSum prodKept τ + evalCosSum dropped τ)
    (τ : ℝ) :
    |evalCosSum (cosProd prevExact nextFactor) τ - evalCosSum prodKept τ| ≤ η₁ + η₂ := by
  have hη₁ : 0 ≤ η₁ := le_trans (abs_nonneg _) (hprev 0)
  have h1 : |evalCosSum (cosProd prevExact nextFactor) τ -
      evalCosSum (cosProd prevKept nextFactor) τ| ≤ η₁ := by
    rw [cosProd_eval, cosProd_eval, ← sub_mul, abs_mul]
    calc
      |evalCosSum prevExact τ - evalCosSum prevKept τ| * |evalCosSum nextFactor τ|
        ≤ η₁ * cosWeightSum nextFactor :=
            mul_le_mul (hprev τ) (evalCosSum_abs_le hnext_nn τ) (abs_nonneg _) hη₁
      _ ≤ η₁ * 1 := mul_le_mul_of_nonneg_left hnext_w hη₁
      _ = η₁ := mul_one η₁
  have h2 : |evalCosSum (cosProd prevKept nextFactor) τ - evalCosSum prodKept τ| ≤ η₂ := by
    have heq : evalCosSum (cosProd prevKept nextFactor) τ - evalCosSum prodKept τ =
        evalCosSum dropped τ := by linarith [hsplit τ]
    rw [heq]
    exact le_trans (evalCosSum_abs_le hdrop_nn τ) hdrop_w
  calc
    |evalCosSum (cosProd prevExact nextFactor) τ - evalCosSum prodKept τ|
      ≤ |evalCosSum (cosProd prevExact nextFactor) τ - evalCosSum (cosProd prevKept nextFactor) τ| +
          |evalCosSum (cosProd prevKept nextFactor) τ - evalCosSum prodKept τ| := by
          have : evalCosSum (cosProd prevExact nextFactor) τ - evalCosSum prodKept τ =
              (evalCosSum (cosProd prevExact nextFactor) τ -
                evalCosSum (cosProd prevKept nextFactor) τ) +
              (evalCosSum (cosProd prevKept nextFactor) τ - evalCosSum prodKept τ) := by ring
          rw [this]; exact abs_add_le _ _
    _ ≤ η₁ + η₂ := add_le_add h1 h2

/-- Inductive specification of iterative product-to-sum multiplication with per-step
nonnegative term dropping (mirroring `gp_bank.py::_periodic_product_cosine_terms`). -/
inductive IterCosDrop : List (List CosTerm) → List CosTerm → ℝ → Prop where
  | nil : IterCosDrop [] [⟨1, 0⟩] 0
  | cons {prevFactors : List (List CosTerm)} {prevKept nextFactor prodKept dropped : List CosTerm}
      {ηPrev ηStep : ℝ}
      (hprev : IterCosDrop prevFactors prevKept ηPrev)
      (hnext_nn : cosTermsNonneg nextFactor)
      (hnext_w : cosWeightSum nextFactor ≤ 1)
      (hdrop_nn : cosTermsNonneg dropped)
      (hdrop_w : cosWeightSum dropped ≤ ηStep)
      (hsplit : ∀ τ, evalCosSum (cosProd prevKept nextFactor) τ =
        evalCosSum prodKept τ + evalCosSum dropped τ) :
      IterCosDrop (nextFactor :: prevFactors) prodKept (ηPrev + ηStep)

/-- Iterative dropped-mass error bound: if `finalKept` is produced by sequentially multiplying
nonnegative cosine factors of weight `≤ 1` and dropping nonnegative terms of total mass `≤ η`,
then the uniform `L∞` error against the exact product `cosListProd factors` is at most `η`. -/
theorem cosListProd_iter_drop_error_bound
    {factors : List (List CosTerm)} {finalKept : List CosTerm} {η : ℝ}
    (h : IterCosDrop factors finalKept η) (τ : ℝ) :
    |evalCosSum (cosListProd factors) τ - evalCosSum finalKept τ| ≤ η := by
  induction h generalizing τ with
  | nil => simp [cosListProd]
  | @cons prevFactors prevKept nextFactor prodKept dropped ηPrev ηStep
      hprev hnext_nn hnext_w hdrop_nn hdrop_w hsplit ih =>
    have hcomm :
        evalCosSum (cosListProd (nextFactor :: prevFactors)) τ =
          evalCosSum (cosProd (cosListProd prevFactors) nextFactor) τ := by
      simp only [cosListProd, List.foldr_cons, cosProd_eval]
      ring
    rw [hcomm]
    exact periodic_product_step_drop_error_bound
      (cosListProd prevFactors) prevKept nextFactor prodKept dropped
      (fun t => ih t) hnext_nn hnext_w hdrop_nn hdrop_w hsplit τ

/-- End-to-end `L∞` uniform entrywise error bound across all `τ ∈ ℝ` for a product of `K`
unit-bounded factors approximated by nonnegative cosine sums with per-factor error `≤ ε_j`
and uniform product-truncation error `≤ η`. This is the general theorem covering `gp_bank.py`'s
harmonic-order-`K` modified-Bessel expansions once per-factor Bessel tail bounds `≤ ε_j` are supplied. -/
theorem periodic_product_Linf_error_bound {K : ℕ}
    (f : Fin K → ℝ → ℝ) (approx : Fin K → List CosTerm) (kept : List CosTerm)
    (ε : Fin K → ℝ) (η : ℝ)
    (hf_bdd : ∀ j τ, |f j τ| ≤ 1)
    (happrox_nn : ∀ j, cosTermsNonneg (approx j))
    (happrox_w : ∀ j, cosWeightSum (approx j) ≤ 1)
    (happrox_err : ∀ j τ, |f j τ - evalCosSum (approx j) τ| ≤ ε j)
    (hdrop_err : ∀ τ, |evalCosSum (cosListProd (List.ofFn approx)) τ - evalCosSum kept τ| ≤ η)
    (τ : ℝ) :
    |(∏ j : Fin K, f j τ) - evalCosSum kept τ| ≤ (∑ j : Fin K, ε j) + η := by
  have hg_bdd : ∀ j, |evalCosSum (approx j) τ| ≤ 1 := fun j =>
    le_trans (evalCosSum_abs_le (happrox_nn j) τ) (happrox_w j)
  have hprod_eval :
      evalCosSum (cosListProd (List.ofFn approx)) τ = ∏ j : Fin K, evalCosSum (approx j) τ := by
    rw [cosListProd_eval, List.map_ofFn, List.prod_ofFn]
    rfl
  have htele :
      |(∏ j : Fin K, f j τ) - ∏ j : Fin K, evalCosSum (approx j) τ| ≤ ∑ j : Fin K, ε j :=
    product_error_telescope (fun j => f j τ) (fun j => evalCosSum (approx j) τ) ε
      (fun j => hf_bdd j τ) hg_bdd (fun j => happrox_err j τ)
  have hdrop :
      |(∏ j : Fin K, evalCosSum (approx j) τ) - evalCosSum kept τ| ≤ η := by
    rw [← hprod_eval]
    exact hdrop_err τ
  have hrew :
      (∏ j : Fin K, f j τ) - evalCosSum kept τ =
        ((∏ j : Fin K, f j τ) - ∏ j : Fin K, evalCosSum (approx j) τ) +
          ((∏ j : Fin K, evalCosSum (approx j) τ) - evalCosSum kept τ) := by ring
  rw [hrew]
  exact le_trans (abs_add_le _ _) (add_le_add htele hdrop)

/-- Specialized end-to-end `L∞` bound for products of `periodicKernel` terms (`l j ≠ 0`;
Python additionally enforces `l j > 0` and `p j > 0`) expanded via the degree-`N` **power-series**
partial sums `jacobiAngerPartialTerms` with per-factor tail mass `≤ ε_j` and uniform
product-dropping error `hdrop ≤ η`.

Note: `gp_bank.py::_jacobi_anger_weights` instead truncates the modified-Bessel Fourier series
by harmonic order `K` using Miller's backward recurrence; formally equating Miller's harmonic
truncation with the degree-`N` Taylor partial sum is outside this theorem. Use
`periodic_product_Linf_error_bound` together with `cosListProd_iter_drop_error_bound` for
arbitrary nonnegative cosine expansions (including Bessel harmonic expansions). -/
theorem jacobiAnger_product_Linf_error_bound {K : ℕ}
    (l p : Fin K → ℝ) (N : Fin K → ℕ) (kept : List CosTerm)
    (ε : Fin K → ℝ) (η : ℝ)
    (hl : ∀ j, l j ≠ 0)
    (htail : ∀ j,
      1 - cosWeightSum (jacobiAngerPartialTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (N j)) ≤ ε j)
    (hdrop : ∀ τ,
      |evalCosSum (cosListProd (List.ofFn fun j =>
          jacobiAngerPartialTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (N j))) τ -
        evalCosSum kept τ| ≤ η)
    (τ : ℝ) :
    |(∏ j : Fin K, periodicKernel (l j) (p j) τ) - evalCosSum kept τ| ≤
      (∑ j : Fin K, ε j) + η := by
  refine periodic_product_Linf_error_bound
    (fun j t => periodicKernel (l j) (p j) t)
    (fun j => jacobiAngerPartialTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (N j))
    kept ε η ?_ ?_ ?_ ?_ hdrop τ
  · intro j t
    unfold periodicKernel
    rw [abs_of_pos (Real.exp_pos _)]
    have hneg : -2 * (Real.sin (Real.pi * t / p j)) ^ 2 / (l j) ^ 2 ≤ 0 := by
      have hnum : -2 * (Real.sin (Real.pi * t / p j)) ^ 2 ≤ 0 := by
        nlinarith [sq_nonneg (Real.sin (Real.pi * t / p j))]
      exact div_nonpos_of_nonpos_of_nonneg hnum (sq_nonneg _)
    exact Real.exp_le_one_iff.mpr hneg
  · intro j
    exact jacobiAngerPartialTerms_nonneg (div_nonneg zero_le_one (sq_nonneg (l j))) _ _
  · intro j
    have hz : (0 : ℝ) ≤ 1 / (l j) ^ 2 := div_nonneg zero_le_one (sq_nonneg (l j))
    have htail_nn := jacobiAnger_tail_nonneg hz (2 * Real.pi / p j) (N j)
    linarith
  · intro j t
    have hz : (0 : ℝ) ≤ 1 / (l j) ^ 2 := div_nonneg zero_le_one (sq_nonneg (l j))
    have hper :
        periodicKernel (l j) (p j) t =
          Real.exp (-(1 / (l j) ^ 2)) *
            Real.exp (1 / (l j) ^ 2 * Real.cos (2 * Real.pi * t / p j)) :=
      periodicKernel_eq_exp_cos (hl j) (p j) t
    have harg : 2 * Real.pi / p j * t = 2 * Real.pi * t / p j := by ring
    have hu := jacobiAnger_uniform_error_bound hz (2 * Real.pi / p j) (N j) t
    rw [harg] at hu
    rw [hper]
    exact hu.trans (htail j)

/-- End-to-end `L∞` bound combining degree-`N` Jacobi–Anger factor truncation (`≤ ε_j`) with
iterative per-step nonnegative term dropping (`IterCosDrop`, cumulative dropped mass `≤ η`). -/
theorem jacobiAnger_product_Linf_error_bound_of_iter_drop {K : ℕ}
    (l p : Fin K → ℝ) (N : Fin K → ℕ) (kept : List CosTerm)
    (ε : Fin K → ℝ) (η : ℝ)
    (hl : ∀ j, l j ≠ 0)
    (htail : ∀ j,
      1 - cosWeightSum (jacobiAngerPartialTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (N j)) ≤ ε j)
    (hdrop : IterCosDrop
      (List.ofFn fun j =>
        jacobiAngerPartialTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (N j))
      kept η)
    (τ : ℝ) :
    |(∏ j : Fin K, periodicKernel (l j) (p j) τ) - evalCosSum kept τ| ≤
      (∑ j : Fin K, ε j) + η :=
  jacobiAnger_product_Linf_error_bound l p N kept ε η hl htail
    (fun t => cosListProd_iter_drop_error_bound hdrop t) τ

end Aiono.GP
