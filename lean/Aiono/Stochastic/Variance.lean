module

public import Aiono.Common
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Analysis.SpecificLimits.Normed
public import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Analysis.PSeries
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Stochastic second-moment, variance-preservation, mean-inflation, stability, and
subspace-projection theorems mirroring:
- `aiono/processes/roots_v2.py::RootDirichletMixupNode.forward`
- `aiono/processes/long_range.py::LongRangePrecedentNode.forward`
- `aiono/processes/stochastic.py::GarchNode`
- `aiono/processes/stochastic.py::StochasticVolNode`
- `aiono/processes/stochastic.py::FFTArmaNode.forward`
- `aiono/processes/coupling.py::LinearFactorCouplingNode`, `CointegrationRootNode`, & `CointegrationCouplingNode`
  (`LinearFactorCouplingNode.forward`, `CointegrationRootNode.forward`, `CointegrationCouplingNode.forward`).

Using an algebraic expectation functional `ExpectationModel` over a commutative `ℝ`-algebra
keeps all moment proofs elementary and free of `MeasureTheory` boilerplate. -/

open Finset Matrix
open scoped BigOperators

@[expose] public section

namespace Aiono.Stochastic

/-! ## Algebraic Expectation, Covariance, and Variance -/

/-- Minimal algebraic expectation model on a commutative `ℝ`-algebra `A`:
a unital `ℝ`-linear functional `E` with `E (x^2) ≥ 0`. -/
structure ExpectationModel (A : Type*) [CommRing A] [Algebra ℝ A] where
  E : A →ₗ[ℝ] ℝ
  E_one : E 1 = 1
  E_sq_nonneg : ∀ x, 0 ≤ E (x ^ 2)

namespace ExpectationModel

variable {A : Type*} [CommRing A] [Algebra ℝ A] (M : ExpectationModel A)

/-- Centered random variable `x - E[x]`. -/
def center (x : A) : A := x - algebraMap ℝ A (M.E x)

/-- Covariance `Cov(x, y) = E[(x - E[x])(y - E[y])]`. -/
def cov (x y : A) : ℝ := M.E (M.center x * M.center y)

/-- Variance `Var(x) = E[(x - E[x])^2]`. -/
def var (x : A) : ℝ := M.E (M.center x ^ 2)

theorem E_algebraMap (r : ℝ) : M.E (algebraMap ℝ A r) = r := by
  rw [Algebra.algebraMap_eq_smul_one, map_smul, M.E_one, smul_eq_mul, mul_one]

theorem center_add (x y : A) : M.center (x + y) = M.center x + M.center y := by
  simp only [center, map_add]
  ring

theorem center_smul (c : ℝ) (x : A) : M.center (c • x) = c • M.center x := by
  simp only [center, map_smul, smul_eq_mul, Algebra.algebraMap_eq_smul_one, smul_sub, smul_smul]

theorem center_sum {ι : Type*} (s : Finset ι) (f : ι → A) :
    M.center (∑ i ∈ s, f i) = ∑ i ∈ s, M.center (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [center]
  | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha, M.center_add, ih]

theorem var_eq_cov_self (x : A) : M.var x = M.cov x x := by
  simp [var, cov, sq]

theorem var_nonneg (x : A) : 0 ≤ M.var x := M.E_sq_nonneg _

theorem cov_comm (x y : A) : M.cov x y = M.cov y x := by
  simp [cov, mul_comm]

theorem var_smul (c : ℝ) (x : A) : M.var (c • x) = c ^ 2 * M.var x := by
  unfold var
  rw [M.center_smul, smul_pow, map_smul, smul_eq_mul]

theorem var_add_eq (x y : A) :
    M.var (x + y) = M.var x + 2 * M.cov x y + M.var y := by
  unfold var cov
  rw [M.center_add]
  have hexp : (M.center x + M.center y) ^ 2 =
      M.center x ^ 2 + (2 : ℝ) • (M.center x * M.center y) + M.center y ^ 2 := by
    rw [Algebra.smul_def, map_ofNat]
    ring
  rw [hexp, map_add, map_add, map_smul, smul_eq_mul]

theorem var_sum_uncorr {ι : Type*} (s : Finset ι) (c : ι → ℝ) (X : ι → A)
    (huncorr : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → M.cov (X i) (X j) = 0) :
    M.var (∑ i ∈ s, c i • X i) = ∑ i ∈ s, c i ^ 2 * M.var (X i) := by
  unfold var
  rw [M.center_sum]
  have hexp :
      (∑ i ∈ s, M.center (c i • X i)) ^ 2 =
        ∑ i ∈ s, ∑ j ∈ s, (c i * c j) • (M.center (X i) * M.center (X j)) := by
    rw [sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [M.center_smul, M.center_smul, smul_mul_smul_comm]
  rw [hexp, map_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [map_sum]
  have hrow :
      ∑ j ∈ s, M.E ((c i * c j) • (M.center (X i) * M.center (X j))) =
        M.E ((c i * c i) • (M.center (X i) * M.center (X i))) := by
    refine Finset.sum_eq_single i (fun j hj hji => ?_) (fun hni => (hni hi).elim)
    rw [map_smul, smul_eq_mul]
    have hc : M.cov (X i) (X j) = 0 := huncorr i hi j hj hji.symm
    change (c i * c j) * M.cov (X i) (X j) = 0
    rw [hc, mul_zero]
  rw [hrow, map_smul, smul_eq_mul, ← sq, ← sq]

theorem E_sum_smul {ι : Type*} (s : Finset ι) (c : ι → ℝ) (X : ι → A) :
    M.E (∑ i ∈ s, c i • X i) = ∑ i ∈ s, c i * M.E (X i) := by
  simp [map_sum, map_smul, smul_eq_mul]

end ExpectationModel

/-! ## 1. `RootDirichletMixupNode` Variance Preservation & Mean-Inflation Bounds -/

/-- Exact simplex squared-norm bounds `1 / K ≤ ∑ w_i² ≤ 1` for `K ≥ 1`, `w_i ≥ 0`, `∑ w_i = 1`. -/
theorem simplex_sum_sq_bounds {K : ℕ} (hK : 1 ≤ K) {w : Fin K → ℝ}
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i, w i = 1) :
    1 / (K : ℝ) ≤ ∑ i, w i ^ 2 ∧ ∑ i, w i ^ 2 ≤ 1 := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast (Nat.lt_of_lt_of_le Nat.zero_lt_one hK)
  have hcs := Aiono.sq_sum_le_card_mul_sum_sq w
  rw [hsum, one_pow] at hcs
  have hlo : 1 / (K : ℝ) ≤ ∑ i, w i ^ 2 := by
    rw [div_le_iff₀ hKpos]
    linarith
  have hhi : ∑ i, w i ^ 2 ≤ 1 := by
    have h := Aiono.sum_sq_le_sq_sum_of_nonneg hw
    rwa [hsum, one_pow] at h
  exact ⟨hlo, hhi⟩

/-- Unit-L2 normalized mixup weights matching `w_norm = w_t / √(∑ w_t²)` (`roots_v2.py::RootDirichletMixupNode.forward`). -/
noncomputable def mixupNormWeights {K : ℕ} (w : Fin K → ℝ) (i : Fin K) : ℝ :=
  w i / Real.sqrt (∑ j, w j ^ 2)

private theorem sum_div_eq {ι : Type*} (s : Finset ι) (f : ι → ℝ) (d : ℝ) :
    (∑ i ∈ s, f i) / d = ∑ i ∈ s, f i / d := by
  simp_rw [div_eq_mul_inv]
  exact Finset.sum_mul s f d⁻¹

theorem mixupNormWeights_sum_sq_eq_one {K : ℕ} {w : Fin K → ℝ} (hsum : ∑ i, w i = 1) :
    ∑ i, mixupNormWeights w i ^ 2 = 1 := by
  have hpos : 0 < ∑ j, w j ^ 2 := Aiono.sum_sq_pos_of_simplex hsum
  have hsq : ∀ i, mixupNormWeights w i ^ 2 = w i ^ 2 / ∑ j, w j ^ 2 := by
    intro i
    unfold mixupNormWeights
    rw [div_pow, Real.sq_sqrt (le_of_lt hpos)]
  simp_rw [hsq]
  rw [← sum_div_eq]
  exact div_self (ne_of_gt hpos)

/-- **Conditional** on fixed weights `w`, for pairwise uncorrelated components with common
variance `σ²`, unit-L2 normalized mixup preserves exact marginal variance `σ²`.
Note: for random sampled weights (`roots_v2.py::RootDirichletMixupNode.forward`) and nonzero common mean `μ`,
the unconditional variance adds `μ² · Var(∑ ŵ_i) ≥ 0` (missing-value zero substitution and
out-of-range masking in `RootDirichletMixupNode.forward` also fall outside this identity). -/
theorem mixup_variance_preserved {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {K : ℕ} {w : Fin K → ℝ} (hsum : ∑ i, w i = 1)
    (X : Fin K → A) (σ2 : ℝ)
    (hvar : ∀ i, M.var (X i) = σ2)
    (huncorr : ∀ i j, i ≠ j → M.cov (X i) (X j) = 0) :
    M.var (∑ i, mixupNormWeights w i • X i) = σ2 := by
  rw [M.var_sum_uncorr univ (mixupNormWeights w) X (fun i _ j _ hij => huncorr i j hij)]
  simp_rw [hvar, ← Finset.sum_mul, mixupNormWeights_sum_sq_eq_one hsum, one_mul]

/-- **Mean-Inflation Bounds:** for simplex weights `w` with `K ≥ 1`,
`1 ≤ (∑ w_i) / √(∑ w_j²) ≤ √K`, documenting nonzero-mean cross-fade drift on positive roots
such as queues. -/
theorem mixup_mean_inflation_bounds {K : ℕ} (hK : 1 ≤ K) {w : Fin K → ℝ}
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i, w i = 1) :
    1 ≤ (∑ i, mixupNormWeights w i) ∧ (∑ i, mixupNormWeights w i) ≤ Real.sqrt K := by
  have hsum_eq : ∑ i, mixupNormWeights w i = (∑ i, w i) / Real.sqrt (∑ j, w j ^ 2) := by
    unfold mixupNormWeights
    rw [← sum_div_eq]
  rw [hsum_eq, hsum]
  obtain ⟨hlo, hhi⟩ := simplex_sum_sq_bounds hK hw hsum
  have hpos : 0 < ∑ j, w j ^ 2 := Aiono.sum_sq_pos_of_simplex hsum
  have hsqrt_pos : 0 < Real.sqrt (∑ j, w j ^ 2) := Real.sqrt_pos.mpr hpos
  have hKpos : (0 : ℝ) < K := by exact_mod_cast (Nat.lt_of_lt_of_le Nat.zero_lt_one hK)
  constructor
  · rw [le_div_iff₀ hsqrt_pos, one_mul]
    calc Real.sqrt (∑ j, w j ^ 2) ≤ Real.sqrt 1 := Real.sqrt_le_sqrt hhi
      _ = 1 := Real.sqrt_one
  · rw [div_le_iff₀ hsqrt_pos]
    calc (1 : ℝ) = Real.sqrt ((K : ℝ) * (1 / (K : ℝ))) := by
          rw [mul_one_div, div_self (ne_of_gt hKpos), Real.sqrt_one]
      _ ≤ Real.sqrt ((K : ℝ) * ∑ j, w j ^ 2) :=
          Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left hlo (le_of_lt hKpos))
      _ = Real.sqrt K * Real.sqrt (∑ j, w j ^ 2) := Real.sqrt_mul (le_of_lt hKpos) _

/-- Lower bound `1` is attained at every simplex vertex `e_k`. -/
theorem mixup_mean_inflation_vertex {K : ℕ} (k : Fin K) :
    ∑ i, mixupNormWeights (Pi.single k (1 : ℝ)) i = 1 := by
  unfold mixupNormWeights
  rw [← sum_div_eq]
  have h1 : ∑ i : Fin K, Pi.single k (1 : ℝ) i = 1 := by
    simp [Pi.single_apply]
  have h2 : ∑ j : Fin K, ((Pi.single k (1 : ℝ) : Fin K → ℝ) j) ^ 2 = 1 := by
    simp [Pi.single_apply]
  rw [h1, h2, Real.sqrt_one, div_one]

/-- Upper bound `√K` is attained at uniform weights `w_i = 1 / K` for `K ≥ 1`. -/
theorem mixup_mean_inflation_uniform {K : ℕ} (hK : 1 ≤ K) :
    ∑ i : Fin K, mixupNormWeights (fun _ => (1 : ℝ) / K) i = Real.sqrt K := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast (Nat.lt_of_lt_of_le Nat.zero_lt_one hK)
  unfold mixupNormWeights
  rw [← sum_div_eq]
  have h1 : ∑ _i : Fin K, (1 : ℝ) / K = 1 := by
    simp [Finset.sum_const, Fintype.card_fin, ne_of_gt hKpos]
  have h2 : ∑ _j : Fin K, ((1 : ℝ) / K) ^ 2 = 1 / (K : ℝ) := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hKpos]
  rw [h1, h2, Real.sqrt_div zero_le_one, Real.sqrt_one, one_div_one_div]

/-- Equal-mean components experience exact multiplicative mean drift `((∑ w_i)/√(∑ w_j²)) * μ`. -/
theorem mixup_equal_mean_drift {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {K : ℕ} (hK : 1 ≤ K) {w : Fin K → ℝ}
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i, w i = 1) (X : Fin K → A) (μ : ℝ)
    (hmean : ∀ i, M.E (X i) = μ) (hμ : 0 ≤ μ) :
    M.E (∑ i, mixupNormWeights w i • X i) = (∑ i, mixupNormWeights w i) * μ ∧
    μ ≤ M.E (∑ i, mixupNormWeights w i • X i) ∧
    M.E (∑ i, mixupNormWeights w i • X i) ≤ Real.sqrt K * μ := by
  have heq : M.E (∑ i, mixupNormWeights w i • X i) = (∑ i, mixupNormWeights w i) * μ := by
    rw [M.E_sum_smul]
    simp_rw [hmean, ← Finset.sum_mul]
  obtain ⟨hlo, hhi⟩ := mixup_mean_inflation_bounds hK hw hsum
  exact ⟨heq, by nlinarith, by nlinarith⟩

/-! ## 2. Stationary AR(1) Constant-Variance Initialization (`long_range.py::LongRangePrecedentNode.forward`) -/

/-- Exact marginal variance invariance for AR(1): for `|φ| < 1` and unit-variance innovations
uncorrelated with the prior state, `Var(y_0) = 1 ⇒ Var(y_t) = 1` for all `t : ℕ`
(marginal variance only; does not separately assert constant mean or autocovariance).
Note: `aiono/processes/long_range.py::LongRangePrecedentNode.forward` clamps `1 - φ²` below at `1e-12` (reachable within
validated inputs, e.g. `φ = 1 - 2⁻⁴²`); `aiono/processes/coupling.py::CointegrationRootNode.forward` clamps at `1e-4`
(unreachable because `phi_high < 0.99` implies `1 - φ² > 0.0199`, and its projected spread
has covariance `P_⊥ = I - Λ Λᵀ`, matching unit variance along unit vectors in `ker Λᵀ`). -/
theorem ar1_stationary_var {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {φ : ℝ} (hφ : |φ| < 1)
    (y ε : ℕ → A)
    (hrec : ∀ t, y (t + 1) = φ • y t + Real.sqrt (1 - φ ^ 2) • ε t)
    (hε : ∀ t, M.var (ε t) = 1)
    (huncorr : ∀ t, M.cov (y t) (ε t) = 0)
    (hy0 : M.var (y 0) = 1) :
    ∀ t, M.var (y t) = 1 := by
  have h1 : 0 ≤ 1 - φ ^ 2 := by
    have hsq : φ ^ 2 < 1 := by nlinarith [abs_lt.mp hφ]
    linarith
  intro t
  induction t with
  | zero => exact hy0
  | succ t ih =>
      rw [hrec t, M.var_add_eq, M.var_smul, M.var_smul, ih, hε t, Real.sq_sqrt h1]
      have hcov : M.cov (φ • y t) (Real.sqrt (1 - φ ^ 2) • ε t) = 0 := by
        unfold ExpectationModel.cov
        rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
        change (φ * Real.sqrt (1 - φ ^ 2)) * M.cov (y t) (ε t) = 0
        rw [huncorr t, mul_zero]
      rw [hcov]
      ring

/-- Witness explaining the numerical innovation-scale floor in `long_range.py::LongRangePrecedentNode.forward`:
when `max (1 - φ²) eps = eps > 1 - φ²`, one AR(1) step strictly inflates variance above `1`.
(Note: unreachable in `coupling.py::CointegrationRootNode.forward` where `phi_high < 0.99` keeps `1 - φ² > 0.0199 > 1e-4`.) -/
theorem ar1_clamped_floor_inflates {φ eps : ℝ} (hfloor : 1 - φ ^ 2 < eps) :
    1 < φ ^ 2 + max (1 - φ ^ 2) eps := by
  have hmax : max (1 - φ ^ 2) eps = eps := max_eq_right (le_of_lt hfloor)
  rw [hmax]
  linarith

/-! ## 3. GJR-GARCH(1,1) Admissible Fixed-Point Variance (`stochastic.py::GarchNode.forward`) -/

/-- Algebraic fixed-point equivalence for GJR-GARCH(1,1): for `ω > 0` and persistence
`ρ = α + β + γ / 2`, a strictly positive fixed-point variance `v = ω + ρ v` exists **iff**
`ρ < 1` (and is uniquely `v = ω / (1 - ρ)`).
Note: `α, β, γ ≥ 0` are not needed for this scalar `iff`, though they are needed dynamically
for `h_t > 0` a.s. (verified for Python's reparameterization in `gjr_reparam_nonneg`). -/
theorem gjr_fixed_point_iff {ω α β γ : ℝ} (hω : 0 < ω) :
    let ρ := α + β + γ / 2
    (∃ v : ℝ, 0 < v ∧ v = ω + ρ * v) ↔ ρ < 1 := by
  intro ρ
  constructor
  · rintro ⟨v, hv, heq⟩
    nlinarith
  · intro hρ
    have hden : 0 < 1 - ρ := by linarith
    refine ⟨ω / (1 - ρ), div_pos hω hden, ?_⟩
    field_simp [ne_of_gt hden]
    ring

/-- Uniqueness of the positive GJR-GARCH(1,1) fixed point when `ρ < 1`. -/
theorem gjr_fixed_point_unique {ω ρ v : ℝ} (hρ : ρ < 1) (heq : v = ω + ρ * v) :
    v = ω / (1 - ρ) := by
  have hden : 1 - ρ ≠ 0 := by linarith
  field_simp [hden]
  linarith

/-- Explicit counterexample showing admissibility (`ω > 0`) is necessary for the "iff"
in `gjr_fixed_point_iff`: `ω = -1, α = 2, β = 0, γ = 0` (`ρ = 2 ≥ 1`) still has the
positive fixed point `v = 1`. -/
theorem gjr_fixed_point_inadmissible_counterexample :
    let ω : ℝ := -1
    let ρ : ℝ := 2
    ¬ (ρ < 1) ∧ ∃ v : ℝ, 0 < v ∧ v = ω + ρ * v := by
  refine ⟨by norm_num, 1, by norm_num, by norm_num⟩

/-- Unconditional expectation recursion for GJR-GARCH(1,1) conditional variance under
ideal symmetric unit-second-moment innovations (`E[z_t²] = 1`, `E[z_t² 1_{z_t < 0}] = 1/2`)
independent of `h_t`: `E[h_{t+1}] = ω + (α + β + γ / 2) E[h_t]`.
Note: in `stochastic.py::GarchNode.forward`, Student-t draws are clipped to `±30`, lowering `E[z²] = q < 1`
(effective persistence `ρ_eff = β + q(α + γ/2)`), and `cond_var` is clamped
post-scan to `[1e-8, 1e8]`. -/
theorem gjr_condVar_mean_rec {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) (ω α β γ : ℝ)
    (h zSq negInd : ℕ → A)
    (hrec : ∀ t,
      h (t + 1) = algebraMap ℝ A ω +
        ((algebraMap ℝ A α + algebraMap ℝ A γ * negInd t) * zSq t + algebraMap ℝ A β) * h t)
    (hind_z : ∀ t, M.E (zSq t * h t) = M.E (zSq t) * M.E (h t))
    (hind_neg : ∀ t, M.E (negInd t * zSq t * h t) = M.E (negInd t * zSq t) * M.E (h t))
    (hz : ∀ t, M.E (zSq t) = 1)
    (hneg : ∀ t, M.E (negInd t * zSq t) = 1 / 2) (t : ℕ) :
    M.E (h (t + 1)) = ω + (α + β + γ / 2) * M.E (h t) := by
  rw [hrec t]
  have hexp :
      algebraMap ℝ A ω +
        ((algebraMap ℝ A α + algebraMap ℝ A γ * negInd t) * zSq t + algebraMap ℝ A β) * h t =
      algebraMap ℝ A ω + α • (zSq t * h t) + γ • (negInd t * zSq t * h t) + β • h t := by
    simp only [Algebra.smul_def]
    ring
  rw [hexp, map_add, map_add, map_add, M.E_algebraMap, map_smul, map_smul, map_smul,
    smul_eq_mul, smul_eq_mul, smul_eq_mul, hind_z t, hind_neg t, hz t, hneg t]
  ring

/-- Stationarity of unconditional GJR-GARCH(1,1) variance: `m_0 = ω / (1 - ρ) ⇒ m_t = ω / (1 - ρ)`
for all `t : ℕ` (matching `stochastic.py::GarchNode.forward` for ideal unit-second-moment innovations). -/
theorem gjr_stationary_mean {ω ρ : ℝ} (hρ : ρ < 1) (m : ℕ → ℝ)
    (hrec : ∀ t, m (t + 1) = ω + ρ * m t) (hm0 : m 0 = ω / (1 - ρ)) :
    ∀ t, m t = ω / (1 - ρ) := by
  have hden : 1 - ρ ≠ 0 := by linarith
  intro t
  induction t with
  | zero => exact hm0
  | succ t ih =>
      rw [hrec t, ih]
      field_simp [hden]
      ring

/-- Exact verification of the reparameterization in `stochastic.py::GarchNode.forward`:
`alpha = ρ * alphaFrac`, `gamma = 2 * ρ * gammaHalfFrac`,
`beta = ρ - alpha - 0.5 * gamma`, `omega = targetVar * (1 - ρ)`. -/
theorem gjr_reparam_exact {ρ alphaFrac gammaHalfFrac targetVar : ℝ} (hρ : ρ < 1) :
    let α := ρ * alphaFrac
    let γ := 2 * ρ * gammaHalfFrac
    let β := ρ - α - (1 / 2) * γ
    let ω := targetVar * (1 - ρ)
    α + β + γ / 2 = ρ ∧ ω / (1 - ρ) = targetVar := by
  have hden : 1 - ρ ≠ 0 := by linarith
  constructor
  · ring
  · field_simp [hden]

/-- Nonnegativity of Python's `GarchNode` reparameterization (`stochastic.py::GarchNode.forward`) under
its sampled ranges (`0 < ρ < 1`, `0 ≤ alphaFrac ≤ 0.25`, `0 ≤ gammaHalfFrac ≤ 0.15`, `targetVar > 0`). -/
theorem gjr_reparam_nonneg {ρ alphaFrac gammaHalfFrac targetVar : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (ha0 : 0 ≤ alphaFrac) (ha1 : alphaFrac ≤ 1 / 4)
    (hg0 : 0 ≤ gammaHalfFrac) (hg1 : gammaHalfFrac ≤ 3 / 20)
    (hv : 0 < targetVar) :
    let α := ρ * alphaFrac
    let γ := 2 * ρ * gammaHalfFrac
    let β := ρ - α - (1 / 2) * γ
    let ω := targetVar * (1 - ρ)
    0 ≤ α ∧ 0 ≤ γ ∧ (3 / 5) * ρ ≤ β ∧ 0 < ω := by
  dsimp only
  refine ⟨by positivity, by positivity, by nlinarith, mul_pos hv (by linarith)⟩

/-! ## 4. ARFIMA Fractional Weights (Elementary Telescoping), Finite-Horizon Norm & AR(2) IR -/

/-- Recursive ARFIMA fractional-differencing MA(∞) weights:
`ψ 0 = 1`, `ψ (n + 1) = ψ n * (n + d) / (n + 1)` (matching `Γ(n + d) / (Γ(d) Γ(n + 1))`
in `stochastic.py::FFTArmaNode.forward`, proved in `arfimaWeight_eq_gamma`). -/
noncomputable def arfimaWeight (d : ℝ) : ℕ → ℝ
  | 0 => 1
  | n + 1 => arfimaWeight d n * (n + d) / (n + 1)

/-- Exact correspondence between recursive `arfimaWeight` and Python's Gamma-ratio formula
`exp(lgamma(n + d) - lgamma(d) - lgamma(n + 1))` (`stochastic.py::FFTArmaNode.forward`) for `d > 0`. -/
theorem arfimaWeight_eq_gamma {d : ℝ} (hd : 0 < d) :
    ∀ n : ℕ, arfimaWeight d n = Real.Gamma (n + d) / (Real.Gamma d * Real.Gamma (n + 1))
  | 0 => by
      have hGd : Real.Gamma d ≠ 0 := ne_of_gt (Real.Gamma_pos_of_pos hd)
      simp [arfimaWeight, Real.Gamma_one, hGd]
  | n + 1 => by
      have hnd : (n : ℝ) + d ≠ 0 := by positivity
      have hn1 : (n : ℝ) + 1 ≠ 0 := by positivity
      have hGd : Real.Gamma d ≠ 0 := ne_of_gt (Real.Gamma_pos_of_pos hd)
      have hGn1 : Real.Gamma ((n : ℝ) + 1) ≠ 0 := ne_of_gt (Real.Gamma_pos_of_pos (by positivity))
      rw [arfimaWeight, arfimaWeight_eq_gamma hd n]
      have h1 : ((n + 1 : ℕ) : ℝ) + d = ((n : ℝ) + d) + 1 := by push_cast; ring
      have h2 : ((n + 1 : ℕ) : ℝ) + 1 = ((n : ℝ) + 1) + 1 := by push_cast; ring
      rw [h1, h2, Real.Gamma_add_one hnd, Real.Gamma_add_one hn1]
      field_simp [hGd, hGn1, hn1]

theorem arfimaWeight_pos {d : ℝ} (hd : 0 < d) : ∀ n, 0 < arfimaWeight d n
  | 0 => by simp [arfimaWeight]
  | n + 1 => by
      have hprev := arfimaWeight_pos hd n
      unfold arfimaWeight
      positivity

/-- Exact elementary telescoping identity (zero Gamma asymptotics):
`n * ψ_n² - (n + 1) * ψ_{n+1}² = (1 - 2d - (1 - d)² / (n + 1)) * ψ_n²`. -/
theorem arfimaWeight_telescope (d : ℝ) (n : ℕ) :
    (n : ℝ) * arfimaWeight d n ^ 2 - (n + 1 : ℝ) * arfimaWeight d (n + 1) ^ 2 =
      (1 - 2 * d - (1 - d) ^ 2 / (n + 1 : ℝ)) * arfimaWeight d n ^ 2 := by
  have hpos : (n + 1 : ℝ) ≠ 0 := by positivity
  simp only [arfimaWeight]
  field_simp [hpos]
  ring

/-- For `0 < d < 1 / 2`, the squared ARFIMA weights are summable (finite asymptotic variance),
proved purely from `arfimaWeight_telescope`. (`0 < d` matches `FFTArmaNode`'s `(0, 1)` domain;
algebraically only `d < 1 / 2` is used.) -/
theorem arfimaWeight_sq_summable {d : ℝ} (_hd0 : 0 < d) (hd1 : d < 1 / 2) :
    Summable (fun n => arfimaWeight d n ^ 2) := by
  set c : ℝ := (1 - 2 * d) / 2
  have hc : 0 < c := by dsimp [c]; linarith
  obtain ⟨N, hN⟩ := exists_nat_gt ((1 - d) ^ 2 / c)
  have hstep : ∀ k : ℕ,
      c * arfimaWeight d (N + k) ^ 2 ≤
        ((N + k : ℕ) : ℝ) * arfimaWeight d (N + k) ^ 2 -
        ((N + k + 1 : ℕ) : ℝ) * arfimaWeight d (N + k + 1) ^ 2 := by
    intro k
    have htel := arfimaWeight_telescope d (N + k)
    have hden_pos : (0 : ℝ) < (N + k : ℕ) + 1 := by positivity
    have hNk : (1 - d) ^ 2 / c < ((N + k : ℕ) : ℝ) + 1 := by
      have : (N : ℝ) ≤ (N + k : ℕ) := by exact_mod_cast Nat.le_add_right N k
      linarith
    have hbound : (1 - d) ^ 2 / (((N + k : ℕ) : ℝ) + 1) ≤ c := by
      rw [div_le_iff₀ hden_pos]
      have hmul : (1 - d) ^ 2 < c * (((N + k : ℕ) : ℝ) + 1) := by
        rwa [div_lt_iff₀ hc, mul_comm] at hNk
      linarith
    have hcoeff : c ≤ 1 - 2 * d - (1 - d) ^ 2 / (((N + k : ℕ) : ℝ) + 1) := by
      dsimp [c] at hbound ⊢; linarith
    have hsq_nn : 0 ≤ arfimaWeight d (N + k) ^ 2 := sq_nonneg _
    have hcast : ((N + k + 1 : ℕ) : ℝ) = ((N + k : ℕ) : ℝ) + 1 := by push_cast; ring
    rw [hcast, htel]
    exact mul_le_mul_of_nonneg_right hcoeff hsq_nn
  have htele_sum : ∀ m : ℕ,
      ∑ k ∈ range m, c * arfimaWeight d (N + k) ^ 2 ≤
        (N : ℝ) * arfimaWeight d N ^ 2 := by
    intro m
    have hpart : ∀ r : ℕ,
        ∑ k ∈ range r,
          (((N + k : ℕ) : ℝ) * arfimaWeight d (N + k) ^ 2 -
           ((N + k + 1 : ℕ) : ℝ) * arfimaWeight d (N + k + 1) ^ 2) =
        (N : ℝ) * arfimaWeight d N ^ 2 -
        ((N + r : ℕ) : ℝ) * arfimaWeight d (N + r) ^ 2 := by
      intro r
      induction r with
      | zero => simp
      | succ r ihr =>
          rw [Finset.sum_range_succ, ihr]
          have : N + (r + 1) = N + r + 1 := by omega
          rw [this]
          ring
    have hle := Finset.sum_le_sum fun k (_ : k ∈ range m) => hstep k
    rw [hpart m] at hle
    have hdrop : 0 ≤ ((N + m : ℕ) : ℝ) * arfimaWeight d (N + m) ^ 2 := by
      positivity
    linarith
  have htail : Summable (fun k => arfimaWeight d (N + k) ^ 2) := by
    refine summable_of_sum_range_le (c := (N : ℝ) * arfimaWeight d N ^ 2 / c)
      (fun k => sq_nonneg _) (fun m => ?_)
    have hm := htele_sum m
    rw [← Finset.mul_sum] at hm
    rwa [le_div_iff₀ hc, mul_comm]
  exact (summable_nat_add_iff N).mp (by simpa [add_comm] using htail)

/-- For `d ≥ 1 / 2`, the squared ARFIMA weights are NOT summable (non-stationary / infinite
asymptotic variance), proved purely from `arfimaWeight_telescope` and harmonic comparison. -/
theorem arfimaWeight_sq_not_summable {d : ℝ} (hd : 1 / 2 ≤ d) :
    ¬ Summable (fun n => arfimaWeight d n ^ 2) := by
  have hd_pos : 0 < d := by linarith
  have hmono : ∀ n : ℕ, (n : ℝ) * arfimaWeight d n ^ 2 ≤
      (n + 1 : ℝ) * arfimaWeight d (n + 1) ^ 2 := by
    intro n
    have htel := arfimaWeight_telescope d n
    have hneg : 1 - 2 * d - (1 - d) ^ 2 / (n + 1 : ℝ) ≤ 0 := by
      have h1 : 1 - 2 * d ≤ 0 := by linarith
      have h2 : 0 ≤ (1 - d) ^ 2 / (n + 1 : ℝ) := by positivity
      linarith
    have hprod : (1 - 2 * d - (1 - d) ^ 2 / (n + 1 : ℝ)) * arfimaWeight d n ^ 2 ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg hneg (sq_nonneg _)
    linarith
  have hge1 : ∀ n : ℕ, 1 ≤ n → arfimaWeight d 1 ^ 2 ≤ (n : ℝ) * arfimaWeight d n ^ 2 := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
        by_cases hm : m = 0
        · subst hm; simp
        · have hm1 : 1 ≤ m := by omega
          calc arfimaWeight d 1 ^ 2
              ≤ (m : ℝ) * arfimaWeight d m ^ 2 := ih hm1
            _ ≤ ((m : ℝ) + 1) * arfimaWeight d (m + 1) ^ 2 := hmono m
            _ = ((m + 1 : ℕ) : ℝ) * arfimaWeight d (m + 1) ^ 2 := by push_cast; ring
  intro hsum
  have hψ1_pos : 0 < arfimaWeight d 1 ^ 2 := sq_pos_of_pos (arfimaWeight_pos hd_pos 1)
  have hharm_le : ∀ n : ℕ, arfimaWeight d 1 ^ 2 * ((n + 1 : ℕ) : ℝ)⁻¹ ≤
      arfimaWeight d (n + 1) ^ 2 := by
    intro n
    have hpos : (0 : ℝ) < (n + 1 : ℕ) := by positivity
    rw [mul_inv_le_iff₀ hpos, mul_comm]
    exact hge1 (n + 1) (by omega)
  have hshift : Summable (fun n : ℕ => arfimaWeight d (n + 1) ^ 2) :=
    (summable_nat_add_iff 1).mpr hsum
  have hscaled_harm : Summable (fun n : ℕ => arfimaWeight d 1 ^ 2 * ((n + 1 : ℕ) : ℝ)⁻¹) :=
    Summable.of_nonneg_of_le (fun _ => by positivity) hharm_le hshift
  have hinv_shift : Summable (fun n : ℕ => ((n + 1 : ℕ) : ℝ)⁻¹) := by
    have := hscaled_harm.mul_left (arfimaWeight d 1 ^ 2)⁻¹
    refine this.congr fun n => ?_
    have hne : arfimaWeight d 1 ^ 2 ≠ 0 := ne_of_gt hψ1_pos
    rw [← mul_assoc, inv_mul_cancel₀ hne, one_mul]
  have hinv : Summable (fun n : ℕ => (n : ℝ)⁻¹) :=
    (summable_nat_add_iff 1).mp hinv_shift
  exact Real.not_summable_natCast_inv hinv

/-- Finite-horizon causal IR variance normalization matching `stochastic.py::FFTArmaNode.forward` (before
optional integration via `diff_prob`): for uncorrelated unit-variance innovations,
normalizing by `√(∑_{k < L} h_k²)` gives exact marginal variance `(∑_{k ≤ t} h_k²) / (∑_{k < L} h_k²)`,
reaching `1` at `t = L - 1` (here `L` corresponds to Python `history_len + seq_len`). -/
theorem finiteHorizon_causal_var {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {L : ℕ} (hL : 1 ≤ L) (h : ℕ → ℝ)
    (hE_pos : 0 < ∑ k ∈ range L, h k ^ 2)
    (ε : ℕ → A)
    (hε_var : ∀ i, M.var (ε i) = 1)
    (hε_uncorr : ∀ i j, i ≠ j → M.cov (ε i) (ε j) = 0) :
    let norm := Real.sqrt (∑ k ∈ range L, h k ^ 2)
    let y : ℕ → A := fun t => (∑ k ∈ range (t + 1), (h k / norm) • ε (t - k))
    (∀ t, t < L → M.var (y t) = (∑ k ∈ range (t + 1), h k ^ 2) / (∑ k ∈ range L, h k ^ 2)) ∧
    M.var (y (L - 1)) = 1 := by
  intro norm y
  have hvar_eq : ∀ t, t < L →
      M.var (y t) = (∑ k ∈ range (t + 1), h k ^ 2) / (∑ k ∈ range L, h k ^ 2) := by
    intro t _
    dsimp only [y]
    rw [M.var_sum_uncorr (range (t + 1)) (fun k => h k / norm) (fun k => ε (t - k))]
    · have hterm : ∀ k ∈ range (t + 1), (h k / norm) ^ 2 * M.var (ε (t - k)) = h k ^ 2 / ∑ j ∈ range L, h j ^ 2 := by
        intro k _
        rw [hε_var, mul_one, div_pow, Real.sq_sqrt (le_of_lt hE_pos)]
      rw [Finset.sum_congr rfl hterm, ← sum_div_eq]
    · intro i hi j hj hij
      have hi' : i ≤ t := by rw [Finset.mem_range] at hi; omega
      have hj' : j ≤ t := by rw [Finset.mem_range] at hj; omega
      exact hε_uncorr (t - i) (t - j) (by omega)
  refine ⟨hvar_eq, ?_⟩
  rw [hvar_eq (L - 1) (by omega)]
  have hadd : L - 1 + 1 = L := by omega
  rw [hadd, div_self (ne_of_gt hE_pos)]

/-- Complex-conjugate AR(2) causal impulse response matching `stochastic.py::FFTArmaNode.forward`:
`h k = r^k * sin((k + 1) * θ) / sin θ`. -/
noncomputable def ar2IR (r θ : ℝ) (k : ℕ) : ℝ :=
  r ^ k * (Real.sin ((k + 1 : ℕ) * θ) / Real.sin θ)

theorem ar2IR_zero (r : ℝ) {θ : ℝ} (hθ : Real.sin θ ≠ 0) :
    ar2IR r θ 0 = 1 := by
  simp [ar2IR, div_self hθ]

theorem ar2IR_one (r : ℝ) {θ : ℝ} (hθ : Real.sin θ ≠ 0) :
    ar2IR r θ 1 = 2 * r * Real.cos θ := by
  unfold ar2IR
  push_cast
  rw [Real.sin_two_mul]
  field_simp [hθ]

/-- Exact 2nd-order linear recurrence for `(1 - 2 r cos θ z⁻¹ + r² z⁻²)⁻¹`. -/
theorem ar2IR_rec (r : ℝ) {θ : ℝ} (hθ : Real.sin θ ≠ 0) (k : ℕ) :
    ar2IR r θ (k + 2) =
      2 * r * Real.cos θ * ar2IR r θ (k + 1) - r ^ 2 * ar2IR r θ k := by
  unfold ar2IR
  have htrig :
      Real.sin (((k + 2 + 1 : ℕ) : ℝ) * θ) =
        2 * Real.cos θ * Real.sin (((k + 1 + 1 : ℕ) : ℝ) * θ) -
        Real.sin (((k + 1 : ℕ) : ℝ) * θ) := by
    have ha : ((k + 2 + 1 : ℕ) : ℝ) * θ = ((k + 1 + 1 : ℕ) : ℝ) * θ + θ := by
      push_cast; ring
    have hb : ((k + 1 : ℕ) : ℝ) * θ = ((k + 1 + 1 : ℕ) : ℝ) * θ - θ := by
      push_cast; ring
    rw [ha, hb, Real.sin_add, Real.sin_sub]
    ring
  rw [htrig]
  have hp2 : r ^ (k + 2) = r ^ 2 * r ^ k := by ring
  have hp1 : r ^ (k + 1) = r * r ^ k := by ring
  rw [hp2, hp1]
  field_simp [hθ]

/-- Square-summability of the AR(2) causal impulse response for every strictly stable radius
`|r| < 1` and `sin θ ≠ 0`. -/
theorem ar2IR_sq_summable {r θ : ℝ} (hr : |r| < 1) (hθ : Real.sin θ ≠ 0) :
    Summable (fun k => ar2IR r θ k ^ 2) := by
  have hr2 : r ^ 2 < 1 := by nlinarith [abs_lt.mp hr]
  have hgeom : Summable (fun k : ℕ => (Real.sin θ ^ 2)⁻¹ * (r ^ 2) ^ k) :=
    (summable_geometric_of_lt_one (sq_nonneg r) hr2).mul_left _
  refine Summable.of_nonneg_of_le (fun _ => sq_nonneg _) (fun k => ?_) hgeom
  unfold ar2IR
  rw [mul_pow, div_pow, ← pow_mul, mul_comm k 2, pow_mul]
  have hsin_le : Real.sin (((k + 1 : ℕ) : ℝ) * θ) ^ 2 ≤ 1 := by
    have h := Real.abs_sin_le_one (((k + 1 : ℕ) : ℝ) * θ)
    have hsq := sq_abs (Real.sin (((k + 1 : ℕ) : ℝ) * θ))
    have hnn := abs_nonneg (Real.sin (((k + 1 : ℕ) : ℝ) * θ))
    nlinarith
  have hden_pos : 0 < Real.sin θ ^ 2 := sq_pos_of_ne_zero hθ
  have hdiv_le : Real.sin (((k + 1 : ℕ) : ℝ) * θ) ^ 2 / Real.sin θ ^ 2 ≤ (Real.sin θ ^ 2)⁻¹ := by
    rw [div_eq_mul_inv]
    calc Real.sin (((k + 1 : ℕ) : ℝ) * θ) ^ 2 * (Real.sin θ ^ 2)⁻¹
        ≤ 1 * (Real.sin θ ^ 2)⁻¹ :=
          mul_le_mul_of_nonneg_right hsin_le (le_of_lt (inv_pos.mpr hden_pos))
      _ = (Real.sin θ ^ 2)⁻¹ := one_mul _
  calc (r ^ 2) ^ k * (Real.sin (((k + 1 : ℕ) : ℝ) * θ) ^ 2 / Real.sin θ ^ 2)
      ≤ (r ^ 2) ^ k * (Real.sin θ ^ 2)⁻¹ :=
        mul_le_mul_of_nonneg_left hdiv_le (by positivity)
    _ = (Real.sin θ ^ 2)⁻¹ * (r ^ 2) ^ k := mul_comm _ _

/-! ## 5. Active-Subspace Orthogonal Mixing & Projected Cointegration (`coupling.py`) -/

/-- Squared Euclidean norm `x ⬝ᵥ x` on `Fin n → ℝ`. -/
def sqNorm {n : ℕ} (x : Fin n → ℝ) : ℝ := x ⬝ᵥ x

theorem sqNorm_eq_sum_sq {n : ℕ} (x : Fin n → ℝ) : sqNorm x = ∑ i, x i ^ 2 := by
  simp [sqNorm, dotProduct, sq]

theorem sqNorm_eq_zero_iff {n : ℕ} (x : Fin n → ℝ) : sqNorm x = 0 ↔ x = 0 := by
  rw [sqNorm_eq_sum_sq]
  constructor
  · intro h
    funext i
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j)).mp h
    exact sq_eq_zero_iff.mp (hall i (Finset.mem_univ i))
  · rintro rfl; simp

/-- Active-subspace orthogonal mixing preserves exact projected energy `‖Q x‖² = ‖P x‖²`
whenever `Qᵀ * Q = P` for a symmetric idempotent projector `P` (`P² = P`, `Pᵀ = P`),
and annihilates the entire inactive subspace `(1 - P) x` (zero inactive-channel leakage).
Applies to `LinearFactorCouplingNode(mode="uniform")` (`coupling.py::_random_active_orthogonal_square`, `LinearFactorCouplingNode.forward`);
the default `mode="power_law"`, `dominant`, and `dipole` branches (`coupling.py::LinearFactorCouplingNode.forward`)
are Frobenius-normalized rather than orthogonal and enforce zero leakage via explicit masks
(`coupling.py::LinearFactorCouplingNode.forward`). -/
theorem active_orth_energy_and_no_leak {C : ℕ}
    (Q P : Matrix (Fin C) (Fin C) ℝ)
    (hQtQ : Qᵀ * Q = P) (hPidem : P * P = P) (hPsym : Pᵀ = P) (x : Fin C → ℝ) :
    sqNorm (Q *ᵥ x) = sqNorm (P *ᵥ x) ∧
    Q *ᵥ (x - P *ᵥ x) = 0 ∧
    Q *ᵥ (P *ᵥ x) = Q *ᵥ x := by
  have henergy : ∀ v : Fin C → ℝ, sqNorm (Q *ᵥ v) = sqNorm (P *ᵥ v) := by
    intro v
    unfold sqNorm
    calc (Q *ᵥ v) ⬝ᵥ (Q *ᵥ v)
        = (v ᵥ* Qᵀ) ⬝ᵥ (Q *ᵥ v) := by rw [Matrix.vecMul_transpose]
      _ = v ⬝ᵥ (Qᵀ *ᵥ (Q *ᵥ v)) := (Matrix.dotProduct_mulVec v Qᵀ (Q *ᵥ v)).symm
      _ = v ⬝ᵥ ((Qᵀ * Q) *ᵥ v) := by rw [Matrix.mulVec_mulVec]
      _ = v ⬝ᵥ (P *ᵥ v) := by rw [hQtQ]
      _ = v ⬝ᵥ ((Pᵀ * P) *ᵥ v) := by rw [hPsym, hPidem]
      _ = v ⬝ᵥ (Pᵀ *ᵥ (P *ᵥ v)) := by rw [Matrix.mulVec_mulVec]
      _ = (v ᵥ* Pᵀ) ⬝ᵥ (P *ᵥ v) := Matrix.dotProduct_mulVec v Pᵀ (P *ᵥ v)
      _ = (P *ᵥ v) ⬝ᵥ (P *ᵥ v) := by rw [← Matrix.vecMul_transpose]
  have hkill : Q *ᵥ (x - P *ᵥ x) = 0 := by
    apply (sqNorm_eq_zero_iff _).mp
    rw [henergy]
    have hzero : P *ᵥ (x - P *ᵥ x) = 0 := by
      rw [Matrix.mulVec_sub, Matrix.mulVec_mulVec, hPidem, sub_self]
    rw [hzero]
    simp [sqNorm]
  have hproj : Q *ᵥ (P *ᵥ x) = Q *ᵥ x := by
    have : Q *ᵥ x - Q *ᵥ (P *ᵥ x) = 0 := by rwa [← Matrix.mulVec_sub]
    exact (sub_eq_zero.mp this).symm
  exact ⟨henergy x, hkill, hproj⟩

/-- Diagonal active-channel mask projector `diag(1_{active i})` is symmetric and idempotent. -/
def activeProj {C : ℕ} (active : Fin C → Bool) : Matrix (Fin C) (Fin C) ℝ :=
  Matrix.diagonal fun i => if active i then 1 else 0

theorem activeProj_idem {C : ℕ} (active : Fin C → Bool) :
    activeProj active * activeProj active = activeProj active := by
  unfold activeProj
  rw [Matrix.diagonal_mul_diagonal]
  congr 1; funext i
  cases active i <;> norm_num

theorem activeProj_symm {C : ℕ} (active : Fin C → Bool) :
    (activeProj active)ᵀ = activeProj active := by
  simp [activeProj]

/-- For block-embedded orthogonal `Q` with `Qᵀ * Q = activeProj active` and
`Q * Qᵀ = activeProj active`, inactive input channels do not leak into outputs and inactive
output channels remain identically zero. -/
theorem active_orth_block_zero_leak {C : ℕ} (active : Fin C → Bool)
    (Q : Matrix (Fin C) (Fin C) ℝ)
    (hQtQ : Qᵀ * Q = activeProj active)
    (hQQt : Q * Qᵀ = activeProj active) (x : Fin C → ℝ) :
    sqNorm (Q *ᵥ x) = ∑ i : Fin C, (if active i then x i ^ 2 else 0) ∧
    (∀ i, active i = false → (Q *ᵥ x) i = 0) ∧
    (∀ x', (∀ i, active i = true → x i = x' i) → Q *ᵥ x = Q *ᵥ x') := by
  have hmain := active_orth_energy_and_no_leak Q (activeProj active) hQtQ
    (activeProj_idem active) (activeProj_symm active) x
  have he : sqNorm (Q *ᵥ x) = ∑ i : Fin C, (if active i then x i ^ 2 else 0) := by
    rw [hmain.1, sqNorm_eq_sum_sq]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [activeProj, Matrix.mulVec_diagonal]
    cases active i <;> norm_num
  have hout : ∀ i, active i = false → (Q *ᵥ x) i = 0 := by
    intro i hi
    have hfix : (activeProj active) *ᵥ (Q *ᵥ x) = Q *ᵥ x := by
      have hsq : sqNorm (Q *ᵥ x - activeProj active *ᵥ (Q *ᵥ x)) = 0 := by
        have hP : (1 - activeProj active) * Q = 0 := by
          have h := active_orth_energy_and_no_leak Qᵀ (activeProj active)
            (by simpa using hQQt) (activeProj_idem active) (activeProj_symm active)
          have htr0 : Qᵀ - Qᵀ * activeProj active = 0 := by
            ext u v
            have hv' := congrFun (h (Pi.single v 1)).2.1 u
            simp only [Matrix.mulVec_sub, Matrix.mulVec_mulVec, Pi.sub_apply, Pi.zero_apply] at hv'
            simpa [Matrix.mulVec_single, Matrix.sub_apply] using hv'
          have htr := congrArg Matrix.transpose htr0
          simpa [Matrix.transpose_sub, Matrix.transpose_mul, activeProj_symm,
            Matrix.sub_mul, Matrix.one_mul] using htr
        have hz : (1 - activeProj active) *ᵥ (Q *ᵥ x) = 0 := by
          rw [Matrix.mulVec_mulVec, hP, Matrix.zero_mulVec]
        rw [show Q *ᵥ x - activeProj active *ᵥ (Q *ᵥ x) =
            (1 - activeProj active) *ᵥ (Q *ᵥ x) by
          rw [Matrix.sub_mulVec, Matrix.one_mulVec]]
        rw [hz]; simp [sqNorm]
      exact (sub_eq_zero.mp ((sqNorm_eq_zero_iff _).mp hsq)).symm
    have hcoord := congrFun hfix i
    simp [activeProj, Matrix.mulVec_diagonal, hi] at hcoord
    exact hcoord.symm
  have hindep : ∀ x', (∀ i, active i = true → x i = x' i) → Q *ᵥ x = Q *ᵥ x' := by
    intro x' hx'
    rw [← hmain.2.2,
      ← (active_orth_energy_and_no_leak Q (activeProj active) hQtQ
        (activeProj_idem active) (activeProj_symm active) x').2.2]
    congr 1; funext i
    simp only [activeProj, Matrix.mulVec_diagonal]
    cases ha : active i
    · simp
    · simp [hx' i ha]
  exact ⟨he, hout, hindep⟩

/-- For orthonormal factor loadings `Λ` (`Λᵀ * Λ = 1`), the complementary projector
`P_⊥ = 1 - Λ * Λᵀ` is symmetric and idempotent (matching `CointegrationRootNode` in
`coupling.py::CointegrationRootNode.forward`). -/
theorem cointegration_orth_proj_spec {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (hΛ : Λᵀ * Λ = 1) :
    let Pperp := (1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ
    Pperpᵀ = Pperp ∧ Pperp * Pperp = Pperp := by
  intro Pperp
  constructor
  · simp [Pperp, Matrix.transpose_mul]
  · dsimp only [Pperp]
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
      Matrix.mul_assoc, ← Matrix.mul_assoc Λᵀ Λ Λᵀ, hΛ, Matrix.one_mul, Matrix.one_mul]
    abel

/-- **Projected Cointegration Annihilation:** every left-nullspace vector `β` (`Λᵀ *ᵥ β = 0`)
annihilates the `I(1)` common trend identically, leaving only the stationary spread `β ⬝ᵥ u`. -/
theorem cointegration_annihilates_trend {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (β u : Fin C → ℝ) (f : Fin r → ℝ) (hβ : Λᵀ *ᵥ β = 0) :
    let Pperp := (1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ
    β ⬝ᵥ (Λ *ᵥ f + Pperp *ᵥ u) = β ⬝ᵥ u := by
  intro Pperp
  have htrend : β ⬝ᵥ (Λ *ᵥ f) = 0 := by
    calc β ⬝ᵥ (Λ *ᵥ f)
        = (β ᵥ* Λ) ⬝ᵥ f := (Matrix.dotProduct_mulVec β Λ f)
      _ = (Λᵀ *ᵥ β) ⬝ᵥ f := by rw [← Matrix.mulVec_transpose]
      _ = 0 := by rw [hβ, zero_dotProduct]
  have hproj : β ⬝ᵥ (Pperp *ᵥ u) = β ⬝ᵥ u := by
    dsimp only [Pperp]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub]
    have hkill : β ⬝ᵥ ((Λ * Λᵀ) *ᵥ u) = 0 := by
      rw [← Matrix.mulVec_mulVec]
      calc β ⬝ᵥ (Λ *ᵥ (Λᵀ *ᵥ u))
          = (β ᵥ* Λ) ⬝ᵥ (Λᵀ *ᵥ u) := Matrix.dotProduct_mulVec β Λ (Λᵀ *ᵥ u)
        _ = (Λᵀ *ᵥ β) ⬝ᵥ (Λᵀ *ᵥ u) := by rw [← Matrix.mulVec_transpose]
        _ = 0 := by rw [hβ, zero_dotProduct]
    rw [hkill, sub_zero]
  rw [dotProduct_add, htrend, hproj, zero_add]

/-- **Cointegrating Space Dimension:** if `Λ : Matrix (Fin C) (Fin r) ℝ` has rank `r < C`,
then the cointegrating left-nullspace `ker Λᵀ` is nontrivial with exact dimension `C - r`. -/
theorem cointegration_nullspace_finrank {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (hrank : Λ.rank = r) (hlt : r < C) :
    0 < Module.finrank ℝ (LinearMap.ker Λᵀ.mulVecLin) ∧
    Module.finrank ℝ (LinearMap.ker Λᵀ.mulVecLin) = C - r := by
  have hnull := LinearMap.finrank_range_add_finrank_ker Λᵀ.mulVecLin
  have hdom : Module.finrank ℝ (Fin C → ℝ) = C := by
    simp [Module.finrank_fintype_fun_eq_card]
  have htr : Module.finrank ℝ (LinearMap.range Λᵀ.mulVecLin) = Λ.rank := by
    rw [← Matrix.rank_transpose Λ]
    exact (Matrix.rank_eq_finrank_range_toLin Λᵀ (Pi.basisFun ℝ (Fin r)) (Pi.basisFun ℝ (Fin C))).symm
  rw [hdom, htr, hrank] at hnull
  have heq : Module.finrank ℝ (LinearMap.ker Λᵀ.mulVecLin) = C - r := by omega
  exact ⟨by omega, heq⟩

/-! ## 6. `StochasticVolNode` EGARCH Analytical Variance (`stochastic.py::StochasticVolNode`) -/

/-- Exact EGARCH forcing shock mean and variance (certifying `stochastic.py::StochasticVolNode`):
for standard symmetric innovation `z` with `E[z] = 0`, `E[z²] = 1`, `E[|z|] = √(2/π)`,
`|z|² = z²`, and `E[z·|z|] = 0`, the shock `0.25 * (|z| - √(2/π)) + λ * z` has mean `0`
and exact variance `0.0625 * (1 - 2 / π) + λ²`. -/
theorem egarch_forcing_moments {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) (z absZ : A) (lam : ℝ)
    (hEz : M.E z = 0) (hEz2 : M.E (z ^ 2) = 1)
    (hEabs : M.E absZ = Real.sqrt (2 / Real.pi))
    (habs_sq : absZ ^ 2 = z ^ 2)
    (hEz_abs : M.E (z * absZ) = 0) :
    let shock : A := (1 / 4 : ℝ) • (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) + lam • z
    M.E shock = 0 ∧
      M.var shock = (1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2 := by
  intro shock
  have hc_nn : 0 ≤ 2 / Real.pi := by positivity
  have hsqrt_sq : Real.sqrt (2 / Real.pi) ^ 2 = 2 / Real.pi := Real.sq_sqrt hc_nn
  have hEshock : M.E shock = 0 := by
    dsimp only [shock]
    rw [map_add, map_smul, map_sub, map_smul, M.E_algebraMap, hEabs, hEz]
    simp
  have hE_abs_c : M.E (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) = 0 := by
    rw [map_sub, M.E_algebraMap, hEabs, sub_self]
  have hvar_abs : M.var (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) = 1 - 2 / Real.pi := by
    unfold ExpectationModel.var ExpectationModel.center
    rw [hE_abs_c, map_zero, sub_zero]
    have hexp : (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) ^ 2 =
        absZ ^ 2 - (2 * Real.sqrt (2 / Real.pi)) • absZ +
          algebraMap ℝ A (Real.sqrt (2 / Real.pi) ^ 2) := by
      simp only [Algebra.smul_def, map_mul, map_ofNat, map_pow]
      ring
    rw [hexp, habs_sq, map_add, map_sub, map_smul, M.E_algebraMap, hEz2, hEabs, smul_eq_mul, hsqrt_sq]
    nlinarith [hsqrt_sq]
  have hcov_zero : M.cov (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) z = 0 := by
    unfold ExpectationModel.cov ExpectationModel.center
    rw [hE_abs_c, hEz, map_zero, sub_zero, sub_zero]
    have hexp : (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) * z =
        z * absZ - Real.sqrt (2 / Real.pi) • z := by
      simp only [Algebra.smul_def]; ring
    rw [hexp, map_sub, map_smul, hEz_abs, hEz, smul_eq_mul, mul_zero, sub_zero]
  have hvar_z : M.var z = 1 := by
    unfold ExpectationModel.var ExpectationModel.center
    rw [hEz, map_zero, sub_zero, hEz2]
  have hvar_shock : M.var shock = (1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2 := by
    dsimp only [shock]
    rw [M.var_add_eq, M.var_smul, M.var_smul, hvar_abs, hvar_z]
    have hcov_s :
        M.cov ((1 / 4 : ℝ) • (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi)))) (lam • z) = 0 := by
      unfold ExpectationModel.cov
      rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
      change ((1 / 4 : ℝ) * lam) * M.cov (absZ - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) z = 0
      rw [hcov_zero, mul_zero]
    rw [hcov_s]
    ring
  exact ⟨hEshock, hvar_shock⟩

/-- Exact **conditional** (fixed sampled parameters) mean `-σ_stat² / 2` and stationary variance
`σ_stat²` of `log_var_t` for ALL `t : ℕ` (including `t = 0` at `history_len = 0`) in
`stochastic.py::StochasticVolNode`, using the random pre-sample draw `z_prev0` (before post-scan
clamping to `[-10, 10]`). Note: for `levOn = 1`, non-Gaussian skewness in `shock` induces drift in
`E[exp(log_var_t)]` both at `t = 0` (e.g. `≈ 1.014` at `λ = -0.35`, `≈ 1.769` at `λ = -3` prior to
clamping) and accumulating for `t > 0` (e.g. `≈ 1.26` at `φ = 0.98, λ = -0.35`). -/
theorem egarch_logvar_moments {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {φ sigmaEta lam levOn : ℝ} (hφ : |φ| < 1)
    (hlev : levOn = 0 ∨ levOn = 1)
    (logVar η zPrev absZPrev : ℕ → A)
    (y0 : A)
    (hrec0 :
      let egarchVar := levOn * ((1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2)
      let statVar := (sigmaEta ^ 2 + egarchVar) / (1 - φ ^ 2)
      let mu := -(statVar / 2)
      let shock0 := (1 / 4 : ℝ) • (absZPrev 0 - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) +
        lam • zPrev 0
      logVar 0 = φ • y0 +
        (algebraMap ℝ A (mu * (1 - φ)) + sigmaEta • η 0 + levOn • shock0))
    (hrec : ∀ t,
      let egarchVar := levOn * ((1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2)
      let statVar := (sigmaEta ^ 2 + egarchVar) / (1 - φ ^ 2)
      let mu := -(statVar / 2)
      let shock := (1 / 4 : ℝ) • (absZPrev (t + 1) - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) +
        lam • zPrev (t + 1)
      logVar (t + 1) = φ • logVar t +
        (algebraMap ℝ A (mu * (1 - φ)) + sigmaEta • η (t + 1) + levOn • shock))
    (hEy0 : M.E y0 = -( ((sigmaEta ^ 2 + levOn * ((1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2)) /
        (1 - φ ^ 2)) / 2 ))
    (hVy0 : M.var y0 = (sigmaEta ^ 2 + levOn * ((1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2)) /
        (1 - φ ^ 2))
    (hEη : ∀ t, M.E (η t) = 0) (hVη : ∀ t, M.var (η t) = 1)
    (hEz : ∀ t, M.E (zPrev t) = 0) (hEz2 : ∀ t, M.E (zPrev t ^ 2) = 1)
    (hEabs : ∀ t, M.E (absZPrev t) = Real.sqrt (2 / Real.pi))
    (habs_sq : ∀ t, absZPrev t ^ 2 = zPrev t ^ 2)
    (hEz_abs : ∀ t, M.E (zPrev t * absZPrev t) = 0)
    (hcov_η_shock : ∀ t, M.cov (η t)
      ((1 / 4 : ℝ) • (absZPrev t - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) + lam • zPrev t) = 0)
    (hcov_y0_η : M.cov y0 (η 0) = 0)
    (hcov_y0_shock : M.cov y0
      ((1 / 4 : ℝ) • (absZPrev 0 - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) + lam • zPrev 0) = 0)
    (hcov_lv_η : ∀ t, M.cov (logVar t) (η (t + 1)) = 0)
    (hcov_lv_shock : ∀ t, M.cov (logVar t)
      ((1 / 4 : ℝ) • (absZPrev (t + 1) - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) +
        lam • zPrev (t + 1)) = 0) :
    let egarchVar := levOn * ((1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2)
    let statVar := (sigmaEta ^ 2 + egarchVar) / (1 - φ ^ 2)
    let mu := -(statVar / 2)
    ∀ t : ℕ, M.E (logVar t) = mu ∧ M.var (logVar t) = statVar := by
  intro egarchVar statVar mu
  have h1φ : 0 < 1 - φ ^ 2 := by nlinarith [abs_lt.mp hφ]
  have h1φ_ne : 1 - φ ^ 2 ≠ 0 := ne_of_gt h1φ
  have hstep : ∀ (prev : A) (t : ℕ),
      let shock := (1 / 4 : ℝ) • (absZPrev t - algebraMap ℝ A (Real.sqrt (2 / Real.pi))) +
        lam • zPrev t
      M.E prev = mu → M.var prev = statVar →
      M.cov prev (η t) = 0 → M.cov prev shock = 0 →
      let nxt := φ • prev + (algebraMap ℝ A (mu * (1 - φ)) + sigmaEta • η t + levOn • shock)
      M.E nxt = mu ∧ M.var nxt = statVar := by
    intro prev t shock hEp hVp hcpη hcpS nxt
    have hsm := egarch_forcing_moments M (zPrev t) (absZPrev t) lam
      (hEz t) (hEz2 t) (hEabs t) (habs_sq t) (hEz_abs t)
    dsimp only at hsm
    have hEnxt : M.E nxt = mu := by
      dsimp only [nxt]
      rw [map_add, map_add, map_add, map_smul, M.E_algebraMap, map_smul, map_smul,
        smul_eq_mul, smul_eq_mul, smul_eq_mul, hEp, hEη t, hsm.1]
      ring
    have hcenter_const : ∀ (c : ℝ) (x : A), M.center (algebraMap ℝ A c + x) = M.center x := by
      intro c x
      unfold ExpectationModel.center
      rw [map_add, M.E_algebraMap, map_add]
      ring
    have hvar_shift : ∀ (c : ℝ) (x : A), M.var (algebraMap ℝ A c + x) = M.var x := by
      intro c x
      unfold ExpectationModel.var
      rw [hcenter_const]
    have hcov_shift : ∀ (c : ℝ) (x y : A), M.cov x (algebraMap ℝ A c + y) = M.cov x y := by
      intro c x y
      unfold ExpectationModel.cov
      rw [hcenter_const]
    have hvar_noise : M.var (sigmaEta • η t + levOn • shock) =
        sigmaEta ^ 2 + levOn ^ 2 * ((1 / 16 : ℝ) * (1 - 2 / Real.pi) + lam ^ 2) := by
      rw [M.var_add_eq, M.var_smul, M.var_smul, hVη t, hsm.2]
      have hcs : M.cov (sigmaEta • η t) (levOn • shock) = 0 := by
        unfold ExpectationModel.cov
        rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
        change (sigmaEta * levOn) * M.cov (η t) shock = 0
        rw [hcov_η_shock t, mul_zero]
      rw [hcs]; ring
    have hcov_prev_noise : M.cov (φ • prev) (sigmaEta • η t + levOn • shock) = 0 := by
      unfold ExpectationModel.cov
      rw [M.center_smul, M.center_add, M.center_smul, M.center_smul, mul_add, map_add,
        smul_mul_smul_comm, smul_mul_smul_comm, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
      change (φ * sigmaEta) * M.cov prev (η t) + (φ * levOn) * M.cov prev shock = 0
      rw [hcpη, hcpS]; ring
    have hlev_sq : levOn ^ 2 = levOn := by rcases hlev with rfl | rfl <;> norm_num
    refine ⟨hEnxt, ?_⟩
    dsimp only [nxt]
    rw [M.var_add_eq, add_assoc (algebraMap ℝ A (mu * (1 - φ))), hvar_shift, hcov_shift,
      M.var_smul, hVp, hvar_noise, hcov_prev_noise, hlev_sq]
    dsimp only [statVar, egarchVar]
    field_simp [h1φ_ne]
    ring
  intro t
  induction t with
  | zero =>
    rw [hrec0]
    exact hstep y0 0 hEy0 hVy0 hcov_y0_η hcov_y0_shock
  | succ t ih =>
    rw [hrec t]
    exact hstep (logVar t) (t + 1) ih.1 ih.2 (hcov_lv_η t) (hcov_lv_shock t)

/-- Exact Gaussian MGF identity for `μ = -v / 2` (`v ≥ 0`):
`∫ x, exp(-v / 2 + √v * x) * (1 / √(2 π)) * exp(-x² / 2) = 1`.
This yields exact unit initial variance `E[exp(log_var_0)] = 1` when `log_var_0 ~ N(-v/2, v)`
(i.e. `lev_on = 0` in `StochasticVolNode`, conditional on fixed sampled parameters and before the
post-scan `[-10, 10]` clamp). It does not certify exact unit exponential moment when `lev_on = 1`,
where `shock_t` introduces non-Gaussian skewness. -/
theorem gaussian_mgf_unit_exp_var {v : ℝ} (hv : 0 ≤ v) :
    ∫ x : ℝ, Real.exp (-(v / 2) + Real.sqrt v * x) *
      ((1 / Real.sqrt (2 * Real.pi)) * Real.exp (-(x ^ 2 / 2))) = 1 := by
  have hsq : Real.sqrt v ^ 2 = v := Real.sq_sqrt hv
  have hrew : ∀ x : ℝ,
      Real.exp (-(v / 2) + Real.sqrt v * x) *
        ((1 / Real.sqrt (2 * Real.pi)) * Real.exp (-(x ^ 2 / 2))) =
      (1 / Real.sqrt (2 * Real.pi)) * Real.exp (-(1 / 2 : ℝ) * (x - Real.sqrt v) ^ 2) := by
    intro x
    calc Real.exp (-(v / 2) + Real.sqrt v * x) *
            ((1 / Real.sqrt (2 * Real.pi)) * Real.exp (-(x ^ 2 / 2)))
        = (1 / Real.sqrt (2 * Real.pi)) *
            (Real.exp (-(v / 2) + Real.sqrt v * x) * Real.exp (-(x ^ 2 / 2))) := by ring
      _ = (1 / Real.sqrt (2 * Real.pi)) *
            Real.exp (-(1 / 2 : ℝ) * (x - Real.sqrt v) ^ 2) := by
            rw [← Real.exp_add]
            congr 2
            nlinarith [hsq]
  simp_rw [hrew]
  rw [MeasureTheory.integral_const_mul]
  rw [MeasureTheory.integral_sub_right_eq_self (fun u : ℝ => Real.exp (-(1 / 2 : ℝ) * u ^ 2)) (Real.sqrt v)]
  rw [integral_gaussian (1 / 2 : ℝ)]
  have hpi : Real.pi / (1 / 2 : ℝ) = 2 * Real.pi := by ring
  rw [hpi]
  have hpos : Real.sqrt (2 * Real.pi) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by positivity))
  field_simp [hpos]

/-! ## 7. `CointegrationCouplingNode(preserve_residuals=True)` Residual-Preserving Projection -/

/-- For orthonormal active loadings `Λ` (`Λᵀ * Λ = 1`; when `effective_rank < rank`, inactive
columns are zeroed in Python, so `Λ` denotes the active column submatrix) and
`P_⊥ = 1 - Λ * Λᵀ`, decomposing an **unscaled** input `x = Λ *ᵥ f + u` with stationary residual
`u ∈ ker(Λᵀ)` recovers `Λ *ᵥ (Λᵀ *ᵥ x) = Λ *ᵥ f`, annihilates the common `I(1)` trend under
`P_⊥`, and preserves `u` unchanged inside `ker(Λᵀ)`. -/
theorem cointegration_preserve_residuals_decomp {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (hΛ : Λᵀ * Λ = 1) (f : Fin r → ℝ) (u : Fin C → ℝ) (hu : Λᵀ *ᵥ u = 0) :
    let Pperp := (1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ
    let x := Λ *ᵥ f + u
    Λ *ᵥ (Λᵀ *ᵥ x) = Λ *ᵥ f ∧
      Pperp *ᵥ x = u ∧
      Λᵀ *ᵥ (Pperp *ᵥ x) = 0 := by
  intro Pperp x
  have hLx : Λᵀ *ᵥ x = f := by
    dsimp only [x]
    rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, hΛ, Matrix.one_mulVec, hu, add_zero]
  have htrend : Λ *ᵥ (Λᵀ *ᵥ x) = Λ *ᵥ f := by rw [hLx]
  have hres : Pperp *ᵥ x = u := by
    dsimp only [Pperp]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, hLx]
    dsimp only [x]
    abel
  have hker : Λᵀ *ᵥ (Pperp *ᵥ x) = 0 := by rwa [hres]
  exact ⟨htrend, hres, hker⟩

/-- For **unscaled** causal first differences `dx_t = x_t - x_{t-1}` (or equal per-channel scales;
see `cointegration_preserve_residuals_scaled_diff` and
`cointegration_preserve_residuals_scaled_leak_counterexample` for Python's per-channel `p_std`
scaling before `P_⊥`), `P_⊥` annihilates `Λ *ᵥ (f_t - f_{t-1})` identically and leaves `u_t - u_{t-1}`. -/
theorem cointegration_preserve_residuals_diff {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (hΛ : Λᵀ * Λ = 1) (f₁ f₀ : Fin r → ℝ) (u₁ u₀ : Fin C → ℝ)
    (hu₁ : Λᵀ *ᵥ u₁ = 0) (hu₀ : Λᵀ *ᵥ u₀ = 0) :
    let Pperp := (1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ
    Pperp *ᵥ ((Λ *ᵥ f₁ + u₁) - (Λ *ᵥ f₀ + u₀)) = u₁ - u₀ := by
  intro Pperp
  have hrew : (Λ *ᵥ f₁ + u₁) - (Λ *ᵥ f₀ + u₀) = Λ *ᵥ (f₁ - f₀) + (u₁ - u₀) := by
    rw [Matrix.mulVec_sub]; abel
  have hker : Λᵀ *ᵥ (u₁ - u₀) = 0 := by
    rw [Matrix.mulVec_sub, hu₁, hu₀, sub_self]
  rw [hrew]
  exact (cointegration_preserve_residuals_decomp Λ hΛ (f₁ - f₀) (u₁ - u₀) hker).2.1

/-- Modeling `CointegrationCouplingNode(preserve_residuals=True)`'s actual per-channel prefix-std
scaling `D = Matrix.diagonal d` applied **before** `P_⊥`:
1. In general, `P_⊥ (D (Λ Δf + Δu)) = P_⊥ (D Λ Δf) + P_⊥ (D Δu)` (still inside `ker(Λᵀ)`), and
2. Under uniform scaling `∀ c, d c = d0`, the common trend increment is annihilated identically
   and `P_⊥ (D (Λ Δf + Δu)) = d0 • Δu`. -/
theorem cointegration_preserve_residuals_scaled_diff {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (hΛ : Λᵀ * Λ = 1) (d : Fin C → ℝ) (f₁ f₀ : Fin r → ℝ) (u₁ u₀ : Fin C → ℝ)
    (hu₁ : Λᵀ *ᵥ u₁ = 0) (hu₀ : Λᵀ *ᵥ u₀ = 0) :
    let Pperp := (1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ
    let D := Matrix.diagonal d
    Pperp *ᵥ (D *ᵥ ((Λ *ᵥ f₁ + u₁) - (Λ *ᵥ f₀ + u₀))) =
      Pperp *ᵥ (D *ᵥ (Λ *ᵥ (f₁ - f₀))) + Pperp *ᵥ (D *ᵥ (u₁ - u₀)) ∧
    (∀ d0 : ℝ, (∀ c, d c = d0) →
      Pperp *ᵥ (D *ᵥ ((Λ *ᵥ f₁ + u₁) - (Λ *ᵥ f₀ + u₀))) = d0 • (u₁ - u₀)) := by
  intro Pperp D
  refine ⟨?_, fun d0 hd0 => ?_⟩
  · have hrew : (Λ *ᵥ f₁ + u₁) - (Λ *ᵥ f₀ + u₀) = Λ *ᵥ (f₁ - f₀) + (u₁ - u₀) := by
      rw [Matrix.mulVec_sub]; abel
    rw [hrew, Matrix.mulVec_add, Matrix.mulVec_add]
  · have hD : D = d0 • (1 : Matrix (Fin C) (Fin C) ℝ) := by
      ext i j; simp [D, Matrix.diagonal_apply, hd0 i, Matrix.one_apply]
    rw [hD, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.mulVec_smul,
      cointegration_preserve_residuals_diff Λ hΛ f₁ f₀ u₁ u₀ hu₁ hu₀]

/-- Counterexample showing that unequal per-channel scaling `D` before `P_⊥` does **not** commute
with `P_⊥`: for `Λ = (3/5, 4/5)ᵀ` (`Λᵀ Λ = 1`) and `D = diag(5/3, 5/4)` (`D Λ = (1, 1)ᵀ`),
a pure common-trend increment `Δf = 1, Δu = 0` leaks `(4/25, -3/25) ≠ 0` into `orth_innov`. -/
theorem cointegration_preserve_residuals_scaled_leak_counterexample :
    let Λ : Matrix (Fin 2) (Fin 1) ℝ := ![![3 / 5], ![4 / 5]]
    let D : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![5 / 3, 5 / 4]
    let Pperp : Matrix (Fin 2) (Fin 2) ℝ := 1 - Λ * Λᵀ
    Λᵀ * Λ = 1 ∧
      Pperp *ᵥ (D *ᵥ (Λ *ᵥ ![1])) = ![4 / 25, -(3 / 25)] ∧
      Pperp *ᵥ (D *ᵥ (Λ *ᵥ ![1])) ≠ 0 := by
  intro Λ D Pperp
  have h1 : Λ *ᵥ ![1] = ![3 / 5, 4 / 5] := by
    funext i; fin_cases i <;> simp [Λ, Matrix.mulVec, dotProduct]
  have h2 : D *ᵥ ![3 / 5, 4 / 5] = ![1, 1] := by
    funext i; fin_cases i <;> simp [D, Matrix.mulVec_diagonal]
  have h3 : Λᵀ *ᵥ ![1, 1] = ![7 / 5] := by
    funext i; fin_cases i
    change ∑ k : Fin 2, Λ k 0 * ![1, 1] k = 7 / 5
    simp [Λ, Fin.sum_univ_two]; norm_num
  have h4 : Λ *ᵥ ![7 / 5] = ![21 / 25, 28 / 25] := by
    funext i; fin_cases i <;> simp [Λ, Matrix.mulVec, dotProduct] <;> norm_num
  have hvec : Pperp *ᵥ (D *ᵥ (Λ *ᵥ ![1])) = ![4 / 25, -(3 / 25)] := by
    rw [h1, h2]
    dsimp only [Pperp]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, h3, h4]
    funext i; fin_cases i <;> norm_num
  refine ⟨?_, hvec, ?_⟩
  · ext i j; fin_cases i; fin_cases j
    change ∑ k : Fin 2, Λ k 0 * Λ k 0 = 1
    simp [Λ, Fin.sum_univ_two]; norm_num
  · intro hz; rw [hvec] at hz; have h0 := congrFun hz 0; norm_num at h0

/-- The residual-preserving Blelloch-OU spread recursion stays strictly in `ker(Λᵀ)` for all
`t : ℕ` (here `dx` represents the **post-scaling** `dx_scaled` tensor passed into `P_⊥`), so every
cointegrating vector `β ∈ ker(Λᵀ)` annihilates the projected trend component identically and
recovers `spreadRatio * (β ⬝ᵥ s_t)`. -/
theorem cointegration_preserve_residuals_ou_mem_ker {C r : ℕ} (Λ : Matrix (Fin C) (Fin r) ℝ)
    (hΛ : Λᵀ * Λ = 1) (φ g spreadRatio : ℝ) (dx : ℕ → Fin C → ℝ) (s : ℕ → Fin C → ℝ)
    (hs0 : s 0 = g • (((1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ) *ᵥ dx 0))
    (hsrec : ∀ t, s (t + 1) = φ • s t +
      g • (((1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ) *ᵥ dx (t + 1))) :
    (∀ t, Λᵀ *ᵥ s t = 0) ∧
    (∀ t (trend : Fin r → ℝ) (β : Fin C → ℝ), Λᵀ *ᵥ β = 0 →
      β ⬝ᵥ (Λ *ᵥ trend + spreadRatio • s t) = spreadRatio * (β ⬝ᵥ s t)) := by
  let Pperp := (1 : Matrix (Fin C) (Fin C) ℝ) - Λ * Λᵀ
  have hPker : ∀ v : Fin C → ℝ, Λᵀ *ᵥ (Pperp *ᵥ v) = 0 := by
    intro v
    dsimp only [Pperp]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.mulVec_sub, Matrix.mulVec_mulVec, hΛ, Matrix.one_mulVec, sub_self]
  have hmem : ∀ t, Λᵀ *ᵥ s t = 0 := by
    intro t
    induction t with
    | zero =>
      rw [hs0, Matrix.mulVec_smul, hPker, smul_zero]
    | succ t ih =>
      rw [hsrec t, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul, ih, hPker,
        smul_zero, smul_zero, add_zero]
  refine ⟨hmem, fun t trend β hβ => ?_⟩
  rw [dotProduct_add]
  have htrend0 : β ⬝ᵥ (Λ *ᵥ trend) = 0 := by
    calc β ⬝ᵥ (Λ *ᵥ trend)
        = (β ᵥ* Λ) ⬝ᵥ trend := Matrix.dotProduct_mulVec β Λ trend
      _ = (Λᵀ *ᵥ β) ⬝ᵥ trend := by rw [← Matrix.mulVec_transpose]
      _ = 0 := by rw [hβ, zero_dotProduct]
  rw [htrend0, zero_add, dotProduct_smul, smul_eq_mul]

/-! ## 8. `CovariateForecastNode` Error-Variance Recursion & Bit-Identity (`covariates.py`) -/

/-- Per-lead innovation variance `σ_0² * max(h / D, 1e-6)^{2g}` matching
`CovariateForecastNode.forward` (`sigma_base * (lead_step / horizon).clamp(min=1e-6).pow(growth_exp)`). -/
noncomputable def forecastErrStepVar (sigma0 D g : ℝ) (h : ℕ) : ℝ :=
  sigma0 ^ 2 * Real.rpow (max ((h : ℝ) / D) (1e-6 : ℝ)) (2 * g)

/-- Conditional forecast error-variance recursion `V_0 = 0`,
`V_{h+1} = φ² V_h + σ_0² max((h+1)/D, 1e-6)^{2g}` (for `h = lead_step` past `origin`),
modeled directly as the scalar recurrence for independent unit-variance innovations. -/
noncomputable def forecastErrVar (φ sigma0 D g : ℝ) : ℕ → ℝ
  | 0 => 0
  | h + 1 => φ ^ 2 * forecastErrVar φ sigma0 D g h + forecastErrStepVar sigma0 D g (h + 1)

theorem forecastErrStepVar_nonneg (sigma0 D g : ℝ) (h : ℕ) :
    0 ≤ forecastErrStepVar sigma0 D g h := by
  unfold forecastErrStepVar
  have hbase : 0 ≤ max ((h : ℝ) / D) (1e-6 : ℝ) :=
    le_trans (by norm_num) (le_max_right _ _)
  exact mul_nonneg (sq_nonneg sigma0) (Real.rpow_nonneg hbase _)

theorem forecastErrStepVar_mono {sigma0 D g : ℝ} (hD : 0 < D) (hg : 0 ≤ g) :
    Monotone (forecastErrStepVar sigma0 D g) := by
  intro h₁ h₂ hle
  unfold forecastErrStepVar
  have hpos1 : 0 < max ((h₁ : ℝ) / D) (1e-6 : ℝ) :=
    lt_of_lt_of_le (by norm_num) (le_max_right _ _)
  have hratio : (h₁ : ℝ) / D ≤ (h₂ : ℝ) / D :=
    div_le_div_of_nonneg_right (Nat.cast_le.mpr hle) (le_of_lt hD)
  have hmax : max ((h₁ : ℝ) / D) (1e-6 : ℝ) ≤ max ((h₂ : ℝ) / D) (1e-6 : ℝ) :=
    max_le_max_right _ hratio
  exact mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow (le_of_lt hpos1) hmax (by linarith)) (sq_nonneg sigma0)

theorem forecastErrVar_nonneg (φ sigma0 D g : ℝ) : ∀ h : ℕ, 0 ≤ forecastErrVar φ sigma0 D g h
  | 0 => le_rfl
  | h + 1 =>
      add_nonneg
        (mul_nonneg (sq_nonneg φ) (forecastErrVar_nonneg φ sigma0 D g h))
        (forecastErrStepVar_nonneg sigma0 D g (h + 1))

/-- **Monotonicity for all `φ ∈ (-1, 1)` (including negative `φ`):** because the recursion
propagates `φ² ≥ 0` and per-lead innovation variance is non-decreasing, `V_h` is monotone
non-decreasing on `ℕ`. -/
theorem forecastErrVar_mono {φ sigma0 D g : ℝ} (_hφ : |φ| < 1) (hD : 0 < D) (hg : 0 ≤ g) :
    Monotone (forecastErrVar φ sigma0 D g) := by
  have hstep_mono := forecastErrStepVar_mono (sigma0 := sigma0) hD hg
  have hinc : ∀ h : ℕ, forecastErrVar φ sigma0 D g h ≤ forecastErrVar φ sigma0 D g (h + 1) := by
    intro h
    induction h with
    | zero =>
        simp only [forecastErrVar, mul_zero, zero_add]
        exact forecastErrStepVar_nonneg sigma0 D g 1
    | succ h ih =>
        have hstep := hstep_mono (Nat.le_succ (h + 1))
        change φ ^ 2 * forecastErrVar φ sigma0 D g h + forecastErrStepVar sigma0 D g (h + 1) ≤
          φ ^ 2 * forecastErrVar φ sigma0 D g (h + 1) + forecastErrStepVar sigma0 D g (h + 2)
        nlinarith [sq_nonneg φ]
  exact monotone_nat_of_le_succ hinc

/-- **Exact strict-monotonicity characterization:** for `|φ| < 1`, `σ_0 ≥ 0`, `g ≥ 0`, and
unclamped horizon `0 < D ≤ 10⁶` (so `1 / D ≥ 1e-6`), `V_h` is strictly increasing on `ℕ`
**iff** `σ_0 > 0 ∧ (φ ≠ 0 ∨ g > 0)`. -/
theorem forecastErrVar_strictMono_iff {φ sigma0 D g : ℝ}
    (_hφ : |φ| < 1) (hσ : 0 ≤ sigma0) (hD_pos : 0 < D) (hD_le : D ≤ 1e6) (hg : 0 ≤ g) :
    StrictMono (forecastErrVar φ sigma0 D g) ↔ 0 < sigma0 ∧ (φ ≠ 0 ∨ 0 < g) := by
  have hstep_mono := forecastErrStepVar_mono (sigma0 := sigma0) hD_pos hg
  constructor
  · intro hstrict
    have h01 : forecastErrVar φ sigma0 D g 0 < forecastErrVar φ sigma0 D g 1 :=
      hstrict (Nat.zero_lt_one)
    have hσ_pos : 0 < sigma0 := by
      by_contra hnot
      have h0 : sigma0 = 0 := le_antisymm (not_lt.mp hnot) hσ
      simp [forecastErrVar, forecastErrStepVar, h0] at h01
    refine ⟨hσ_pos, ?_⟩
    by_contra hneither
    push Not at hneither
    have hg0 : g = 0 := le_antisymm hneither.2 hg
    have h12 : forecastErrVar φ sigma0 D g 1 < forecastErrVar φ sigma0 D g 2 :=
      hstrict (by omega)
    simp [forecastErrVar, forecastErrStepVar, hneither.1, hg0] at h12
  · rintro ⟨hσ_pos, hcond⟩
    have hσ2 : 0 < sigma0 ^ 2 := sq_pos_of_pos hσ_pos
    have hinc : ∀ h : ℕ, forecastErrVar φ sigma0 D g h < forecastErrVar φ sigma0 D g (h + 1) := by
      intro h
      induction h with
      | zero =>
          simp only [forecastErrVar, mul_zero, zero_add]
          unfold forecastErrStepVar
          have hpos : 0 < max (((1 : ℕ) : ℝ) / D) (1e-6 : ℝ) :=
            lt_of_lt_of_le (by norm_num) (le_max_right _ _)
          exact mul_pos hσ2 (Real.rpow_pos_of_pos hpos _)
      | succ h ih =>
          change φ ^ 2 * forecastErrVar φ sigma0 D g h + forecastErrStepVar sigma0 D g (h + 1) <
            φ ^ 2 * forecastErrVar φ sigma0 D g (h + 1) + forecastErrStepVar sigma0 D g (h + 2)
          rcases hcond with hφ_ne | hg_pos
          · have hφ2 : 0 < φ ^ 2 := sq_pos_of_ne_zero hφ_ne
            have hstep := hstep_mono (Nat.le_succ (h + 1))
            nlinarith
          · have h1D : (1e-6 : ℝ) ≤ ((h + 1 : ℕ) : ℝ) / D := by
              rw [le_div_iff₀ hD_pos]
              have hge1 : (1 : ℝ) ≤ ((h + 1 : ℕ) : ℝ) := by exact_mod_cast (Nat.succ_pos h)
              nlinarith
            have h12 : ((h + 1 : ℕ) : ℝ) / D < ((h + 2 : ℕ) : ℝ) / D :=
              div_lt_div_of_pos_right (by push_cast; linarith) hD_pos
            have hmax_lt :
                max (((h + 1 : ℕ) : ℝ) / D) (1e-6 : ℝ) <
                  max (((h + 2 : ℕ) : ℝ) / D) (1e-6 : ℝ) := by
              rw [max_eq_left h1D, max_eq_left (le_trans h1D (le_of_lt h12))]
              exact h12
            have hrp_lt :
                Real.rpow (max (((h + 1 : ℕ) : ℝ) / D) (1e-6 : ℝ)) (2 * g) <
                  Real.rpow (max (((h + 2 : ℕ) : ℝ) / D) (1e-6 : ℝ)) (2 * g) :=
              Real.rpow_lt_rpow
                (le_trans (by norm_num) (le_max_right _ _)) hmax_lt (by linarith)
            have hstep_lt :
                forecastErrStepVar sigma0 D g (h + 1) <
                  forecastErrStepVar sigma0 D g (h + 2) :=
              mul_lt_mul_of_pos_left hrp_lt hσ2
            nlinarith [sq_nonneg φ]
    exact strictMono_nat_of_lt_succ hinc

/-- Witness showing the `1e-6` clamp can break strict monotonicity for sufficiently large `D`
(`0 < D ≤ 10⁶` is sufficient for the unclamped characterization in `forecastErrVar_strictMono_iff`,
not sharp for all `g > 0`): at `φ = 0, σ_0 = 1, g = 1, D = 10⁷`, the `1e-6` clamp makes `V_1 = V_2`. -/
theorem forecastErrVar_clamp_plateau_counterexample :
    forecastErrVar 0 1 (1e7 : ℝ) 1 1 = forecastErrVar 0 1 (1e7 : ℝ) 1 2 := by
  have h1 : (1 : ℝ) / (1e7 : ℝ) ≤ (1e-6 : ℝ) := by norm_num
  have h2 : (2 : ℝ) / (1e7 : ℝ) ≤ (1e-6 : ℝ) := by norm_num
  have hv1 : forecastErrStepVar 1 (1e7 : ℝ) 1 1 = (1e-6 : ℝ) ^ (2 : ℝ) := by
    unfold forecastErrStepVar; norm_num [max_eq_right h1]
  have hv2 : forecastErrStepVar 1 (1e7 : ℝ) 1 2 = (1e-6 : ℝ) ^ (2 : ℝ) := by
    unfold forecastErrStepVar; norm_num [max_eq_right h2]
  change 0 ^ 2 * 0 + forecastErrStepVar 1 (1e7 : ℝ) 1 1 =
    0 ^ 2 * forecastErrVar 0 1 (1e7 : ℝ) 1 1 + forecastErrStepVar 1 (1e7 : ℝ) 1 2
  rw [hv1, hv2]
  ring

/-- Pure eligibility/update mask mirroring `CovariateForecastNode.forward`. -/
def covariateForecastOut {C L : ℕ}
    (origin : ℕ) (chMask kfMask tgtMask isBin isCat isExact : Fin C → Bool)
    (signal issued : Fin C → Fin L → ℝ) (c : Fin C) (t : Fin L) : ℝ :=
  let eligible := chMask c && kfMask c && !tgtMask c && !isBin c && !isCat c && !isExact c
  let isFuture := decide (origin ≤ t.val)
  if eligible && isFuture then issued c t else signal c t

/-- Pre-origin steps (`t < origin`), inactive/non-known-future/target channels, exact families,
binary channels, and categorical channels remain bit-identically untouched by
`CovariateForecastNode`. -/
theorem covariateForecast_bit_identity {C L : ℕ}
    (origin : ℕ) (chMask kfMask tgtMask isBin isCat isExact : Fin C → Bool)
    (signal issued : Fin C → Fin L → ℝ) (c : Fin C) (t : Fin L)
    (hexempt :
      t.val < origin ∨ chMask c = false ∨ kfMask c = false ∨ tgtMask c = true ∨
        isExact c = true ∨ isBin c = true ∨ isCat c = true) :
    covariateForecastOut origin chMask kfMask tgtMask isBin isCat isExact signal issued c t =
      signal c t := by
  unfold covariateForecastOut
  rcases hexempt with ht | hch | hkf | htgt | hex | hbin | hcat
  · simp [show ¬ origin ≤ t.val by omega]
  · simp [hch]
  · simp [hkf]
  · simp [htgt]
  · simp [hex]
  · simp [hbin]
  · simp [hcat]

/-! ## 9. `RegimeOUNode` Fixed-Regime Stationary Variance & Geometric Rate (`stochastic.py`) -/

/-- **Fixed-regime stationary variance corollary of `ar1_stationary_var`:**
for a single fixed regime `(θ > 0, dt > 0, σ > 0, μ)` with exact exponential discretization
`a = exp(-θ dt)`, `exact_std = σ * √((1 - a²) / (2θ))`, and `Var(x_0) = σ² / (2θ)`,
`RegimeOUNode` maintains exact marginal variance `σ² / (2θ)` for all `t : ℕ`.
(Scoped strictly to a fixed regime; regime-switching mixtures fall outside this identity.) -/
theorem regimeOU_fixed_stationary_var {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {θ dt μ σ : ℝ} (hθ : 0 < θ) (hdt : 0 < dt) (hσ : 0 < σ)
    (x ε : ℕ → A)
    (hrec : ∀ t,
      let a := Real.exp (-θ * dt)
      let exactStd := σ * Real.sqrt ((1 - a ^ 2) / (2 * θ))
      x (t + 1) = a • x t + (algebraMap ℝ A (μ * (1 - a)) + exactStd • ε t))
    (hε : ∀ t, M.var (ε t) = 1)
    (huncorr : ∀ t, M.cov (x t) (ε t) = 0)
    (hx0 : M.var (x 0) = σ ^ 2 / (2 * θ)) :
    ∀ t : ℕ, M.var (x t) = σ ^ 2 / (2 * θ) := by
  set a : ℝ := Real.exp (-θ * dt)
  set statStd : ℝ := σ / Real.sqrt (2 * θ)
  have h2θ : 0 < 2 * θ := by linarith
  have hsqrt_pos : 0 < Real.sqrt (2 * θ) := Real.sqrt_pos.mpr h2θ
  have hstd_pos : 0 < statStd := div_pos hσ hsqrt_pos
  have ha_pos : 0 < a := Real.exp_pos _
  have ha_lt1 : a < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have habs_a : |a| < 1 := abs_lt.mpr ⟨by linarith, ha_lt1⟩
  have h1a2 : 0 ≤ 1 - a ^ 2 := by nlinarith
  have hstd_sq : statStd ^ 2 = σ ^ 2 / (2 * θ) := by
    dsimp only [statStd]
    rw [div_pow, Real.sq_sqrt (le_of_lt h2θ)]
  let y : ℕ → A := fun t => statStd⁻¹ • (x t - algebraMap ℝ A μ)
  have hcenter_sub : ∀ (c : ℝ) (z : A), M.center (z - algebraMap ℝ A c) = M.center z := by
    intro c z
    unfold ExpectationModel.center
    rw [map_sub, M.E_algebraMap, map_sub]
    ring
  have hvar_y : ∀ t, M.var (y t) = (statStd⁻¹) ^ 2 * M.var (x t) := by
    intro t
    dsimp only [y]
    rw [M.var_smul]
    unfold ExpectationModel.var
    rw [hcenter_sub]
  have hy_rec : ∀ t, y (t + 1) = a • y t + Real.sqrt (1 - a ^ 2) • ε t := by
    intro t
    dsimp only [y]
    have ht := hrec t
    dsimp only at ht
    have hcoeff :
        statStd⁻¹ * (σ * Real.sqrt ((1 - a ^ 2) / (2 * θ))) = Real.sqrt (1 - a ^ 2) := by
      dsimp only [statStd]
      rw [Real.sqrt_div h1a2]
      field_simp [ne_of_gt hσ, ne_of_gt hsqrt_pos]
    rw [ht]
    have heq1 :
        a • x t + (algebraMap ℝ A (μ * (1 - a)) +
          (σ * Real.sqrt ((1 - a ^ 2) / (2 * θ))) • ε t) - algebraMap ℝ A μ =
        a • (x t - algebraMap ℝ A μ) + (σ * Real.sqrt ((1 - a ^ 2) / (2 * θ))) • ε t := by
      simp only [Algebra.smul_def, map_mul, map_sub, map_one]
      ring
    rw [heq1, smul_add, smul_smul, smul_smul, hcoeff, mul_comm statStd⁻¹ a, ← smul_smul]
  have hy_uncorr : ∀ t, M.cov (y t) (ε t) = 0 := by
    intro t
    dsimp only [y, ExpectationModel.cov]
    rw [M.center_smul, hcenter_sub, smul_mul_assoc, map_smul, smul_eq_mul]
    change statStd⁻¹ * M.cov (x t) (ε t) = 0
    rw [huncorr t, mul_zero]
  have hy0 : M.var (y 0) = 1 := by
    rw [hvar_y 0, hx0, ← hstd_sq, inv_pow, inv_mul_cancel₀ (ne_of_gt (sq_pos_of_pos hstd_pos))]
  have hunit := ar1_stationary_var M habs_a y ε hy_rec hε hy_uncorr hy0
  intro t
  have hvt := hunit t
  rw [hvar_y t, inv_pow] at hvt
  have hsq_ne : statStd ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hstd_pos)
  have hmx : M.var (x t) = statStd ^ 2 := by
    have := congrArg (fun r => statStd ^ 2 * r) hvt
    simpa [← mul_assoc, mul_inv_cancel₀ hsq_ne] using this
  rwa [hstd_sq] at hmx

/-- **Geometric variance convergence rate for fixed-regime `RegimeOUNode`:**
for arbitrary initial variance `Var(x_0)`,
`Var(x_t) - σ² / (2θ) = a^{2t} * (Var(x_0) - σ² / (2θ))` with `a = exp(-θ dt)`,
and therefore `Var(x_t) → σ² / (2θ)` as `t → ∞`. -/
theorem regimeOU_variance_convergence {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : ExpectationModel A) {θ dt μ σ : ℝ} (hθ : 0 < θ) (hdt : 0 < dt)
    (x ε : ℕ → A)
    (hrec : ∀ t,
      let a := Real.exp (-θ * dt)
      let exactStd := σ * Real.sqrt ((1 - a ^ 2) / (2 * θ))
      x (t + 1) = a • x t + (algebraMap ℝ A (μ * (1 - a)) + exactStd • ε t))
    (hε : ∀ t, M.var (ε t) = 1)
    (huncorr : ∀ t, M.cov (x t) (ε t) = 0) :
    let a := Real.exp (-θ * dt)
    let vStar := σ ^ 2 / (2 * θ)
    (∀ t : ℕ, M.var (x t) - vStar = (a ^ 2) ^ t * (M.var (x 0) - vStar)) ∧
      Filter.Tendsto (fun t : ℕ => M.var (x t)) Filter.atTop (nhds vStar) := by
  intro a vStar
  have h2θ : 0 < 2 * θ := by linarith
  have ha_pos : 0 < a := Real.exp_pos _
  have ha_lt1 : a < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1a2 : 0 ≤ 1 - a ^ 2 := by nlinarith
  have hstep : ∀ t : ℕ, M.var (x (t + 1)) - vStar = a ^ 2 * (M.var (x t) - vStar) := by
    intro t
    have ht := hrec t
    dsimp only at ht
    set exactStd : ℝ := σ * Real.sqrt ((1 - a ^ 2) / (2 * θ))
    have hcenter_shift : ∀ (c : ℝ) (z : A), M.center (algebraMap ℝ A c + z) = M.center z := by
      intro c z
      unfold ExpectationModel.center
      rw [map_add, M.E_algebraMap, map_add]
      ring
    have hvar_shift : ∀ (c : ℝ) (z : A), M.var (algebraMap ℝ A c + z) = M.var z := by
      intro c z; unfold ExpectationModel.var; rw [hcenter_shift]
    have hcov_shift : ∀ (c : ℝ) (z₁ z₂ : A), M.cov z₁ (algebraMap ℝ A c + z₂) = M.cov z₁ z₂ := by
      intro c z₁ z₂; unfold ExpectationModel.cov; rw [hcenter_shift]
    have hcov0 : M.cov (a • x t) (exactStd • ε t) = 0 := by
      unfold ExpectationModel.cov
      rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
      change (a * exactStd) * M.cov (x t) (ε t) = 0
      rw [huncorr t, mul_zero]
    have hexact_sq : exactStd ^ 2 = (1 - a ^ 2) * vStar := by
      dsimp only [exactStd, vStar]
      rw [mul_pow, Real.sq_sqrt (div_nonneg h1a2 (le_of_lt h2θ))]
      ring
    rw [ht, M.var_add_eq, hvar_shift, hcov_shift, M.var_smul, M.var_smul, hε t, mul_one,
      hcov0, hexact_sq]
    ring
  have hdiff : ∀ t : ℕ, M.var (x t) - vStar = (a ^ 2) ^ t * (M.var (x 0) - vStar) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
        rw [hstep t, ih, pow_succ']
        ring
  refine ⟨hdiff, ?_⟩
  have hpow0 : Filter.Tendsto (fun t : ℕ => (a ^ 2) ^ t) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg a) (by nlinarith)
  have hlim : Filter.Tendsto (fun t : ℕ => (a ^ 2) ^ t * (M.var (x 0) - vStar) + vStar)
      Filter.atTop (nhds (0 * (M.var (x 0) - vStar) + vStar)) :=
    (hpow0.mul_const _).add_const vStar
  simp only [zero_mul, zero_add] at hlim
  exact hlim.congr fun t => by linarith [hdiff t]

end Aiono.Stochastic
