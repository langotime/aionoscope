module

public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.Calculus.FDeriv.Mul
public import Mathlib.Analysis.Calculus.FDeriv.Pi
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.LinearAlgebra.Matrix.ToLin
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Affine state-time conjugacy certificates, RK4 equivariance, cross-split polynomial
non-conjugacy obstructions, and fixed-run skew-product RK4 driver independence mirroring
`aiono/offline/ode_bank.py` (`ODE_SYSTEM_SPECS`, `_simulate_sparse_monomial_batch`,
and `_simulate_group_with_retries`).

Scope caveats:
- Non-conjugacy results certify **nominal-parameter affine** inequivalence (`AffineConjugacy`)
  for **all 76 cross-split pairs of the 19 autonomous 3D polynomial systems** (`14` train, `3` val,
  `2` test), which is distinct from jittered-family equivalence or nonlinear diffeomorphisms.
- The 5 two-dimensional polynomial families (`van_der_pol` and forced `vanderpol_forced`,
  `duffing_forced`, `brusselator_forced`, `fitzhugh_forced`) differ from the 19 3D autonomous
  families by ambient dimension, while the cross-split 2D pairs (`fitzhugh_forced` vs the 4 train
  2D families) and the non-polynomial 3D pair (`thomas` vs `sir_epidemic`) are outside these
  nominal 3D polynomial certificates.
- For the 4 forced systems, `ode_bank.py::_simulate_sparse_monomial_batch` projects the harmonic clock `(U, V)` back onto
  the unit circle after every RK4 substep; that nonlinear projection is not modeled by `rk4Iter`.
- Skew-product driver independence holds for a **single fixed run with fixed `(dt, substeps, f, x₀)`**.
  In `ode_bank.py`, pairing alters `dt = min(...)` and `substeps = max(...)`,
  enabling skew consumes a `jitter_rsp` draw before the driver initial state,
  and joint rejection retries couple acceptance and halve coupling via `0.5 ** min(attempt, 6)`
  (freezing at `0.5^6` after attempt 6 inside `_simulate_group_with_retries`). -/

open Matrix
open scoped BigOperators

@[expose] public noncomputable section

namespace Aiono.ODE

/-- Autonomous real vector field on `ℝ^n`. -/
abbrev VecField (n : ℕ) := (Fin n → ℝ) → (Fin n → ℝ)

/-! ## Invertible Affine State-Time Conjugacy (Equivalence Relation) -/

/-- Explicit data witnessing invertible affine state-time conjugacy `X = A x + b`, `τ = c t`
(`c > 0`) carrying `dx/dt = F(x)` to `dX/dτ = G(X)`. -/
structure AffineConjData {n : ℕ} (F G : VecField n) where
  A : Matrix (Fin n) (Fin n) ℝ
  A_inv : Matrix (Fin n) (Fin n) ℝ
  b : Fin n → ℝ
  c : ℝ
  mul_inv : A * A_inv = 1
  inv_mul : A_inv * A = 1
  c_pos : 0 < c
  conj : ∀ x, G (A *ᵥ x + b) = c⁻¹ • (A *ᵥ F x)

/-- Prop-level invertible affine state-time conjugacy relation. -/
def AffineConjugacy {n : ℕ} (F G : VecField n) : Prop :=
  Nonempty (AffineConjData F G)

namespace AffineConjData

/-- Identity conjugacy. -/
def refl {n : ℕ} (F : VecField n) : AffineConjData F F where
  A := 1
  A_inv := 1
  b := 0
  c := 1
  mul_inv := Matrix.one_mul 1
  inv_mul := Matrix.one_mul 1
  c_pos := by norm_num
  conj := fun x => by simp

/-- Inverse conjugacy: `x = A⁻¹ X - A⁻¹ b`, `t = c⁻¹ τ`. -/
def symm {n : ℕ} {F G : VecField n} (h : AffineConjData F G) : AffineConjData G F where
  A := h.A_inv
  A_inv := h.A
  b := -(h.A_inv *ᵥ h.b)
  c := h.c⁻¹
  mul_inv := h.inv_mul
  inv_mul := h.mul_inv
  c_pos := inv_pos.mpr h.c_pos
  conj := fun X => by
    have hx : h.A *ᵥ (h.A_inv *ᵥ X + -(h.A_inv *ᵥ h.b)) + h.b = X := by
      rw [Matrix.mulVec_add, Matrix.mulVec_neg, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec,
        h.mul_inv, Matrix.one_mulVec, Matrix.one_mulVec]
      abel
    have heq := h.conj (h.A_inv *ᵥ X + -(h.A_inv *ᵥ h.b))
    rw [hx] at heq
    have hc : h.c ≠ 0 := ne_of_gt h.c_pos
    have hmul := congrArg (fun v => h.c • (h.A_inv *ᵥ v)) heq
    simpa [Matrix.mulVec_smul, Matrix.mulVec_mulVec, h.inv_mul, smul_smul, hc] using hmul.symm

/-- Composition of two affine conjugacies. -/
def trans {n : ℕ} {F G H : VecField n}
    (h₁ : AffineConjData F G) (h₂ : AffineConjData G H) : AffineConjData F H where
  A := h₂.A * h₁.A
  A_inv := h₁.A_inv * h₂.A_inv
  b := h₂.A *ᵥ h₁.b + h₂.b
  c := h₂.c * h₁.c
  mul_inv := by
    calc (h₂.A * h₁.A) * (h₁.A_inv * h₂.A_inv)
        = h₂.A * (h₁.A * h₁.A_inv) * h₂.A_inv := by simp [Matrix.mul_assoc]
      _ = 1 := by rw [h₁.mul_inv, Matrix.mul_one, h₂.mul_inv]
  inv_mul := by
    calc (h₁.A_inv * h₂.A_inv) * (h₂.A * h₁.A)
        = h₁.A_inv * (h₂.A_inv * h₂.A) * h₁.A := by simp [Matrix.mul_assoc]
      _ = 1 := by rw [h₂.inv_mul, Matrix.mul_one, h₁.inv_mul]
  c_pos := mul_pos h₂.c_pos h₁.c_pos
  conj := fun x => by
    have harg : (h₂.A * h₁.A) *ᵥ x + (h₂.A *ᵥ h₁.b + h₂.b) =
        h₂.A *ᵥ (h₁.A *ᵥ x + h₁.b) + h₂.b := by
      rw [Matrix.mulVec_add, ← Matrix.mulVec_mulVec]
      abel
    rw [harg, h₂.conj, h₁.conj, Matrix.mulVec_smul, smul_smul,
      ← Matrix.mulVec_mulVec, _root_.mul_inv_rev]
    rw [mul_comm h₁.c⁻¹ h₂.c⁻¹]

theorem apply_eq_zero_iff {n : ℕ} {F G : VecField n} (h : AffineConjData F G) (x : Fin n → ℝ) :
    G (h.A *ᵥ x + h.b) = 0 ↔ F x = 0 := by
  rw [h.conj]
  constructor
  · intro hz
    have hc : h.c ≠ 0 := ne_of_gt h.c_pos
    have h1 := congrArg (fun v => h.c • (h.A_inv *ᵥ v)) hz
    simpa [Matrix.mulVec_smul, Matrix.mulVec_mulVec, h.inv_mul, smul_smul, hc] using h1
  · intro hz
    simp [hz]

/-- Bijection between equilibrium sets induced by `x ↦ A x + b`. -/
def eqEquiv {n : ℕ} {F G : VecField n} (h : AffineConjData F G) :
    {x : Fin n → ℝ // F x = 0} ≃ {y : Fin n → ℝ // G y = 0} where
  toFun x := ⟨h.A *ᵥ x.1 + h.b, (h.apply_eq_zero_iff x.1).mpr x.2⟩
  invFun y := ⟨h.symm.A *ᵥ y.1 + h.symm.b, (h.symm.apply_eq_zero_iff y.1).mpr y.2⟩
  left_inv x := by
    ext i
    have hx : h.A_inv *ᵥ (h.A *ᵥ x.1 + h.b) + -(h.A_inv *ᵥ h.b) = x.1 := by
      rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, h.inv_mul, Matrix.one_mulVec]
      abel
    exact congrFun hx i
  right_inv y := by
    ext i
    have hy : h.A *ᵥ (h.A_inv *ᵥ y.1 + -(h.A_inv *ᵥ h.b)) + h.b = y.1 := by
      rw [Matrix.mulVec_add, Matrix.mulVec_neg, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec,
        h.mul_inv, Matrix.one_mulVec, Matrix.one_mulVec]
      abel
    exact congrFun hy i

end AffineConjData

theorem affineConjugacy_equivalence (n : ℕ) : Equivalence (@AffineConjugacy n) where
  refl := fun F => ⟨AffineConjData.refl F⟩
  symm := fun ⟨h⟩ => ⟨h.symm⟩
  trans := fun ⟨h₁⟩ ⟨h₂⟩ => ⟨h₁.trans h₂⟩

/-! ## Classical RK4 Step & Equivariance Under Affine Conjugacy -/

/-- One classical 4th-order Runge–Kutta step matching `ode_bank.py::_simulate_sparse_monomial_batch`. -/
noncomputable def rk4Step {n : ℕ} (F : VecField n) (dt : ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  let k1 := F x
  let k2 := F (x + (dt / 2) • k1)
  let k3 := F (x + (dt / 2) • k2)
  let k4 := F (x + dt • k3)
  x + (dt / 6) • (k1 + (2 : ℝ) • k2 + (2 : ℝ) • k3 + k4)

/-- `N` sequential RK4 steps. -/
noncomputable def rk4Iter {n : ℕ} (F : VecField n) (dt : ℝ) : ℕ → (Fin n → ℝ) → (Fin n → ℝ)
  | 0, x => x
  | k + 1, x => rk4Step F dt (rk4Iter F dt k x)

/-- **RK4 Affine Equivariance (1 step):** carrying state by `X = A x + b` and step size by
`dτ = c dt` commutes identically with classical RK4. -/
theorem AffineConjData.rk4Step_equivariant {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G) (dt : ℝ) (x : Fin n → ℝ) :
    rk4Step G (h.c * dt) (h.A *ᵥ x + h.b) = h.A *ᵥ rk4Step F dt x + h.b := by
  have hc : h.c ≠ 0 := ne_of_gt h.c_pos
  have hscale : ∀ (s : ℝ) (v : Fin n → ℝ),
      (h.c * dt / s) • (h.c⁻¹ • (h.A *ᵥ v)) = h.A *ᵥ ((dt / s) • v) := by
    intro s v
    rw [Matrix.mulVec_smul, smul_smul]
    congr 1
    field_simp [hc]
  have hscale1 : ∀ v : Fin n → ℝ,
      (h.c * dt) • (h.c⁻¹ • (h.A *ᵥ v)) = h.A *ᵥ (dt • v) := by
    intro v
    rw [Matrix.mulVec_smul, smul_smul]
    congr 1
    field_simp [hc]
  have hshift : ∀ u v : Fin n → ℝ, (h.A *ᵥ u + h.b) + h.A *ᵥ v = h.A *ᵥ (u + v) + h.b := by
    intro u v
    rw [Matrix.mulVec_add]
    abel
  unfold rk4Step
  dsimp only
  have hk1 : G (h.A *ᵥ x + h.b) = h.c⁻¹ • (h.A *ᵥ F x) := h.conj x
  rw [hk1]
  have ha2 : h.A *ᵥ x + h.b + (h.c * dt / 2) • (h.c⁻¹ • (h.A *ᵥ F x)) =
      h.A *ᵥ (x + (dt / 2) • F x) + h.b := by rw [hscale, hshift]
  rw [ha2, h.conj]
  have ha3 : h.A *ᵥ x + h.b + (h.c * dt / 2) • (h.c⁻¹ • (h.A *ᵥ F (x + (dt / 2) • F x))) =
      h.A *ᵥ (x + (dt / 2) • F (x + (dt / 2) • F x)) + h.b := by rw [hscale, hshift]
  rw [ha3, h.conj]
  have ha4 : h.A *ᵥ x + h.b + (h.c * dt) • (h.c⁻¹ • (h.A *ᵥ F (x + (dt / 2) • F (x + (dt / 2) • F x)))) =
      h.A *ᵥ (x + dt • F (x + (dt / 2) • F (x + (dt / 2) • F x))) + h.b := by rw [hscale1, hshift]
  rw [ha4, h.conj]
  have hcomb :
      h.c⁻¹ • (h.A *ᵥ F x)
        + (2 : ℝ) • (h.c⁻¹ • (h.A *ᵥ F (x + (dt / 2) • F x)))
        + (2 : ℝ) • (h.c⁻¹ • (h.A *ᵥ F (x + (dt / 2) • F (x + (dt / 2) • F x))))
        + h.c⁻¹ • (h.A *ᵥ F (x + dt • F (x + (dt / 2) • F (x + (dt / 2) • F x)))) =
      h.c⁻¹ • (h.A *ᵥ (F x + (2 : ℝ) • F (x + (dt / 2) • F x)
        + (2 : ℝ) • F (x + (dt / 2) • F (x + (dt / 2) • F x))
        + F (x + dt • F (x + (dt / 2) • F (x + (dt / 2) • F x))))) := by
    simp only [Matrix.mulVec_add, Matrix.mulVec_smul, smul_add, smul_comm (2 : ℝ) h.c⁻¹]
  rw [hcomb, hscale, hshift]

/-- **RK4 Affine Equivariance (`N` steps):** continuous affine conjugacy carries directly to
discrete multi-step RK4 trajectories. -/
theorem AffineConjData.rk4Iter_equivariant {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G) (dt : ℝ) (k : ℕ) (x : Fin n → ℝ) :
    rk4Iter G (h.c * dt) k (h.A *ᵥ x + h.b) = h.A *ᵥ rk4Iter F dt k x + h.b := by
  induction k with
  | zero => rfl
  | succ k ih =>
      simp only [rk4Iter, ih, h.rk4Step_equivariant]

/-! ## General Obstruction Lemmas (Jacobian/Trace/Det, Degree, Quadratic Cone & Rank) -/

/-- Helper: continuous linear map for a real matrix `M`. -/
def matCLM {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) :=
  LinearMap.toContinuousLinearMap (Matrix.mulVecLin M)

/-- Exact matrix Jacobian witness `DF(x) = J x` via Mathlib Fréchet derivatives. -/
def HasJacobian {n : ℕ} (F : VecField n) (J : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ x, HasFDerivAt F (matCLM (J x)) x

/-- **Jacobian Scaling Law:** `DG(A x + b) = c⁻¹ • (A * DF(x) * A⁻¹)`. -/
theorem AffineConjData.jacobian_conj {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G)
    {JF JG : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ}
    (hJF : HasJacobian F JF) (hJG : HasJacobian G JG) (x : Fin n → ℝ) :
    JG (h.A *ᵥ x + h.b) = h.c⁻¹ • (h.A * JF x * h.A_inv) := by
  let L_A : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) := matCLM h.A
  have haff : HasFDerivAt (fun z => h.A *ᵥ z + h.b) L_A x := by
    have hlin : HasFDerivAt (fun z => L_A z) L_A x := L_A.hasFDerivAt
    have hconst : HasFDerivAt (fun _ : Fin n → ℝ => h.b) (0 : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ)) x :=
      hasFDerivAt_const h.b x
    simpa [L_A, matCLM] using hlin.add hconst
  have hlhs : HasFDerivAt (fun z => G (h.A *ᵥ z + h.b))
      ((matCLM (JG (h.A *ᵥ x + h.b))).comp L_A) x :=
    (hJG (h.A *ᵥ x + h.b)).comp x haff
  have hrhs_fn : (fun z => G (h.A *ᵥ z + h.b)) = (fun z => h.c⁻¹ • (L_A (F z))) := by
    funext z; exact h.conj z
  have hrhs : HasFDerivAt (fun z => h.c⁻¹ • (L_A (F z)))
      (h.c⁻¹ • (L_A.comp (matCLM (JF x)))) x :=
    (L_A.hasFDerivAt.comp x (hJF x)).const_smul h.c⁻¹
  rw [hrhs_fn] at hlhs
  have huniq := hlhs.unique hrhs
  have hmat_mul : JG (h.A *ᵥ x + h.b) * h.A = h.c⁻¹ • (h.A * JF x) := by
    ext i j
    have hv := congrFun (congrArg (fun T : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) => T (Pi.single j 1)) huniq) i
    change ((JG (h.A *ᵥ x + h.b)) *ᵥ (h.A *ᵥ Pi.single j 1)) i =
      h.c⁻¹ * (h.A *ᵥ (JF x *ᵥ Pi.single j 1)) i at hv
    simp only [Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true] at hv
    simpa [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hv
  calc JG (h.A *ᵥ x + h.b)
      = JG (h.A *ᵥ x + h.b) * (h.A * h.A_inv) := by rw [h.mul_inv, Matrix.mul_one]
    _ = (JG (h.A *ᵥ x + h.b) * h.A) * h.A_inv := by rw [Matrix.mul_assoc]
    _ = (h.c⁻¹ • (h.A * JF x)) * h.A_inv := by rw [hmat_mul]
    _ = h.c⁻¹ • (h.A * JF x * h.A_inv) := by rw [Matrix.smul_mul]

/-- **Trace/Divergence Scaling Law:** `tr(DG(A x + b)) = c⁻¹ * tr(DF(x))`. -/
theorem AffineConjData.trace_conj {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G)
    {JF JG : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ}
    (hJF : HasJacobian F JF) (hJG : HasJacobian G JG) (x : Fin n → ℝ) :
    Matrix.trace (JG (h.A *ᵥ x + h.b)) = h.c⁻¹ * Matrix.trace (JF x) := by
  rw [h.jacobian_conj hJF hJG x, Matrix.trace_smul, smul_eq_mul]
  congr 1
  calc Matrix.trace (h.A * JF x * h.A_inv)
      = Matrix.trace (h.A_inv * (h.A * JF x)) := Matrix.trace_mul_comm _ _
    _ = Matrix.trace ((h.A_inv * h.A) * JF x) := by rw [Matrix.mul_assoc]
    _ = Matrix.trace (JF x) := by rw [h.inv_mul, Matrix.one_mul]

/-- **Determinant Scaling Law:** `det(DG(A x + b)) = c⁻ⁿ * det(DF(x))`. -/
theorem AffineConjData.det_conj {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G)
    {JF JG : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ}
    (hJF : HasJacobian F JF) (hJG : HasJacobian G JG) (x : Fin n → ℝ) :
    Matrix.det (JG (h.A *ᵥ x + h.b)) = (h.c⁻¹) ^ n * Matrix.det (JF x) := by
  rw [h.jacobian_conj hJF hJG x, Matrix.det_smul, Fintype.card_fin, Matrix.det_mul, Matrix.det_mul]
  have hdet1 : h.A.det * h.A_inv.det = 1 := by
    rw [← Matrix.det_mul, h.mul_inv, Matrix.det_one]
  calc (h.c⁻¹) ^ n * (h.A.det * (JF x).det * h.A_inv.det)
      = (h.c⁻¹) ^ n * ((h.A.det * h.A_inv.det) * (JF x).det) := by ring
    _ = (h.c⁻¹) ^ n * (JF x).det := by rw [hdet1, one_mul]

theorem AffineConjData.det_pos_iff {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G)
    {JF JG : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ}
    (hJF : HasJacobian F JF) (hJG : HasJacobian G JG) (x : Fin n → ℝ) :
    0 < Matrix.det (JG (h.A *ᵥ x + h.b)) ↔ 0 < Matrix.det (JF x) := by
  rw [h.det_conj hJF hJG x]
  have hp : 0 < (h.c⁻¹) ^ n := pow_pos (inv_pos.mpr h.c_pos) n
  exact mul_pos_iff_of_pos_left hp

/-- Constant-trace vs non-constant-trace obstruction. -/
theorem not_conj_of_const_trace_vs_nonconst {n : ℕ} {F G : VecField n}
    {JF JG : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ}
    (hJF : HasJacobian F JF) (hJG : HasJacobian G JG)
    {t : ℝ} (hF : ∀ x, Matrix.trace (JF x) = t)
    {y₁ y₂ : Fin n → ℝ} (hG : Matrix.trace (JG y₁) ≠ Matrix.trace (JG y₂)) :
    ¬ AffineConjugacy F G := by
  rintro ⟨h⟩
  have h1 := h.trace_conj hJF hJG (h.A_inv *ᵥ (y₁ - h.b))
  have h2 := h.trace_conj hJF hJG (h.A_inv *ᵥ (y₂ - h.b))
  have ha1 : h.A *ᵥ (h.A_inv *ᵥ (y₁ - h.b)) + h.b = y₁ := by
    rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]; abel
  have ha2 : h.A *ᵥ (h.A_inv *ᵥ (y₂ - h.b)) + h.b = y₂ := by
    rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]; abel
  rw [ha1, hF] at h1
  rw [ha2, hF] at h2
  exact hG (h1.trans h2.symm)

/-- Zero-divergence systems cannot affinely conjugate to nonzero-divergence systems. -/
theorem not_conj_of_zero_trace_vs_nonzero {n : ℕ} {F G : VecField n}
    {JF JG : (Fin n → ℝ) → Matrix (Fin n) (Fin n) ℝ}
    (hJF : HasJacobian F JF) (hJG : HasJacobian G JG)
    (hF : ∀ x, Matrix.trace (JF x) = 0)
    {y : Fin n → ℝ} (hG : Matrix.trace (JG y) ≠ 0) :
    ¬ AffineConjugacy F G := by
  rintro ⟨h⟩
  have h1 := h.trace_conj hJF hJG (h.A_inv *ᵥ (y - h.b))
  have ha : h.A *ᵥ (h.A_inv *ᵥ (y - h.b)) + h.b = y := by
    rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]; abel
  rw [ha, hF, mul_zero] at h1
  exact hG h1

/-- Pure bilinear-quadratic decomposition `F x = F₀ + F₁ x + B(x, x)` (making arbitrary
basepoint shifts and quadratic zero-cone conjugation exact algebraically). -/
structure BilinQuadDecomp {n : ℕ} (F : VecField n) where
  F0 : Fin n → ℝ
  F1 : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)
  B : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)
  eq_decomp : ∀ x, F x = F0 + F1 x + B x x

namespace BilinQuadDecomp

def quadPart {n : ℕ} {F : VecField n} (q : BilinQuadDecomp F) : VecField n :=
  fun x => q.B x x

theorem quadPart_smul {n : ℕ} {F : VecField n} (q : BilinQuadDecomp F) (t : ℝ) (x : Fin n → ℝ) :
    q.quadPart (t • x) = t ^ 2 • q.quadPart x := by
  simp [quadPart, map_smul, smul_smul, sq]

theorem third_diff_at_zero {n : ℕ} {F : VecField n} (q : BilinQuadDecomp F)
    (x0 u : Fin n → ℝ) :
    F (x0 + (2 : ℝ) • u) - (2 : ℝ) • F (x0 + u) + (2 : ℝ) • F (x0 + (-1 : ℝ) • u) -
      F (x0 + (-2 : ℝ) • u) = 0 := by
  have heval : ∀ t : ℝ,
      F (x0 + t • u) = (q.F0 + q.F1 x0 + q.B x0 x0)
        + t • (q.F1 u + q.B x0 u + q.B u x0)
        + (t ^ 2) • q.B u u := by
    intro t
    rw [q.eq_decomp (x0 + t • u)]
    simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_add, smul_smul, sq]
    ext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  rw [heval 2, heval (-1), heval (-2)]
  have he1 : F (x0 + u) = (q.F0 + q.F1 x0 + q.B x0 x0)
        + (1 : ℝ) • (q.F1 u + q.B x0 u + q.B u x0)
        + ((1 : ℝ) ^ 2) • q.B u u := by simpa using heval 1
  rw [he1]
  ext i
  simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul]
  ring

/-- **Affine Conjugacy Conjugates the Homogeneous Quadratic Part:**
`G₂(A v) = c⁻¹ • (A *ᵥ F₂(v))` for every `v : Fin n → ℝ` (exact algebraic identity, no limits!). -/
theorem conj_quadPart {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G) (qF : BilinQuadDecomp F) (qG : BilinQuadDecomp G) (v : Fin n → ℝ) :
    qG.quadPart (h.A *ᵥ v) = h.c⁻¹ • (h.A *ᵥ qF.quadPart v) := by
  have hsym_id : ∀ {H : VecField n} (q : BilinQuadDecomp H) (x0 w : Fin n → ℝ),
      H (x0 + w) + H (x0 + (-1 : ℝ) • w) - (2 : ℝ) • H x0 = (2 : ℝ) • q.quadPart w := by
    intro H q x0 w
    rw [q.eq_decomp (x0 + w), q.eq_decomp (x0 + (-1 : ℝ) • w), q.eq_decomp x0]
    simp only [quadPart, map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply]
    ext i
    simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hG1 := hsym_id qG h.b (h.A *ᵥ v)
  have hF1 := hsym_id qF 0 v
  have h1 : G (h.b + h.A *ᵥ v) = h.c⁻¹ • (h.A *ᵥ F v) := by
    rw [add_comm]; exact h.conj v
  have h2 : G (h.b + (-1 : ℝ) • (h.A *ᵥ v)) = h.c⁻¹ • (h.A *ᵥ F (-v)) := by
    have : h.b + (-1 : ℝ) • (h.A *ᵥ v) = h.A *ᵥ (-v) + h.b := by
      rw [Matrix.mulVec_neg]; simp [add_comm]
    rw [this, h.conj]
  have h3 : G h.b = h.c⁻¹ • (h.A *ᵥ F 0) := by
    simpa using h.conj 0
  rw [h1, h2, h3] at hG1
  have hF1' : F v + F (-v) - (2 : ℝ) • F 0 = (2 : ℝ) • qF.quadPart v := by
    simpa using hF1
  have hG2 : (2 : ℝ) • qG.quadPart (h.A *ᵥ v) =
      h.c⁻¹ • (h.A *ᵥ ((2 : ℝ) • qF.quadPart v)) := by
    rw [← hF1', Matrix.mulVec_sub, Matrix.mulVec_add, Matrix.mulVec_smul,
      smul_sub, smul_add, smul_comm h.c⁻¹ (2 : ℝ), ← hG1]
  rw [Matrix.mulVec_smul, smul_comm h.c⁻¹ (2 : ℝ)] at hG2
  ext i
  have hi := congrFun hG2 i
  simp only [Pi.smul_apply, smul_eq_mul] at hi ⊢
  linarith

end BilinQuadDecomp

/-- **Degree Obstruction (Pure Algebra):** no bilinear-quadratic vector field conjugates to any
vector field with a nonzero 3rd central finite difference (e.g. cubic `aizawa`). -/
theorem not_conj_of_bilinQuad_vs_nondeg2 {n : ℕ} {F G : VecField n}
    (qF : BilinQuadDecomp F) {v : Fin n → ℝ}
    (hG : G ((2 : ℝ) • v) - (2 : ℝ) • G v + (2 : ℝ) • G (-v) - G ((-2 : ℝ) • v) ≠ 0) :
    ¬ AffineConjugacy F G := by
  rintro ⟨h⟩
  let x0 := h.A_inv *ᵥ (-h.b)
  let u := h.A_inv *ᵥ v
  have hGval : ∀ t : ℝ, G (t • v) = h.c⁻¹ • (h.A *ᵥ F (x0 + t • u)) := by
    intro t
    have harg : h.A *ᵥ (x0 + t • u) + h.b = t • v := by
      dsimp only [x0, u]
      rw [Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec,
        h.mul_inv, Matrix.one_mulVec, Matrix.one_mulVec]
      abel
    rw [← harg, h.conj]
  apply hG
  have h0 : G ((2 : ℝ) • v) = h.c⁻¹ • (h.A *ᵥ F (x0 + (2 : ℝ) • u)) := hGval 2
  have h1 : G v = h.c⁻¹ • (h.A *ᵥ F (x0 + u)) := by simpa using hGval 1
  have hm1 : G (-v) = h.c⁻¹ • (h.A *ᵥ F (x0 + (-1 : ℝ) • u)) := by simpa using hGval (-1)
  have hm2 : G ((-2 : ℝ) • v) = h.c⁻¹ • (h.A *ᵥ F (x0 + (-2 : ℝ) • u)) := hGval (-2)
  rw [h0, h1, hm1, hm2]
  have hlin := congrArg (fun z => h.c⁻¹ • (h.A *ᵥ z)) (qF.third_diff_at_zero x0 u)
  simpa [Matrix.mulVec_sub, Matrix.mulVec_add, Matrix.mulVec_smul,
    smul_sub, smul_add, smul_comm (2 : ℝ) h.c⁻¹] using hlin

/-- Quadratic zero-cone obstruction: if `F₂` vanishes only at `0` while `G₂` has a nonzero zero,
then `¬ AffineConjugacy F G`. -/
theorem not_conj_of_quad_trivial_zero_vs_nontrivial {n : ℕ} {F G : VecField n}
    (qF : BilinQuadDecomp F) (qG : BilinQuadDecomp G)
    (hF : ∀ v, qF.quadPart v = 0 → v = 0)
    {w : Fin n → ℝ} (hw : w ≠ 0) (hG : qG.quadPart w = 0) :
    ¬ AffineConjugacy F G := by
  rintro ⟨h⟩
  let v := h.A_inv *ᵥ w
  have hav : h.A *ᵥ v = w := by
    dsimp only [v]; rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]
  have hq := qF.conj_quadPart h qG v
  rw [hav, hG] at hq
  have hc : h.c ≠ 0 := ne_of_gt h.c_pos
  have hFv : qF.quadPart v = 0 := by
    have := congrArg (fun z => h.c • (h.A_inv *ᵥ z)) hq.symm
    simpa [Matrix.mulVec_smul, Matrix.mulVec_mulVec, h.inv_mul, smul_smul, hc] using this
  have hv0 : v = 0 := hF v hFv
  apply hw
  rw [← hav, hv0, Matrix.mulVec_zero]

/-- Quadratic zero-cone closure obstruction: if `{v | F₂ v = 0}` is closed under addition while
`{w | G₂ w = 0}` is not (e.g. a union of two distinct planes vs a single plane), then
`¬ AffineConjugacy F G`. -/
theorem not_conj_of_quad_zero_closed_vs_not {n : ℕ} {F G : VecField n}
    (qF : BilinQuadDecomp F) (qG : BilinQuadDecomp G)
    (hF : ∀ u v, qF.quadPart u = 0 → qF.quadPart v = 0 → qF.quadPart (u + v) = 0)
    {w₁ w₂ : Fin n → ℝ} (h1 : qG.quadPart w₁ = 0) (h2 : qG.quadPart w₂ = 0)
    (hsum : qG.quadPart (w₁ + w₂) ≠ 0) :
    ¬ AffineConjugacy F G := by
  rintro ⟨h⟩
  have hkill : ∀ w, qG.quadPart w = 0 → qF.quadPart (h.A_inv *ᵥ w) = 0 := by
    intro w hw
    have hav : h.A *ᵥ (h.A_inv *ᵥ w) = w := by rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]
    have hq := qF.conj_quadPart h qG (h.A_inv *ᵥ w)
    rw [hav, hw] at hq
    have hc : h.c ≠ 0 := ne_of_gt h.c_pos
    have := congrArg (fun z => h.c • (h.A_inv *ᵥ z)) hq.symm
    simpa [Matrix.mulVec_smul, Matrix.mulVec_mulVec, h.inv_mul, smul_smul, hc] using this
  have hadd : qF.quadPart (h.A_inv *ᵥ (w₁ + w₂)) = 0 := by
    rw [Matrix.mulVec_add]
    exact hF _ _ (hkill w₁ h1) (hkill w₂ h2)
  have hq := qF.conj_quadPart h qG (h.A_inv *ᵥ (w₁ + w₂))
  have hav : h.A *ᵥ (h.A_inv *ᵥ (w₁ + w₂)) = w₁ + w₂ := by
    rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]
  rw [hav, hadd, Matrix.mulVec_zero, smul_zero] at hq
  exact hsum hq

/-- **Quadratic Image-Span Rank Invariance:** `finrank (span (range F₂)) = finrank (span (range G₂))`. -/
theorem AffineConjData.quad_span_finrank_eq {n : ℕ} {F G : VecField n}
    (h : AffineConjData F G) (qF : BilinQuadDecomp F) (qG : BilinQuadDecomp G) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range qF.quadPart)) =
      Module.finrank ℝ (Submodule.span ℝ (Set.range qG.quadPart)) := by
  let e : (Fin n → ℝ) ≃ₗ[ℝ] (Fin n → ℝ) :=
    { toFun := fun v => h.c⁻¹ • (h.A *ᵥ v)
      invFun := fun w => h.c • (h.A_inv *ᵥ w)
      left_inv := fun v => by
        have hc : h.c ≠ 0 := ne_of_gt h.c_pos
        simp [Matrix.mulVec_smul, Matrix.mulVec_mulVec, h.inv_mul, smul_smul, hc]
      right_inv := fun w => by
        have hc : h.c ≠ 0 := ne_of_gt h.c_pos
        simp [Matrix.mulVec_smul, Matrix.mulVec_mulVec, h.mul_inv, smul_smul, hc]
      map_add' := fun u v => by simp [Matrix.mulVec_add, smul_add]
      map_smul' := fun r v => by simp [Matrix.mulVec_smul, smul_comm r h.c⁻¹] }
  have hrange : Set.range qG.quadPart = e '' Set.range qF.quadPart := by
    ext w
    constructor
    · rintro ⟨y, rfl⟩
      refine ⟨qF.quadPart (h.A_inv *ᵥ y), ⟨h.A_inv *ᵥ y, rfl⟩, ?_⟩
      have hav : h.A *ᵥ (h.A_inv *ᵥ y) = y := by rw [Matrix.mulVec_mulVec, h.mul_inv, Matrix.one_mulVec]
      have hq := qF.conj_quadPart h qG (h.A_inv *ᵥ y)
      rw [hav] at hq
      exact hq.symm
    · rintro ⟨_, ⟨v, rfl⟩, rfl⟩
      exact ⟨h.A *ᵥ v, qF.conj_quadPart h qG v⟩
  rw [hrange]
  have hmap : Submodule.span ℝ (e '' Set.range qF.quadPart) =
      Submodule.map e.toLinearMap (Submodule.span ℝ (Set.range qF.quadPart)) :=
    (Submodule.map_span e.toLinearMap (Set.range qF.quadPart)).symm
  rw [hmap]
  exact (e.submoduleMap (Submodule.span ℝ (Set.range qF.quadPart))).finrank_eq

theorem not_conj_of_quad_span_finrank_ne {n : ℕ} {F G : VecField n}
    (qF : BilinQuadDecomp F) (qG : BilinQuadDecomp G)
    (hne : Module.finrank ℝ (Submodule.span ℝ (Set.range qF.quadPart)) ≠
      Module.finrank ℝ (Submodule.span ℝ (Set.range qG.quadPart))) :
    ¬ AffineConjugacy F G := by
  rintro ⟨h⟩
  exact hne (h.quad_span_finrank_eq qF qG)

/-! ## Catalog Vector Fields (`aiono/offline/ode_bank.py::ODE_SYSTEM_SPECS`) -/

/-- Exact 3-coordinate Fréchet-derivative Jacobian helper for polynomial 3D vector fields. -/
private theorem hasJacobian_three {F : VecField 3} {J : (Fin 3 → ℝ) → Matrix (Fin 3) (Fin 3) ℝ}
    (h0 : ∀ x, HasFDerivAt (fun y : Fin 3 → ℝ => F y 0)
      ((J x 0 0) • ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3)
        + (J x 0 1) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3)
        + (J x 0 2) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3)) x)
    (h1 : ∀ x, HasFDerivAt (fun y : Fin 3 → ℝ => F y 1)
      ((J x 1 0) • ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3)
        + (J x 1 1) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3)
        + (J x 1 2) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3)) x)
    (h2 : ∀ x, HasFDerivAt (fun y : Fin 3 → ℝ => F y 2)
      ((J x 2 0) • ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3)
        + (J x 2 1) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3)
        + (J x 2 2) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3)) x) :
    HasJacobian F J := by
  intro x
  have hpi : HasFDerivAt F
      (ContinuousLinearMap.pi fun i => (ContinuousLinearMap.proj (R := ℝ) i).comp (matCLM (J x))) x := by
    rw [hasFDerivAt_pi]
    intro i
    have hcoord :
        (ContinuousLinearMap.proj (R := ℝ) i).comp (matCLM (J x)) =
        (J x i 0) • ContinuousLinearMap.proj (R := ℝ) (0 : Fin 3)
          + (J x i 1) • ContinuousLinearMap.proj (R := ℝ) (1 : Fin 3)
          + (J x i 2) • ContinuousLinearMap.proj (R := ℝ) (2 : Fin 3) := by
      ext v
      simp [matCLM, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    rw [hcoord]
    fin_cases i
    · exact h0 x
    · exact h1 x
    · exact h2 x
  refine hpi.congr_fderiv ?_
  ext v i
  simp

private def coordP (i : Fin 3) : (Fin 3 → ℝ) →L[ℝ] ℝ :=
  ContinuousLinearMap.proj (R := ℝ) i

private theorem hfd_coord (i : Fin 3) (x : Fin 3 → ℝ) :
    HasFDerivAt (fun y : Fin 3 → ℝ => y i) (coordP i) x :=
  (coordP i).hasFDerivAt

private theorem hfd_mul_coords (i j : Fin 3) (x : Fin 3 → ℝ) :
    HasFDerivAt (fun y : Fin 3 → ℝ => y i * y j)
      (x j • coordP i + x i • coordP j) x := by
  have h := (hfd_coord i x).mul (hfd_coord j x)
  convert h using 1
  ext v
  simp [coordP]; ring

-- --- Train (14 autonomous 3D polynomial families) ---

def lorenzNominal : VecField 3 := fun x =>
  ![-10 * x 0 + 10 * x 1, 28 * x 0 - x 0 * x 2 - x 1, x 0 * x 1 - (8 / 3) * x 2]

def lorenzJ (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![-10, 10, 0; 28 - x 2, -1, -x 0; x 1, x 0, -(8 / 3)]

def chenNominal : VecField 3 := fun x =>
  ![-35 * x 0 + 35 * x 1, -7 * x 0 - x 0 * x 2 + 28 * x 1, x 0 * x 1 - 3 * x 2]

def luNominal : VecField 3 := fun x =>
  ![-36 * x 0 + 36 * x 1, -x 0 * x 2 + 20 * x 1, x 0 * x 1 - 3 * x 2]

def sprottANominal : VecField 3 := fun x =>
  ![x 1, -x 0 + x 1 * x 2, 1 - x 1 * x 1]

def sprottBNominal : VecField 3 := fun x =>
  ![x 1 * x 2, x 0 - x 1, 1 - x 0 * x 1]

def sprottCNominal : VecField 3 := fun x =>
  ![x 1 * x 2, x 0 - x 1, 1 - x 0 * x 0]

def sprottENominal : VecField 3 := fun x =>
  ![x 1 * x 2, x 0 * x 0 - x 1, 1 - 4 * x 0]

def sprottGNominal : VecField 3 := fun x =>
  ![(2 / 5) * x 0 + x 2, x 0 * x 2 - x 1, -x 0 + x 1]

def sprottHNominal : VecField 3 := fun x =>
  ![-x 1 + x 2 * x 2, x 0 + (1 / 2) * x 1, x 0 - x 2]

def sprottHJ (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, -1, 2 * x 2; 1, 1 / 2, 0; 1, 0, -1]

/-- Literal `sprott_j` from `ode_bank.py::ODE_SYSTEM_SPECS`. -/
def sprottJ : VecField 3 := fun x =>
  ![2 * x 2, -2 * x 1 + x 2, -x 0 + x 1 + x 1 * x 1]

/-- Literal `sprott_n` from `ode_bank.py::ODE_SYSTEM_SPECS`. -/
def sprottN : VecField 3 := fun x =>
  ![-2 * x 1, x 0 + x 2 * x 2, 1 + x 1 - 2 * x 2]

def sprottKNominal : VecField 3 := fun x =>
  ![x 0 * x 1 - x 2, x 0 - x 1, x 0 + (3 / 10) * x 2]

def sprottKJac (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![x 1, x 0, -1; 1, -1, 0; 1, 0, 3 / 10]

/-- 2-parameter Shimizu–Morioka family: `x' = y`, `y' = x - a y - x z`, `z' = -b z + x²`. -/
def shimizuFamily (a b : ℝ) : VecField 3 := fun x =>
  ![x 1, x 0 - a * x 1 - x 0 * x 2, -b * x 2 + x 0 * x 0]

/-- Literal `shimizu` from `ode_bank.py::ODE_SYSTEM_SPECS` (`a = 0.75, b = 0.45`). -/
def shimizuNominal : VecField 3 := shimizuFamily (3 / 4) (9 / 20)

def shimizuNominalJ (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 1, 0; 1 - x 2, -(3 / 4), -x 0; 2 * x 0, 0, -(9 / 20)]

/-- 2-parameter Rucklidge family: `X' = -κ X + λ Y - Y Z`, `Y' = X`, `Z' = -Z + Y²`. -/
def rucklidgeFamily (κ lam : ℝ) : VecField 3 := fun x =>
  ![-κ * x 0 + lam * x 1 - x 1 * x 2, x 0, -x 2 + x 1 * x 1]

/-- Literal `rucklidge` from `ode_bank.py::ODE_SYSTEM_SPECS` (`κ = 2, λ = 6.7`). -/
def rucklidgeNominal : VecField 3 := rucklidgeFamily 2 (67 / 10)

def rucklidgeNominalJ (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![-2, 67 / 10 - x 2, -x 1; 1, 0, 0; 0, 2 * x 1, -1]

-- --- Val (3 autonomous 3D polynomial families) ---

def rosslerNominal : VecField 3 := fun x =>
  ![-x 1 - x 2, x 0 + (1 / 5) * x 1, (1 / 5) + x 0 * x 2 - (57 / 10) * x 2]

def rosslerJ (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, -1, -1; 1, 1 / 5, 0; x 2, 0, x 0 - 57 / 10]

def genesioNominal : VecField 3 := fun x =>
  ![x 1, x 2, -x 0 - (11 / 10) * x 1 - (11 / 25) * x 2 + x 0 * x 0]

def genesioJ (x : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 1, 0; 0, 0, 1; -1 + 2 * x 0, -(11 / 10), -(11 / 25)]

def halvorsenNominal : VecField 3 := fun x =>
  ![-(189 / 100) * x 0 - 4 * x 1 - 4 * x 2 - x 1 * x 1,
    -(189 / 100) * x 1 - 4 * x 2 - 4 * x 0 - x 2 * x 2,
    -(189 / 100) * x 2 - 4 * x 0 - 4 * x 1 - x 0 * x 0]

-- --- Test (2 autonomous 3D polynomial families) ---

def aizawaNominal : VecField 3 := fun x =>
  ![x 0 * x 2 - (7 / 10) * x 0 - (7 / 2) * x 1,
    (7 / 2) * x 0 + x 1 * x 2 - (7 / 10) * x 1,
    (3 / 5) + (19 / 20) * x 2 - (1 / 3) * x 2 * x 2 * x 2
      - x 0 * x 0 - x 1 * x 1 - (1 / 4) * x 0 * x 0 * x 2 - (1 / 4) * x 1 * x 1 * x 2]

def dadrasNominal : VecField 3 := fun x =>
  ![x 1 - 3 * x 0 + (27 / 10) * x 1 * x 2,
    (17 / 10) * x 1 - x 0 * x 2 + x 2,
    2 * x 0 * x 1 - 9 * x 2]

/-! ## Exact Conjugacy Certificates & `shimizuNominal ≇ rucklidgeNominal` -/

/-- **Literal Catalog Conjugacy `sprott_j ≅ sprott_n` (`ode_bank.py::ODE_SYSTEM_SPECS`):**
`(X, Y, Z) = (-x - 1/4, z, y + 1/2)` with `c = 1`. -/
def sprottJ_conj_sprottN : AffineConjData sprottJ sprottN where
  A := !![-1, 0, 0; 0, 0, 1; 0, 1, 0]
  A_inv := !![-1, 0, 0; 0, 0, 1; 0, 1, 0]
  b := ![-(1 / 4), 0, 1 / 2]
  c := 1
  mul_inv := by ext i j; fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply, Fin.sum_univ_three]
  inv_mul := by ext i j; fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply, Fin.sum_univ_three]
  c_pos := by norm_num
  conj := fun x => by
    funext i
    fin_cases i <;> simp [sprottJ, sprottN, dotProduct, Fin.sum_univ_three] <;> ring

theorem sprottJ_affineConjugate_sprottN : AffineConjugacy sprottJ sprottN :=
  ⟨sprottJ_conj_sprottN⟩

/-- **2-Parameter Family Conjugacy:** `ShimizuMorioka(a, r²) ≅ Rucklidge(a / r², 1 / r⁴)`
for every `r > 0`, via `(X, Y, Z) = (r⁻⁵ y, r⁻³ x, r⁻⁴ z)` and time scale `c = r²`.
(Note: substituting `b = r² > 0` yields `Rucklidge(a / b, 1 / b²)`.) -/
noncomputable def shimizu_conj_rucklidge (a r : ℝ) (hr : 0 < r) :
    AffineConjData (shimizuFamily a (r ^ 2)) (rucklidgeFamily (a / r ^ 2) (1 / r ^ 4)) where
  A := !![0, r⁻¹ ^ 5, 0; r⁻¹ ^ 3, 0, 0; 0, 0, r⁻¹ ^ 4]
  A_inv := !![0, r ^ 3, 0; r ^ 5, 0, 0; 0, 0, r ^ 4]
  b := 0
  c := r ^ 2
  mul_inv := by
    have hr0 : r ≠ 0 := ne_of_gt hr
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_three] <;> field_simp [hr0]
  inv_mul := by
    have hr0 : r ≠ 0 := ne_of_gt hr
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_three] <;> field_simp [hr0]
  c_pos := by positivity
  conj := fun x => by
    have hr0 : r ≠ 0 := ne_of_gt hr
    funext i
    fin_cases i <;>
      (simp [shimizuFamily, rucklidgeFamily, dotProduct, Fin.sum_univ_three];
       field_simp [hr0])
    ring

theorem shimizu_conj_rucklidge_of_pos (a b : ℝ) (hb : 0 < b) :
    AffineConjugacy (shimizuFamily a b) (rucklidgeFamily (a / b) (1 / b ^ 2)) := by
  have hr : 0 < Real.sqrt b := Real.sqrt_pos.mpr hb
  have hsq : Real.sqrt b ^ 2 = b := Real.sq_sqrt (le_of_lt hb)
  have h4 : Real.sqrt b ^ 4 = b ^ 2 := by
    calc Real.sqrt b ^ 4 = (Real.sqrt b ^ 2) ^ 2 := by ring
      _ = b ^ 2 := by rw [hsq]
  have h := shimizu_conj_rucklidge a (Real.sqrt b) hr
  rw [hsq, h4] at h
  exact ⟨h⟩

-- Jacobian certificates for trace/determinant proofs

private theorem hasJac_shimizuNominal : HasJacobian shimizuNominal shimizuNominalJ := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · have h := hfd_coord 1 x
    refine h.congr_fderiv ?_ |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [shimizuNominal, shimizuFamily])
    ext v; simp [shimizuNominalJ, coordP]
  · have h := ((hfd_coord 0 x).sub ((hfd_coord 1 x).const_mul (3 / 4))).sub (hfd_mul_coords 0 2 x)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [shimizuNominal, shimizuFamily])
    ext v; simp [shimizuNominalJ, coordP]; ring
  · have h := ((hfd_coord 2 x).const_mul (-(9 / 20))).add (hfd_mul_coords 0 0 x)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [shimizuNominal, shimizuFamily])
    ext v; simp [shimizuNominalJ, coordP]; ring

private theorem hasJac_rucklidgeNominal : HasJacobian rucklidgeNominal rucklidgeNominalJ := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · have h := (((hfd_coord 0 x).const_mul (-2)).add ((hfd_coord 1 x).const_mul (67 / 10))).sub
      (hfd_mul_coords 1 2 x)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [rucklidgeNominal, rucklidgeFamily])
    ext v; simp [rucklidgeNominalJ, coordP]; ring
  · have h := hfd_coord 0 x
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [rucklidgeNominal, rucklidgeFamily])
    ext v; simp [rucklidgeNominalJ, coordP]
  · have h := ((hfd_coord 2 x).neg).add (hfd_mul_coords 1 1 x)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [rucklidgeNominal, rucklidgeFamily])
    ext v; simp [rucklidgeNominalJ, coordP]; ring

/-- **Literal Catalog Non-Conjugacy `shimizuNominal ≇ rucklidgeNominal`:**
constant traces `-1.2` vs `-3` force `c = 0.4`, and matching the unique positive-determinant
equilibrium at the origin gives `0.45 / 0.4³ = 7.03125 ≠ 6.7`. -/
theorem not_affineConjugacy_shimizuNominal_rucklidgeNominal :
    ¬ AffineConjugacy shimizuNominal rucklidgeNominal := by
  rintro ⟨h⟩
  have htr_eq := h.trace_conj hasJac_shimizuNominal hasJac_rucklidgeNominal 0
  have htrS : ∀ x, Matrix.trace (shimizuNominalJ x) = -(6 / 5) := fun x => by
    simp [shimizuNominalJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
  have htrR : ∀ y, Matrix.trace (rucklidgeNominalJ y) = -3 := fun y => by
    simp [rucklidgeNominalJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
  rw [htrS, htrR] at htr_eq
  have hc : h.c = 2 / 5 := by
    have hc0 : h.c ≠ 0 := ne_of_gt h.c_pos
    field_simp [hc0] at htr_eq
    linarith
  -- Image of origin is an equilibrium of rucklidge with positive Jacobian determinant.
  have hS0 : shimizuNominal 0 = 0 := by
    funext i; fin_cases i <;> norm_num [shimizuNominal, shimizuFamily]
  have hR_eq : rucklidgeNominal (h.A *ᵥ 0 + h.b) = 0 := (h.apply_eq_zero_iff 0).mpr hS0
  have hdetS0 : Matrix.det (shimizuNominalJ 0) = 9 / 20 := by
    norm_num [shimizuNominalJ, Matrix.det_fin_three]
  have hdet_pos : 0 < Matrix.det (rucklidgeNominalJ (h.A *ᵥ 0 + h.b)) := by
    rw [h.det_pos_iff hasJac_shimizuNominal hasJac_rucklidgeNominal 0, hdetS0]; norm_num
  -- Unique positive-det equilibrium of rucklidgeNominal is the origin.
  have hhb : h.A *ᵥ 0 + h.b = 0 := by
    set y := h.A *ᵥ 0 + h.b
    have hy0 : -2 * y 0 + (67 / 10) * y 1 - y 1 * y 2 = 0 := by
      have := congrFun hR_eq 0; simpa [rucklidgeNominal, rucklidgeFamily] using this
    have hy1 : y 0 = 0 := by
      have := congrFun hR_eq 1; simpa [rucklidgeNominal, rucklidgeFamily] using this
    have hy2 : -y 2 + y 1 * y 1 = 0 := by
      have := congrFun hR_eq 2; simpa [rucklidgeNominal, rucklidgeFamily] using this
    have hz_eq : y 2 = y 1 * y 1 := by linarith
    by_cases hy1_zero : y 1 = 0
    · funext i; fin_cases i
      · exact hy1
      · exact hy1_zero
      · simp [hz_eq, hy1_zero]
    · exfalso
      have hz_val : y 2 = 67 / 10 := by
        rw [hy1] at hy0
        have hmul : y 1 * (67 / 10 - y 2) = 0 := by linarith
        have := (mul_eq_zero.mp hmul).resolve_left hy1_zero
        linarith
      have hdet_neg : Matrix.det (rucklidgeNominalJ y) = -2 * y 1 ^ 2 := by
        simp [rucklidgeNominalJ, Matrix.det_fin_three, hz_val]; ring
      rw [hdet_neg] at hdet_pos
      nlinarith [sq_pos_of_ne_zero hy1_zero]
  have hdet_eq := h.det_conj hasJac_shimizuNominal hasJac_rucklidgeNominal 0
  have hdetR0 : Matrix.det (rucklidgeNominalJ 0) = 67 / 10 := by
    norm_num [rucklidgeNominalJ, Matrix.det_fin_three]
  rw [hhb, hdetR0, hdetS0, hc] at hdet_eq
  norm_num at hdet_eq

/-! ## Bilinear-Quadratic Decompositions & Cross-Split Non-Conjugacy Certificates -/

private def mkBilinQuad3 (F : VecField 3) (F0 : Fin 3 → ℝ)
    (M1 : Matrix (Fin 3) (Fin 3) ℝ)
    (Q : Fin 3 → Matrix (Fin 3) (Fin 3) ℝ)
    (heq : ∀ x i, F x i = F0 i + (M1 *ᵥ x) i + ∑ j : Fin 3, ∑ k : Fin 3, Q i j k * x j * x k) :
    BilinQuadDecomp F where
  F0 := F0
  F1 := Matrix.toLin' M1
  B :=
    { toFun := fun u =>
        { toFun := fun v i => ∑ j : Fin 3, ∑ k : Fin 3, Q i j k * u j * v k
          map_add' := fun v w => by
            funext i; simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
          map_smul' := fun r v => by
            funext i; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring }
      map_add' := fun u w => by
        apply LinearMap.ext; intro v; funext i
        simp only [LinearMap.coe_mk, AddHom.coe_mk, LinearMap.add_apply,
          Pi.add_apply, mul_add, add_mul, Finset.sum_add_distrib]
      map_smul' := fun r u => by
        apply LinearMap.ext; intro v; funext i
        simp only [LinearMap.coe_mk, AddHom.coe_mk, LinearMap.smul_apply,
          Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring }
  eq_decomp := fun x => by
    funext i
    simpa [Matrix.mulVecLin_apply] using heq x i

private def bqLorenz : BilinQuadDecomp lorenzNominal :=
  mkBilinQuad3 lorenzNominal 0 !![-10, 10, 0; 28, -1, 0; 0, 0, -(8 / 3)]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, -1; 0, 0, 0; 0, 0, 0]
      | 2 => !![0, 1, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [lorenzNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three] <;> ring)

private def bqChen : BilinQuadDecomp chenNominal :=
  mkBilinQuad3 chenNominal 0 !![-35, 35, 0; -7, 28, 0; 0, 0, -3]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, -1; 0, 0, 0; 0, 0, 0]
      | 2 => !![0, 1, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [chenNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three] <;> ring)

private def bqLu : BilinQuadDecomp luNominal :=
  mkBilinQuad3 luNominal 0 !![-36, 36, 0; 0, 20, 0; 0, 0, -3]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, -1; 0, 0, 0; 0, 0, 0]
      | 2 => !![0, 1, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [luNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three] <;> ring)

private def bqSprottA : BilinQuadDecomp sprottANominal :=
  mkBilinQuad3 sprottANominal ![0, 0, 1] !![0, 1, 0; -1, 0, 0; 0, 0, 0]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, 0; 0, 0, 1; 0, 0, 0]
      | 2 => !![0, 0, 0; 0, -1, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [sprottANominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqSprottB : BilinQuadDecomp sprottBNominal :=
  mkBilinQuad3 sprottBNominal ![0, 0, 1] !![0, 0, 0; 1, -1, 0; 0, 0, 0]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, 0, 1; 0, 0, 0]
      | 1 => 0
      | 2 => !![0, -1, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [sprottBNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; all_goals ring)

private def bqSprottC : BilinQuadDecomp sprottCNominal :=
  mkBilinQuad3 sprottCNominal ![0, 0, 1] !![0, 0, 0; 1, -1, 0; 0, 0, 0]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, 0, 1; 0, 0, 0]
      | 1 => 0
      | 2 => !![-1, 0, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [sprottCNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; all_goals ring)

private def bqSprottE : BilinQuadDecomp sprottENominal :=
  mkBilinQuad3 sprottENominal ![0, 0, 1] !![0, 0, 0; 0, -1, 0; -4, 0, 0]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, 0, 1; 0, 0, 0]
      | 1 => !![1, 0, 0; 0, 0, 0; 0, 0, 0]
      | 2 => 0)
    (fun x i => by fin_cases i <;> simp [sprottENominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; all_goals ring)

private def bqSprottG : BilinQuadDecomp sprottGNominal :=
  mkBilinQuad3 sprottGNominal 0 !![2 / 5, 0, 1; 0, -1, 0; -1, 1, 0]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, 1; 0, 0, 0; 0, 0, 0]
      | 2 => 0)
    (fun x i => by fin_cases i <;> simp [sprottGNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqSprottH : BilinQuadDecomp sprottHNominal :=
  mkBilinQuad3 sprottHNominal 0 !![0, -1, 0; 1, 1 / 2, 0; 1, 0, -1]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, 0, 0; 0, 0, 1]
      | 1 => 0
      | 2 => 0)
    (fun x i => by fin_cases i <;> simp [sprottHNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqSprottJ : BilinQuadDecomp sprottJ :=
  mkBilinQuad3 sprottJ 0 !![0, 0, 2; 0, -2, 1; -1, 1, 0]
    (fun i => match i with
      | 0 => 0
      | 1 => 0
      | 2 => !![0, 0, 0; 0, 1, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [sprottJ, Matrix.mulVec, dotProduct, Fin.sum_univ_three])

private def bqSprottN : BilinQuadDecomp sprottN :=
  mkBilinQuad3 sprottN ![0, 0, 1] !![0, -2, 0; 1, 0, 0; 0, 1, -2]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, 0; 0, 0, 0; 0, 0, 1]
      | 2 => 0)
    (fun x i => by fin_cases i <;> simp [sprottN, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqSprottK : BilinQuadDecomp sprottKNominal :=
  mkBilinQuad3 sprottKNominal 0 !![0, 0, -1; 1, -1, 0; 1, 0, 3 / 10]
    (fun i => match i with
      | 0 => !![0, 1, 0; 0, 0, 0; 0, 0, 0]
      | 1 => 0
      | 2 => 0)
    (fun x i => by fin_cases i <;> simp [sprottKNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; all_goals ring)

private def bqShimizu : BilinQuadDecomp shimizuNominal :=
  mkBilinQuad3 shimizuNominal 0 !![0, 1, 0; 1, -(3 / 4), 0; 0, 0, -(9 / 20)]
    (fun i => match i with
      | 0 => 0
      | 1 => !![0, 0, -1; 0, 0, 0; 0, 0, 0]
      | 2 => !![1, 0, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [shimizuNominal, shimizuFamily, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqRucklidge : BilinQuadDecomp rucklidgeNominal :=
  mkBilinQuad3 rucklidgeNominal 0 !![-2, 67 / 10, 0; 1, 0, 0; 0, 0, -1]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, 0, -1; 0, 0, 0]
      | 1 => 0
      | 2 => !![0, 0, 0; 0, 1, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [rucklidgeNominal, rucklidgeFamily, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqRossler : BilinQuadDecomp rosslerNominal :=
  mkBilinQuad3 rosslerNominal ![0, 0, 1 / 5] !![0, -1, -1; 1, 1 / 5, 0; 0, 0, -(57 / 10)]
    (fun i => match i with
      | 0 => 0
      | 1 => 0
      | 2 => !![0, 0, 1; 0, 0, 0; 0, 0, 0])
    (fun x i => by
      fin_cases i
      · simp [rosslerNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring
      · simp [rosslerNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
      · simp [rosslerNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqGenesio : BilinQuadDecomp genesioNominal :=
  mkBilinQuad3 genesioNominal 0 !![0, 1, 0; 0, 0, 1; -1, -(11 / 10), -(11 / 25)]
    (fun i => match i with
      | 0 => 0
      | 1 => 0
      | 2 => !![1, 0, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [genesioNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring)

private def bqHalvorsen : BilinQuadDecomp halvorsenNominal :=
  mkBilinQuad3 halvorsenNominal 0
    !![-(189 / 100), -4, -4; -4, -(189 / 100), -4; -4, -4, -(189 / 100)]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, -1, 0; 0, 0, 0]
      | 1 => !![0, 0, 0; 0, 0, 0; 0, 0, -1]
      | 2 => !![-1, 0, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> (simp [halvorsenNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring))

private def bqDadras : BilinQuadDecomp dadrasNominal :=
  mkBilinQuad3 dadrasNominal 0 !![-3, 1, 0; 0, 17 / 10, 1; 0, 0, -9]
    (fun i => match i with
      | 0 => !![0, 0, 0; 0, 0, 27 / 10; 0, 0, 0]
      | 1 => !![0, 0, -1; 0, 0, 0; 0, 0, 0]
      | 2 => !![0, 2, 0; 0, 0, 0; 0, 0, 0])
    (fun x i => by fin_cases i <;> simp [dadrasNominal, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; all_goals ring)

-- Helper finrank bounds for quadratic image spans in ℝ³

private theorem finrank_span_range_eq_three_of_basis {f : VecField 3}
    (h0 : ∃ v, f v = ![1, 0, 0]) (h1 : ∃ v, f v = ![0, 1, 0]) (h2 : ∃ v, f v = ![0, 0, 1]) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range f)) = 3 := by
  have htop : Submodule.span ℝ (Set.range f) = ⊤ := by
    rw [eq_top_iff]
    intro x _
    have hx : x = x 0 • ![1, 0, 0] + x 1 • ![0, 1, 0] + x 2 • ![0, 0, 1] := by
      funext i; fin_cases i <;> simp
    rw [hx]
    obtain ⟨v0, hv0⟩ := h0
    obtain ⟨v1, hv1⟩ := h1
    obtain ⟨v2, hv2⟩ := h2
    refine Submodule.add_mem _ (Submodule.add_mem _ ?_ ?_) ?_ <;>
      exact Submodule.smul_mem _ _ (Submodule.subset_span (by first | exact ⟨v0, hv0⟩ | exact ⟨v1, hv1⟩ | exact ⟨v2, hv2⟩))
  rw [htop, finrank_top]
  simp [Module.finrank_fintype_fun_eq_card]

private theorem finrank_span_range_le_one_of_coord {f : VecField 3} (j : Fin 3)
    (hzero : ∀ v i, i ≠ j → f v i = 0) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range f)) ≤ 1 := by
  have hle : Submodule.span ℝ (Set.range f) ≤ Submodule.span ℝ ({Pi.single j (1 : ℝ)} : Set (Fin 3 → ℝ)) := by
    refine Submodule.span_le.mpr ?_
    rintro _ ⟨v, rfl⟩
    have hv : f v = (f v j) • (Pi.single j (1 : ℝ) : Fin 3 → ℝ) := by
      funext i
      by_cases hij : i = j
      · subst hij; simp
      · simp [hij, hzero v i hij]
    rw [hv]
    exact Submodule.smul_mem _ _ (Submodule.subset_span rfl)
  calc Module.finrank ℝ (Submodule.span ℝ (Set.range f))
      ≤ Module.finrank ℝ (Submodule.span ℝ ({Pi.single j (1 : ℝ)} : Set (Fin 3 → ℝ))) :=
        Submodule.finrank_mono hle
    _ ≤ 1 := by
        simpa using finrank_span_le_card ({Pi.single j (1 : ℝ)} : Set (Fin 3 → ℝ))

private theorem finrank_span_range_le_two_of_zero_coord {f : VecField 3} (j : Fin 3)
    (hzero : ∀ v, f v j = 0) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range f)) ≤ 2 := by
  let kerJ : Submodule ℝ (Fin 3 → ℝ) := LinearMap.ker (LinearMap.proj (R := ℝ) j)
  have hle : Submodule.span ℝ (Set.range f) ≤ kerJ := by
    refine Submodule.span_le.mpr ?_
    rintro _ ⟨v, rfl⟩
    exact hzero v
  have hker : Module.finrank ℝ kerJ = 2 := by
    have hnull := LinearMap.finrank_range_add_finrank_ker
      (LinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) j)
    have hsurj : LinearMap.range (LinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) j) = ⊤ :=
      LinearMap.range_eq_top.mpr fun r => ⟨Pi.single j r, by simp⟩
    have hdom : Module.finrank ℝ (Fin 3 → ℝ) = 3 := by
      simp [Module.finrank_fintype_fun_eq_card]
    rw [hsurj, finrank_top, Module.finrank_self, hdom] at hnull
    dsimp only [kerJ] at hnull ⊢
    omega
  exact (Submodule.finrank_mono hle).trans_eq hker

private theorem finrank_span_range_ge_two {f : VecField 3} {u v : Fin 3 → ℝ}
    (hli : ∀ a b : ℝ, a • f u + b • f v = 0 → a = 0 ∧ b = 0) :
    2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range f)) := by
  have hlin : LinearIndependent ℝ ![f u, f v] := by
    rw [Fintype.linearIndependent_iff]
    intro g hg
    have hsum : g 0 • f u + g 1 • f v = 0 := by
      simpa [Fin.sum_univ_two] using hg
    obtain ⟨h0, h1⟩ := hli (g 0) (g 1) hsum
    intro i; fin_cases i <;> assumption
  have hle : Submodule.span ℝ (Set.range ![f u, f v]) ≤ Submodule.span ℝ (Set.range f) := by
    refine Submodule.span_mono ?_
    rintro _ ⟨i, rfl⟩
    fin_cases i
    · exact ⟨u, rfl⟩
    · exact ⟨v, rfl⟩
  calc 2 = Fintype.card (Fin 2) := by simp
    _ = Module.finrank ℝ (Submodule.span ℝ (Set.range ![f u, f v])) :=
        (finrank_span_eq_card hlin).symm
    _ ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range f)) := Submodule.finrank_mono hle

-- Representative cross-split non-conjugacy theorems

/-- **Test `aizawa` (cubic) is not affinely conjugate to any quadratic system** (witness at `(0,0,1)`). -/
theorem aizawa_third_diff_ne_zero :
    aizawaNominal ((2 : ℝ) • ![0, 0, 1]) - (2 : ℝ) • aizawaNominal ![0, 0, 1]
      + (2 : ℝ) • aizawaNominal (-![0, 0, 1]) - aizawaNominal ((-2 : ℝ) • ![0, 0, 1]) ≠ 0 := by
  intro h
  have h2 := congrFun h 2
  norm_num [aizawaNominal] at h2

-- All 17 cross-split quadratic 3D pairs vs Test `aizawa` (cubic)
theorem not_conj_lorenz_aizawa : ¬ AffineConjugacy lorenzNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqLorenz aizawa_third_diff_ne_zero
theorem not_conj_chen_aizawa : ¬ AffineConjugacy chenNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqChen aizawa_third_diff_ne_zero
theorem not_conj_lu_aizawa : ¬ AffineConjugacy luNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqLu aizawa_third_diff_ne_zero
theorem not_conj_sprottA_aizawa : ¬ AffineConjugacy sprottANominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottA aizawa_third_diff_ne_zero
theorem not_conj_sprottB_aizawa : ¬ AffineConjugacy sprottBNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottB aizawa_third_diff_ne_zero
theorem not_conj_sprottC_aizawa : ¬ AffineConjugacy sprottCNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottC aizawa_third_diff_ne_zero
theorem not_conj_sprottE_aizawa : ¬ AffineConjugacy sprottENominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottE aizawa_third_diff_ne_zero
theorem not_conj_sprottG_aizawa : ¬ AffineConjugacy sprottGNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottG aizawa_third_diff_ne_zero
theorem not_conj_sprottH_aizawa : ¬ AffineConjugacy sprottHNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottH aizawa_third_diff_ne_zero
theorem not_conj_sprottJ_aizawa : ¬ AffineConjugacy sprottJ aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottJ aizawa_third_diff_ne_zero
theorem not_conj_sprottN_aizawa : ¬ AffineConjugacy sprottN aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottN aizawa_third_diff_ne_zero
theorem not_conj_sprottK_aizawa : ¬ AffineConjugacy sprottKNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqSprottK aizawa_third_diff_ne_zero
theorem not_conj_shimizu_aizawa : ¬ AffineConjugacy shimizuNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqShimizu aizawa_third_diff_ne_zero
theorem not_conj_rucklidge_aizawa : ¬ AffineConjugacy rucklidgeNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqRucklidge aizawa_third_diff_ne_zero
theorem not_conj_rossler_aizawa : ¬ AffineConjugacy rosslerNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqRossler aizawa_third_diff_ne_zero
theorem not_conj_genesio_aizawa : ¬ AffineConjugacy genesioNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqGenesio aizawa_third_diff_ne_zero
theorem not_conj_halvorsen_aizawa : ¬ AffineConjugacy halvorsenNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqHalvorsen aizawa_third_diff_ne_zero

private theorem halvorsen_quad_eq_zero (v : Fin 3 → ℝ) (hv : bqHalvorsen.quadPart v = 0) :
    v = 0 := by
  funext i
  have h0 := congrFun hv 0; have h1 := congrFun hv 1; have h2 := congrFun hv 2
  simp [BilinQuadDecomp.quadPart, bqHalvorsen, mkBilinQuad3, Fin.sum_univ_three] at h0 h1 h2
  fin_cases i <;> simpa using (by assumption)

-- All 16 cross-split quadratic 3D pairs vs Val `halvorsen` (trivial quadratic zero-cone)
theorem not_conj_halvorsen_dadras : ¬ AffineConjugacy halvorsenNominal dadrasNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqDadras halvorsen_quad_eq_zero
    (w := ![1, 0, 0]) (by intro h; have := congrFun h 0; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqDadras, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_lorenz : ¬ AffineConjugacy halvorsenNominal lorenzNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqLorenz halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqLorenz, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_chen : ¬ AffineConjugacy halvorsenNominal chenNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqChen halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqChen, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_lu : ¬ AffineConjugacy halvorsenNominal luNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqLu halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqLu, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottA : ¬ AffineConjugacy halvorsenNominal sprottANominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottA halvorsen_quad_eq_zero
    (w := ![1, 0, 0]) (by intro h; have := congrFun h 0; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottA, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottB : ¬ AffineConjugacy halvorsenNominal sprottBNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottB halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottB, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottC : ¬ AffineConjugacy halvorsenNominal sprottCNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottC halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottC, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottE : ¬ AffineConjugacy halvorsenNominal sprottENominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottE halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottE, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottG : ¬ AffineConjugacy halvorsenNominal sprottGNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottG halvorsen_quad_eq_zero
    (w := ![0, 1, 0]) (by intro h; have := congrFun h 1; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottG, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottH : ¬ AffineConjugacy halvorsenNominal sprottHNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottH halvorsen_quad_eq_zero
    (w := ![1, 0, 0]) (by intro h; have := congrFun h 0; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottH, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottJ : ¬ AffineConjugacy halvorsenNominal sprottJ :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottJ halvorsen_quad_eq_zero
    (w := ![1, 0, 0]) (by intro h; have := congrFun h 0; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottJ, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_sprottN : ¬ AffineConjugacy halvorsenNominal sprottN :=
  fun h => not_conj_halvorsen_sprottJ ((affineConjugacy_equivalence 3).trans h
    ((affineConjugacy_equivalence 3).symm sprottJ_affineConjugate_sprottN))
theorem not_conj_halvorsen_sprottK : ¬ AffineConjugacy halvorsenNominal sprottKNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqSprottK halvorsen_quad_eq_zero
    (w := ![0, 0, 1]) (by intro h; have := congrFun h 2; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottK, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_shimizu : ¬ AffineConjugacy halvorsenNominal shimizuNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqShimizu halvorsen_quad_eq_zero
    (w := ![0, 1, 0]) (by intro h; have := congrFun h 1; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqShimizu, mkBilinQuad3, Fin.sum_univ_three])
theorem not_conj_halvorsen_rucklidge : ¬ AffineConjugacy halvorsenNominal rucklidgeNominal :=
  not_conj_of_quad_trivial_zero_vs_nontrivial bqHalvorsen bqRucklidge halvorsen_quad_eq_zero
    (w := ![1, 0, 0]) (by intro h; have := congrFun h 0; norm_num at this)
    (by funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqRucklidge, mkBilinQuad3, Fin.sum_univ_three])

/-- **Quadratic image-span rank of `dadras` is `3`**, separating `dadras` (`test`) from
every rank-≤-2 system across `train` and `val`. -/
private theorem dadras_quad_span_finrank :
    Module.finrank ℝ (Submodule.span ℝ (Set.range bqDadras.quadPart)) = 3 := by
  refine finrank_span_range_eq_three_of_basis ?_ ?_ ?_
  · refine ⟨![0, 1, 10 / 27], ?_⟩
    funext i; fin_cases i <;>
      norm_num [BilinQuadDecomp.quadPart, bqDadras, mkBilinQuad3, Fin.sum_univ_three]
  · refine ⟨![1, 0, -1], ?_⟩
    funext i; fin_cases i <;>
      norm_num [BilinQuadDecomp.quadPart, bqDadras, mkBilinQuad3, Fin.sum_univ_three]
  · refine ⟨![1, 1 / 2, 0], ?_⟩
    funext i; fin_cases i <;>
      norm_num [BilinQuadDecomp.quadPart, bqDadras, mkBilinQuad3, Fin.sum_univ_three]

theorem not_conj_lorenz_dadras : ¬ AffineConjugacy lorenzNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqLorenz bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqLorenz.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 0 fun v => by
      simp [BilinQuadDecomp.quadPart, bqLorenz, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_genesio_dadras : ¬ AffineConjugacy genesioNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqGenesio bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqGenesio.quadPart)) ≤ 1 :=
    finrank_span_range_le_one_of_coord 2 fun v i hi => by
      fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqGenesio, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_rossler_dadras : ¬ AffineConjugacy rosslerNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqRossler bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqRossler.quadPart)) ≤ 1 :=
    finrank_span_range_le_one_of_coord 2 fun v i hi => by
      fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqRossler, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

/-- Non-constant trace Jacobian certificate for Val `rossler` (`tr = x - 5.5`). -/
private theorem hasJac_rossler : HasJacobian rosslerNominal rosslerJ := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · have h := (hfd_coord 1 x).neg.sub (hfd_coord 2 x)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [rosslerNominal])
    ext v; simp [rosslerJ, coordP]; ring
  · have h := (hfd_coord 0 x).add ((hfd_coord 1 x).const_mul (1 / 5))
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [rosslerNominal])
    ext v; simp [rosslerJ, coordP]
  · have h := ((hasFDerivAt_const (1 / 5 : ℝ) x).add (hfd_mul_coords 0 2 x)).sub
      ((hfd_coord 2 x).const_mul (57 / 10))
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [rosslerNominal])
    ext v; simp [rosslerJ, coordP]; ring

private theorem rossler_trace_ne : Matrix.trace (rosslerJ 0) ≠ Matrix.trace (rosslerJ ![1, 0, 0]) := by
  norm_num [rosslerJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]

/-- Helper: any 3D vector field with constant Jacobian trace is non-conjugate to `rossler`. -/
private theorem not_conj_rossler_of_const_trace {F : VecField 3}
    {JF : (Fin 3 → ℝ) → Matrix (Fin 3) (Fin 3) ℝ} (hJF : HasJacobian F JF)
    {t : ℝ} (hF : ∀ x, Matrix.trace (JF x) = t) : ¬ AffineConjugacy F rosslerNominal :=
  not_conj_of_const_trace_vs_nonconst hJF hasJac_rossler hF rossler_trace_ne

private theorem hasJac_lorenz : HasJacobian lorenzNominal lorenzJ := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · have h := ((hfd_coord 0 x).const_mul (-10)).add ((hfd_coord 1 x).const_mul 10)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [lorenzNominal])
    ext v; simp [lorenzJ, coordP]
  · have h := (((hfd_coord 0 x).const_mul 28).sub (hfd_mul_coords 0 2 x)).sub (hfd_coord 1 x)
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [lorenzNominal])
    ext v; simp [lorenzJ, coordP]; ring
  · have h := (hfd_mul_coords 0 1 x).sub ((hfd_coord 2 x).const_mul (8 / 3))
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by
      simp [lorenzNominal])
    ext v; simp [lorenzJ, coordP]; ring

private theorem genesio_quad_rank_le_one :
    Module.finrank ℝ (Submodule.span ℝ (Set.range bqGenesio.quadPart)) ≤ 1 :=
  finrank_span_range_le_one_of_coord 2 fun v i hi => by
    fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqGenesio, mkBilinQuad3, Fin.sum_univ_three]

private theorem rossler_quad_rank_le_one :
    Module.finrank ℝ (Submodule.span ℝ (Set.range bqRossler.quadPart)) ≤ 1 :=
  finrank_span_range_le_one_of_coord 2 fun v i hi => by
    fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqRossler, mkBilinQuad3, Fin.sum_univ_three]

-- Remaining Train × Val `rossler` pairs (12/14; `sprott_k` proved below, `lorenz` right here)
theorem not_conj_lorenz_rossler : ¬ AffineConjugacy lorenzNominal rosslerNominal :=
  not_conj_rossler_of_const_trace hasJac_lorenz (t := -(41 / 3)) fun x => by
    simp [lorenzJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num

private theorem not_conj_const_trace_of_bilinQuad_rossler {F : VecField 3}
    (qF : BilinQuadDecomp F) {t : ℝ}
    (htr : ∀ x, Matrix.trace (fun i j => qF.F1 (Pi.single j 1) i +
      (qF.B x (Pi.single j 1) + qF.B (Pi.single j 1) x) i) = t) :
    ¬ AffineConjugacy F rosslerNominal := by
  let JF : (Fin 3 → ℝ) → Matrix (Fin 3) (Fin 3) ℝ := fun x i j =>
    qF.F1 (Pi.single j 1) i + (qF.B x (Pi.single j 1) + qF.B (Pi.single j 1) x) i
  refine not_conj_rossler_of_const_trace (JF := JF) ?_ htr
  intro x
  have hbasis : ∀ v : Fin 3 → ℝ,
      v = ∑ j : Fin 3, v j • (Pi.single j (1 : ℝ) : Fin 3 → ℝ) := fun v => by
    funext c; fin_cases c <;> simp [Fin.sum_univ_three]
  have hpi : HasFDerivAt F
      (ContinuousLinearMap.pi fun i =>
        ∑ j : Fin 3, (JF x i j) • coordP j) x := by
    rw [hasFDerivAt_pi]
    intro i
    have hcoord_eq : (fun y : Fin 3 → ℝ => F y i) = fun y =>
        qF.F0 i
          + ∑ j : Fin 3, qF.F1 (Pi.single j 1) i * y j
          + ∑ j : Fin 3, ∑ k : Fin 3, qF.B (Pi.single j 1) (Pi.single k 1) i * (y j * y k) := by
      funext y
      have hdecomp := congrFun (qF.eq_decomp y) i
      rw [hdecomp]
      simp only [Pi.add_apply]
      have h1 : qF.F1 y i = ∑ j : Fin 3, qF.F1 (Pi.single j 1) i * y j := by
        conv_lhs => rw [hbasis y]
        simp [map_smul, Fin.sum_univ_three, mul_comm]
      have h2 : qF.B y y i =
          ∑ j : Fin 3, ∑ k : Fin 3, qF.B (Pi.single j 1) (Pi.single k 1) i * (y j * y k) := by
        conv_lhs => rw [hbasis y]
        simp [map_smul, Fin.sum_univ_three, mul_left_comm, mul_comm, mul_assoc]
      rw [h1, h2]
    rw [hcoord_eq]
    have hfd0 : HasFDerivAt (fun _ : Fin 3 → ℝ => qF.F0 i) (0 : (Fin 3 → ℝ) →L[ℝ] ℝ) x :=
      hasFDerivAt_const _ x
    have hfd1 : HasFDerivAt (fun y : Fin 3 → ℝ => ∑ j : Fin 3, qF.F1 (Pi.single j 1) i * y j)
        (∑ j : Fin 3, qF.F1 (Pi.single j 1) i • coordP j) x := by
      refine HasFDerivAt.fun_sum fun j _ => ?_
      exact (hfd_coord j x).const_mul _
    have hfd2 : HasFDerivAt
        (fun y : Fin 3 → ℝ =>
          ∑ j : Fin 3, ∑ k : Fin 3, qF.B (Pi.single j 1) (Pi.single k 1) i * (y j * y k))
        (∑ j : Fin 3, ∑ k : Fin 3,
          qF.B (Pi.single j 1) (Pi.single k 1) i • (x k • coordP j + x j • coordP k)) x := by
      refine HasFDerivAt.fun_sum fun j _ => HasFDerivAt.fun_sum fun k _ => ?_
      exact (hfd_mul_coords j k x).const_mul _
    refine ((hfd0.add hfd1).add hfd2).congr_fderiv ?_
    ext v
    have hBx : ∀ k : Fin 3, qF.B x (Pi.single k 1) i =
        ∑ j : Fin 3, qF.B (Pi.single j 1) (Pi.single k 1) i * x j := fun k => by
      conv_lhs => rw [hbasis x]
      simp [map_smul, Fin.sum_univ_three, mul_comm]
    have hBx' : ∀ j : Fin 3, qF.B (Pi.single j 1) x i =
        ∑ k : Fin 3, qF.B (Pi.single j 1) (Pi.single k 1) i * x k := fun j => by
      conv_lhs => rw [hbasis x]
      simp [map_smul, Fin.sum_univ_three, mul_comm]
    simp [JF, coordP, hBx, hBx', Fin.sum_univ_three]
    ring
  refine hpi.congr_fderiv ?_
  ext v i
  simp [coordP, matCLM, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

theorem not_conj_chen_rossler : ¬ AffineConjugacy chenNominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqChen (t := -10) fun x => by
    simp [bqChen, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
theorem not_conj_lu_rossler : ¬ AffineConjugacy luNominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqLu (t := -19) fun x => by
    simp [bqLu, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
theorem not_conj_sprottB_rossler : ¬ AffineConjugacy sprottBNominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqSprottB (t := -1) fun x => by
    simp [bqSprottB, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]
theorem not_conj_sprottC_rossler : ¬ AffineConjugacy sprottCNominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqSprottC (t := -1) fun x => by
    simp [bqSprottC, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]
theorem not_conj_sprottE_rossler : ¬ AffineConjugacy sprottENominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqSprottE (t := -1) fun x => by
    simp [bqSprottE, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]
theorem not_conj_sprottG_rossler : ¬ AffineConjugacy sprottGNominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqSprottG (t := -(3 / 5)) fun x => by
    simp [bqSprottG, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
theorem not_conj_sprottH_rossler : ¬ AffineConjugacy sprottHNominal rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqSprottH (t := -(1 / 2)) fun x => by
    simp [bqSprottH, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
theorem not_conj_sprottJ_rossler : ¬ AffineConjugacy sprottJ rosslerNominal :=
  not_conj_const_trace_of_bilinQuad_rossler bqSprottJ (t := -2) fun x => by
    simp [bqSprottJ, mkBilinQuad3, Matrix.trace, Matrix.diag, Fin.sum_univ_three]
theorem not_conj_sprottN_rossler : ¬ AffineConjugacy sprottN rosslerNominal :=
  fun h => not_conj_sprottJ_rossler ((affineConjugacy_equivalence 3).trans sprottJ_affineConjugate_sprottN h)
theorem not_conj_shimizu_rossler : ¬ AffineConjugacy shimizuNominal rosslerNominal :=
  not_conj_rossler_of_const_trace hasJac_shimizuNominal (t := -(6 / 5)) fun x => by
    simp [shimizuNominalJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
theorem not_conj_rucklidge_rossler : ¬ AffineConjugacy rucklidgeNominal rosslerNominal :=
  not_conj_rossler_of_const_trace hasJac_rucklidgeNominal (t := -3) fun x => by
    simp [rucklidgeNominalJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
theorem not_conj_sprottA_rossler : ¬ AffineConjugacy sprottANominal rosslerNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottA bqRossler ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottA.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![0, 1, 1]) (v := ![0, 1, 0]) ?_
    intro a b hab
    have h1 := congrFun hab 1; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqSprottA, mkBilinQuad3, Fin.sum_univ_three] at h1 h2
    exact ⟨by linarith, by linarith⟩
  have hle := rossler_quad_rank_le_one; omega

-- All 14 Train × Val `genesio` pairs (rank 2 vs 1, zero-cone closure, equilibrium count, det scaling)
theorem not_conj_lorenz_genesio : ¬ AffineConjugacy lorenzNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqLorenz bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqLorenz.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![1, 0, 1]) (v := ![1, 1, 0]) ?_
    intro a b hab
    have h1 := congrFun hab 1; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqLorenz, mkBilinQuad3, Fin.sum_univ_three] at h1 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_chen_genesio : ¬ AffineConjugacy chenNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqChen bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqChen.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![1, 0, 1]) (v := ![1, 1, 0]) ?_
    intro a b hab
    have h1 := congrFun hab 1; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqChen, mkBilinQuad3, Fin.sum_univ_three] at h1 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_lu_genesio : ¬ AffineConjugacy luNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqLu bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqLu.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![1, 0, 1]) (v := ![1, 1, 0]) ?_
    intro a b hab
    have h1 := congrFun hab 1; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqLu, mkBilinQuad3, Fin.sum_univ_three] at h1 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_sprottA_genesio : ¬ AffineConjugacy sprottANominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottA bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottA.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![0, 1, 1]) (v := ![0, 1, 0]) ?_
    intro a b hab
    have h1 := congrFun hab 1; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqSprottA, mkBilinQuad3, Fin.sum_univ_three] at h1 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_sprottB_genesio : ¬ AffineConjugacy sprottBNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottB bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottB.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![0, 1, 1]) (v := ![1, 1, 0]) ?_
    intro a b hab
    have h0 := congrFun hab 0; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqSprottB, mkBilinQuad3, Fin.sum_univ_three] at h0 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_sprottC_genesio : ¬ AffineConjugacy sprottCNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottC bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottC.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![0, 1, 1]) (v := ![1, 0, 0]) ?_
    intro a b hab
    have h0 := congrFun hab 0; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqSprottC, mkBilinQuad3, Fin.sum_univ_three] at h0 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_sprottE_genesio : ¬ AffineConjugacy sprottENominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottE bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottE.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![0, 1, 1]) (v := ![1, 0, 0]) ?_
    intro a b hab
    have h0 := congrFun hab 0; have h1 := congrFun hab 1
    norm_num [BilinQuadDecomp.quadPart, bqSprottE, mkBilinQuad3, Fin.sum_univ_three] at h0 h1
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_shimizu_genesio : ¬ AffineConjugacy shimizuNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqShimizu bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqShimizu.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![1, 0, 1]) (v := ![1, 0, 0]) ?_
    intro a b hab
    have h1 := congrFun hab 1; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqShimizu, mkBilinQuad3, Fin.sum_univ_three] at h1 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega
theorem not_conj_rucklidge_genesio : ¬ AffineConjugacy rucklidgeNominal genesioNominal := by
  refine not_conj_of_quad_span_finrank_ne bqRucklidge bqGenesio ?_
  have hge : 2 ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range bqRucklidge.quadPart)) := by
    refine finrank_span_range_ge_two (u := ![0, 1, 1]) (v := ![0, 1, 0]) ?_
    intro a b hab
    have h0 := congrFun hab 0; have h2 := congrFun hab 2
    norm_num [BilinQuadDecomp.quadPart, bqRucklidge, mkBilinQuad3, Fin.sum_univ_three] at h0 h2
    exact ⟨by linarith, by linarith⟩
  have hle := genesio_quad_rank_le_one; omega

theorem not_conj_genesio_sprottG : ¬ AffineConjugacy genesioNominal sprottGNominal := by
  refine not_conj_of_quad_zero_closed_vs_not bqGenesio bqSprottG ?_
    (w₁ := ![1, 0, 0]) (w₂ := ![0, 0, 1]) ?_ ?_ ?_
  · intro u v hu hv
    have hu2 := congrFun hu 2
    have hv2 := congrFun hv 2
    simp [BilinQuadDecomp.quadPart, bqGenesio, mkBilinQuad3, Fin.sum_univ_three] at hu2 hv2
    have hu0 : u 0 = 0 := by nlinarith
    have hv0 : v 0 = 0 := by nlinarith
    funext i; fin_cases i <;>
      simp [BilinQuadDecomp.quadPart, bqGenesio, mkBilinQuad3, Fin.sum_univ_three, hu0, hv0]
  · funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottG, mkBilinQuad3, Fin.sum_univ_three]
  · funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottG, mkBilinQuad3, Fin.sum_univ_three]
  · intro h; have := congrFun h 1
    norm_num [BilinQuadDecomp.quadPart, bqSprottG, mkBilinQuad3, Fin.sum_univ_three] at this

theorem not_conj_genesio_sprottJ : ¬ AffineConjugacy genesioNominal sprottJ := by
  rintro ⟨h⟩
  have huniq : ∀ y : Fin 3 → ℝ, sprottJ y = 0 → y = 0 := by
    intro y hy
    have h0 := congrFun hy 0; have h1 := congrFun hy 1; have h2 := congrFun hy 2
    simp [sprottJ] at h0 h1 h2
    have hy2 : y 2 = 0 := h0
    have hy1 : y 1 = 0 := by linarith
    have hy0 : y 0 = 0 := by nlinarith
    funext i; fin_cases i <;> simp [hy0, hy1, hy2]
  have hg0 : genesioNominal 0 = 0 := by funext i; fin_cases i <;> norm_num [genesioNominal]
  have hg1 : genesioNominal ![1, 0, 0] = 0 := by funext i; fin_cases i <;> norm_num [genesioNominal]
  have heq := (h.eqEquiv ⟨0, hg0⟩).2
  have heq' := (h.eqEquiv ⟨![1, 0, 0], hg1⟩).2
  have h01 : h.eqEquiv ⟨0, hg0⟩ = h.eqEquiv ⟨![1, 0, 0], hg1⟩ :=
    Subtype.ext ((huniq _ heq).trans (huniq _ heq').symm)
  have hbad := congrFun (congrArg Subtype.val (h.eqEquiv.injective h01)) 0
  norm_num at hbad

theorem not_conj_genesio_sprottN : ¬ AffineConjugacy genesioNominal sprottN :=
  fun h => not_conj_genesio_sprottJ ((affineConjugacy_equivalence 3).trans h
    ((affineConjugacy_equivalence 3).symm sprottJ_affineConjugate_sprottN))

private theorem hasJac_genesio : HasJacobian genesioNominal genesioJ := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · refine (hfd_coord 1 x).congr_fderiv (by ext v; simp [genesioJ, coordP])
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [genesioNominal])
  · refine (hfd_coord 2 x).congr_fderiv (by ext v; simp [genesioJ, coordP])
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [genesioNominal])
  · have h := ((((hfd_coord 0 x).neg).sub ((hfd_coord 1 x).const_mul (11 / 10))).sub
      ((hfd_coord 2 x).const_mul (11 / 25))).add (hfd_mul_coords 0 0 x)
    refine (h.congr_fderiv (by ext v; simp [genesioJ, coordP]; ring))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [genesioNominal])

private theorem hasJac_sprottH : HasJacobian sprottHNominal sprottHJ := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · have h := (hfd_coord 1 x).neg.add (hfd_mul_coords 2 2 x)
    refine (h.congr_fderiv (by ext v; simp [sprottHJ, coordP]; ring))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [sprottHNominal])
  · have h := (hfd_coord 0 x).add ((hfd_coord 1 x).const_mul (1 / 2))
    refine (h.congr_fderiv (by ext v; simp [sprottHJ, coordP]))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [sprottHNominal])
  · have h := (hfd_coord 0 x).sub (hfd_coord 2 x)
    refine (h.congr_fderiv (by ext v; simp [sprottHJ, coordP]; ring))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [sprottHNominal])

/-- **Val `genesio` ≇ Train `sprott_h`:** constant traces `-0.44` vs `-0.5` force `c = 22/25`,
while the unique negative-determinant equilibria have `det = -1` on both sides (`(25/22)³ ≠ 1`). -/
theorem not_conj_genesio_sprottH : ¬ AffineConjugacy genesioNominal sprottHNominal := by
  rintro ⟨h⟩
  have htr_eq := h.trace_conj hasJac_genesio hasJac_sprottH 0
  have htrG : Matrix.trace (genesioJ 0) = -(11 / 25) := by
    simp [genesioJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]
  have htrH : Matrix.trace (sprottHJ (h.A *ᵥ 0 + h.b)) = -(1 / 2) := by
    simp [sprottHJ, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; norm_num
  rw [htrG, htrH] at htr_eq
  have hc : h.c = 22 / 25 := by
    have hc0 : h.c ≠ 0 := ne_of_gt h.c_pos
    field_simp [hc0] at htr_eq
    linarith
  have hg0 : genesioNominal 0 = 0 := by funext i; fin_cases i <;> norm_num [genesioNominal]
  have hh_eq : sprottHNominal (h.A *ᵥ 0 + h.b) = 0 := (h.apply_eq_zero_iff 0).mpr hg0
  have hdetG0 : Matrix.det (genesioJ 0) = -1 := by norm_num [genesioJ, Matrix.det_fin_three]
  have hdet_eq := h.det_conj hasJac_genesio hasJac_sprottH 0
  rw [hdetG0, hc] at hdet_eq
  -- Classify equilibria of sprott_h: (0, 0, 0) with det = -1, or (-2, 4, -2) with det = +1.
  set y := h.A *ᵥ 0 + h.b
  have hy0 : -y 1 + y 2 * y 2 = 0 := by simpa [sprottHNominal] using congrFun hh_eq 0
  have hy1 : y 0 + (1 / 2) * y 1 = 0 := by simpa [sprottHNominal] using congrFun hh_eq 1
  have hy2 : y 0 - y 2 = 0 := by simpa [sprottHNominal] using congrFun hh_eq 2
  have hz_fac : y 2 * (y 2 + 2) = 0 := by linarith
  rcases mul_eq_zero.mp hz_fac with hz0 | hz2
  · have hdetH : Matrix.det (sprottHJ y) = -1 := by
      simp [sprottHJ, Matrix.det_fin_three, hz0]
    rw [hdetH] at hdet_eq
    norm_num at hdet_eq
  · have hzv : y 2 = -2 := by linarith
    have hdetH : Matrix.det (sprottHJ y) = 1 := by
      simp [sprottHJ, Matrix.det_fin_three, hzv]; norm_num
    rw [hdetH] at hdet_eq
    norm_num at hdet_eq

private theorem hasJac_sprottK : HasJacobian sprottKNominal sprottKJac := by
  refine hasJacobian_three ?_ ?_ ?_ <;> intro x
  · have h := (hfd_mul_coords 0 1 x).sub (hfd_coord 2 x)
    refine (h.congr_fderiv (by ext v; simp [sprottKJac, coordP]; ring))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [sprottKNominal])
  · have h := (hfd_coord 0 x).sub (hfd_coord 1 x)
    refine (h.congr_fderiv (by ext v; simp [sprottKJac, coordP]; ring))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [sprottKNominal])
  · have h := (hfd_coord 0 x).add ((hfd_coord 2 x).const_mul (3 / 10))
    refine (h.congr_fderiv (by ext v; simp [sprottKJac, coordP]))
      |>.congr_of_eventuallyEq (Filter.Eventually.of_forall fun v => by simp [sprottKNominal])

/-- **Val `rossler` ≇ Train `sprott_k`:** `rossler` admits an equilibrium with strictly positive
divergence while every equilibrium of `sprott_k` has strictly negative divergence (`c > 0`). -/
theorem not_conj_rossler_sprottK : ¬ AffineConjugacy rosslerNominal sprottKNominal := by
  rintro ⟨h⟩
  let s := Real.sqrt ((57 / 2 : ℝ) ^ 2 - 4)
  have hs_nonneg : 0 ≤ (57 / 2 : ℝ) ^ 2 - 4 := by norm_num
  have hs_sq : s ^ 2 = (57 / 2 : ℝ) ^ 2 - 4 := Real.sq_sqrt hs_nonneg
  have hs_gt : (28 : ℝ) < s := by
    have hs_nn : 0 ≤ s := Real.sqrt_nonneg _
    have : (28 : ℝ) ^ 2 < s ^ 2 := by rw [hs_sq]; norm_num
    nlinarith
  let y₀ : ℝ := (-(57 / 2 : ℝ) - s) / 2
  let x₀ : Fin 3 → ℝ := ![-(1 / 5) * y₀, y₀, -y₀]
  have hx₀_eq : rosslerNominal x₀ = 0 := by
    funext i
    fin_cases i
    · simp [rosslerNominal, x₀]
    · simp [rosslerNominal, x₀]
    · simp [rosslerNominal, x₀]
      have hquad : y₀ ^ 2 + (57 / 2) * y₀ + 1 = 0 := by
        dsimp only [y₀]; nlinarith [hs_sq]
      linarith
  have htr_pos : 0 < Matrix.trace (rosslerJ x₀) := by
    simp [rosslerJ, x₀, Matrix.trace, Matrix.diag, Fin.sum_univ_three]
    dsimp only [y₀]
    linarith
  have hk_eq : sprottKNominal (h.A *ᵥ x₀ + h.b) = 0 := (h.apply_eq_zero_iff x₀).mpr hx₀_eq
  have htr_conj := h.trace_conj hasJac_rossler hasJac_sprottK x₀
  have htr_k_pos : 0 < Matrix.trace (sprottKJac (h.A *ᵥ x₀ + h.b)) := by
    rw [htr_conj]
    exact mul_pos (inv_pos.mpr h.c_pos) htr_pos
  set y := h.A *ᵥ x₀ + h.b
  have hy0 : y 0 * y 1 - y 2 = 0 := by simpa [sprottKNominal] using congrFun hk_eq 0
  have hy1 : y 0 - y 1 = 0 := by simpa [sprottKNominal] using congrFun hk_eq 1
  have hy2 : y 0 + (3 / 10) * y 2 = 0 := by simpa [sprottKNominal] using congrFun hk_eq 2
  have hfac : y 1 * (1 + (3 / 10) * y 1) = 0 := by
    have h01 : y 0 = y 1 := by linarith
    have hz : y 2 = y 1 * y 1 := by rw [h01] at hy0; linarith
    rw [h01, hz] at hy2
    linarith
  have htr_k : Matrix.trace (sprottKJac y) = y 1 - 7 / 10 := by
    simp [sprottKJac, Matrix.trace, Matrix.diag, Fin.sum_univ_three]; ring
  rw [htr_k] at htr_k_pos
  rcases mul_eq_zero.mp hfac with hy1_0 | hy1_n
  · linarith
  · linarith

theorem not_conj_dadras_aizawa : ¬ AffineConjugacy dadrasNominal aizawaNominal :=
  not_conj_of_bilinQuad_vs_nondeg2 bqDadras aizawa_third_diff_ne_zero

theorem not_conj_genesio_sprottK : ¬ AffineConjugacy genesioNominal sprottKNominal := by
  refine not_conj_of_quad_zero_closed_vs_not bqGenesio bqSprottK ?_
    (w₁ := ![1, 0, 0]) (w₂ := ![0, 1, 0]) ?_ ?_ ?_
  · intro u v hu hv
    have hu2 := congrFun hu 2; have hv2 := congrFun hv 2
    simp [BilinQuadDecomp.quadPart, bqGenesio, mkBilinQuad3, Fin.sum_univ_three] at hu2 hv2
    have hu0 : u 0 = 0 := by nlinarith
    have hv0 : v 0 = 0 := by nlinarith
    funext i; fin_cases i <;>
      simp [BilinQuadDecomp.quadPart, bqGenesio, mkBilinQuad3, Fin.sum_univ_three, hu0, hv0]
  · funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottK, mkBilinQuad3, Fin.sum_univ_three]
  · funext i; fin_cases i <;> simp [BilinQuadDecomp.quadPart, bqSprottK, mkBilinQuad3, Fin.sum_univ_three]
  · intro h; have := congrFun h 0
    norm_num [BilinQuadDecomp.quadPart, bqSprottK, mkBilinQuad3, Fin.sum_univ_three] at this

theorem not_conj_chen_dadras : ¬ AffineConjugacy chenNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqChen bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqChen.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 0 fun v => by
      simp [BilinQuadDecomp.quadPart, bqChen, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_lu_dadras : ¬ AffineConjugacy luNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqLu bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqLu.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 0 fun v => by
      simp [BilinQuadDecomp.quadPart, bqLu, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_shimizu_dadras : ¬ AffineConjugacy shimizuNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqShimizu bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqShimizu.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 0 fun v => by
      simp [BilinQuadDecomp.quadPart, bqShimizu, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_rucklidge_dadras : ¬ AffineConjugacy rucklidgeNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqRucklidge bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqRucklidge.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 1 fun v => by
      simp [BilinQuadDecomp.quadPart, bqRucklidge, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottA_dadras : ¬ AffineConjugacy sprottANominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottA bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottA.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 0 fun v => by
      simp [BilinQuadDecomp.quadPart, bqSprottA, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottB_dadras : ¬ AffineConjugacy sprottBNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottB bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottB.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 1 fun v => by
      simp [BilinQuadDecomp.quadPart, bqSprottB, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottC_dadras : ¬ AffineConjugacy sprottCNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottC bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottC.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 1 fun v => by
      simp [BilinQuadDecomp.quadPart, bqSprottC, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottE_dadras : ¬ AffineConjugacy sprottENominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottE bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottE.quadPart)) ≤ 2 :=
    finrank_span_range_le_two_of_zero_coord 2 fun v => by
      simp [BilinQuadDecomp.quadPart, bqSprottE, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottG_dadras : ¬ AffineConjugacy sprottGNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottG bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottG.quadPart)) ≤ 1 :=
    finrank_span_range_le_one_of_coord 1 fun v i hi => by
      fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqSprottG, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottH_dadras : ¬ AffineConjugacy sprottHNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottH bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottH.quadPart)) ≤ 1 :=
    finrank_span_range_le_one_of_coord 0 fun v i hi => by
      fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqSprottH, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottJ_dadras : ¬ AffineConjugacy sprottJ dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottJ bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottJ.quadPart)) ≤ 1 :=
    finrank_span_range_le_one_of_coord 2 fun v i hi => by
      fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqSprottJ, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

theorem not_conj_sprottN_dadras : ¬ AffineConjugacy sprottN dadrasNominal :=
  fun h => not_conj_sprottJ_dadras ((affineConjugacy_equivalence 3).trans sprottJ_affineConjugate_sprottN h)

theorem not_conj_sprottK_dadras : ¬ AffineConjugacy sprottKNominal dadrasNominal := by
  refine not_conj_of_quad_span_finrank_ne bqSprottK bqDadras ?_
  have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range bqSprottK.quadPart)) ≤ 1 :=
    finrank_span_range_le_one_of_coord 0 fun v i hi => by
      fin_cases i <;> simp_all [BilinQuadDecomp.quadPart, bqSprottK, mkBilinQuad3, Fin.sum_univ_three]
  rw [dadras_quad_span_finrank]; omega

/-! ## Skew-Product Fixed-Run RK4 Driver Independence (`ode_bank.py::_simulate_sparse_monomial_batch`, `_simulate_group_with_retries`) -/

/-- Extract the `m`-dimensional driver coordinates from a coupled `(m + k)`-dimensional state. -/
def driverPart {m k : ℕ} (z : Fin (m + k) → ℝ) : Fin m → ℝ :=
  fun i => z (Fin.castAdd k i)

/-- Extract the `k`-dimensional response coordinates from a coupled `(m + k)`-dimensional state. -/
def responsePart {m k : ℕ} (z : Fin (m + k) → ℝ) : Fin k → ℝ :=
  fun j => z (Fin.natAdd m j)

/-- Skew-product vector field `dx/dt = f(x)`, `dy/dt = g(y) + ε h(x)`. -/
def skewField {m k : ℕ}
    (f : VecField m) (g : VecField k) (h : (Fin m → ℝ) → (Fin k → ℝ)) (ε : ℝ) :
    VecField (m + k) :=
  fun z =>
    Fin.addCases
      (fun i => f (driverPart z) i)
      (fun j => g (responsePart z) j + ε * h (driverPart z) j)

theorem driverPart_skewField {m k : ℕ}
    (f : VecField m) (g : VecField k) (h : (Fin m → ℝ) → (Fin k → ℝ)) (ε : ℝ)
    (z : Fin (m + k) → ℝ) :
    driverPart (skewField f g h ε z) = f (driverPart z) := by
  funext i
  simp [driverPart, skewField]

theorem driverPart_add {m k : ℕ} (z₁ z₂ : Fin (m + k) → ℝ) :
    driverPart (z₁ + z₂) = driverPart z₁ + driverPart z₂ := rfl

theorem driverPart_smul {m k : ℕ} (r : ℝ) (z : Fin (m + k) → ℝ) :
    driverPart (r • z) = r • driverPart z := rfl

/-- Single-step RK4 projection onto the driver equals RK4 on the standalone driver field `f`. -/
theorem driverPart_rk4Step_skew {m k : ℕ}
    (f : VecField m) (g : VecField k) (h : (Fin m → ℝ) → (Fin k → ℝ)) (ε dt : ℝ)
    (z : Fin (m + k) → ℝ) :
    driverPart (rk4Step (skewField f g h ε) dt z) = rk4Step f dt (driverPart z) := by
  simp only [rk4Step, driverPart_add, driverPart_smul, driverPart_skewField]

/-- Multi-step RK4 projection onto the driver equals `rk4Iter f dt n (driverPart z)`. -/
theorem driverPart_rk4Iter_skew {m k : ℕ}
    (f : VecField m) (g : VecField k) (h : (Fin m → ℝ) → (Fin k → ℝ)) (ε dt : ℝ)
    (n : ℕ) (z : Fin (m + k) → ℝ) :
    driverPart (rk4Iter (skewField f g h ε) dt n z) = rk4Iter f dt n (driverPart z) := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [rk4Iter, driverPart_rk4Step_skew, ih]

/-- **Fixed-Run Skew-Product Driver Independence:** for fixed `(f, x₀, dt, n)` and any two
choices of response dynamics `(g₁, g₂)`, coupling maps `(h₁, h₂)`, coupling strengths `(ε₁, ε₂)`,
and response initial states `(y₁, y₂)`, the driver trajectory after `n` RK4 steps is strictly
identical.
Caveats in `ode_bank.py`: pairing sets `dt = min(...)` and `substeps = max(...)`,
enabling skew consumes a `jitter_rsp` draw before driver initial state, and
joint rejection retries couple acceptance and halve coupling via `0.5 ** min(attempt, 6)`
(freezing at `0.5^6` after attempt 6 inside `_simulate_group_with_retries`). -/
theorem skew_rk4_driver_independent {m k : ℕ}
    (f : VecField m)
    (g₁ g₂ : VecField k)
    (h₁ h₂ : (Fin m → ℝ) → (Fin k → ℝ))
    (ε₁ ε₂ dt : ℝ) (n : ℕ)
    (x₀ : Fin m → ℝ) (y₁ y₂ : Fin k → ℝ) :
    driverPart (rk4Iter (skewField f g₁ h₁ ε₁) dt n (Fin.append x₀ y₁)) =
      driverPart (rk4Iter (skewField f g₂ h₂ ε₂) dt n (Fin.append x₀ y₂)) := by
  rw [driverPart_rk4Iter_skew, driverPart_rk4Iter_skew]
  have hd1 : driverPart (Fin.append x₀ y₁) = x₀ := by
    funext i; simp [driverPart, Fin.append_left]
  have hd2 : driverPart (Fin.append x₀ y₂) = x₀ := by
    funext i; simp [driverPart, Fin.append_left]
  rw [hd1, hd2]

end Aiono.ODE
