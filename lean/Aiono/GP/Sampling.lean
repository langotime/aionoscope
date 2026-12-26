module

public import Aiono.GP.Circulant
public import Aiono.GP.JacobiAnger
public import Aiono.Stochastic.Variance
public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Parseval unit-variance `irfft` / Hermitian Gaussian sampling covariance proofs and
modified Bessel `I_k(z)` bridge into `GP/JacobiAnger.lean` mirroring:
- `aiono/processes/_tier1_common.py::sample_hermitian_unit_noise` & `parseval_unit_variance_irfft`
- `aiono/offline/gp_bank.py::_draw_from_circulant_eigvals` & `_jacobi_anger_weights`.

Notes:
- Algebraic covariance and unit-variance theorems use `Aiono.Stochastic.ExpectationModel`,
  holding over exact `ℝ` for every `m ≥ 1` (both even and odd) without measure-theory boilerplate.
- In `parseval_unit_variance_irfft`, Python clamps `denom` below at `1e-12`; unit variance
  holds strictly on the positive-energy regime `0 < denom` (`1e-12 ≤ denom` in Python).
- Modified Bessel `I_k(z)` generating identity and Jacobi–Anger harmonic Fourier series are
  proved directly via complex `(p, q) ∈ ℕ × ℕ` factorization of `exp((z/2) e^{iθ}) exp((z/2) e^{-iθ})`,
  and bridged straight into `Aiono.GP.periodic_product_Linf_error_bound`. Note: Python's
  `_jacobi_anger_weights` initializes Miller's backward recurrence at a finite horizon
  `f_{top+1} = 0, f_top = 1` and normalizes by a finite sum with cumulative stopping; that
  finite-horizon boundary condition and floating-point rounding are outside this infinite-series
  exact-`ℝ` proof. -/

open Finset
open scoped BigOperators

@[expose] public section

namespace Aiono.GP

/-! ## 1. Hermitian Unit-Variance Gaussian Bins & Exact `irfft` Covariance -/

/-- Number of non-redundant `rfft` frequency bins `m // 2 + 1`. -/
def numRfftFreqs (m : ℕ) : ℕ := m / 2 + 1

/-- Whether frequency index `k` is a purely real bin: DC (`k = 0`) or Nyquist (`m` even, `2 * k = m`). -/
def isRealRfftBin (m k : ℕ) : Bool :=
  decide (k = 0 ∨ (m % 2 = 0 ∧ 2 * k = m))

/-- Parseval multiplicity weight of `rfft` bin `k` (`1` for DC/Nyquist, `2` for interior bins). -/
def rfftBinWeight (m k : ℕ) : ℝ :=
  if isRealRfftBin m k then 1 else 2

/-- Scaling factor matching `inv_sqrt2` in `sample_hermitian_unit_noise` and `_draw_from_circulant_eigvals`. -/
theorem inv_sqrt2_sq : (1 / Real.sqrt 2 : ℝ) ^ 2 = 1 / 2 := by
  rw [div_pow, one_pow, Real.sq_sqrt (by norm_num)]

/-- Algebraic second-moment specification of zero-mean uncorrelated Hermitian unit-power bins
matching `sample_hermitian_unit_noise`: DC (and Nyquist when `m` is even) are real with
variance `1`; interior bins have uncorrelated `re, im` each with variance `1 / 2`.
(This structure captures second moments and zero cross-covariances only, not Gaussianity or
full statistical independence.) -/
structure HermitianUnitNoise {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : Aiono.Stochastic.ExpectationModel A) (m : ℕ) where
  re : Fin (numRfftFreqs m) → A
  im : Fin (numRfftFreqs m) → A
  E_re_zero : ∀ k, M.E (re k) = 0
  E_im_zero : ∀ k, M.E (im k) = 0
  im_real_bin_zero : ∀ k, isRealRfftBin m k.val = true → im k = 0
  var_re : ∀ k, M.var (re k) = if isRealRfftBin m k.val then 1 else 1 / 2
  var_im : ∀ k, M.var (im k) = if isRealRfftBin m k.val then 0 else 1 / 2
  cov_re_re : ∀ k l, k ≠ l → M.cov (re k) (re l) = 0
  cov_im_im : ∀ k l, k ≠ l → M.cov (im k) (im l) = 0
  cov_re_im : ∀ k l, M.cov (re k) (im l) = 0

/-- Construct `HermitianUnitNoise` directly from two i.i.d. unit-variance zero-mean Gaussian
arrays `(rawRe, rawIm)` via the exact scaling of `sample_hermitian_unit_noise` and
`_draw_from_circulant_eigvals`. -/
noncomputable def mkHermitianUnitNoise {A : Type*} [CommRing A] [Algebra ℝ A]
    (M : Aiono.Stochastic.ExpectationModel A) (m : ℕ)
    (rawRe rawIm : Fin (numRfftFreqs m) → A)
    (hEre : ∀ k, M.E (rawRe k) = 0)
    (hEim : ∀ k, M.E (rawIm k) = 0)
    (hVre : ∀ k, M.var (rawRe k) = 1)
    (hVim : ∀ k, M.var (rawIm k) = 1)
    (hCrr : ∀ k l, k ≠ l → M.cov (rawRe k) (rawRe l) = 0)
    (hCii : ∀ k l, k ≠ l → M.cov (rawIm k) (rawIm l) = 0)
    (hCri : ∀ k l, M.cov (rawRe k) (rawIm l) = 0) :
    HermitianUnitNoise M m where
  re k := if isRealRfftBin m k.val then rawRe k else (1 / Real.sqrt 2) • rawRe k
  im k := if isRealRfftBin m k.val then 0 else (1 / Real.sqrt 2) • rawIm k
  E_re_zero k := by
    split_ifs <;> simp [hEre k]
  E_im_zero k := by
    split_ifs <;> simp [hEim k]
  im_real_bin_zero k hk := by
    simp [hk]
  var_re k := by
    split_ifs
    · exact hVre k
    · rw [M.var_smul, inv_sqrt2_sq, hVre k, mul_one]
  var_im k := by
    split_ifs
    · simp [Aiono.Stochastic.ExpectationModel.var, Aiono.Stochastic.ExpectationModel.center]
    · rw [M.var_smul, inv_sqrt2_sq, hVim k, mul_one]
  cov_re_re k l hkl := by
    unfold Aiono.Stochastic.ExpectationModel.cov
    split_ifs
    · exact hCrr k l hkl
    · rw [M.center_smul, mul_smul_comm, map_smul, smul_eq_mul]
      change (1 / Real.sqrt 2) * M.cov (rawRe k) (rawRe l) = 0
      rw [hCrr k l hkl, mul_zero]
    · rw [M.center_smul, smul_mul_assoc, map_smul, smul_eq_mul]
      change (1 / Real.sqrt 2) * M.cov (rawRe k) (rawRe l) = 0
      rw [hCrr k l hkl, mul_zero]
    · rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
      change (1 / Real.sqrt 2 * (1 / Real.sqrt 2)) * M.cov (rawRe k) (rawRe l) = 0
      rw [hCrr k l hkl, mul_zero]
  cov_im_im k l hkl := by
    unfold Aiono.Stochastic.ExpectationModel.cov
    split_ifs
    · simp [Aiono.Stochastic.ExpectationModel.center]
    · simp [Aiono.Stochastic.ExpectationModel.center]
    · simp [Aiono.Stochastic.ExpectationModel.center]
    · rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
      change (1 / Real.sqrt 2 * (1 / Real.sqrt 2)) * M.cov (rawIm k) (rawIm l) = 0
      rw [hCii k l hkl, mul_zero]
  cov_re_im k l := by
    unfold Aiono.Stochastic.ExpectationModel.cov
    split_ifs
    · simp [Aiono.Stochastic.ExpectationModel.center]
    · rw [M.center_smul, mul_smul_comm, map_smul, smul_eq_mul]
      change (1 / Real.sqrt 2) * M.cov (rawRe k) (rawIm l) = 0
      rw [hCri k l, mul_zero]
    · simp [Aiono.Stochastic.ExpectationModel.center]
    · rw [M.center_smul, M.center_smul, smul_mul_smul_comm, map_smul, smul_eq_mul]
      change (1 / Real.sqrt 2 * (1 / Real.sqrt 2)) * M.cov (rawRe k) (rawIm l) = 0
      rw [hCri k l, mul_zero]

/-- Unit Parseval power per bin: `E[re_k^2 + im_k^2] = 1` for every `rfft` bin `k`
(DC, Nyquist when even, and interior bins). -/
theorem HermitianUnitNoise.bin_power_eq_one {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ}
    (Z : HermitianUnitNoise M m) (k : Fin (numRfftFreqs m)) :
    M.E (Z.re k ^ 2 + Z.im k ^ 2) = 1 := by
  have hre : M.E (Z.re k ^ 2) = M.var (Z.re k) := by
    simp [Aiono.Stochastic.ExpectationModel.var, Aiono.Stochastic.ExpectationModel.center,
      Z.E_re_zero k]
  have him : M.E (Z.im k ^ 2) = M.var (Z.im k) := by
    simp [Aiono.Stochastic.ExpectationModel.var, Aiono.Stochastic.ExpectationModel.center,
      Z.E_im_zero k]
  rw [map_add, hre, him, Z.var_re k, Z.var_im k]
  cases isRealRfftBin m k.val <;> norm_num

/-- Real-valued Hermitian extension of a half-spectrum `Z : Fin (numRfftFreqs m) → ℂ`
matching `torch.fft.irfft(Z, n=m, norm="ortho")` (assuming `Z_k.im = 0` on DC/Nyquist). -/
def hermitianExtend (m : ℕ) (Z : Fin (numRfftFreqs m) → ℂ) (k : Fin m) : ℂ :=
  if h : k.val < numRfftFreqs m then Z ⟨k.val, h⟩
  else star (Z ⟨m - k.val, by unfold numRfftFreqs at *; omega⟩)

/-- Helper: conjugate-symmetric real spectrum folded onto `Fin (numRfftFreqs m)`. -/
def symSpectrum (m : ℕ) (eig : Fin (numRfftFreqs m) → ℝ) (k : Fin m) : ℝ :=
  if h : k.val < numRfftFreqs m then eig ⟨k.val, h⟩
  else eig ⟨m - k.val, by unfold numRfftFreqs at *; omega⟩

theorem symSpectrum_conj_symm {m : ℕ} (hm : 0 < m)
    (eig : Fin (numRfftFreqs m) → ℝ) (k : Fin m) :
    symSpectrum m eig ⟨(m - k.val) % m, Nat.mod_lt _ hm⟩ = symSpectrum m eig k := by
  unfold symSpectrum numRfftFreqs
  by_cases hk0 : k.val = 0
  · simp [hk0]
  · have hmod : (m - k.val) % m = m - k.val := Nat.mod_eq_of_lt (by omega)
    simp only [hmod]
    by_cases h1 : k.val < m / 2 + 1
    · by_cases h2 : m - k.val < m / 2 + 1
      · have heq : m - k.val = k.val := by omega
        simp [h1, heq]
      · have hsub : m - (m - k.val) = k.val := by omega
        simp [h1, h2, hsub]
    · have h2 : m - k.val < m / 2 + 1 := by omega
      simp [h1, h2]

/-- Weighted half-spectrum sum equals full symmetric spectrum sum for **both even and odd** `m ≥ 1`. -/
theorem rfft_weighted_sum_eq_full {m : ℕ} (hm : 0 < m) (f : ℕ → ℝ)
    (hsym : ∀ k, k ≤ m → f (m - k) = f k) :
    ∑ k : Fin (numRfftFreqs m), rfftBinWeight m k.val * f k.val =
      ∑ k : Fin m, f k.val := by
  unfold rfftBinWeight isRealRfftBin numRfftFreqs
  by_cases heven : m % 2 = 0
  · set p := m / 2
    have hm_eq : m = 2 * p := by omega
    have hp : 0 < p := by omega
    have hsplit_lhs :
        ∑ k : Fin (p + 1), (if decide (k.val = 0 ∨ (m % 2 = 0 ∧ 2 * k.val = m)) then (1 : ℝ) else 2) * f k.val =
          f 0 + 2 * (∑ k ∈ Finset.Ico 1 p, f k) + f p := by
      rw [Fin.sum_univ_eq_sum_range (fun k =>
        (if decide (k = 0 ∨ (m % 2 = 0 ∧ 2 * k = m)) then (1 : ℝ) else 2) * f k)]
      rw [Finset.sum_range_succ]
      have hlast : (if decide (p = 0 ∨ (m % 2 = 0 ∧ 2 * p = m)) then (1 : ℝ) else 2) * f p = f p := by
        simp [hm_eq]
      rw [hlast]
      have hr : Finset.range p = insert 0 (Finset.Ico 1 p) := by
        ext x; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
      have h0not : 0 ∉ Finset.Ico 1 p := by simp
      rw [hr, Finset.sum_insert h0not]
      have hzero : (if decide (0 = 0 ∨ (m % 2 = 0 ∧ 2 * 0 = m)) then (1 : ℝ) else 2) * f 0 = f 0 := by
        simp
      have hint :
          ∑ x ∈ Finset.Ico 1 p,
              (if decide (x = 0 ∨ (m % 2 = 0 ∧ 2 * x = m)) then (1 : ℝ) else 2) * f x =
            2 * ∑ x ∈ Finset.Ico 1 p, f x := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x hx => ?_
        simp only [Finset.mem_Ico] at hx
        have hne : ¬ (x = 0 ∨ (m % 2 = 0 ∧ 2 * x = m)) := by omega
        simp [hne]
      rw [hzero, hint]
    rw [hsplit_lhs]
    have hfull_eq : ∑ k : Fin m, f k.val = ∑ k : Fin (2 * p), f k.val := by
      rw [Fin.sum_univ_eq_sum_range, Fin.sum_univ_eq_sum_range, hm_eq]
    rw [hfull_eq]
    exact even_rfft_weighted_sum hp f (fun k hk => by simpa [hm_eq] using hsym k (by omega))
  · set p := m / 2
    have hm_eq : m = 2 * p + 1 := by omega
    rw [Fin.sum_univ_eq_sum_range (fun k =>
          (if decide (k = 0 ∨ (m % 2 = 0 ∧ 2 * k = m)) then (1 : ℝ) else 2) * f k),
        Fin.sum_univ_eq_sum_range f]
    have hsplit_lhs :
        ∑ k ∈ Finset.range (p + 1),
            (if decide (k = 0 ∨ (m % 2 = 0 ∧ 2 * k = m)) then (1 : ℝ) else 2) * f k =
          f 0 + 2 * ∑ k ∈ Finset.Ico 1 (p + 1), f k := by
      have hr : Finset.range (p + 1) = insert 0 (Finset.Ico 1 (p + 1)) := by
        ext x; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
      have h0not : 0 ∉ Finset.Ico 1 (p + 1) := by simp
      rw [hr, Finset.sum_insert h0not]
      have hzero : (if decide (0 = 0 ∨ (m % 2 = 0 ∧ 2 * 0 = m)) then (1 : ℝ) else 2) * f 0 = f 0 := by
        simp
      have hint :
          ∑ x ∈ Finset.Ico 1 (p + 1),
              (if decide (x = 0 ∨ (m % 2 = 0 ∧ 2 * x = m)) then (1 : ℝ) else 2) * f x =
            2 * ∑ x ∈ Finset.Ico 1 (p + 1), f x := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x hx => ?_
        simp only [Finset.mem_Ico] at hx
        have hne : ¬ (x = 0 ∨ (m % 2 = 0 ∧ 2 * x = m)) := by omega
        simp [hne]
      rw [hzero, hint]
    rw [hsplit_lhs]
    have hsplit_rhs : Finset.range m = Finset.range (p + 1) ∪ Finset.Ico (p + 1) m := by
      ext x; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
    have hdisj : Disjoint (Finset.range (p + 1)) (Finset.Ico (p + 1) m) := by
      rw [Finset.disjoint_left]; intro x h1 h2
      simp only [Finset.mem_range, Finset.mem_Ico] at h1 h2; omega
    rw [hsplit_rhs, Finset.sum_union hdisj]
    have hlow : ∑ k ∈ Finset.range (p + 1), f k = f 0 + ∑ k ∈ Finset.Ico 1 (p + 1), f k := by
      have hr : Finset.range (p + 1) = insert 0 (Finset.Ico 1 (p + 1)) := by
        ext x; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
      have h0not : 0 ∉ Finset.Ico 1 (p + 1) := by simp
      rw [hr, Finset.sum_insert h0not]
    have hhigh : ∑ k ∈ Finset.Ico (p + 1) m, f k = ∑ k ∈ Finset.Ico 1 (p + 1), f k := by
      refine Finset.sum_bij (fun k _ => m - k) ?_ ?_ ?_ ?_
      · intro k hk; simp only [Finset.mem_Ico] at hk ⊢; omega
      · intro k₁ hk₁ k₂ hk₂ heq; simp only [Finset.mem_Ico] at hk₁ hk₂; omega
      · intro k hk
        refine ⟨m - k, ?_, ?_⟩
        · simp only [Finset.mem_Ico] at hk ⊢; omega
        · simp only [Finset.mem_Ico] at hk; omega
      · intro k hk
        simp only [Finset.mem_Ico] at hk
        exact (hsym k (by omega)).symm
    rw [hlow, hhigh]
    ring

/-- The orthonormal inverse DFT of a Hermitian-extended half-spectrum is strictly real
(imaginary part is `0`) and equals the weighted cosine-minus-sine sum. -/
theorem hermitian_idft_real_and_eq {m : ℕ} (hm : 0 < m)
    (Z : Fin (numRfftFreqs m) → ℂ)
    (hreal : ∀ k, isRealRfftBin m k.val = true → (Z k).im = 0) (i : ℕ) :
    let full := (1 / (Real.sqrt m : ℂ)) *
      ∑ k : Fin m, hermitianExtend m Z k *
        Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))
    full.im = 0 ∧
    full.re = (1 / Real.sqrt m) *
      ∑ k : Fin (numRfftFreqs m), rfftBinWeight m k.val *
        ((Z k).re * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) -
          (Z k).im * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m)) := by
  intro full
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  have hterm_re_im (k : Fin m) :
      let θ : ℝ := 2 * Real.pi * (k.val * i : ℝ) / m
      (hermitianExtend m Z k *
        Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))) =
      ((hermitianExtend m Z k).re * Real.cos θ - (hermitianExtend m Z k).im * Real.sin θ : ℝ) +
      Complex.I *
        ((hermitianExtend m Z k).re * Real.sin θ + (hermitianExtend m Z k).im * Real.cos θ : ℝ) := by
    intro θ
    have hrew :
        2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ) = (θ : ℂ) * Complex.I := by
      simp only [θ, Nat.cast_mul]; push_cast; ring
    rw [hrew, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    apply Complex.ext <;> simp
  have hconj_pair (k : Fin m) :
      let rev : Fin m := ⟨(m - k.val) % m, Nat.mod_lt _ hm⟩
      let θ : ℝ := 2 * Real.pi * (k.val * i : ℝ) / m
      let θr : ℝ := 2 * Real.pi * (rev.val * i : ℝ) / m
      ((hermitianExtend m Z rev).re * Real.sin θr + (hermitianExtend m Z rev).im * Real.cos θr) =
        -((hermitianExtend m Z k).re * Real.sin θ + (hermitianExtend m Z k).im * Real.cos θ) := by
    intro rev θ θr
    have hangle : θr = -θ + ((if k.val = 0 then (0 : ℤ) else (i : ℤ)) * (2 * Real.pi)) := by
      by_cases hk0 : k.val = 0
      · simp [θr, θ, rev, hk0]
      · have hmod : (m - k.val) % m = m - k.val := Nat.mod_eq_of_lt (by omega)
        have hrev : (rev.val : ℝ) = (m : ℝ) - (k.val : ℝ) := by
          simp only [rev, hmod]; exact Nat.cast_sub (le_of_lt k.isLt)
        simp only [θr, θ, hk0, ↓reduceIte, hrev]
        field_simp [hm_ne]; push_cast; ring
    have hcos_eq : Real.cos θr = Real.cos θ := by
      rw [hangle, Real.cos_add_int_mul_two_pi, Real.cos_neg]
    have hsin_eq : Real.sin θr = -Real.sin θ := by
      rw [hangle, Real.sin_add_int_mul_two_pi, Real.sin_neg]
    have hZrev : hermitianExtend m Z rev = star (hermitianExtend m Z k) := by
      unfold hermitianExtend numRfftFreqs
      by_cases hk0 : k.val = 0
      · have hrev_val : rev.val = 0 := by simp [rev, hk0]
        have h0lt : 0 < m / 2 + 1 := by omega
        have hklt : k.val < m / 2 + 1 := by omega
        have hrevlt : rev.val < m / 2 + 1 := by omega
        have hsp : isRealRfftBin m 0 = true := by simp [isRealRfftBin]
        have him0 := hreal ⟨0, h0lt⟩ hsp
        simp only [hrevlt, hklt, ↓reduceDIte]
        have h1 : (⟨rev.val, hrevlt⟩ : Fin (m / 2 + 1)) = ⟨0, h0lt⟩ := Fin.ext hrev_val
        have h2 : (⟨k.val, hklt⟩ : Fin (m / 2 + 1)) = ⟨0, h0lt⟩ := Fin.ext hk0
        rw [h1, h2]
        exact Complex.ext (by simp) (by
          rw [Complex.star_def, Complex.conj_im]
          change (Z ⟨0, h0lt⟩).im = -(Z ⟨0, h0lt⟩).im
          rw [him0, neg_zero])
      · have hmod : (m - k.val) % m = m - k.val := Nat.mod_eq_of_lt (by omega)
        have hrev_val : rev.val = m - k.val := hmod
        by_cases hkl : k.val < m / 2 + 1
        · by_cases hrl : rev.val < m / 2 + 1
          · have hnyq : m % 2 = 0 ∧ 2 * k.val = m := by omega
            have heq : rev.val = k.val := by omega
            have hsp : isRealRfftBin m k.val = true := by simp [isRealRfftBin, hnyq]
            have him0 := hreal ⟨k.val, hkl⟩ hsp
            simp only [hrl, hkl, ↓reduceDIte]
            have h1 : (⟨rev.val, hrl⟩ : Fin (m / 2 + 1)) = ⟨k.val, hkl⟩ := Fin.ext heq
            rw [h1]
            exact Complex.ext (by simp) (by
              rw [Complex.star_def, Complex.conj_im]
              change (Z ⟨k.val, hkl⟩).im = -(Z ⟨k.val, hkl⟩).im
              rw [him0, neg_zero])
          · simp only [hrl, hkl, ↓reduceDIte]
            have h1 : (⟨m - rev.val, by omega⟩ : Fin (m / 2 + 1)) = ⟨k.val, hkl⟩ :=
              Fin.ext (by dsimp only; omega)
            rw [h1]
        · have hrl : rev.val < m / 2 + 1 := by omega
          simp only [hrl, hkl, ↓reduceDIte, star_star]
          have h1 : (⟨rev.val, hrl⟩ : Fin (m / 2 + 1)) = ⟨m - k.val, by omega⟩ :=
            Fin.ext hrev_val
          rw [h1]
    rw [hZrev, hcos_eq, hsin_eq]
    simp only [Complex.star_def, Complex.conj_re, Complex.conj_im]
    ring
  have him_sum_zero :
      ∑ k : Fin m,
        ((hermitianExtend m Z k).re * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) +
          (hermitianExtend m Z k).im * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m)) = 0 := by
    let revEquiv : Fin m ≃ Fin m :=
      { toFun := fun k => ⟨(m - k.val) % m, Nat.mod_lt _ hm⟩
        invFun := fun k => ⟨(m - k.val) % m, Nat.mod_lt _ hm⟩
        left_inv := fun k => by
          ext; by_cases hk : k.val = 0
          · simp [hk]
          · simp only [Nat.mod_eq_of_lt (show m - k.val < m by omega)]
            have : m - (m - k.val) = k.val := by omega
            rw [this, Nat.mod_eq_of_lt k.isLt]
        right_inv := fun k => by
          ext; by_cases hk : k.val = 0
          · simp [hk]
          · simp only [Nat.mod_eq_of_lt (show m - k.val < m by omega)]
            have : m - (m - k.val) = k.val := by omega
            rw [this, Nat.mod_eq_of_lt k.isLt] }
    have hneg :
        ∑ k : Fin m,
          ((hermitianExtend m Z k).re * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) +
            (hermitianExtend m Z k).im * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m)) =
        -(∑ k : Fin m,
          ((hermitianExtend m Z k).re * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) +
            (hermitianExtend m Z k).im * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m))) := by
      conv_lhs => rw [← Equiv.sum_comp revEquiv]
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun k _ => hconj_pair k
    linarith
  let fRe : ℕ → ℝ := fun idx =>
    let zk := hermitianExtend m Z ⟨idx % m, Nat.mod_lt _ hm⟩
    zk.re * Real.cos (2 * Real.pi * ((idx % m : ℕ) * i : ℝ) / m) -
      zk.im * Real.sin (2 * Real.pi * ((idx % m : ℕ) * i : ℝ) / m)
  have hre_sym (k : ℕ) (hk : k ≤ m) : fRe (m - k) = fRe k := by
    by_cases hk0 : k = 0
    · subst hk0; simp [fRe]
    · by_cases hkm : k = m
      · subst hkm; simp [fRe]
      · have hklt : k < m := by omega
        have hrlt : m - k < m := by omega
        simp only [fRe, Nat.mod_eq_of_lt hrlt, Nat.mod_eq_of_lt hklt]
        have hangle :
            2 * Real.pi * (((m - k : ℕ) : ℝ) * (i : ℝ)) / m =
              -(2 * Real.pi * ((k : ℝ) * (i : ℝ)) / m) + (i : ℤ) * (2 * Real.pi) := by
          rw [Nat.cast_sub hk]; field_simp [hm_ne]; push_cast; ring
        have hcos_eq :
            Real.cos (2 * Real.pi * (((m - k : ℕ) : ℝ) * (i : ℝ)) / m) =
              Real.cos (2 * Real.pi * ((k : ℝ) * (i : ℝ)) / m) := by
          rw [hangle, Real.cos_add_int_mul_two_pi, Real.cos_neg]
        have hsin_eq :
            Real.sin (2 * Real.pi * (((m - k : ℕ) : ℝ) * (i : ℝ)) / m) =
              -Real.sin (2 * Real.pi * ((k : ℝ) * (i : ℝ)) / m) := by
          rw [hangle, Real.sin_add_int_mul_two_pi, Real.sin_neg]
        have hZrev : hermitianExtend m Z ⟨m - k, hrlt⟩ = star (hermitianExtend m Z ⟨k, hklt⟩) := by
          unfold hermitianExtend
          by_cases h1 : k < numRfftFreqs m
          · by_cases h2 : m - k < numRfftFreqs m
            · have heq : m - k = k := by unfold numRfftFreqs at h1 h2; omega
              have hsp : isRealRfftBin m k = true := by
                simp only [isRealRfftBin, decide_eq_true_eq]; right; unfold numRfftFreqs at h1 h2; omega
              have him0 := hreal ⟨k, h1⟩ hsp
              simp only [h2, h1, ↓reduceDIte]
              have hfin : (⟨m - k, h2⟩ : Fin (numRfftFreqs m)) = ⟨k, h1⟩ := Fin.ext heq
              rw [hfin]; exact Complex.ext (by simp) (by simp [him0])
            · simp only [h2, h1, ↓reduceDIte]
              have hsub_lt : m - (m - k) < numRfftFreqs m := by
                rw [show m - (m - k) = k by omega]; exact h1
              have hfin : (⟨m - (m - k), hsub_lt⟩ : Fin (numRfftFreqs m)) = ⟨k, h1⟩ :=
                Fin.ext (by dsimp only; omega)
              rw [hfin]
          · have h2 : m - k < numRfftFreqs m := by unfold numRfftFreqs at h1 ⊢; omega
            simp only [h2, h1, ↓reduceDIte, star_star]
        rw [hZrev, hcos_eq, hsin_eq]
        simp only [Complex.star_def, Complex.conj_re, Complex.conj_im]
        ring
  have hterm_re (k : Fin m) :
      (hermitianExtend m Z k *
        Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))).re =
      (hermitianExtend m Z k).re * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) -
        (hermitianExtend m Z k).im * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) := by
    rw [hterm_re_im k]
    simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      Complex.ofReal_im, zero_mul, mul_zero, sub_zero, add_zero]
  have hterm_im (k : Fin m) :
      (hermitianExtend m Z k *
        Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))).im =
      (hermitianExtend m Z k).re * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) +
        (hermitianExtend m Z k).im * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) := by
    rw [hterm_re_im k]
    simp only [Complex.add_im, Complex.ofReal_im, Complex.mul_im, Complex.I_re, Complex.I_im,
      Complex.ofReal_re, zero_mul, one_mul, zero_add]
  constructor
  · have hscale_im : full.im = (1 / Real.sqrt m) *
        (∑ k : Fin m, hermitianExtend m Z k *
          Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))).im := by
      unfold full
      have : (1 / (Real.sqrt m : ℂ)) = ((1 / Real.sqrt m : ℝ) : ℂ) := by push_cast; rfl
      rw [this, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, zero_mul, add_zero]
    rw [hscale_im, Complex.im_sum]
    have hsum_im :
        ∑ k : Fin m, (hermitianExtend m Z k *
          Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))).im =
        ∑ k : Fin m,
          ((hermitianExtend m Z k).re * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) +
            (hermitianExtend m Z k).im * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m)) :=
      Finset.sum_congr rfl fun k _ => hterm_im k
    rw [hsum_im, him_sum_zero, mul_zero]
  · have hscale_re : full.re = (1 / Real.sqrt m) *
        (∑ k : Fin m, hermitianExtend m Z k *
          Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))).re := by
      unfold full
      have : (1 / (Real.sqrt m : ℂ)) = ((1 / Real.sqrt m : ℝ) : ℂ) := by push_cast; rfl
      rw [this, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero]
    rw [hscale_re, Complex.re_sum]
    congr 1
    have hlhs :
        ∑ k : Fin m, (hermitianExtend m Z k *
          Complex.exp (2 * Real.pi * Complex.I * (((k.val * i : ℕ) : ℝ) / m : ℝ))).re =
        ∑ k : Fin m, fRe k.val :=
      Finset.sum_congr rfl fun k _ => by
        rw [hterm_re k]
        simp only [fRe, Nat.mod_eq_of_lt k.isLt]
    rw [hlhs, ← rfft_weighted_sum_eq_full hm fRe hre_sym]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hklt : k.val < m := by unfold numRfftFreqs at *; omega
    simp [fRe, Nat.mod_eq_of_lt hklt, hermitianExtend, k.isLt]

/-- Real orthonormal `irfft` sample element in the algebraic `ExpectationModel` algebra `A`
matching `torch.fft.irfft(Z * sqrt(eig), n=m, norm="ortho")`. -/
noncomputable def irfftSample {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ}
    (Z : HermitianUnitNoise M m) (eig : Fin (numRfftFreqs m) → ℝ) (i : ℕ) : A :=
  (1 / Real.sqrt m) • ∑ k : Fin (numRfftFreqs m),
    ((rfftBinWeight m k.val * Real.sqrt (eig k) * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m)) • Z.re k +
     (-(rfftBinWeight m k.val * Real.sqrt (eig k) * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m))) • Z.im k)

/-- Every `irfft` sample has exact mean `0`. -/
theorem irfftSample_mean_zero {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ}
    (Z : HermitianUnitNoise M m) (eig : Fin (numRfftFreqs m) → ℝ) (i : ℕ) :
    M.E (irfftSample Z eig i) = 0 := by
  unfold irfftSample
  rw [map_smul, map_sum]
  simp [map_add, map_smul, Z.E_re_zero, Z.E_im_zero]

/-- **Exact Circulant Covariance Theorem (even AND odd `m ≥ 1`):**
sampling Hermitian unit Gaussian noise scaled by `√eig_k` (`eig_k ≥ 0`) via orthonormal `irfft`
produces exact circulant covariance
`Cov(x_i, x_j) = (1 / m) * ∑_{k=0}^{m-1} symSpectrum(eig)_k * cos(2 π k (i - j) / m)`. -/
theorem irfftSample_cov_eq_circulant {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ} (hm : 0 < m)
    (Z : HermitianUnitNoise M m) (eig : Fin (numRfftFreqs m) → ℝ)
    (heig : ∀ k, 0 ≤ eig k) (i j : ℕ) :
    M.cov (irfftSample Z eig i) (irfftSample Z eig j) =
      (1 / (m : ℝ)) *
        ∑ k : Fin m,
          symSpectrum m eig k *
            Real.cos (2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m) := by
  let a (idx : ℕ) (k : Fin (numRfftFreqs m)) : ℝ :=
    rfftBinWeight m k.val * Real.sqrt (eig k) * Real.cos (2 * Real.pi * (k.val * idx : ℝ) / m)
  let b (idx : ℕ) (k : Fin (numRfftFreqs m)) : ℝ :=
    -(rfftBinWeight m k.val * Real.sqrt (eig k) * Real.sin (2 * Real.pi * (k.val * idx : ℝ) / m))
  have hcenter (idx : ℕ) : M.center (irfftSample Z eig idx) = irfftSample Z eig idx := by
    simp [Aiono.Stochastic.ExpectationModel.center, irfftSample_mean_zero]
  have hcov_re_re (k l : Fin (numRfftFreqs m)) :
      M.E (Z.re k * Z.re l) = if k = l then (if isRealRfftBin m k.val then 1 else 1 / 2) else 0 := by
    by_cases hkl : k = l
    · subst hkl
      have hv := Z.var_re k
      simp only [Aiono.Stochastic.ExpectationModel.var, Aiono.Stochastic.ExpectationModel.center,
        Z.E_re_zero k, map_zero, sub_zero, sq] at hv
      simp [hv]
    · have hc := Z.cov_re_re k l hkl
      simp only [Aiono.Stochastic.ExpectationModel.cov, Aiono.Stochastic.ExpectationModel.center,
        Z.E_re_zero k, Z.E_re_zero l, map_zero, sub_zero] at hc
      simp [hkl, hc]
  have hcov_im_im (k l : Fin (numRfftFreqs m)) :
      M.E (Z.im k * Z.im l) = if k = l then (if isRealRfftBin m k.val then 0 else 1 / 2) else 0 := by
    by_cases hkl : k = l
    · subst hkl
      have hv := Z.var_im k
      simp only [Aiono.Stochastic.ExpectationModel.var, Aiono.Stochastic.ExpectationModel.center,
        Z.E_im_zero k, map_zero, sub_zero, sq] at hv
      simp [hv]
    · have hc := Z.cov_im_im k l hkl
      simp only [Aiono.Stochastic.ExpectationModel.cov, Aiono.Stochastic.ExpectationModel.center,
        Z.E_im_zero k, Z.E_im_zero l, map_zero, sub_zero] at hc
      simp [hkl, hc]
  have hcov_re_im (k l : Fin (numRfftFreqs m)) : M.E (Z.re k * Z.im l) = 0 := by
    have hc := Z.cov_re_im k l
    simpa [Aiono.Stochastic.ExpectationModel.cov, Aiono.Stochastic.ExpectationModel.center,
      Z.E_re_zero k, Z.E_im_zero l] using hc
  have hcov_im_re (k l : Fin (numRfftFreqs m)) : M.E (Z.im k * Z.re l) = 0 := by
    rw [mul_comm]; exact hcov_re_im l k
  unfold Aiono.Stochastic.ExpectationModel.cov
  rw [hcenter i, hcenter j]
  change M.E (((1 / Real.sqrt m) • ∑ k, (a i k • Z.re k + b i k • Z.im k)) *
      ((1 / Real.sqrt m) • ∑ l, (a j l • Z.re l + b j l • Z.im l))) = _
  rw [smul_mul_smul_comm, map_smul, smul_eq_mul]
  have hscale : (1 / Real.sqrt m) * (1 / Real.sqrt m) = 1 / (m : ℝ) := by
    have hmp : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    rw [one_div_mul_one_div, Real.mul_self_sqrt hmp]
  rw [hscale]
  congr 1
  rw [Finset.sum_mul_sum, map_sum]
  have hterm_diag :
      ∀ k : Fin (numRfftFreqs m),
        M.E ((a i k • Z.re k + b i k • Z.im k) * (a j k • Z.re k + b j k • Z.im k)) =
          rfftBinWeight m k.val * eig k *
            Real.cos (2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m) := by
    intro k
    have hexp :
        (a i k • Z.re k + b i k • Z.im k) * (a j k • Z.re k + b j k • Z.im k) =
          (a i k * a j k) • (Z.re k * Z.re k) +
          (a i k * b j k) • (Z.re k * Z.im k) +
          (b i k * a j k) • (Z.im k * Z.re k) +
          (b i k * b j k) • (Z.im k * Z.im k) := by
      simp only [add_mul, mul_add, smul_mul_smul_comm]
      abel
    rw [hexp, map_add, map_add, map_add, map_smul, map_smul, map_smul, map_smul,
      smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
      hcov_re_re, hcov_re_im, hcov_im_re, hcov_im_im]
    simp only [↓reduceIte, mul_zero, add_zero]
    have hsq : Real.sqrt (eig k) * Real.sqrt (eig k) = eig k := Real.mul_self_sqrt (heig k)
    have hcos_sub :
        Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) * Real.cos (2 * Real.pi * (k.val * j : ℝ) / m) +
        Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) * Real.sin (2 * Real.pi * (k.val * j : ℝ) / m) =
        Real.cos (2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m) := by
      rw [show 2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m =
            2 * Real.pi * (k.val * i : ℝ) / m - 2 * Real.pi * (k.val * j : ℝ) / m by ring,
          Real.cos_sub]
    dsimp only [a, b, rfftBinWeight]
    cases hbin : isRealRfftBin m k.val
    · simp only [Bool.false_eq_true, ↓reduceIte]
      calc (2 * Real.sqrt (eig k) * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) *
              (2 * Real.sqrt (eig k) * Real.cos (2 * Real.pi * (k.val * j : ℝ) / m))) * (1 / 2) +
            (-(2 * Real.sqrt (eig k) * Real.sin (2 * Real.pi * (k.val * i : ℝ) / m)) *
              -(2 * Real.sqrt (eig k) * Real.sin (2 * Real.pi * (k.val * j : ℝ) / m))) * (1 / 2)
          = 2 * (Real.sqrt (eig k) * Real.sqrt (eig k)) *
              (Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) *
                Real.cos (2 * Real.pi * (k.val * j : ℝ) / m) +
               Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) *
                Real.sin (2 * Real.pi * (k.val * j : ℝ) / m)) := by ring
        _ = 2 * eig k * Real.cos (2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m) := by
              rw [hsq, hcos_sub]
    · simp only [↓reduceIte, mul_zero, add_zero, mul_one]
      have hsin_zero : Real.sin (2 * Real.pi * (k.val * i : ℝ) / m) = 0 := by
        simp only [isRealRfftBin, decide_eq_true_eq] at hbin
        rcases hbin with hk0 | ⟨heven, h2k⟩
        · simp [hk0]
        · have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
          have h2kr : 2 * (k.val : ℝ) = (m : ℝ) := by exact_mod_cast h2k
          have harg : 2 * Real.pi * (k.val * i : ℝ) / m = (i : ℤ) * Real.pi := by
            field_simp [hm_ne]; push_cast
            rw [show 2 * (k.val : ℝ) * (i : ℝ) = (2 * (k.val : ℝ)) * (i : ℝ) by ring, h2kr]
          rw [harg, Real.sin_int_mul_pi]
      have hsin_zero_j : Real.sin (2 * Real.pi * (k.val * j : ℝ) / m) = 0 := by
        simp only [isRealRfftBin, decide_eq_true_eq] at hbin
        rcases hbin with hk0 | ⟨heven, h2k⟩
        · simp [hk0]
        · have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
          have h2kr : 2 * (k.val : ℝ) = (m : ℝ) := by exact_mod_cast h2k
          have harg : 2 * Real.pi * (k.val * j : ℝ) / m = (j : ℤ) * Real.pi := by
            field_simp [hm_ne]; push_cast
            rw [show 2 * (k.val : ℝ) * (j : ℝ) = (2 * (k.val : ℝ)) * (j : ℝ) by ring, h2kr]
          rw [harg, Real.sin_int_mul_pi]
      rw [← hcos_sub, hsin_zero, hsin_zero_j]
      calc 1 * Real.sqrt (eig k) * Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) *
              (1 * Real.sqrt (eig k) * Real.cos (2 * Real.pi * (k.val * j : ℝ) / m))
          = (Real.sqrt (eig k) * Real.sqrt (eig k)) *
              (Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) *
                Real.cos (2 * Real.pi * (k.val * j : ℝ) / m)) := by ring
        _ = eig k *
              (Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) *
                Real.cos (2 * Real.pi * (k.val * j : ℝ) / m) + 0 * 0) := by
              rw [hsq]; ring
        _ = 1 * eig k *
              (Real.cos (2 * Real.pi * (k.val * i : ℝ) / m) *
                Real.cos (2 * Real.pi * (k.val * j : ℝ) / m) + 0 * 0) := by ring
  have hsum_reduce :
      ∑ k : Fin (numRfftFreqs m),
        M.E (∑ l : Fin (numRfftFreqs m),
          (a i k • Z.re k + b i k • Z.im k) * (a j l • Z.re l + b j l • Z.im l)) =
      ∑ k : Fin (numRfftFreqs m),
        rfftBinWeight m k.val * eig k *
          Real.cos (2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m) := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [map_sum, Finset.sum_eq_single k]
    · exact hterm_diag k
    · intro l _ hlk
      have hexp :
          (a i k • Z.re k + b i k • Z.im k) * (a j l • Z.re l + b j l • Z.im l) =
            (a i k * a j l) • (Z.re k * Z.re l) +
            (a i k * b j l) • (Z.re k * Z.im l) +
            (b i k * a j l) • (Z.im k * Z.re l) +
            (b i k * b j l) • (Z.im k * Z.im l) := by
        simp only [add_mul, mul_add, smul_mul_smul_comm]
        abel
      rw [hexp, map_add, map_add, map_add, map_smul, map_smul, map_smul, map_smul,
        smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
        hcov_re_re, hcov_re_im, hcov_im_re, hcov_im_im]
      have hne : k ≠ l := hlk.symm
      simp [hne]
    · intro h; exact absurd (Finset.mem_univ k) h
  rw [hsum_reduce]
  let g : ℕ → ℝ := fun idx =>
    symSpectrum m eig ⟨idx % m, Nat.mod_lt _ hm⟩ *
      Real.cos (2 * Real.pi * ((idx % m : ℕ) * ((i : ℝ) - (j : ℝ))) / m)
  have hgsym : ∀ k, k ≤ m → g (m - k) = g k := by
    intro k hk
    by_cases hk0 : k = 0
    · subst hk0; simp [g]
    · by_cases hkm : k = m
      · subst hkm; simp [g]
      · have hklt : k < m := by omega
        have hrlt : m - k < m := by omega
        simp only [g, Nat.mod_eq_of_lt hrlt, Nat.mod_eq_of_lt hklt]
        have hsp : symSpectrum m eig ⟨m - k, hrlt⟩ = symSpectrum m eig ⟨k, hklt⟩ := by
          have := symSpectrum_conj_symm hm eig ⟨k, hklt⟩
          have hmod : (m - k) % m = m - k := Nat.mod_eq_of_lt hrlt
          have hfin : (⟨(m - k) % m, Nat.mod_lt _ hm⟩ : Fin m) = ⟨m - k, hrlt⟩ := Fin.ext hmod
          rwa [hfin] at this
        have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
        have hangle :
            2 * Real.pi * (((m - k : ℕ) : ℝ) * ((i : ℝ) - (j : ℝ))) / m =
              -(2 * Real.pi * ((k : ℝ) * ((i : ℝ) - (j : ℝ))) / m) +
                (((i : ℤ) - (j : ℤ) : ℤ) : ℝ) * (2 * Real.pi) := by
          rw [Nat.cast_sub hk]; field_simp [hm_ne]; push_cast; ring
        rw [hsp, hangle, Real.cos_add_int_mul_two_pi, Real.cos_neg]
  have hfold :
      ∑ k : Fin (numRfftFreqs m),
        rfftBinWeight m k.val * eig k *
          Real.cos (2 * Real.pi * (k.val * ((i : ℝ) - (j : ℝ))) / m) =
      ∑ k : Fin (numRfftFreqs m), rfftBinWeight m k.val * g k.val := by
    refine Finset.sum_congr rfl fun k _ => ?_
    have hklt : k.val < m := by unfold numRfftFreqs at *; omega
    simp only [g, Nat.mod_eq_of_lt hklt, symSpectrum, k.isLt, ↓reduceDIte, mul_assoc]
  rw [hfold, rfft_weighted_sum_eq_full hm g hgsym]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp [g, Nat.mod_eq_of_lt k.isLt]

/-- **Exact certification of `gp_bank.py::_draw_from_circulant_eigvals`:**
clamping circulant eigenvalues at `0` and sampling via orthonormal `irfft` produces exact
covariance matrix `Aiono.GP.clippedCirculant m c` for both even and odd `m ≥ 1`. -/
theorem draw_from_circulant_eigvals_cov_eq_clipped {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ} (hm : 0 < m)
    (Z : HermitianUnitNoise M m) (c : Fin m → ℝ) (i j : Fin m) :
    let eig : Fin (numRfftFreqs m) → ℝ := fun k => max 0 (circEig m c k.val)
    M.cov (irfftSample Z eig i.val) (irfftSample Z eig j.val) = clippedCirculant m c i j := by
  intro eig
  rw [irfftSample_cov_eq_circulant hm Z eig (fun k => le_max_left 0 _) i.val j.val]
  unfold clippedCirculant
  simp only [Matrix.of_apply]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  have hsp : symSpectrum m eig k = max 0 (circEig m c k.val) := by
    unfold symSpectrum eig
    split_ifs with h
    · rfl
    · congr 1
      exact circEig_conj_symm m c (le_of_lt k.isLt)
  rw [hsp]
  congr 1
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  have hi := i.isLt
  have hj := j.isLt
  rw [Nat.cast_mul]
  rcases lt_or_ge j.val i.val with hji | hji
  · have hmod : (j.val + m - i.val) % m = j.val + m - i.val := Nat.mod_eq_of_lt (by omega)
    have hcast : (((j.val + m - i.val) % m : ℕ) : ℝ) = (j.val : ℝ) + (m : ℝ) - (i.val : ℝ) := by
      rw [hmod, Nat.cast_sub (by omega), Nat.cast_add]
    have hangle :
        2 * Real.pi * ((k.val : ℝ) * (((j.val + m - i.val) % m : ℕ) : ℝ) / m) =
          -(2 * Real.pi * ((k.val : ℝ) * ((i.val : ℝ) - (j.val : ℝ))) / m) +
            (k.val : ℤ) * (2 * Real.pi) := by
      rw [hcast]; field_simp [hm_ne]; push_cast; ring
    rw [hangle, Real.cos_add_int_mul_two_pi, Real.cos_neg]
  · have hmod : (j.val + m - i.val) % m = j.val - i.val := by
      have : j.val + m - i.val = (j.val - i.val) + m := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have hcast : (((j.val + m - i.val) % m : ℕ) : ℝ) = (j.val : ℝ) - (i.val : ℝ) := by
      rw [hmod, Nat.cast_sub hji]
    have hangle :
        2 * Real.pi * ((k.val : ℝ) * (((j.val + m - i.val) % m : ℕ) : ℝ) / m) =
          -(2 * Real.pi * ((k.val : ℝ) * ((i.val : ℝ) - (j.val : ℝ))) / m) := by
      rw [hcast]; field_simp [hm_ne]; ring
    rw [hangle, Real.cos_neg]

/-- When all circulant eigenvalues are nonnegative, `_draw_from_circulant_eigvals` achieves
the exact unclipped `circulantEmbed m r` covariance (pairing with
`Aiono.GP.wood_chan_submatrix_exact` for the leading `T × T` Toeplitz submatrix under
Wood–Chan `m ≥ max 1 (2 * (T - 1))`). -/
theorem draw_from_circulant_eigvals_cov_eq_exact {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ} (hm : 0 < m)
    (Z : HermitianUnitNoise M m) (r : ℕ → ℝ)
    (hpsd : ∀ k : Fin m, 0 ≤ circEig m (circulantFirstRow m r) k.val)
    (i j : Fin m) :
    let eig : Fin (numRfftFreqs m) → ℝ := fun k =>
      max 0 (circEig m (circulantFirstRow m r) k.val)
    M.cov (irfftSample Z eig i.val) (irfftSample Z eig j.val) = circulantEmbed m r i j := by
  intro eig
  rw [draw_from_circulant_eigvals_cov_eq_clipped hm Z (circulantFirstRow m r) i j]
  unfold clippedCirculant
  simp only [Matrix.of_apply]
  have heq :
      ∑ k : Fin m,
          max 0 (circEig m (circulantFirstRow m r) k.val) *
            Real.cos (2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m)) =
      ∑ k : Fin m,
          circEig m (circulantFirstRow m r) k.val *
            Real.cos (2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m)) := by
    refine Finset.sum_congr rfl fun k _ => by rw [max_eq_right (hpsd k)]
  rw [heq]
  exact circulantEmbed_idft hm r i j

/-- Spectral-energy denominator matching `aiono/processes/_tier1_common.py::parseval_unit_variance_irfft`
for **both even and odd** `m ≥ 1`. -/
def parsevalDenom (m : ℕ) (psd : Fin (numRfftFreqs m) → ℝ) : ℝ :=
  ∑ k : Fin (numRfftFreqs m), rfftBinWeight m k.val * max 0 (psd k)

/-- **Exact certification of `_tier1_common.py::parseval_unit_variance_irfft`:**
for both even and odd `m ≥ 1` and any nonnegative PSD with `0 < parsevalDenom m psd`,
normalizing `eig_k = m * max 0 (psd k) / parsevalDenom m psd` yields exact unit marginal
variance `Var(x_t) = 1` at every time index `t : ℕ`. -/
theorem parseval_unit_variance_irfft_var_eq_one {A : Type*} [CommRing A] [Algebra ℝ A]
    {M : Aiono.Stochastic.ExpectationModel A} {m : ℕ} (hm : 0 < m)
    (Z : HermitianUnitNoise M m) (psd : Fin (numRfftFreqs m) → ℝ)
    (hdenom : 0 < parsevalDenom m psd) (t : ℕ) :
    let eig : Fin (numRfftFreqs m) → ℝ := fun k =>
      (m : ℝ) * max 0 (psd k) / parsevalDenom m psd
    M.var (irfftSample Z eig t) = 1 := by
  intro eig
  rw [M.var_eq_cov_self]
  have heig_nn : ∀ k, 0 ≤ eig k := fun k =>
    div_nonneg (mul_nonneg (Nat.cast_nonneg m) (le_max_left 0 _)) (le_of_lt hdenom)
  rw [irfftSample_cov_eq_circulant hm Z eig heig_nn t t]
  simp only [sub_self, mul_zero, zero_div, Real.cos_zero, mul_one]
  let f : ℕ → ℝ := fun idx => symSpectrum m eig ⟨idx % m, Nat.mod_lt _ hm⟩
  have hfsym : ∀ k, k ≤ m → f (m - k) = f k := by
    intro k hk
    by_cases hk0 : k = 0
    · subst hk0; simp [f]
    · by_cases hkm : k = m
      · subst hkm; simp [f]
      · have hklt : k < m := by omega
        have hrlt : m - k < m := by omega
        simp only [f, Nat.mod_eq_of_lt hrlt, Nat.mod_eq_of_lt hklt]
        have := symSpectrum_conj_symm hm eig ⟨k, hklt⟩
        have hmod : (m - k) % m = m - k := Nat.mod_eq_of_lt hrlt
        have hfin : (⟨(m - k) % m, Nat.mod_lt _ hm⟩ : Fin m) = ⟨m - k, hrlt⟩ := Fin.ext hmod
        rwa [hfin] at this
  have hrew : ∑ k : Fin m, symSpectrum m eig k = ∑ k : Fin m, f k.val :=
    Finset.sum_congr rfl fun k _ => by simp [f, Nat.mod_eq_of_lt k.isLt]
  rw [hrew, ← rfft_weighted_sum_eq_full hm f hfsym]
  have hfold :
      ∑ k : Fin (numRfftFreqs m), rfftBinWeight m k.val * f k.val =
        ((m : ℝ) / parsevalDenom m psd) * parsevalDenom m psd := by
    conv_rhs => arg 2; unfold parsevalDenom
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hklt : k.val < m := by unfold numRfftFreqs at *; omega
    simp only [f, Nat.mod_eq_of_lt hklt, symSpectrum, k.isLt, ↓reduceDIte, eig]
    ring
  rw [hfold]
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  have hd_ne : parsevalDenom m psd ≠ 0 := ne_of_gt hdenom
  field_simp [hm_ne, hd_ne]

/-! ## 2. Modified Bessel `I_k(z)` Bridge for Jacobi–Anger (`gp_bank.py::_jacobi_anger_weights`) -/

/-- `n`-th power-series term of the modified Bessel function of the first kind `I_k(z)`. -/
noncomputable def besselTerm (k : ℕ) (z : ℝ) (n : ℕ) : ℝ :=
  (z / 2) ^ (2 * n + k) / ((n.factorial : ℝ) * ((n + k).factorial : ℝ))

/-- Modified Bessel function of the first kind `I_k(z)`. -/
noncomputable def besselI (k : ℕ) (z : ℝ) : ℝ :=
  ∑' n : ℕ, besselTerm k z n

/-- Normalized Jacobi–Anger harmonic weights: `c_0 = exp(-z) I_0(z)` and `c_k = 2 exp(-z) I_k(z)` (`k ≥ 1`). -/
noncomputable def besselWeight (z : ℝ) (k : ℕ) : ℝ :=
  if k = 0 then Real.exp (-z) * besselI 0 z else 2 * Real.exp (-z) * besselI k z

theorem besselTerm_nonneg (k : ℕ) {z : ℝ} (hz : 0 ≤ z) (n : ℕ) :
    0 ≤ besselTerm k z n := by
  unfold besselTerm
  positivity

theorem summable_besselTerm_norm (k : ℕ) (z : ℝ) :
    Summable (fun n : ℕ => ‖besselTerm k z n‖) := by
  have hdom : Summable (fun n : ℕ =>
      (|z / 2| ^ k / (k.factorial : ℝ)) * (((z / 2) ^ 2) ^ n / (n.factorial : ℝ))) :=
    (Real.summable_pow_div_factorial ((z / 2) ^ 2)).mul_left _
  refine Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (fun n => ?_) hdom
  rw [Real.norm_eq_abs]
  unfold besselTerm
  rw [abs_div, abs_pow, abs_of_nonneg (show (0 : ℝ) ≤ (n.factorial : ℝ) * ((n + k).factorial : ℝ) by positivity)]
  have hpow : |z / 2| ^ (2 * n + k) = |z / 2| ^ k * ((z / 2) ^ 2) ^ n := by
    rw [pow_add, pow_mul, sq_abs, mul_comm]
  have hfac : (k.factorial : ℝ) * (n.factorial : ℝ) ≤ (n.factorial : ℝ) * ((n + k).factorial : ℝ) := by
    rw [mul_comm (k.factorial : ℝ)]
    have hk : k.factorial ≤ (n + k).factorial := Nat.factorial_le (Nat.le_add_left k n)
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast hk) (Nat.cast_nonneg _)
  rw [hpow]
  calc |z / 2| ^ k * ((z / 2) ^ 2) ^ n / ((n.factorial : ℝ) * ((n + k).factorial : ℝ))
      ≤ |z / 2| ^ k * ((z / 2) ^ 2) ^ n / ((k.factorial : ℝ) * (n.factorial : ℝ)) :=
        div_le_div_of_nonneg_left (by positivity) (by positivity) hfac
    _ = |z / 2| ^ k / (k.factorial : ℝ) * (((z / 2) ^ 2) ^ n / (n.factorial : ℝ)) := by ring

theorem summable_besselTerm (k : ℕ) (z : ℝ) : Summable (besselTerm k z) :=
  (summable_besselTerm_norm k z).of_norm

theorem besselI_nonneg (k : ℕ) {z : ℝ} (hz : 0 ≤ z) : 0 ≤ besselI k z :=
  tsum_nonneg (besselTerm_nonneg k hz)

theorem besselI_pos (k : ℕ) {z : ℝ} (hz : 0 < z) : 0 < besselI k z := by
  unfold besselI
  have h0_pos : 0 < besselTerm k z 0 := by unfold besselTerm; positivity
  have hle : besselTerm k z 0 ≤ ∑' n : ℕ, besselTerm k z n :=
    (summable_besselTerm k z).le_tsum 0 (fun n _ => besselTerm_nonneg k hz.le n)
  exact lt_of_lt_of_le h0_pos hle

@[simp] theorem besselI_zero_right_zero : besselI 0 0 = 1 := by
  unfold besselI
  rw [tsum_eq_single 0]
  · simp [besselTerm]
  · intro n hn
    unfold besselTerm
    have : 2 * n + 0 ≠ 0 := by omega
    rw [zero_div, zero_pow this, zero_div]

@[simp] theorem besselI_succ_zero_right (k : ℕ) : besselI (k + 1) 0 = 0 := by
  unfold besselI
  have hz : ∀ n, besselTerm (k + 1) 0 n = 0 := by
    intro n
    unfold besselTerm
    have : 2 * n + (k + 1) ≠ 0 := by omega
    rw [zero_div, zero_pow this, zero_div]
  simp [hz]

/-- **Exact 3-Term Modified Bessel Recurrence (the exact infinite-series recurrence behind
Miller's algorithm in `gp_bank.py::_jacobi_anger_weights`):**
`I_{k-1}(z) - (2 k / z) I_k(z) = I_{k+1}(z)` for all `k ≥ 1` and `z > 0`. -/
theorem besselI_recurrence {k : ℕ} (hk : 1 ≤ k) {z : ℝ} (hz : 0 < z) :
    besselI (k - 1) z - (2 * (k : ℝ) / z) * besselI k z = besselI (k + 1) z := by
  have hz_ne : z ≠ 0 := ne_of_gt hz
  have hs1 := summable_besselTerm (k - 1) z
  have hs2 := summable_besselTerm k z
  unfold besselI
  rw [hs1.tsum_eq_zero_add, hs2.tsum_eq_zero_add, mul_add]
  have h0_cancel : besselTerm (k - 1) z 0 = (2 * (k : ℝ) / z) * besselTerm k z 0 := by
    unfold besselTerm
    simp only [mul_zero, zero_add, Nat.factorial_zero, Nat.cast_one, one_mul]
    have hpow : (z / 2) ^ k = (z / 2) * (z / 2) ^ (k - 1) := by
      conv_lhs => rw [show k = (k - 1) + 1 by omega, pow_succ']
    have hfac : (k.factorial : ℝ) = (k : ℝ) * ((k - 1).factorial : ℝ) := by
      have : k.factorial = k * (k - 1).factorial := by
        conv_lhs => rw [show k = (k - 1) + 1 by omega, Nat.factorial_succ]
        rw [show k - 1 + 1 = k by omega]
      exact_mod_cast this
    have hk_ne : (k : ℝ) ≠ 0 := by exact_mod_cast (show k ≠ 0 by omega)
    rw [hpow, hfac]
    field_simp [hz_ne, hk_ne]
  have hs1_s : Summable (fun n : ℕ => besselTerm (k - 1) z (n + 1)) :=
    (summable_nat_add_iff 1).mpr hs1
  have hs2_s : Summable (fun n : ℕ => (2 * (k : ℝ) / z) * besselTerm k z (n + 1)) :=
    ((summable_nat_add_iff 1).mpr hs2).mul_left _
  rw [← tsum_mul_left, h0_cancel]
  have hcancel :
      (2 * (k : ℝ) / z) * besselTerm k z 0 + ∑' n, besselTerm (k - 1) z (n + 1) -
        ((2 * (k : ℝ) / z) * besselTerm k z 0 + ∑' n, (2 * (k : ℝ) / z) * besselTerm k z (n + 1)) =
      (∑' n, besselTerm (k - 1) z (n + 1)) - ∑' n, (2 * (k : ℝ) / z) * besselTerm k z (n + 1) := by
    ring
  rw [hcancel, ← hs1_s.tsum_sub hs2_s]
  refine tsum_congr fun n => ?_
  unfold besselTerm
  have hne1 : (n.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero n)
  have hne3 : ((n + k).factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _)
  have hidx1 : 2 * (n + 1) + (k - 1) = 2 * n + (k + 1) := by omega
  have hidx2 : n + 1 + (k - 1) = n + k := by omega
  have hidx3 : n + 1 + k = n + (k + 1) := by omega
  have hpow : (z / 2) ^ (2 * (n + 1) + k) = (z / 2) * (z / 2) ^ (2 * n + (k + 1)) := by
    rw [show 2 * (n + 1) + k = (2 * n + (k + 1)) + 1 by omega, pow_succ']
  have hfac_n : ((n + 1).factorial : ℝ) = ((n : ℝ) + 1) * (n.factorial : ℝ) := by
    rw [Nat.factorial_succ]; push_cast; ring
  have hfac_nk : ((n + (k + 1)).factorial : ℝ) = ((n : ℝ) + (k : ℝ) + 1) * ((n + k).factorial : ℝ) := by
    have : n + (k + 1) = (n + k) + 1 := by omega
    rw [this, Nat.factorial_succ]; push_cast; ring
  rw [hidx1, hidx2, hidx3, hpow, hfac_n, hfac_nk]
  have hne_n1 : (n : ℝ) + 1 ≠ 0 := by positivity
  have hne_nk1 : (n : ℝ) + (k : ℝ) + 1 ≠ 0 := by positivity
  field_simp [hz_ne, hne1, hne_n1, hne_nk1, hne3]
  ring

/-- Bijection partitioning `ℕ × ℕ` into diagonal `(n, n)`, strict upper `(n + k + 1, n)`,
and strict lower `(n, n + k + 1)`. -/
private def prodNatPartitionEquiv : ℕ ⊕ (Bool × ℕ × ℕ) ≃ ℕ × ℕ where
  toFun
    | .inl n => (n, n)
    | .inr (false, k, n) => (n + (k + 1), n)
    | .inr (true, k, n) => (n, n + (k + 1))
  invFun pq :=
    if pq.1 = pq.2 then .inl pq.1
    else if pq.2 < pq.1 then .inr (false, pq.1 - pq.2 - 1, pq.2)
    else .inr (true, pq.2 - pq.1 - 1, pq.1)
  left_inv
    | .inl n => by simp
    | .inr (false, k, n) => by
      simp [show n < n + (k + 1) by omega]
    | .inr (true, k, n) => by
      simp [show ¬ (n + (k + 1) < n) by omega]
  right_inv := fun ⟨p, q⟩ => by
    by_cases h1 : p = q
    · simp [h1]
    · by_cases h2 : q < p
      · simp only [h1, ↓reduceIte, h2]
        exact Prod.ext (by omega) rfl
      · simp only [h1, ↓reduceIte, h2]
        exact Prod.ext rfl (by omega)

/-- **Exact Complex-Factorization Proof of the Jacobi–Anger Modified-Bessel Fourier Series:**
for ALL `z, θ : ℝ`,
`exp(z cos θ) = I_0(z) + 2 ∑' k, I_{k+1}(z) cos((k + 1) θ)`,
and `fun k => besselI (k + 1) z * cos((k + 1) θ)` is summable. -/
theorem summable_besselI_succ_and_fourier (z θ : ℝ) :
    Summable (fun k : ℕ => besselI (k + 1) z) ∧
    (∀ t : ℝ, Summable (fun k : ℕ => besselI (k + 1) z * Real.cos ((k + 1 : ℕ) * t))) ∧
    Real.exp (z * Real.cos θ) =
      besselI 0 z + 2 * ∑' k : ℕ, besselI (k + 1) z * Real.cos ((k + 1 : ℕ) * θ) := by
  let w₁ : ℂ := ((z / 2 : ℝ) : ℂ) * Complex.exp ((θ : ℂ) * Complex.I)
  let w₂ : ℂ := ((z / 2 : ℝ) : ℂ) * Complex.exp ((-(θ : ℝ) : ℂ) * Complex.I)
  let f (t : ℝ) (pq : ℕ × ℕ) : ℂ :=
    (((z / 2 : ℝ) : ℂ) * Complex.exp ((t : ℂ) * Complex.I)) ^ pq.1 / (pq.1.factorial : ℂ) *
    ((((z / 2 : ℝ) : ℂ) * Complex.exp ((-(t : ℝ) : ℂ) * Complex.I)) ^ pq.2 / (pq.2.factorial : ℂ))
  have hnorm_f (t : ℝ) (pq : ℕ × ℕ) :
      ‖f t pq‖ = (|z / 2| ^ pq.1 / (pq.1.factorial : ℝ)) * (|z / 2| ^ pq.2 / (pq.2.factorial : ℝ)) := by
    have hneg : (-(t : ℝ) : ℂ) = ((-t : ℝ) : ℂ) := by push_cast; rfl
    simp only [f, hneg, norm_mul, norm_div, norm_pow, Complex.norm_real, Real.norm_eq_abs,
      Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_natCast, abs_div]
  have hs_abs_1d : Summable (fun n : ℕ => |z / 2| ^ n / (n.factorial : ℝ)) :=
    Real.summable_pow_div_factorial |z / 2|
  have hs_prod_norm : Summable (fun pq : ℕ × ℕ =>
      (|z / 2| ^ pq.1 / (pq.1.factorial : ℝ)) * (|z / 2| ^ pq.2 / (pq.2.factorial : ℝ))) :=
    summable_mul_of_summable_norm hs_abs_1d.norm hs_abs_1d.norm
  have hs_f_norm (t : ℝ) : Summable (fun pq : ℕ × ℕ => ‖f t pq‖) := by
    simpa only [hnorm_f] using hs_prod_norm
  have hs_f (t : ℝ) : Summable (f t) := (hs_f_norm t).of_norm
  have hcomp_norm : Summable (fun kn : ℕ × ℕ => ‖besselTerm (kn.1 + 1) z kn.2‖) := by
    have hpull : Summable (fun kn : ℕ × ℕ =>
        ‖f 0 (prodNatPartitionEquiv (.inr (false, kn)))‖) :=
      (hs_f_norm 0).comp_injective fun a b hab => by
        have := prodNatPartitionEquiv.injective hab
        cases this; rfl
    refine hpull.congr fun ⟨k, n⟩ => ?_
    rw [hnorm_f]
    change (|z / 2| ^ (n + (k + 1)) / ((n + (k + 1)).factorial : ℝ)) * (|z / 2| ^ n / (n.factorial : ℝ)) =
      ‖besselTerm (k + 1) z n‖
    unfold besselTerm
    simp only [Real.norm_eq_abs, abs_div, abs_pow,
      abs_of_nonneg (show (0 : ℝ) ≤ (n.factorial : ℝ) * ((n + (k + 1)).factorial : ℝ) by positivity)]
    have hpow : (|z| / |2|) ^ (n + (k + 1)) * (|z| / |2|) ^ n = (|z| / |2|) ^ (2 * n + (k + 1)) := by
      rw [← pow_add]; congr 1; omega
    calc ((|z| / |2|) ^ (n + (k + 1)) / ((n + (k + 1)).factorial : ℝ)) * ((|z| / |2|) ^ n / (n.factorial : ℝ))
        = ((|z| / |2|) ^ (n + (k + 1)) * (|z| / |2|) ^ n) / ((n.factorial : ℝ) * ((n + (k + 1)).factorial : ℝ)) := by ring
      _ = (|z| / |2|) ^ (2 * n + (k + 1)) / ((n.factorial : ℝ) * ((n + (k + 1)).factorial : ℝ)) := by rw [hpow]
  have hs_bessel_abs_succ : Summable (fun k : ℕ => ∑' n : ℕ, ‖besselTerm (k + 1) z n‖) :=
    (summable_prod_of_nonneg (fun _ => norm_nonneg _)).mp hcomp_norm |>.2
  have hs_bessel_succ : Summable (fun k : ℕ => besselI (k + 1) z) :=
    Summable.of_norm_bounded hs_bessel_abs_succ fun k =>
      norm_tsum_le_tsum_norm (summable_besselTerm_norm (k + 1) z)
  have hs_fourier (t : ℝ) : Summable (fun k : ℕ => besselI (k + 1) z * Real.cos ((k + 1 : ℕ) * t)) :=
    Summable.of_norm_bounded hs_bessel_abs_succ fun k => by
      rw [Real.norm_eq_abs, abs_mul]
      calc |besselI (k + 1) z| * |Real.cos ((k + 1 : ℕ) * t)|
          ≤ |besselI (k + 1) z| * 1 :=
            mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) (abs_nonneg _)
        _ = ‖∑' n : ℕ, besselTerm (k + 1) z n‖ := by rw [mul_one]; rfl
        _ ≤ ∑' n : ℕ, ‖besselTerm (k + 1) z n‖ :=
            norm_tsum_le_tsum_norm (summable_besselTerm_norm (k + 1) z)
  have hprod_eq_exp : ∑' pq : ℕ × ℕ, f θ pq = ((Real.exp (z * Real.cos θ) : ℝ) : ℂ) := by
    have hs1_norm : Summable (fun p : ℕ => ‖w₁ ^ p / (p.factorial : ℂ)‖) := by
      refine hs_abs_1d.congr fun p => ?_
      simp [w₁, Complex.norm_real, Complex.norm_exp_ofReal_mul_I, abs_div]
    have hs2_norm : Summable (fun q : ℕ => ‖w₂ ^ q / (q.factorial : ℂ)‖) := by
      refine hs_abs_1d.congr fun q => ?_
      have hnorm_w2 : ‖w₂‖ = |z / 2| := by
        simp only [w₂, norm_mul, Complex.norm_real, Real.norm_eq_abs,
          show (-(θ : ℝ) : ℂ) = ((-θ : ℝ) : ℂ) by push_cast; rfl,
          Complex.norm_exp_ofReal_mul_I, mul_one]
      rw [norm_div, norm_pow, hnorm_w2, Complex.norm_natCast]
    have hmul :
        (∑' p : ℕ, w₁ ^ p / (p.factorial : ℂ)) * (∑' q : ℕ, w₂ ^ q / (q.factorial : ℂ)) =
          ∑' pq : ℕ × ℕ, (w₁ ^ pq.1 / (pq.1.factorial : ℂ)) * (w₂ ^ pq.2 / (pq.2.factorial : ℂ)) :=
      tsum_mul_tsum_of_summable_norm hs1_norm hs2_norm
    have hexp_eq : Complex.exp = fun x : ℂ => ∑' n : ℕ, x ^ n / (n.factorial : ℂ) := by
      rw [Complex.exp_eq_exp_ℂ]
      exact NormedSpace.exp_eq_tsum_div
    have hsum_eq : ∑' pq : ℕ × ℕ, f θ pq = Complex.exp w₁ * Complex.exp w₂ := by
      rw [congrFun hexp_eq w₁, congrFun hexp_eq w₂]
      exact hmul.symm
    rw [hsum_eq, ← Complex.exp_add]
    have hw_sum : w₁ + w₂ = ((z * Real.cos θ : ℝ) : ℂ) := by
      simp only [w₁, w₂, ← mul_add]
      have hcos : Complex.exp ((θ : ℂ) * Complex.I) + Complex.exp ((-(θ : ℝ) : ℂ) * Complex.I) =
          (2 * Real.cos θ : ℝ) := by
        rw [Complex.exp_mul_I, Complex.exp_mul_I,
          ← Complex.ofReal_cos θ, ← Complex.ofReal_sin θ,
          show (-(θ : ℝ) : ℂ) = ((-θ : ℝ) : ℂ) by push_cast; rfl,
          ← Complex.ofReal_cos (-θ), ← Complex.ofReal_sin (-θ),
          Real.cos_neg, Real.sin_neg]
        push_cast; ring
      rw [hcos]; push_cast; ring
    rw [hw_sum, Complex.ofReal_exp]
  have hf_re (p q : ℕ) :
      (f θ (p, q)).re =
        (z / 2) ^ (p + q) / ((p.factorial : ℝ) * (q.factorial : ℝ)) *
          Real.cos (((p : ℤ) - (q : ℤ) : ℤ) * θ) := by
    have hrew : f θ (p, q) =
        (((z / 2) ^ (p + q) / ((p.factorial : ℝ) * (q.factorial : ℝ)) : ℝ) : ℂ) *
          Complex.exp (((((p : ℤ) - (q : ℤ) : ℤ) * θ : ℝ) : ℂ) * Complex.I) := by
      simp only [f]
      have hp_pow :
          (((z / 2 : ℝ) : ℂ) * Complex.exp ((θ : ℂ) * Complex.I)) ^ p =
            ((z / 2 : ℝ) : ℂ) ^ p * Complex.exp ((p : ℂ) * ((θ : ℂ) * Complex.I)) := by
        rw [mul_pow, ← Complex.exp_natCast_mul]
      have hq_pow :
          (((z / 2 : ℝ) : ℂ) * Complex.exp ((-(θ : ℝ) : ℂ) * Complex.I)) ^ q =
            ((z / 2 : ℝ) : ℂ) ^ q * Complex.exp ((q : ℂ) * ((-(θ : ℝ) : ℂ) * Complex.I)) := by
        rw [mul_pow, ← Complex.exp_natCast_mul]
      rw [hp_pow, hq_pow]
      calc ((z / 2 : ℝ) : ℂ) ^ p * Complex.exp ((p : ℂ) * ((θ : ℂ) * Complex.I)) / (p.factorial : ℂ) *
            (((z / 2 : ℝ) : ℂ) ^ q * Complex.exp ((q : ℂ) * ((-(θ : ℝ) : ℂ) * Complex.I)) / (q.factorial : ℂ))
          = (((z / 2 : ℝ) : ℂ) ^ p * ((z / 2 : ℝ) : ℂ) ^ q / ((p.factorial : ℂ) * (q.factorial : ℂ))) *
            (Complex.exp ((p : ℂ) * ((θ : ℂ) * Complex.I)) *
              Complex.exp ((q : ℂ) * ((-(θ : ℝ) : ℂ) * Complex.I))) := by ring
        _ = (((z / 2) ^ (p + q) / ((p.factorial : ℝ) * (q.factorial : ℝ)) : ℝ) : ℂ) *
            Complex.exp (((((p : ℤ) - (q : ℤ) : ℤ) * θ : ℝ) : ℂ) * Complex.I) := by
            rw [← pow_add, ← Complex.exp_add]
            congr 1
            · push_cast; rfl
            · congr 1; push_cast; ring
    rw [hrew, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    simp only [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, Complex.add_re,
      Complex.I_re, Complex.I_im, zero_mul, mul_zero, sub_zero, add_zero]
  have hpart := (prodNatPartitionEquiv.tsum_eq (fun pq => (f θ pq).re)).symm
  have hs_re : Summable (fun pq : ℕ × ℕ => (f θ pq).re) :=
    (hs_f_norm θ).of_norm_bounded fun pq => by
      simpa [Real.norm_eq_abs] using Complex.abs_re_le_norm (f θ pq)
  have hs_part : Summable (fun s => (f θ (prodNatPartitionEquiv s)).re) :=
    hs_re.comp_injective prodNatPartitionEquiv.injective
  have hs_diag : Summable (fun n : ℕ => (f θ (prodNatPartitionEquiv (.inl n))).re) :=
    hs_part.comp_injective Sum.inl_injective
  have hs_off : Summable (fun x : Bool × ℕ × ℕ => (f θ (prodNatPartitionEquiv (.inr x))).re) :=
    hs_part.comp_injective Sum.inr_injective
  have hs_pos : Summable (fun kn : ℕ × ℕ => (f θ (prodNatPartitionEquiv (.inr (false, kn)))).re) :=
    hs_off.comp_injective fun _ _ h => by cases h; rfl
  have hs_neg : Summable (fun kn : ℕ × ℕ => (f θ (prodNatPartitionEquiv (.inr (true, kn)))).re) :=
    hs_off.comp_injective fun _ _ h => by cases h; rfl
  have hdiag_val : ∑' n : ℕ, (f θ (prodNatPartitionEquiv (.inl n))).re = besselI 0 z := by
    unfold besselI
    refine tsum_congr fun n => ?_
    change (f θ (n, n)).re = besselTerm 0 z n
    rw [hf_re n n]
    simp [besselTerm, two_mul]
  have hoff_pos_val :
      ∑' kn : ℕ × ℕ, (f θ (prodNatPartitionEquiv (.inr (false, kn)))).re =
        ∑' k : ℕ, besselI (k + 1) z * Real.cos ((k + 1 : ℕ) * θ) := by
    have hkn : ∀ kn : ℕ × ℕ,
        (f θ (prodNatPartitionEquiv (.inr (false, kn)))).re =
          besselTerm (kn.1 + 1) z kn.2 * Real.cos ((kn.1 + 1 : ℕ) * θ) := by
      intro ⟨k, n⟩
      change (f θ (n + (k + 1), n)).re = besselTerm (k + 1) z n * Real.cos ((k + 1 : ℕ) * θ)
      rw [hf_re (n + (k + 1)) n]
      unfold besselTerm
      have h1 : n + (k + 1) + n = 2 * n + (k + 1) := by omega
      have h2 : (((n + (k + 1) : ℕ) : ℤ) - (n : ℤ) : ℤ) = (k + 1 : ℕ) := by push_cast; omega
      rw [h1, h2, mul_comm ((n + (k + 1)).factorial : ℝ)]
      push_cast; rfl
    rw [tsum_congr hkn]
    let g : ℕ × ℕ → ℝ := fun kn => besselTerm (kn.1 + 1) z kn.2 * Real.cos ((kn.1 + 1 : ℕ) * θ)
    have hs_kn : Summable g := by
      refine Summable.of_norm_bounded hcomp_norm fun ⟨k, n⟩ => ?_
      change ‖besselTerm (k + 1) z n * Real.cos ((k + 1 : ℕ) * θ)‖ ≤ _
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_cos_le_one _)
    have hs_row : ∀ k : ℕ, Summable (fun n : ℕ => g (k, n)) :=
      fun k => (summable_besselTerm (k + 1) z).mul_right (Real.cos ((k + 1 : ℕ) * θ))
    have hts := hs_kn.tsum_prod' hs_row
    change (∑' kn : ℕ × ℕ, g kn) = _
    rw [hts]
    exact tsum_congr fun k => by
      change (∑' n : ℕ, besselTerm (k + 1) z n * Real.cos ((k + 1 : ℕ) * θ)) = _
      exact tsum_mul_right
  have hoff_neg_val :
      ∑' kn : ℕ × ℕ, (f θ (prodNatPartitionEquiv (.inr (true, kn)))).re =
        ∑' kn : ℕ × ℕ, (f θ (prodNatPartitionEquiv (.inr (false, kn)))).re := by
    refine tsum_congr fun ⟨k, n⟩ => ?_
    change (f θ (n, n + (k + 1))).re = (f θ (n + (k + 1), n)).re
    rw [hf_re n (n + (k + 1)), hf_re (n + (k + 1)) n]
    have hcos : Real.cos (((n : ℤ) - ((n + (k + 1) : ℕ) : ℤ) : ℤ) * θ) =
        Real.cos ((((n + (k + 1) : ℕ) : ℤ) - (n : ℤ) : ℤ) * θ) := by
      have : ((((n : ℤ) - ((n + (k + 1) : ℕ) : ℤ) : ℤ) : ℝ) * θ) =
          -(((((n + (k + 1) : ℕ) : ℤ) - (n : ℤ) : ℤ) : ℝ) * θ) := by push_cast; ring
      rw [this, Real.cos_neg]
    rw [hcos, add_comm n (n + (k + 1)), mul_comm (n.factorial : ℝ)]
  refine ⟨hs_bessel_succ, hs_fourier, ?_⟩
  have hre_exp : Real.exp (z * Real.cos θ) = ∑' pq : ℕ × ℕ, (f θ pq).re := by
    have h := congrArg Complex.re hprod_eq_exp
    rw [Complex.ofReal_re] at h
    rw [← h, Complex.re_tsum (hs_f θ)]
  rw [hre_exp, hpart, hs_diag.tsum_sum hs_off, hdiag_val]
  have hs_off_eq :
      ∑' x : Bool × ℕ × ℕ, (f θ (prodNatPartitionEquiv (.inr x))).re =
        (∑' kn : ℕ × ℕ, (f θ (prodNatPartitionEquiv (.inr (false, kn)))).re) +
        (∑' kn : ℕ × ℕ, (f θ (prodNatPartitionEquiv (.inr (true, kn)))).re) := by
    rw [hs_off.tsum_prod' (fun b => by cases b <;> assumption)]
    rw [tsum_fintype, Fintype.sum_bool, add_comm]
  rw [hs_off_eq, hoff_neg_val, hoff_pos_val]
  ring

/-- **Exact Generating Identity:** `I_0(z) + 2 ∑' k, I_{k+1}(z) = exp(z)` for ALL `z : ℝ`. -/
theorem besselI_generating_identity (z : ℝ) :
    besselI 0 z + 2 * ∑' k : ℕ, besselI (k + 1) z = Real.exp z := by
  have h := (summable_besselI_succ_and_fourier z 0).2.2
  simpa using h.symm

theorem besselWeight_nonneg {z : ℝ} (hz : 0 ≤ z) (k : ℕ) : 0 ≤ besselWeight z k := by
  unfold besselWeight
  split_ifs
  · exact mul_nonneg (Real.exp_pos _).le (besselI_nonneg 0 hz)
  · exact mul_nonneg (mul_nonneg (by norm_num) (Real.exp_pos _).le) (besselI_nonneg k hz)

theorem summable_besselWeight_succ (z : ℝ) : Summable (fun k : ℕ => besselWeight z (k + 1)) := by
  have h := (summable_besselI_succ_and_fourier z 0).1.mul_left (2 * Real.exp (-z))
  refine h.congr fun k => ?_
  simp [besselWeight]

theorem summable_besselWeight (z : ℝ) : Summable (besselWeight z) :=
  (summable_nat_add_iff 1).mp (summable_besselWeight_succ z)

/-- Normalized Jacobi–Anger Bessel weights sum identically to `1` for ALL `z : ℝ`. -/
theorem besselWeight_tsum_eq_one (z : ℝ) : ∑' k : ℕ, besselWeight z k = 1 := by
  rw [(summable_besselWeight z).tsum_eq_zero_add]
  have h0 : besselWeight z 0 = Real.exp (-z) * besselI 0 z := by simp [besselWeight]
  have hs : ∑' k : ℕ, besselWeight z (k + 1) = 2 * Real.exp (-z) * ∑' k : ℕ, besselI (k + 1) z := by
    rw [← tsum_mul_left]
    refine tsum_congr fun k => by simp [besselWeight]
  rw [h0, hs]
  calc Real.exp (-z) * besselI 0 z + 2 * Real.exp (-z) * ∑' k : ℕ, besselI (k + 1) z
      = Real.exp (-z) * (besselI 0 z + 2 * ∑' k : ℕ, besselI (k + 1) z) := by ring
    _ = Real.exp (-z) * Real.exp z := by rw [besselI_generating_identity]
    _ = 1 := by rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]

/-- Rescaling invariance of the **ideal infinite** Miller normalization: any positive common
factor `α > 0` (such as `1e-100` overflow rescaling) cancels identically when dividing
`α * I_k(z)` by `α * (I_0(z) + 2 * ∑' j, I_{j+1}(z))`. (Python instead starts from finite
`f_{top+1} = 0, f_top = 1` and normalizes by a finite sum; finite-horizon start-index truncation
error is outside this theorem.) -/
theorem besselWeight_miller_scale_invariant (z : ℝ) {α : ℝ} (hα : 0 < α) (k : ℕ) :
    let vals : ℕ → ℝ := fun j => α * besselI j z
    let norm := vals 0 + 2 * ∑' j : ℕ, vals (j + 1)
    (if k = 0 then vals 0 / norm else 2 * vals k / norm) = besselWeight z k := by
  intro vals norm
  have hnorm : norm = α * Real.exp z := by
    dsimp only [norm, vals]
    rw [tsum_mul_left]
    calc α * besselI 0 z + 2 * (α * ∑' j : ℕ, besselI (j + 1) z)
        = α * (besselI 0 z + 2 * ∑' j : ℕ, besselI (j + 1) z) := by ring
      _ = α * Real.exp z := by rw [besselI_generating_identity]
  have hα_ne : α ≠ 0 := ne_of_gt hα
  have hexp_ne : Real.exp z ≠ 0 := (Real.exp_pos z).ne'
  rw [hnorm]
  dsimp only [vals, besselWeight]
  rw [Real.exp_neg]
  split_ifs <;> field_simp [hα_ne, hexp_ne]

/-- Exact normalized harmonic Fourier expansion:
`exp(-z) * exp(z * cos θ) = c_0 + ∑' k, c_{k+1} * cos((k + 1) * θ)`. -/
theorem exp_neg_mul_exp_cos_eq_bessel_fourier (z θ : ℝ) :
    Real.exp (-z) * Real.exp (z * Real.cos θ) =
      besselWeight z 0 + ∑' k : ℕ, besselWeight z (k + 1) * Real.cos ((k + 1 : ℕ) * θ) := by
  rw [(summable_besselI_succ_and_fourier z θ).2.2, mul_add]
  have h0 : besselWeight z 0 = Real.exp (-z) * besselI 0 z := by simp [besselWeight]
  rw [h0]
  congr 1
  rw [← mul_assoc, ← tsum_mul_left]
  refine tsum_congr fun k => ?_
  simp only [besselWeight, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte]
  ring

/-- Harmonic-order-`K` Bessel cosine expansion matching `gp_bank.py::_jacobi_anger_weights`. -/
noncomputable def besselHarmonicTerms (z ω : ℝ) (K : ℕ) : List CosTerm :=
  (List.range (K + 1)).map fun k => ⟨besselWeight z k, (k : ℝ) * ω⟩

theorem besselHarmonicTerms_nonneg {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) (K : ℕ) :
    cosTermsNonneg (besselHarmonicTerms z ω K) := by
  intro term hterm
  simp only [besselHarmonicTerms, List.mem_map, List.mem_range] at hterm
  rcases hterm with ⟨k, _, rfl⟩
  exact besselWeight_nonneg hz k

private theorem list_sum_range_eq_finset_sum_bessel (N : ℕ) (f : ℕ → ℝ) :
    ((List.range N).map f).sum = ∑ k ∈ Finset.range N, f k := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]
    simp

theorem besselHarmonicTerms_eval (z ω : ℝ) (K : ℕ) (τ : ℝ) :
    evalCosSum (besselHarmonicTerms z ω K) τ =
      ∑ k ∈ Finset.range (K + 1), besselWeight z k * Real.cos ((k : ℝ) * (ω * τ)) := by
  unfold evalCosSum besselHarmonicTerms
  rw [List.map_map, list_sum_range_eq_finset_sum_bessel]
  refine Finset.sum_congr rfl fun k _ => by simp [mul_assoc]

theorem besselHarmonicTerms_weightSum (z ω : ℝ) (K : ℕ) :
    cosWeightSum (besselHarmonicTerms z ω K) =
      ∑ k ∈ Finset.range (K + 1), besselWeight z k := by
  unfold cosWeightSum besselHarmonicTerms
  rw [List.map_map, list_sum_range_eq_finset_sum_bessel]
  rfl

theorem besselHarmonicTerms_weightSum_le_one {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) (K : ℕ) :
    cosWeightSum (besselHarmonicTerms z ω K) ≤ 1 := by
  rw [besselHarmonicTerms_weightSum, ← besselWeight_tsum_eq_one z]
  exact (summable_besselWeight z).sum_le_tsum (Finset.range (K + 1)) (fun k _ => besselWeight_nonneg hz k)

/-- **Uniform `L∞` truncation bound for the harmonic-order-`K` Bessel expansion:**
for all `z ≥ 0` and all `ω, τ ∈ ℝ`,
`|exp(-z) exp(z cos(ω τ)) - ∑_{k=0}^K c_k cos(k ω τ)| ≤ 1 - ∑_{k=0}^K c_k`. -/
theorem besselHarmonic_uniform_error_bound {z : ℝ} (hz : 0 ≤ z) (ω : ℝ) (K : ℕ) (τ : ℝ) :
    |Real.exp (-z) * Real.exp (z * Real.cos (ω * τ)) -
        evalCosSum (besselHarmonicTerms z ω K) τ| ≤
      1 - ∑ k ∈ Finset.range (K + 1), besselWeight z k := by
  rw [exp_neg_mul_exp_cos_eq_bessel_fourier z (ω * τ), besselHarmonicTerms_eval]
  have hs_w : Summable (besselWeight z) := summable_besselWeight z
  have hs_wc : Summable (fun k : ℕ => besselWeight z (k + 1) * Real.cos ((k + 1 : ℕ) * (ω * τ))) := by
    have h := (summable_besselI_succ_and_fourier z (ω * τ)).2.1 (ω * τ) |>.mul_left (2 * Real.exp (-z))
    refine h.congr fun k => ?_
    simp only [besselWeight, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte]
    ring
  have hsplit_lhs :
      ∑ k ∈ Finset.range (K + 1), besselWeight z k * Real.cos ((k : ℝ) * (ω * τ)) =
        besselWeight z 0 +
          ∑ k ∈ Finset.range K, besselWeight z (k + 1) * Real.cos ((k + 1 : ℕ) * (ω * τ)) := by
    rw [Finset.sum_range_succ']
    simp only [Nat.cast_zero, zero_mul, Real.cos_zero, mul_one, add_comm]
  rw [hsplit_lhs]
  have htail_eq :
      (besselWeight z 0 +
          ∑' k : ℕ, besselWeight z (k + 1) * Real.cos ((k + 1 : ℕ) * (ω * τ))) -
        (besselWeight z 0 +
          ∑ k ∈ Finset.range K, besselWeight z (k + 1) * Real.cos ((k + 1 : ℕ) * (ω * τ))) =
      ∑' j : ℕ, besselWeight z (j + K + 1) * Real.cos (((j + K + 1 : ℕ) : ℝ) * (ω * τ)) := by
    have hsplit := hs_wc.sum_add_tsum_nat_add K
    linarith [show ∀ j : ℕ, j + K + 1 = (j + K) + 1 from fun _ => rfl]
  have hmass_tail :
      1 - ∑ k ∈ Finset.range (K + 1), besselWeight z k =
        ∑' j : ℕ, besselWeight z (j + K + 1) := by
    have hsplit := hs_w.sum_add_tsum_nat_add (K + 1)
    rw [besselWeight_tsum_eq_one z] at hsplit
    have hshift : (∑' j : ℕ, besselWeight z (j + K + 1)) =
        ∑' j : ℕ, besselWeight z (j + (K + 1)) :=
      tsum_congr fun j => by rw [Nat.add_assoc]
    linarith
  rw [htail_eq, hmass_tail]
  have hs_tail_w : Summable (fun j : ℕ => besselWeight z (j + K + 1)) :=
    ((summable_nat_add_iff (K + 1)).mpr hs_w).congr fun j => by rw [Nat.add_assoc]
  have hs_tail_wc_norm :
      Summable (fun j : ℕ =>
        ‖besselWeight z (j + K + 1) * Real.cos (((j + K + 1 : ℕ) : ℝ) * (ω * τ))‖) :=
    ((summable_nat_add_iff K).mpr hs_wc).norm
  calc |∑' j : ℕ, besselWeight z (j + K + 1) * Real.cos (((j + K + 1 : ℕ) : ℝ) * (ω * τ))|
      = ‖∑' j : ℕ, besselWeight z (j + K + 1) * Real.cos (((j + K + 1 : ℕ) : ℝ) * (ω * τ))‖ := rfl
    _ ≤ ∑' j : ℕ, ‖besselWeight z (j + K + 1) * Real.cos (((j + K + 1 : ℕ) : ℝ) * (ω * τ))‖ :=
          norm_tsum_le_tsum_norm hs_tail_wc_norm
    _ ≤ ∑' j : ℕ, besselWeight z (j + K + 1) := by
          refine hs_tail_wc_norm.tsum_le_tsum (fun j => ?_) hs_tail_w
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (besselWeight_nonneg hz _)]
          calc besselWeight z (j + K + 1) * |Real.cos (((j + K + 1 : ℕ) : ℝ) * (ω * τ))|
              ≤ besselWeight z (j + K + 1) * 1 :=
                mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) (besselWeight_nonneg hz _)
            _ = besselWeight z (j + K + 1) := mul_one _

/-- **End-to-End Harmonic-Order-`K` Bessel `L∞` Product Bound (bridging directly into
`Aiono.GP.periodic_product_Linf_error_bound`):**
for any product of periodic kernels (`l j ≠ 0`) expanded via `besselHarmonicTerms` up to
harmonic order `K j` with tail mass `1 - ∑_{k=0}^{K j} c_{j,k} ≤ ε j` and iterative
nonnegative dropped-mass error `≤ η`, the uniform `L∞` error across all `τ ∈ ℝ` is at most
`(∑ j, ε j) + η`. -/
theorem besselHarmonic_product_Linf_error_bound {M : ℕ}
    (l p : Fin M → ℝ) (K : Fin M → ℕ) (kept : List CosTerm)
    (ε : Fin M → ℝ) (η : ℝ)
    (hl : ∀ j, l j ≠ 0)
    (htail : ∀ j, 1 - ∑ k ∈ Finset.range (K j + 1), besselWeight (1 / (l j) ^ 2) k ≤ ε j)
    (hdrop : ∀ τ,
      |evalCosSum (cosListProd (List.ofFn fun j =>
          besselHarmonicTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (K j))) τ -
        evalCosSum kept τ| ≤ η)
    (τ : ℝ) :
    |(∏ j : Fin M, periodicKernel (l j) (p j) τ) - evalCosSum kept τ| ≤
      (∑ j : Fin M, ε j) + η := by
  refine periodic_product_Linf_error_bound
    (fun j t => periodicKernel (l j) (p j) t)
    (fun j => besselHarmonicTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (K j))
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
    exact besselHarmonicTerms_nonneg (div_nonneg zero_le_one (sq_nonneg (l j))) _ _
  · intro j
    exact besselHarmonicTerms_weightSum_le_one (div_nonneg zero_le_one (sq_nonneg (l j))) _ _
  · intro j t
    have hz : (0 : ℝ) ≤ 1 / (l j) ^ 2 := div_nonneg zero_le_one (sq_nonneg (l j))
    have hper :
        periodicKernel (l j) (p j) t =
          Real.exp (-(1 / (l j) ^ 2)) *
            Real.exp (1 / (l j) ^ 2 * Real.cos (2 * Real.pi * t / p j)) :=
      periodicKernel_eq_exp_cos (hl j) (p j) t
    have harg : 2 * Real.pi / p j * t = 2 * Real.pi * t / p j := by ring
    have hu := besselHarmonic_uniform_error_bound hz (2 * Real.pi / p j) (K j) t
    rw [harg] at hu
    rw [hper]
    exact hu.trans (htail j)

/-- Specialization of `besselHarmonic_product_Linf_error_bound` driven directly by `IterCosDrop`
matching `gp_bank.py::_periodic_product_cosine_terms`. -/
theorem besselHarmonic_product_Linf_error_bound_of_iter_drop {M : ℕ}
    (l p : Fin M → ℝ) (K : Fin M → ℕ) (kept : List CosTerm)
    (ε : Fin M → ℝ) (η : ℝ)
    (hl : ∀ j, l j ≠ 0)
    (htail : ∀ j, 1 - ∑ k ∈ Finset.range (K j + 1), besselWeight (1 / (l j) ^ 2) k ≤ ε j)
    (hdrop : IterCosDrop
      (List.ofFn fun j =>
        besselHarmonicTerms (1 / (l j) ^ 2) (2 * Real.pi / p j) (K j))
      kept η)
    (τ : ℝ) :
    |(∏ j : Fin M, periodicKernel (l j) (p j) τ) - evalCosSum kept τ| ≤
      (∑ j : Fin M, ε j) + η :=
  besselHarmonic_product_Linf_error_bound l p K kept ε η hl htail
    (fun t => cosListProd_iter_drop_error_bound hdrop t) τ

end Aiono.GP
