module

public import Aiono.GP.Kernels
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Basic.Complex.Basic
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Wood–Chan Toeplitz circulant embedding exactness, wrap-around aliasing counterexample, real symmetric circulant DFT diagonalization, weighted rFFT trace identity, non-PSD counterexample, entrywise spectral clipping error bounds (`f * r_0 / (1 - 2f)` unmodulated, `√(q_i q_j) · err` basis-modulated, `2f / (1 - f)` unit-variance renormalized), and zero-padded causal linear FFT convolution equivalence (`FFTArmaNode`) plus direct bounded FIR equivalence (`CausalKernelCouplingNode`) mirroring `aiono/offline/gp_bank.py`, `aiono/processes/gp.py::_sample_rq_circulant`, `aiono/processes/stochastic.py::FFTArmaNode`, and `aiono/processes/coupling.py::CausalKernelCouplingNode`. -/

open Finset Matrix
open scoped BigOperators Matrix ComplexConjugate

@[expose] public section

namespace Aiono.GP

/-! ## Wood–Chan Circulant Embedding & Aliasing Counterexample -/

/-- Cyclic lag distance `min ((j + m - i) % m) ((i + m - j) % m)` on `Z / m Z`. -/
def circDist (m i j : ℕ) : ℕ :=
  min ((j + m - i) % m) ((i + m - j) % m)

/-- Symmetric length-`m` circulant matrix generated from lag function `r : ℕ → ℝ`. -/
def circulantEmbed (m : ℕ) (r : ℕ → ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun i j => r (circDist m i.val j.val)

/-- Natural-number distance `|i - j|`. -/
def natDist (i j : ℕ) : ℕ :=
  (i - j) + (j - i)

/-- Symmetric length-`T` Toeplitz covariance matrix `r(|i - j|)`. -/
def toeplitzMat (T : ℕ) (r : ℕ → ℝ) : Matrix (Fin T) (Fin T) ℝ :=
  Matrix.of fun i j => r (natDist i.val j.val)

/-- First row of the symmetric length-`m` circulant embedding: `c[k] = r(min k (m - k))`. -/
def circulantFirstRow (m : ℕ) (r : ℕ → ℝ) (k : Fin m) : ℝ :=
  r (min k.val (m - k.val))

theorem circulantFirstRow_symm (m : ℕ) (r : ℕ → ℝ) (hm : 0 < m) (k : Fin m) :
    circulantFirstRow m r ⟨(m - k.val) % m, Nat.mod_lt _ hm⟩ = circulantFirstRow m r k := by
  unfold circulantFirstRow
  by_cases hk0 : k.val = 0
  · simp [hk0]
  · have hlt : m - k.val < m := by omega
    have hmod : (m - k.val) % m = m - k.val := Nat.mod_eq_of_lt hlt
    have hmin : min (m - k.val) (m - (m - k.val)) = min k.val (m - k.val) := by
      have : m - (m - k.val) = k.val := by omega
      rw [this, Nat.min_comm]
    dsimp only
    rw [hmod, hmin]

theorem circulantEmbed_eq_firstRow (m : ℕ) (r : ℕ → ℝ) (hm : 0 < m) (i j : Fin m) :
    circulantEmbed m r i j =
      circulantFirstRow m r ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩ := by
  unfold circulantEmbed circulantFirstRow circDist
  simp only [Matrix.of_apply]
  congr 1
  have hi := i.isLt
  have hj := j.isLt
  by_cases hij : i.val = j.val
  · simp [hij]
  · have hsum : (j.val + m - i.val) % m + (i.val + m - j.val) % m = m := by
      rcases Nat.lt_or_gt_of_ne hij with hlt | hgt
      · have h1 : (j.val + m - i.val) % m = j.val - i.val := by
          have : j.val + m - i.val = (j.val - i.val) + m := by omega
          rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        have h2 : (i.val + m - j.val) % m = m - (j.val - i.val) := by
          rw [Nat.mod_eq_of_lt (by omega)]; omega
        omega
      · have h1 : (j.val + m - i.val) % m = m - (i.val - j.val) := by
          rw [Nat.mod_eq_of_lt (by omega)]; omega
        have h2 : (i.val + m - j.val) % m = i.val - j.val := by
          have : i.val + m - j.val = (i.val - j.val) + m := by omega
          rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        omega
    have hsub : m - (j.val + m - i.val) % m = (i.val + m - j.val) % m := by omega
    rw [hsub]

/-- **Wood–Chan Toeplitz Embedding Exactness:** for any `r : ℕ → ℝ` and
`m ≥ max 1 (2 * (T - 1))`, the leading `T × T` principal submatrix of the
symmetric length-`m` circulant embedding equals the exact Toeplitz matrix `r(|i - j|)`.
(Note: `max 1 (2 * (T - 1)) ≤ m` automatically implies `T ≤ m` for every `T : ℕ`.) -/
theorem wood_chan_exact (r : ℕ → ℝ) {T m : ℕ}
    (hm_embed : max 1 (2 * (T - 1)) ≤ m)
    {i j : ℕ} (hi : i < T) (hj : j < T) :
    r (circDist m i j) = r (natDist i j) := by
  congr 1
  unfold circDist natDist
  have h2 : 2 * (T - 1) ≤ m := le_trans (le_max_right _ _) hm_embed
  rcases le_total i j with hij | hji
  · have h1 : (j + m - i) % m = j - i := by
      have : j + m - i = (j - i) + m := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have h3 : (i + m - j) % m = if i = j then 0 else m - (j - i) := by
      split_ifs with heq
      · subst heq; simp
      · rw [Nat.mod_eq_of_lt (by omega)]; omega
    rw [h1, h3]
    split_ifs with heq <;> omega
  · have h1 : (i + m - j) % m = i - j := by
      have : i + m - j = (i - j) + m := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have h3 : (j + m - i) % m = if i = j then 0 else m - (i - j) := by
      split_ifs with heq
      · subst heq; simp
      · rw [Nat.mod_eq_of_lt (by omega)]; omega
    rw [h1, h3]
    split_ifs with heq <;> omega

theorem wood_chan_submatrix_exact (r : ℕ → ℝ) {T m : ℕ}
    (hm_embed : max 1 (2 * (T - 1)) ≤ m) :
    (circulantEmbed m r).submatrix
      (Fin.castLE (by omega : T ≤ m)) (Fin.castLE (by omega : T ≤ m)) = toeplitzMat T r := by
  ext i j
  exact wood_chan_exact r hm_embed i.isLt j.isLt

/-- **Wrap-Around Aliasing Counterexample:** at `T = 4, m = 4` (satisfying `T ≤ m < 2(T - 1)`),
`C[0, 3] = r(1) ≠ r(3)` for the stationary OU lag kernel `r(k) = (1/2)^k`. -/
theorem wrap_around_aliasing_counterexample :
    let r : ℕ → ℝ := fun k => (1 / 2 : ℝ) ^ k
    (4 : ℕ) ≤ 4 ∧ (4 : ℕ) < 2 * (4 - 1) ∧
      circulantEmbed 4 r ⟨0, by omega⟩ ⟨3, by omega⟩ = r 1 ∧
      toeplitzMat 4 r ⟨0, by omega⟩ ⟨3, by omega⟩ = r 3 ∧
      circulantEmbed 4 r ⟨0, by omega⟩ ⟨3, by omega⟩ ≠
        toeplitzMat 4 r ⟨0, by omega⟩ ⟨3, by omega⟩ := by
  refine ⟨by omega, by omega, ?_, ?_, ?_⟩
  · simp [circulantEmbed, circDist]
  · simp [toeplitzMat, natDist]
  · simp [circulantEmbed, toeplitzMat, circDist, natDist]
    norm_num

/-! ## Real Symmetric Circulant DFT, Trace, Nugget Shift & Non-PSD Counterexample -/

/-- Real symmetric circulant eigenvalue `λ_k = ∑_j c_j cos(2 π k j / m)`. -/
noncomputable def circEig (m : ℕ) (c : Fin m → ℝ) (k : ℕ) : ℝ :=
  ∑ j : Fin m, c j * Real.cos (2 * Real.pi * (k * j.val : ℝ) / m)

/-- Complex DFT of a real length-`m` vector `c`: `∑_j c_j exp(-2 π i k j / m)`. -/
noncomputable def circDFT (m : ℕ) (c : Fin m → ℝ) (k : ℕ) : ℂ :=
  ∑ j : Fin m, (c j : ℂ) * Complex.exp (-2 * Real.pi * Complex.I * ((k * j.val : ℝ) / m : ℝ))

/-- Symmetry predicate for the first row of a real symmetric circulant matrix. -/
def IsCircSymm (m : ℕ) (hm : 0 < m) (c : Fin m → ℝ) : Prop :=
  ∀ j : Fin m, c ⟨(m - j.val) % m, Nat.mod_lt _ hm⟩ = c j

theorem circEig_conj_symm (m : ℕ) (c : Fin m → ℝ) {k : ℕ} (hk : k ≤ m) :
    circEig m c (m - k) = circEig m c k := by
  unfold circEig
  by_cases hm : m = 0
  · subst hm; simp
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm
  have hcast : ((m - k : ℕ) : ℝ) = (m : ℝ) - (k : ℝ) := Nat.cast_sub hk
  have hangle :
      2 * Real.pi * (((m - k : ℕ) : ℝ) * (j.val : ℝ)) / m =
        -(2 * Real.pi * ((k : ℝ) * (j.val : ℝ)) / m) + (j.val : ℤ) * (2 * Real.pi) := by
    rw [hcast]
    field_simp [hm_ne]
    push_cast
    ring
  rw [hangle, Real.cos_add_int_mul_two_pi, Real.cos_neg]

private theorem sum_sin_eq_zero_of_symm {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (k : ℕ) :
    ∑ j : Fin m, c j * Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) = 0 := by
  let rev : Fin m ≃ Fin m :=
    { toFun := fun j => ⟨(m - j.val) % m, Nat.mod_lt _ hm⟩
      invFun := fun j => ⟨(m - j.val) % m, Nat.mod_lt _ hm⟩
      left_inv := fun j => by
        ext
        by_cases hj : j.val = 0
        · simp [hj]
        · have h1 : m - j.val < m := by omega
          have h2 : (m - j.val) % m = m - j.val := Nat.mod_eq_of_lt h1
          have h3 : m - (m - j.val) = j.val := by omega
          dsimp only
          rw [h2, h3, Nat.mod_eq_of_lt j.isLt]
      right_inv := fun j => by
        ext
        by_cases hj : j.val = 0
        · simp [hj]
        · have h1 : m - j.val < m := by omega
          have h2 : (m - j.val) % m = m - j.val := Nat.mod_eq_of_lt h1
          have h3 : m - (m - j.val) = j.val := by omega
          dsimp only
          rw [h2, h3, Nat.mod_eq_of_lt j.isLt] }
  have hneg :
      ∑ j : Fin m, c j * Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) =
        -(∑ j : Fin m, c j * Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m))) := by
    conv_lhs => rw [← Equiv.sum_comp rev]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hc_eq : c (rev j) = c j := hsym j
    rw [hc_eq]
    have hsin :
        Real.sin (2 * Real.pi * ((k * (rev j).val : ℝ) / m)) =
          -Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) := by
      by_cases hj : j.val = 0
      · simp [rev, hj]
      · have hrev_val : (rev j).val = m - j.val := Nat.mod_eq_of_lt (by omega)
        have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
        have hcast : ((m - j.val : ℕ) : ℝ) = (m : ℝ) - (j.val : ℝ) :=
          Nat.cast_sub (le_of_lt j.isLt)
        rw [hrev_val, hcast]
        have hangle :
            2 * Real.pi * ((k : ℝ) * ((m : ℝ) - (j.val : ℝ)) / m) =
              -(2 * Real.pi * ((k : ℝ) * (j.val : ℝ) / m)) + (k : ℤ) * (2 * Real.pi) := by
          field_simp [hm_ne]
          push_cast
          ring
        rw [hangle, Real.sin_add_int_mul_two_pi, Real.sin_neg]
    rw [hsin]
    ring
  linarith

/-- For any symmetric real vector `c`, every complex DFT eigenvalue is strictly real and equals `circEig`. -/
theorem circDFT_eq_real {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (k : ℕ) :
    circDFT m c k = (circEig m c k : ℂ) := by
  unfold circDFT circEig
  have hexp (j : Fin m) :
      Complex.exp (-2 * Real.pi * Complex.I * ((k * j.val : ℝ) / m : ℝ)) =
        (Real.cos (2 * Real.pi * ((k * j.val : ℝ) / m)) : ℂ) -
          Complex.I * (Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) : ℂ) := by
    have hrew :
        -2 * Real.pi * Complex.I * ((k * j.val : ℝ) / m : ℝ) =
          (-(2 * Real.pi * ((k * j.val : ℝ) / m)) : ℝ) * Complex.I := by
      push_cast; ring
    rw [hrew, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    rw [Real.cos_neg, Real.sin_neg]
    push_cast
    ring
  simp_rw [hexp, mul_sub, Finset.sum_sub_distrib]
  have him :
      ∑ j : Fin m, (c j : ℂ) * (Complex.I * (Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) : ℂ)) =
        0 := by
    have hpull :
        ∑ j : Fin m, (c j : ℂ) * (Complex.I * (Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) : ℂ)) =
          Complex.I * ((∑ j : Fin m, c j * Real.sin (2 * Real.pi * ((k * j.val : ℝ) / m)) : ℝ) : ℂ) := by
      rw [Complex.ofReal_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      push_cast; ring
    rw [hpull, sum_sin_eq_zero_of_symm hm hsym k]
    simp
  rw [him, sub_zero, Complex.ofReal_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  push_cast
  congr 2
  ring

private theorem sum_roots_of_unity {m : ℕ} (hm : 0 < m) (t : ℤ) :
    ∑ k : Fin m, Complex.exp (2 * Real.pi * Complex.I * ((k.val : ℝ) * (t : ℝ) / m : ℝ)) =
      if m ∣ t.natAbs then (m : ℂ) else 0 := by
  let ω : ℂ := Complex.exp (2 * Real.pi * Complex.I * ((t : ℝ) / m : ℝ))
  have hterm (k : Fin m) :
      Complex.exp (2 * Real.pi * Complex.I * ((k.val : ℝ) * (t : ℝ) / m : ℝ)) = ω ^ k.val := by
    simp only [ω, ← Complex.exp_natCast_mul]
    congr 1; push_cast; ring
  simp_rw [hterm]
  rw [Fin.sum_univ_eq_sum_range (fun k => ω ^ k)]
  by_cases hdvd : (m : ℤ) ∣ t
  · rcases hdvd with ⟨q, hq⟩
    have hω1 : ω = 1 := by
      simp only [ω, hq]
      have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
      have harg :
          2 * Real.pi * Complex.I * ((((m : ℤ) * q : ℤ) : ℝ) / m : ℝ) =
            (q : ℂ) * (2 * Real.pi * Complex.I) := by
        push_cast; field_simp [hm_ne]
      rw [harg, Complex.exp_int_mul_two_pi_mul_I]
    have hna : m ∣ t.natAbs := by
      rw [hq, Int.natAbs_mul, Int.natAbs_natCast]
      exact dvd_mul_right m q.natAbs
    simp [hω1, hna]
  · have hna : ¬ m ∣ t.natAbs := by
      intro h
      exact hdvd (Int.natCast_dvd.mpr h)
    have hω_ne : ω ≠ 1 := by
      intro hω1
      rw [Complex.exp_eq_one_iff] at hω1
      rcases hω1 with ⟨q, hq⟩
      have hpi : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := by
        have h1 : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
        exact mul_ne_zero (mul_ne_zero (by norm_num) h1) Complex.I_ne_zero
      have hm_ne : (m : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
      have hq' : (t : ℂ) / (m : ℂ) = (q : ℂ) := by
        have hmul : (2 * Real.pi * Complex.I) * ((t : ℂ) / (m : ℂ)) =
            (2 * Real.pi * Complex.I) * (q : ℂ) := by
          calc
            (2 * Real.pi * Complex.I) * ((t : ℂ) / (m : ℂ))
              = 2 * Real.pi * Complex.I * ((t : ℝ) / m : ℝ) := by push_cast; ring
            _ = (q : ℂ) * (2 * Real.pi * Complex.I) := hq
            _ = (2 * Real.pi * Complex.I) * (q : ℂ) := by ring
        exact mul_left_cancel₀ hpi hmul
      have ht_eq : (t : ℂ) = ((m : ℤ) * q : ℤ) := by
        push_cast
        have := congrArg (· * (m : ℂ)) hq'
        field_simp [hm_ne] at this
        exact this
      have ht_int : t = (m : ℤ) * q := by exact_mod_cast ht_eq
      exact hdvd ⟨q, ht_int⟩
    have hωm : ω ^ m = 1 := by
      simp only [ω, ← Complex.exp_natCast_mul]
      have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
      have harg : (m : ℂ) * (2 * Real.pi * Complex.I * ((t : ℝ) / m : ℝ)) =
          (t : ℂ) * (2 * Real.pi * Complex.I) := by
        push_cast; field_simp [hm_ne]
      rw [harg, Complex.exp_int_mul_two_pi_mul_I]
    rw [geom_sum_eq hω_ne, hωm, sub_self, zero_div]
    simp [hna]

/-- Exact inverse DFT identity for any real symmetric length-`m` vector (`m ≥ 1`). -/
theorem circulant_idft_eq_entry {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (d : Fin m) :
    (1 / (m : ℝ)) *
        ∑ k : Fin m, circEig m c k.val * Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m)) =
      c d := by
  have hcomplex :
      ∑ k : Fin m,
        circDFT m c k.val * Complex.exp (2 * Real.pi * Complex.I * ((k.val * d.val : ℝ) / m : ℝ)) =
      (m : ℂ) * c d := by
    unfold circDFT
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    have hinner (j : Fin m) :
        ∑ k : Fin m,
          (c j : ℂ) * Complex.exp (-2 * Real.pi * Complex.I * ((k.val * j.val : ℝ) / m : ℝ)) *
            Complex.exp (2 * Real.pi * Complex.I * ((k.val * d.val : ℝ) / m : ℝ)) =
        if j = d then (m : ℂ) * c j else 0 := by
      have hrew (k : Fin m) :
          (c j : ℂ) * Complex.exp (-2 * Real.pi * Complex.I * ((k.val * j.val : ℝ) / m : ℝ)) *
            Complex.exp (2 * Real.pi * Complex.I * ((k.val * d.val : ℝ) / m : ℝ)) =
          (c j : ℂ) *
            Complex.exp (2 * Real.pi * Complex.I *
              ((k.val : ℝ) * (((d.val : ℤ) - (j.val : ℤ) : ℤ) : ℝ) / m : ℝ)) := by
        rw [mul_assoc, ← Complex.exp_add]
        congr 2
        push_cast
        ring
      simp_rw [hrew, ← Finset.mul_sum]
      rw [sum_roots_of_unity hm ((d.val : ℤ) - (j.val : ℤ))]
      have hiff : m ∣ ((d.val : ℤ) - (j.val : ℤ)).natAbs ↔ j = d := by
        constructor
        · intro hdvd
          have hlt : ((d.val : ℤ) - (j.val : ℤ)).natAbs < m := by
            have := d.isLt; have := j.isLt; omega
          have hzero : ((d.val : ℤ) - (j.val : ℤ)).natAbs = 0 :=
            Nat.eq_zero_of_dvd_of_lt hdvd hlt
          ext; omega
        · intro hjd; subst hjd; simp
      by_cases hjd : j = d
      · simp [hjd, mul_comm]
      · have hndvd : ¬ m ∣ ((d.val : ℤ) - (j.val : ℤ)).natAbs := fun h => hjd (hiff.mp h)
        simp [hndvd, hjd]
    simp_rw [hinner]
    simp
  have hreal_part := congrArg Complex.re hcomplex
  have hlhs :
      (∑ k : Fin m,
        circDFT m c k.val *
          Complex.exp (2 * Real.pi * Complex.I * ((k.val * d.val : ℝ) / m : ℝ))).re =
      ∑ k : Fin m, circEig m c k.val * Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m)) := by
    rw [Complex.re_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [circDFT_eq_real hm hsym k.val]
    have hrew :
        2 * Real.pi * Complex.I * ((k.val * d.val : ℝ) / m : ℝ) =
          (2 * Real.pi * ((k.val * d.val : ℝ) / m) : ℝ) * Complex.I := by
      push_cast; ring
    rw [hrew, Complex.exp_mul_I]
    set θ : ℝ := 2 * Real.pi * ((k.val * d.val : ℝ) / m)
    have hcos_c : Complex.cos (θ : ℂ) = (Real.cos θ : ℂ) := (Complex.ofReal_cos θ).symm
    have hsin_c : Complex.sin (θ : ℂ) = (Real.sin θ : ℂ) := (Complex.ofReal_sin θ).symm
    rw [hcos_c, hsin_c]
    simp only [Complex.mul_re, Complex.add_re, Complex.ofReal_re, Complex.ofReal_im,
      Complex.I_re, Complex.I_im]
    ring
  rw [hlhs] at hreal_part
  have hrhs : ((m : ℂ) * (c d : ℂ)).re = (m : ℝ) * c d := by
    simp [Complex.mul_re]
  rw [hrhs] at hreal_part
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  rw [hreal_part]
  field_simp [hm_ne]

/-- Exact spectral reconstruction of every entry of `circulantEmbed m r`. -/
theorem circulantEmbed_idft {m : ℕ} (hm : 0 < m) (r : ℕ → ℝ) (i j : Fin m) :
    (1 / (m : ℝ)) *
        ∑ k : Fin m,
          circEig m (circulantFirstRow m r) k.val *
            Real.cos (2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m)) =
      circulantEmbed m r i j := by
  rw [circulantEmbed_eq_firstRow m r hm i j]
  simpa [Nat.cast_mul] using circulant_idft_eq_entry hm (circulantFirstRow_symm m r hm)
    ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩

/-- Trace identity: `∑_{k=0}^{m-1} λ_k = m * c[0]`. -/
theorem circEig_sum_eq_m_mul_c0 {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) :
    ∑ k : Fin m, circEig m c k.val = (m : ℝ) * c ⟨0, hm⟩ := by
  have hid := circulant_idft_eq_entry hm hsym ⟨0, hm⟩
  simp only [Nat.cast_zero, mul_zero, zero_div, Real.cos_zero, mul_one] at hid
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  have := congrArg (· * (m : ℝ)) hid
  field_simp [hm_ne] at this
  linarith

/-- Helper: weighted rFFT sum equals full `Fin (2 * p)` sum for any symmetric function `g`. -/
theorem even_rfft_weighted_sum {p : ℕ} (hp : 0 < p) (g : ℕ → ℝ)
    (hsym : ∀ k, k ≤ 2 * p → g (2 * p - k) = g k) :
    g 0 + 2 * (∑ k ∈ Finset.Ico 1 p, g k) + g p = ∑ k : Fin (2 * p), g k.val := by
  rw [Fin.sum_univ_eq_sum_range g]
  have hsplit : Finset.range (2 * p) = Finset.range (p + 1) ∪ Finset.Ico (p + 1) (2 * p) := by
    ext x; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
  have hdisj : Disjoint (Finset.range (p + 1)) (Finset.Ico (p + 1) (2 * p)) := by
    rw [Finset.disjoint_left]; intro x h1 h2
    simp only [Finset.mem_range, Finset.mem_Ico] at h1 h2; omega
  rw [hsplit, Finset.sum_union hdisj]
  have hlow : ∑ k ∈ Finset.range (p + 1), g k = g 0 + (∑ k ∈ Finset.Ico 1 p, g k) + g p := by
    rw [Finset.sum_range_succ]
    have hr : Finset.range p = insert 0 (Finset.Ico 1 p) := by
      ext x; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
    have h0not : 0 ∉ Finset.Ico 1 p := by simp
    rw [hr, Finset.sum_insert h0not]
  have hhigh : ∑ k ∈ Finset.Ico (p + 1) (2 * p), g k = ∑ k ∈ Finset.Ico 1 p, g k := by
    refine Finset.sum_bij (fun k _ => 2 * p - k) ?_ ?_ ?_ ?_
    · intro k hk; simp only [Finset.mem_Ico] at hk ⊢; omega
    · intro k₁ hk₁ k₂ hk₂ heq; simp only [Finset.mem_Ico] at hk₁ hk₂; omega
    · intro k hk
      refine ⟨2 * p - k, ?_, ?_⟩
      · simp only [Finset.mem_Ico] at hk ⊢; omega
      · simp only [Finset.mem_Ico] at hk; omega
    · intro k hk
      simp only [Finset.mem_Ico] at hk
      exact (hsym k (by omega)).symm
  rw [hlow, hhigh]
  ring

/-- Weighted rFFT trace identity for even `m = 2 * p` (`p ≥ 1`):
`λ_0 + 2 ∑_{k=1}^{p-1} λ_k + λ_p = m * c[0]`.
(Matches `gp_bank.py::_adaptive_circulant_eigvals`; `gp.py::SpectralGPNode._sample_rq_circulant` applies the same
`even_rfft_weighted_sum` weights to the **already-clamped** spectrum `max 0 λ_k`, yielding
`posMass / m` for unit-variance renormalization rather than the unclipped trace `c[0]`.) -/
theorem circEig_weighted_rfft_sum_even {p : ℕ} (hp : 0 < p) {c : Fin (2 * p) → ℝ}
    (hsym : IsCircSymm (2 * p) (by omega) c) :
    circEig (2 * p) c 0 +
      2 * (∑ k ∈ Finset.Ico 1 p, circEig (2 * p) c k) +
      circEig (2 * p) c p = (2 * p : ℝ) * c ⟨0, by omega⟩ := by
  rw [even_rfft_weighted_sum hp (circEig (2 * p) c) (fun k hk => circEig_conj_symm (2 * p) c hk)]
  have h := circEig_sum_eq_m_mul_c0 (by omega : 0 < 2 * p) hsym
  push_cast at h
  exact h

/-- Add nugget `σ²` to `c[0]`. -/
def addNugget {m : ℕ} (c : Fin m → ℝ) (σsq : ℝ) (j : Fin m) : ℝ :=
  if j.val = 0 then c j + σsq else c j

theorem addNugget_symm {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (σsq : ℝ) :
    IsCircSymm m hm (addNugget c σsq) := by
  intro j
  unfold addNugget
  by_cases hj : j.val = 0
  · have hjeq : j = ⟨0, hm⟩ := Fin.ext hj
    simp [hjeq]
  · have hrev_ne : (m - j.val) % m ≠ 0 := by
      have : (m - j.val) % m = m - j.val := Nat.mod_eq_of_lt (by omega)
      omega
    simp [hj, hrev_ne, hsym j]

/-- Adding `σ²` to `c[0]` shifts every circulant eigenvalue uniformly by `+σ²`. -/
theorem circEig_add_nugget {m : ℕ} (hm : 0 < m) (c : Fin m → ℝ) (σsq : ℝ) (k : ℕ) :
    circEig m (addNugget c σsq) k = circEig m c k + σsq := by
  unfold circEig addNugget
  have hterm (j : Fin m) :
      (if j.val = 0 then c j + σsq else c j) * Real.cos (2 * Real.pi * (k * j.val : ℝ) / m) =
        c j * Real.cos (2 * Real.pi * (k * j.val : ℝ) / m) + if j.val = 0 then σsq else 0 := by
    by_cases hj : j.val = 0
    · simp [hj]
    · simp [hj]
  simp_rw [hterm, Finset.sum_add_distrib]
  congr 1
  have hzero :
      ∑ j : Fin m, (if j.val = 0 then σsq else 0) =
        ∑ j : Fin m, (if j = ⟨0, hm⟩ then σsq else 0) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [Fin.ext_iff]
  rw [hzero]
  simp

/-- **Non-PSD Circulant Counterexample:** even for a valid RBF kernel `r(k) = (4/5)^(k^2)`
with `T = 2, m = 4` (satisfying Wood–Chan `m ≥ max 1 (2 * (T - 1))` and `m ≥ T`),
eigenvalue `λ_2 = 1 - 2 * (4/5) + (4/5)^4 = -0.1904 < 0` and the circulant embedding is NOT PSD. -/
theorem non_psd_circulant_counterexample :
    let r : ℕ → ℝ := fun k => (4 / 5 : ℝ) ^ (k ^ 2)
    max 1 (2 * (2 - 1)) ≤ 4 ∧ (2 : ℕ) ≤ 4 ∧
      circEig 4 (circulantFirstRow 4 r) 2 = -(119 / 625 : ℝ) ∧
      circEig 4 (circulantFirstRow 4 r) 2 < 0 ∧
      ¬ (circulantEmbed 4 r).PosSemidef := by
  dsimp only
  let r : ℕ → ℝ := fun k => (4 / 5 : ℝ) ^ (k ^ 2)
  have heig : circEig 4 (circulantFirstRow 4 r) 2 = -(119 / 625 : ℝ) := by
    unfold circEig
    rw [Fin.sum_univ_four]
    simp only [circulantFirstRow, Fin.val_zero, Fin.val_one, Fin.val_two]
    have hval3 : (3 : Fin 4).val = 3 := rfl
    rw [hval3]
    simp only [r, show min 0 (4 - 0) = 0 by omega, show min 1 (4 - 1) = 1 by omega,
      show min 2 (4 - 2) = 2 by omega, show min 3 (4 - 3) = 1 by omega]
    have hc0 : Real.cos (2 * Real.pi * (((2 : ℕ) : ℝ) * ((0 : ℕ) : ℝ)) / (4 : ℕ)) = 1 := by simp
    have hc1 : Real.cos (2 * Real.pi * (((2 : ℕ) : ℝ) * ((1 : ℕ) : ℝ)) / (4 : ℕ)) = -1 := by
      have : 2 * Real.pi * (((2 : ℕ) : ℝ) * ((1 : ℕ) : ℝ)) / (4 : ℕ) = Real.pi := by
        push_cast; ring
      rw [this, Real.cos_pi]
    have hc2 : Real.cos (2 * Real.pi * (((2 : ℕ) : ℝ) * ((2 : ℕ) : ℝ)) / (4 : ℕ)) = 1 := by
      have : 2 * Real.pi * (((2 : ℕ) : ℝ) * ((2 : ℕ) : ℝ)) / (4 : ℕ) = 2 * Real.pi := by
        push_cast; ring
      rw [this, Real.cos_two_pi]
    have hc3 : Real.cos (2 * Real.pi * (((2 : ℕ) : ℝ) * ((3 : ℕ) : ℝ)) / (4 : ℕ)) = -1 := by
      have : 2 * Real.pi * (((2 : ℕ) : ℝ) * ((3 : ℕ) : ℝ)) / (4 : ℕ) = Real.pi + 2 * Real.pi := by
        push_cast; ring
      rw [this, Real.cos_add_two_pi, Real.cos_pi]
    rw [hc0, hc1, hc2, hc3]
    norm_num
  have hneg : circEig 4 (circulantFirstRow 4 r) 2 < 0 := by linarith
  have hnot_psd : ¬ (circulantEmbed 4 r).PosSemidef := by
    intro hpsd
    let v : Fin 4 → ℝ := ![1, -1, 1, -1]
    have hnn : 0 ≤ star v ⬝ᵥ (circulantEmbed 4 r *ᵥ v) := hpsd.dotProduct_mulVec_nonneg v
    have hquad : star v ⬝ᵥ (circulantEmbed 4 r *ᵥ v) = -(476 / 625 : ℝ) := by
      simp only [dotProduct, Matrix.mulVec, star_trivial, Fin.sum_univ_four,
        circulantEmbed, Matrix.of_apply, circDist, v, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_two, Matrix.cons_val_three, r]
      norm_num
    linarith
  exact ⟨by omega, by omega, heig, hneg, hnot_psd⟩

/-! ## Entrywise Spectral Clipping Error Bound (`gp_bank.py` `clipped_frac`) -/

/-- PSD circulant matrix reconstructed after clamping eigenvalues to `max 0 λ_k`. -/
noncomputable def clippedCirculant (m : ℕ) (c : Fin m → ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun i j =>
    (1 / (m : ℝ)) *
      ∑ k : Fin m,
        max 0 (circEig m c k.val) *
          Real.cos (2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m))

/-- Spectral clipping always produces a positive semidefinite matrix. -/
theorem clippedCirculant_posSemidef {m : ℕ} (hm : 0 < m) (c : Fin m → ℝ) :
    (clippedCirculant m c).PosSemidef := by
  have hcos_eq (k i j : Fin m) :
      Real.cos (2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m)) =
        Real.cos (2 * Real.pi * ((k.val * j.val : ℝ) / m)) *
          Real.cos (2 * Real.pi * ((k.val * i.val : ℝ) / m)) +
        Real.sin (2 * Real.pi * ((k.val * j.val : ℝ) / m)) *
          Real.sin (2 * Real.pi * ((k.val * i.val : ℝ) / m)) := by
    have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
    have hdiff :
        2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m) =
          (2 * Real.pi * ((k.val * j.val : ℝ) / m) -
            2 * Real.pi * ((k.val * i.val : ℝ) / m)) +
          ((if j.val < i.val then (k.val : ℤ) else 0) : ℤ) * (2 * Real.pi) := by
      have hi := i.isLt; have hj := j.isLt
      rw [Nat.cast_mul]
      rcases lt_or_ge j.val i.val with hji | hji
      · have hmod : (j.val + m - i.val) % m = j.val + m - i.val := Nat.mod_eq_of_lt (by omega)
        have hcast : (((j.val + m - i.val) % m : ℕ) : ℝ) = (j.val : ℝ) + (m : ℝ) - (i.val : ℝ) := by
          rw [hmod, Nat.cast_sub (by omega), Nat.cast_add]
        rw [hcast, ite_eq_left hji]
        field_simp [hm_ne]; push_cast; ring
      · have hmod : (j.val + m - i.val) % m = j.val - i.val := by
          have : j.val + m - i.val = (j.val - i.val) + m := by omega
          rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        have hcast : (((j.val + m - i.val) % m : ℕ) : ℝ) = (j.val : ℝ) - (i.val : ℝ) := by
          rw [hmod, Nat.cast_sub hji]
        rw [hcast, ite_eq_right (not_lt.mpr hji)]
        field_simp [hm_ne]; push_cast; ring
    rw [hdiff, Real.cos_add_int_mul_two_pi, Real.cos_sub]
  have hgram :
      clippedCirculant m c =
        (1 / (m : ℝ)) •
          ∑ k : Fin m,
            max 0 (circEig m c k.val) •
              ((Matrix.of fun (_ : Fin 1) i =>
                  Real.cos (2 * Real.pi * ((k.val * i.val : ℝ) / m)))ᵀ *
                (Matrix.of fun (_ : Fin 1) i =>
                  Real.cos (2 * Real.pi * ((k.val * i.val : ℝ) / m))) +
               (Matrix.of fun (_ : Fin 1) i =>
                  Real.sin (2 * Real.pi * ((k.val * i.val : ℝ) / m)))ᵀ *
                (Matrix.of fun (_ : Fin 1) i =>
                  Real.sin (2 * Real.pi * ((k.val * i.val : ℝ) / m)))) := by
    ext i j
    simp only [clippedCirculant, Matrix.of_apply, Matrix.smul_apply, Matrix.sum_apply,
      Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_one, smul_eq_mul]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [hcos_eq k i j]
    ring
  rw [hgram]
  refine (Matrix.posSemidef_sum Finset.univ fun k _ => ?_).smul (by positivity)
  exact ((psd_transpose_mul_self _).add (psd_transpose_mul_self _)).smul (le_max_left 0 _)

/-- Total positive spectral mass `∑_k max 0 λ_k`. -/
noncomputable def posMass (m : ℕ) (c : Fin m → ℝ) : ℝ :=
  ∑ k : Fin m, max 0 (circEig m c k.val)

/-- Total negative spectral mass `∑_k max 0 (-λ_k)`. -/
noncomputable def negMass (m : ℕ) (c : Fin m → ℝ) : ℝ :=
  ∑ k : Fin m, max 0 (-circEig m c k.val)

theorem posMass_nonneg (m : ℕ) (c : Fin m → ℝ) : 0 ≤ posMass m c :=
  Finset.sum_nonneg fun _ _ => le_max_left _ _

theorem negMass_nonneg (m : ℕ) (c : Fin m → ℝ) : 0 ≤ negMass m c :=
  Finset.sum_nonneg fun _ _ => le_max_left _ _

theorem posMass_add_negMass (m : ℕ) (c : Fin m → ℝ) :
    posMass m c + negMass m c = ∑ k : Fin m, |circEig m c k.val| := by
  unfold posMass negMass
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : 0 ≤ circEig m c k.val
  · rw [max_eq_right h, max_eq_left (by linarith), abs_of_nonneg h]; ring
  · have hlt : circEig m c k.val ≤ 0 := le_of_not_ge h
    rw [max_eq_left hlt, max_eq_right (by linarith), abs_of_nonpos hlt]; ring

theorem posMass_sub_negMass {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) :
    posMass m c - negMass m c = (m : ℝ) * c ⟨0, hm⟩ := by
  rw [← circEig_sum_eq_m_mul_c0 hm hsym]
  unfold posMass negMass
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : 0 ≤ circEig m c k.val
  · rw [max_eq_right h, max_eq_left (by linarith)]; ring
  · have hlt : circEig m c k.val ≤ 0 := le_of_not_ge h
    rw [max_eq_left hlt, max_eq_right (by linarith)]; ring

/-- For even `m = 2 * p`, `negMass` equals the exact weighted rFFT sum computed in `gp_bank.py`. -/
theorem negMass_even_rfft {p : ℕ} (hp : 0 < p) (c : Fin (2 * p) → ℝ) :
    max 0 (-circEig (2 * p) c 0) +
      2 * (∑ k ∈ Finset.Ico 1 p, max 0 (-circEig (2 * p) c k)) +
      max 0 (-circEig (2 * p) c p) = negMass (2 * p) c :=
  even_rfft_weighted_sum hp (fun k => max 0 (-circEig (2 * p) c k)) fun k hk => by
    rw [circEig_conj_symm (2 * p) c hk]

/-- For even `m = 2 * p`, `posMass + negMass` equals the exact weighted rFFT `tot_mass` in `gp_bank.py`. -/
theorem totMass_even_rfft {p : ℕ} (hp : 0 < p) (c : Fin (2 * p) → ℝ) :
    |circEig (2 * p) c 0| +
      2 * (∑ k ∈ Finset.Ico 1 p, |circEig (2 * p) c k|) +
      |circEig (2 * p) c p| = posMass (2 * p) c + negMass (2 * p) c := by
  rw [posMass_add_negMass]
  exact even_rfft_weighted_sum hp (fun k => |circEig (2 * p) c k|) fun k hk => by
    rw [circEig_conj_symm (2 * p) c hk]

/-- **Entrywise Spectral Clipping Error Bound:** replacing `λ_k` by `max 0 λ_k` perturbs every
covariance entry by at most `(1 / m) * ∑_k max 0 (-λ_k)`. -/
theorem spectral_clipping_entrywise_error {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (i j : Fin m) :
    |clippedCirculant m c i j - c ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩| ≤
      (1 / (m : ℝ)) * negMass m c := by
  let d : Fin m := ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩
  rw [← circulant_idft_eq_entry hm hsym d]
  have hdiff :
      clippedCirculant m c i j -
        (1 / (m : ℝ)) *
          ∑ k : Fin m, circEig m c k.val * Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m)) =
      (1 / (m : ℝ)) *
        ∑ k : Fin m, max 0 (-circEig m c k.val) *
          Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m)) := by
    simp only [clippedCirculant, Matrix.of_apply, ← mul_sub, ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    have hmax : max 0 (circEig m c k.val) - circEig m c k.val = max 0 (-circEig m c k.val) := by
      by_cases h : 0 ≤ circEig m c k.val
      · rw [max_eq_right h, max_eq_left (by linarith)]; ring
      · have hlt : circEig m c k.val ≤ 0 := le_of_not_ge h
        rw [max_eq_left hlt, max_eq_right (by linarith)]; ring
    calc
      max 0 (circEig m c k.val) *
            Real.cos (2 * Real.pi * (((k.val * ((j.val + m - i.val) % m) : ℕ) : ℝ) / m)) -
          circEig m c k.val * Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m))
        = (max 0 (circEig m c k.val) - circEig m c k.val) *
            Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m)) := by
            simp only [d, Nat.cast_mul]; ring
      _ = max 0 (-circEig m c k.val) *
            Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m)) := by rw [hmax]
  rw [hdiff, abs_mul,
    abs_of_nonneg (by positivity : 0 ≤ (1 / (m : ℝ)))]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  calc
    |∑ k : Fin m, max 0 (-circEig m c k.val) *
        Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m))|
      ≤ ∑ k : Fin m,
          |max 0 (-circEig m c k.val) * Real.cos (2 * Real.pi * ((k.val * d.val : ℝ) / m))| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k : Fin m, max 0 (-circEig m c k.val) := by
          refine Finset.sum_le_sum fun k _ => ?_
          rw [abs_mul, abs_of_nonneg (le_max_left _ _)]
          simpa using mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) (le_max_left 0 _)

/-- Whenever `r_0 = c[0] > 0`, `f = negMass / (posMass + negMass)` satisfies `0 ≤ f < 1/2`. -/
theorem clipped_frac_lt_half {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (hr0 : 0 < c ⟨0, hm⟩) :
    let f := negMass m c / (posMass m c + negMass m c)
    0 ≤ f ∧ f < 1 / 2 := by
  dsimp only
  have hsub := posMass_sub_negMass hm hsym
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hneg_nn : 0 ≤ negMass m c := negMass_nonneg m c
  have htot_pos : 0 < posMass m c + negMass m c := by nlinarith
  refine ⟨div_nonneg hneg_nn htot_pos.le, ?_⟩
  rw [div_lt_div_iff₀ htot_pos (by norm_num : (0 : ℝ) < 2)]
  nlinarith

/-- Exact algebraic identity linking `f = negMass / (posMass + negMass)` to mean clipped spectral mass:
when `r_0 = c[0] > 0` and `f < 1/2`, `(1 / m) * negMass = f * r_0 / (1 - 2 * f)`. -/
theorem neg_mass_eq_clipped_frac_of_lt_half {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c)
    (hr0 : 0 < c ⟨0, hm⟩)
    (_hf_lt : negMass m c / (posMass m c + negMass m c) < 1 / 2) :
    let f := negMass m c / (posMass m c + negMass m c)
    (1 / (m : ℝ)) * negMass m c = f * c ⟨0, hm⟩ / (1 - 2 * f) := by
  dsimp only
  have hsub := posMass_sub_negMass hm hsym
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hneg_nn : 0 ≤ negMass m c := negMass_nonneg m c
  have htot_pos : 0 < posMass m c + negMass m c := by nlinarith
  have htot_ne : posMass m c + negMass m c ≠ 0 := ne_of_gt htot_pos
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hr0_eq : c ⟨0, hm⟩ = (posMass m c - negMass m c) / (m : ℝ) := by
    field_simp [hm_ne]; linarith
  have hsub_pos : 0 < posMass m c - negMass m c := by nlinarith
  have hden_eq : 1 - 2 * (negMass m c / (posMass m c + negMass m c)) =
      (posMass m c - negMass m c) / (posMass m c + negMass m c) := by
    field_simp [htot_ne]; ring
  rw [hr0_eq, hden_eq]
  have hpn_ne : posMass m c - negMass m c ≠ 0 := ne_of_gt hsub_pos
  field_simp [htot_ne, hm_ne, hpn_ne]

/-- Same identity without the redundant `f < 1/2` hypothesis (derived automatically from `r_0 > 0`).
Zero-guard note: `gp_bank.py::_adaptive_circulant_eigvals` uses exact `0.0 if tot_mass == 0.0 else neg_mass / tot_mass`
(no `1e-15` clamp), matching Lean's division convention over all nonnegative scales. -/
theorem neg_mass_eq_clipped_frac_formula {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (hr0 : 0 < c ⟨0, hm⟩) :
    let f := negMass m c / (posMass m c + negMass m c)
    (1 / (m : ℝ)) * negMass m c = f * c ⟨0, hm⟩ / (1 - 2 * f) :=
  neg_mass_eq_clipped_frac_of_lt_half hm hsym hr0 (clipped_frac_lt_half hm hsym hr0).2

/-- Combined entrywise covariance error bound for an **unmodulated**, un-renormalized circulant
embedding directly in terms of `f = negMass / (posMass + negMass)` (matching `gp_bank.py`'s
`wood_chan` `clipped_frac` with exact zero-guard; note that `_draw_from_circulant_eigvals`
covariance equivalence in `float64` is verified numerically by `pytest`). -/
theorem spectral_clipping_error_le_frac {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (hr0 : 0 < c ⟨0, hm⟩) (i j : Fin m) :
    let f := negMass m c / (posMass m c + negMass m c)
    |clippedCirculant m c i j - c ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩| ≤
      f * c ⟨0, hm⟩ / (1 - 2 * f) := by
  dsimp only
  rw [← neg_mass_eq_clipped_frac_formula hm hsym hr0]
  exact spectral_clipping_entrywise_error hm hsym i j

/-- Leading `T × T` Toeplitz block error bound combining `wood_chan_exact` and
`spectral_clipping_error_le_frac` (for `m ≥ max 1 (2 * (T - 1))` and `r 0 > 0`). -/
theorem spectral_clipping_toeplitz_error_le_frac (r : ℕ → ℝ) {T m : ℕ}
    (hm_embed : max 1 (2 * (T - 1)) ≤ m) (hr0 : 0 < r 0)
    (i j : Fin T) :
    let c := circulantFirstRow m r
    let f := negMass m c / (posMass m c + negMass m c)
    |clippedCirculant m c
        (Fin.castLE (by omega : T ≤ m) i) (Fin.castLE (by omega : T ≤ m) j) -
        toeplitzMat T r i j| ≤
      f * r 0 / (1 - 2 * f) := by
  dsimp only
  have hm : 0 < m := lt_of_lt_of_le Nat.zero_lt_one (le_trans (le_max_left _ _) hm_embed)
  have hsym := circulantFirstRow_symm m r hm
  have hc0 : circulantFirstRow m r ⟨0, hm⟩ = r 0 := by simp [circulantFirstRow]
  have hwc := wood_chan_exact r hm_embed i.isLt j.isLt
  have hent := circulantEmbed_eq_firstRow m r hm
    (Fin.castLE (by omega : T ≤ m) i) (Fin.castLE (by omega : T ≤ m) j)
  simp only [Fin.val_castLE] at hent
  have hsub : toeplitzMat T r i j =
      circulantFirstRow m r ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩ := by
    rw [← hent]
    exact hwc.symm
  rw [hsub]
  have herr := spectral_clipping_error_le_frac hm hsym (by rwa [hc0])
    (Fin.castLE (by omega : T ≤ m) i) (Fin.castLE (by omega : T ≤ m) j)
  dsimp only at herr
  rw [hc0] at herr
  have hfin : (⟨((Fin.castLE (by omega : T ≤ m) j).val + m -
      (Fin.castLE (by omega : T ≤ m) i).val) % m, Nat.mod_lt _ hm⟩ : Fin m) =
      ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩ := by
    ext; simp [Fin.val_castLE]
  rw [hfin] at herr
  exact herr

/-- Basis-modulated clipping error propagation (for `gp_bank.py::_sample_basis_modulated`):
if `|E_{i, j}| ≤ err`, then `|((Fᵀ F) ⊙ E)_{i, j}| ≤ √(q_i q_j) · err` by Cauchy–Schwarz,
where `q_i = ∑_r F_{r, i}^2`. -/
theorem modulated_clipping_entrywise_error {R T : ℕ}
    (F : Matrix (Fin R) (Fin T) ℝ) (E : Matrix (Fin T) (Fin T) ℝ) {err : ℝ}
    (hE : ∀ i j, |E i j| ≤ err) (i j : Fin T) :
    |((Fᵀ * F) ⊙ E) i j| ≤
      Real.sqrt (basisDiagNormSq F i * basisDiagNormSq F j) * err := by
  simp only [Matrix.hadamard_apply, Matrix.mul_apply, Matrix.transpose_apply, abs_mul]
  have hcs :
      |∑ r : Fin R, F r i * F r j| ≤
        Real.sqrt (basisDiagNormSq F i * basisDiagNormSq F j) := by
    have hsq := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun r => F r i) (fun r => F r j)
    have hnn : 0 ≤ basisDiagNormSq F i * basisDiagNormSq F j :=
      mul_nonneg (basisDiagNormSq_nonneg F i) (basisDiagNormSq_nonneg F j)
    have habs_sq : (|∑ r : Fin R, F r i * F r j|) ^ 2 ≤
        (Real.sqrt (basisDiagNormSq F i * basisDiagNormSq F j)) ^ 2 := by
      rw [sq_abs, Real.sq_sqrt hnn]
      exact hsq
    nlinarith [abs_nonneg (∑ r : Fin R, F r i * F r j),
      Real.sqrt_nonneg (basisDiagNormSq F i * basisDiagNormSq F j)]
  exact mul_le_mul hcs (hE i j) (abs_nonneg _) (Real.sqrt_nonneg _)

/-- Unit-variance renormalized clipping error bound (mirrors `gp.py::SpectralGPNode._sample_rq_circulant`):
for a unit-variance correlation row (`c[0] = 1` and `|c[d]| ≤ 1`), dividing the
clamped circulant by `full_var = posMass / m` yields entrywise error at most `2 * f / (1 - f)`. -/
theorem rq_renorm_clipping_error_le_frac {m : ℕ} (hm : 0 < m) {c : Fin m → ℝ}
    (hsym : IsCircSymm m hm c) (hr0 : c ⟨0, hm⟩ = 1) (hcorr : ∀ d : Fin m, |c d| ≤ 1)
    (i j : Fin m) :
    let f := negMass m c / (posMass m c + negMass m c)
    let fullVar := posMass m c / (m : ℝ)
    |clippedCirculant m c i j / fullVar - c ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩| ≤
      2 * f / (1 - f) := by
  dsimp only
  let d : Fin m := ⟨(j.val + m - i.val) % m, Nat.mod_lt _ hm⟩
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hsub := posMass_sub_negMass hm hsym
  rw [hr0, mul_one] at hsub
  have hneg_nn : 0 ≤ negMass m c := negMass_nonneg m c
  have hpos_pos : 0 < posMass m c := by linarith
  have hpos_ne : posMass m c ≠ 0 := ne_of_gt hpos_pos
  have htot_pos : 0 < posMass m c + negMass m c := by linarith
  have htot_ne : posMass m c + negMass m c ≠ 0 := ne_of_gt htot_pos
  have hfv_pos : 0 < posMass m c / (m : ℝ) := div_pos hpos_pos hm_pos
  have hclip_err : |clippedCirculant m c i j - c d| ≤ negMass m c / (m : ℝ) := by
    simpa [one_div, div_eq_mul_inv, mul_comm] using spectral_clipping_entrywise_error hm hsym i j
  have hrew :
      clippedCirculant m c i j / (posMass m c / (m : ℝ)) - c d =
        (clippedCirculant m c i j - c d) / (posMass m c / (m : ℝ)) +
          c d * (1 - posMass m c / (m : ℝ)) / (posMass m c / (m : ℝ)) := by
    field_simp [ne_of_gt hfv_pos]
    ring
  have h1_sub : |1 - posMass m c / (m : ℝ)| = negMass m c / (m : ℝ) := by
    have heq : 1 - posMass m c / (m : ℝ) = -(negMass m c / (m : ℝ)) := by
      field_simp [hm_ne]; linarith
    rw [heq, abs_neg, abs_of_nonneg (div_nonneg hneg_nn hm_pos.le)]
  have hbound :
      |clippedCirculant m c i j / (posMass m c / (m : ℝ)) - c d| ≤
        2 * negMass m c / posMass m c := by
    rw [hrew]
    calc
      |(clippedCirculant m c i j - c d) / (posMass m c / (m : ℝ)) +
          c d * (1 - posMass m c / (m : ℝ)) / (posMass m c / (m : ℝ))|
        ≤ |(clippedCirculant m c i j - c d) / (posMass m c / (m : ℝ))| +
            |c d * (1 - posMass m c / (m : ℝ)) / (posMass m c / (m : ℝ))| := abs_add_le _ _
      _ = |clippedCirculant m c i j - c d| / (posMass m c / (m : ℝ)) +
            |c d| * |1 - posMass m c / (m : ℝ)| / (posMass m c / (m : ℝ)) := by
            rw [abs_div (clippedCirculant m c i j - c d), abs_div (c d * _),
              abs_mul, abs_of_pos hfv_pos]
      _ ≤ (negMass m c / (m : ℝ)) / (posMass m c / (m : ℝ)) +
            1 * (negMass m c / (m : ℝ)) / (posMass m c / (m : ℝ)) := by
            rw [h1_sub]
            exact add_le_add
              (div_le_div_of_nonneg_right hclip_err hfv_pos.le)
              (div_le_div_of_nonneg_right
                (mul_le_mul_of_nonneg_right (hcorr d) (div_nonneg hneg_nn hm_pos.le))
                hfv_pos.le)
      _ = 2 * negMass m c / posMass m c := by
            field_simp [hm_ne, hpos_ne]; ring
  have hfrac_eq :
      2 * (negMass m c / (posMass m c + negMass m c)) /
          (1 - negMass m c / (posMass m c + negMass m c)) =
        2 * negMass m c / posMass m c := by
    have hden_eq : 1 - negMass m c / (posMass m c + negMass m c) =
        posMass m c / (posMass m c + negMass m c) := by
      field_simp [htot_ne]; ring
    rw [hden_eq]
    field_simp [htot_ne, hpos_ne]
  rw [hfrac_eq]
  exact hbound

/-! ## Linear FFT Convolution (`FFTArmaNode`) & Direct Causal FIR (`CausalKernelCouplingNode`) -/

/-- Zero-pad a signal to length `T` (vanishes for all indices `k ≥ T`). -/
def zeroPad (T : ℕ) (f : ℕ → ℝ) (k : ℕ) : ℝ :=
  if k < T then f k else 0

/-- Length-`m` cyclic convolution `(a ⊛_m b)[t] = ∑_{k=0}^{m-1} a[k] b[(t + m - k) mod m]`. -/
def cyclicConv (m : ℕ) (a b : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ k ∈ Finset.range m, a k * b ((t + m - k) % m)

/-- Exact causal linear convolution `(h * x)[t] = ∑_{k=0}^t h[k] x[t - k]`. -/
def causalLinearConv (h x : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ k ∈ Finset.range (t + 1), h k * x (t - k)

/-- **Zero-Padded Cyclic Convolution = Exact Causal Linear Convolution:**
whenever `m ≥ 2 * T - 1`, circular wrap-around into `[0, T)` is impossible. -/
theorem cyclicConv_zeroPad_eq_causalLinearConv {T m : ℕ} (hm : 2 * T - 1 ≤ m)
    (h x : ℕ → ℝ) {t : ℕ} (ht : t < T) :
    cyclicConv m (zeroPad T h) (zeroPad T x) t = causalLinearConv h x t := by
  unfold cyclicConv causalLinearConv
  have hsub : t + 1 ≤ m := by omega
  have hzero_outside :
      ∑ k ∈ Finset.range m, zeroPad T h k * zeroPad T x ((t + m - k) % m) =
        ∑ k ∈ Finset.range (t + 1), zeroPad T h k * zeroPad T x ((t + m - k) % m) := by
    symm
    refine Finset.sum_subset (Finset.range_mono hsub) fun k hk hknot => ?_
    simp only [Finset.mem_range] at hk hknot
    by_cases hkT : k < T
    · have hidx_eq : (t + m - k) % m = t + m - k := Nat.mod_eq_of_lt (by omega)
      have hidx_ge : T ≤ t + m - k := by omega
      simp [zeroPad, hidx_eq, not_lt.mpr hidx_ge]
    · simp [zeroPad, hkT]
  rw [hzero_outside]
  refine Finset.sum_congr rfl fun k hk => ?_
  simp only [Finset.mem_range] at hk
  have hidx_eq : (t + m - k) % m = t - k := by
    have : t + m - k = (t - k) + m := by omega
    rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  simp [zeroPad, hidx_eq, show k < T by omega, show t - k < T by omega]

/-- Corollary matching `FFTArmaNode`'s `fft_len >= 2 * total_len` guard. -/
theorem fftArma_no_wrap_around {T m : ℕ} (hm : 2 * T ≤ m)
    (h x : ℕ → ℝ) {t : ℕ} (ht : t < T) :
    cyclicConv m (zeroPad T h) (zeroPad T x) t = causalLinearConv h x t :=
  cyclicConv_zeroPad_eq_causalLinearConv (by omega) h x ht

/-- Discrete convolution theorem: complex DFT maps length-`m` cyclic convolution to pointwise multiplication. -/
theorem dft_cyclicConv_eq_mul {m : ℕ} (hm : 0 < m) (a b : ℕ → ℝ) (freq : ℕ) :
    (∑ t ∈ Finset.range m,
      (cyclicConv m a b t : ℂ) *
        Complex.exp (-2 * Real.pi * Complex.I * ((freq * t : ℝ) / m : ℝ))) =
    (∑ k ∈ Finset.range m,
      (a k : ℂ) * Complex.exp (-2 * Real.pi * Complex.I * ((freq * k : ℝ) / m : ℝ))) *
    (∑ j ∈ Finset.range m,
      (b j : ℂ) * Complex.exp (-2 * Real.pi * Complex.I * ((freq * j : ℝ) / m : ℝ))) := by
  unfold cyclicConv
  simp_rw [Complex.ofReal_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k hk => ?_
  simp only [Finset.mem_range] at hk
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  rw [Finset.mul_sum]
  refine Finset.sum_bij (fun t _ => (t + m - k) % m) ?_ ?_ ?_ ?_
  · intro t _; simp only [Finset.mem_range]; exact Nat.mod_lt _ hm
  · intro t₁ ht₁ t₂ ht₂ heq
    simp only [Finset.mem_range] at ht₁ ht₂
    by_cases h1 : k ≤ t₁ <;> by_cases h2 : k ≤ t₂
    · have e1 : (t₁ + m - k) % m = t₁ - k := by
        rw [show t₁ + m - k = (t₁ - k) + m by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      have e2 : (t₂ + m - k) % m = t₂ - k := by
        rw [show t₂ + m - k = (t₂ - k) + m by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      omega
    · have e1 : (t₁ + m - k) % m = t₁ - k := by
        rw [show t₁ + m - k = (t₁ - k) + m by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      have e2 : (t₂ + m - k) % m = t₂ + m - k := Nat.mod_eq_of_lt (by omega)
      omega
    · have e1 : (t₁ + m - k) % m = t₁ + m - k := Nat.mod_eq_of_lt (by omega)
      have e2 : (t₂ + m - k) % m = t₂ - k := by
        rw [show t₂ + m - k = (t₂ - k) + m by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      omega
    · have e1 : (t₁ + m - k) % m = t₁ + m - k := Nat.mod_eq_of_lt (by omega)
      have e2 : (t₂ + m - k) % m = t₂ + m - k := Nat.mod_eq_of_lt (by omega)
      omega
  · intro j hj
    simp only [Finset.mem_range] at hj
    refine ⟨(j + k) % m, Finset.mem_range.mpr (Nat.mod_lt _ hm), ?_⟩
    by_cases hjk : j + k < m
    · rw [Nat.mod_eq_of_lt hjk]
      rw [show j + k + m - k = j + m by omega, Nat.add_mod_right, Nat.mod_eq_of_lt hj]
    · have hmod : (j + k) % m = j + k - m := by
        have hjk_lt : j + k - m < m := by omega
        have heq_jk : j + k = (j + k - m) + m := by omega
        conv_lhs => rw [heq_jk]
        rw [Nat.add_mod_right, Nat.mod_eq_of_lt hjk_lt]
      rw [hmod]
      have hsub_eq : j + k - m + m - k = j := by omega
      rw [hsub_eq, Nat.mod_eq_of_lt hj]
  · intro t ht
    simp only [Finset.mem_range] at ht
    have hexp_eq :
        Complex.exp (-2 * Real.pi * Complex.I * (((freq * t : ℝ) / m : ℝ))) =
          Complex.exp (-2 * Real.pi * Complex.I * (((freq * k : ℝ) / m : ℝ))) *
          Complex.exp (-2 * Real.pi * Complex.I *
            (((freq * (((t + m - k) % m : ℕ) : ℝ)) / m : ℝ))) := by
      rw [← Complex.exp_add]
      have hphase :
          -2 * Real.pi * Complex.I * (((freq * t : ℝ) / m : ℝ)) =
          (-2 * Real.pi * Complex.I * (((freq * k : ℝ) / m : ℝ)) +
            -2 * Real.pi * Complex.I * (((freq * (((t + m - k) % m : ℕ) : ℝ)) / m : ℝ))) +
          ((if t < k then (freq : ℤ) else (0 : ℤ) : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
        by_cases htk : t < k
        · have hm' : (t + m - k) % m = t + m - k := Nat.mod_eq_of_lt (by omega)
          have hcast : ((t + m - k : ℕ) : ℝ) = (t : ℝ) + (m : ℝ) - (k : ℝ) := by
            rw [Nat.cast_sub (by omega), Nat.cast_add]
          rw [hm', hcast, ite_eq_left htk]
          push_cast; field_simp [hm_ne]; ring
        · have hm' : (t + m - k) % m = t - k := by
            rw [show t + m - k = (t - k) + m by omega, Nat.add_mod_right,
              Nat.mod_eq_of_lt (by omega)]
          have hcast : ((t - k : ℕ) : ℝ) = (t : ℝ) - (k : ℝ) := Nat.cast_sub (by omega)
          rw [hm', hcast, ite_eq_right htk]
          push_cast; field_simp [hm_ne]; ring
      rw [hphase, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]
    push_cast
    rw [show -2 * ↑Real.pi * Complex.I * (↑freq * ↑t / ↑m) =
        -2 * ↑Real.pi * Complex.I * ↑((freq * t : ℝ) / m) by push_cast; ring, hexp_eq]
    push_cast
    ring

/-- General (non-symmetric) complex DFT/IDFT round-trip for length `m ≥ 1`. -/
theorem idft_dft_eq {m : ℕ} (hm : 0 < m) (f : ℕ → ℂ) {t : ℕ} (ht : t < m) :
    (1 / (m : ℂ)) *
      ∑ freq ∈ Finset.range m,
        (∑ j ∈ Finset.range m,
          f j * Complex.exp (-2 * Real.pi * Complex.I * ((freq * j : ℝ) / m : ℝ))) *
        Complex.exp (2 * Real.pi * Complex.I * ((freq * t : ℝ) / m : ℝ)) =
      f t := by
  have hm_ne : (m : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hm)
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  have hinner (j : ℕ) (hj : j ∈ Finset.range m) :
      ∑ freq ∈ Finset.range m,
        f j * Complex.exp (-2 * Real.pi * Complex.I * ((freq * j : ℝ) / m : ℝ)) *
          Complex.exp (2 * Real.pi * Complex.I * ((freq * t : ℝ) / m : ℝ)) =
      if j = t then (m : ℂ) * f j else 0 := by
    simp only [Finset.mem_range] at hj
    have hrew (freq : ℕ) :
        f j * Complex.exp (-2 * Real.pi * Complex.I * ((freq * j : ℝ) / m : ℝ)) *
          Complex.exp (2 * Real.pi * Complex.I * ((freq * t : ℝ) / m : ℝ)) =
        f j * Complex.exp (2 * Real.pi * Complex.I *
          ((freq : ℝ) * (((t : ℤ) - (j : ℤ) : ℤ) : ℝ) / m : ℝ)) := by
      rw [mul_assoc, ← Complex.exp_add]
      congr 2
      push_cast
      ring
    simp_rw [hrew, ← Finset.mul_sum]
    have hfin :
        ∑ freq ∈ Finset.range m,
          Complex.exp (2 * Real.pi * Complex.I *
            ((freq : ℝ) * (((t : ℤ) - (j : ℤ) : ℤ) : ℝ) / m : ℝ)) =
        ∑ freq : Fin m,
          Complex.exp (2 * Real.pi * Complex.I *
            ((freq.val : ℝ) * (((t : ℤ) - (j : ℤ) : ℤ) : ℝ) / m : ℝ)) :=
      (Fin.sum_univ_eq_sum_range _ m).symm
    rw [hfin, sum_roots_of_unity hm ((t : ℤ) - (j : ℤ))]
    have hiff : m ∣ ((t : ℤ) - (j : ℤ)).natAbs ↔ j = t := by
      constructor
      · intro hdvd
        have hlt : ((t : ℤ) - (j : ℤ)).natAbs < m := by omega
        have hzero : ((t : ℤ) - (j : ℤ)).natAbs = 0 :=
          Nat.eq_zero_of_dvd_of_lt hdvd hlt
        omega
      · intro hjt; subst hjt; simp
    by_cases hjt : j = t
    · simp [hjt, mul_comm]
    · have hndvd : ¬ m ∣ ((t : ℤ) - (j : ℤ)).natAbs := fun h => hjt (hiff.mp h)
      simp [hndvd, hjt]
  rw [Finset.sum_congr rfl hinner, Finset.sum_ite_eq']
  simp only [Finset.mem_range.mpr ht, ↓reduceIte]
  field_simp [hm_ne]

/-- Full end-to-end FFT linear convolution identity certifying `FFTArmaNode` (`m ≥ 2 * T`):
`IDFT(DFT(zeroPad T h) * DFT(zeroPad T x))[t] = causalLinearConv h x t` for all `t < T`. -/
theorem idft_dft_cyclicConv_zeroPad_eq_causalLinearConv {T m : ℕ}
    (hm_conv : 2 * T - 1 ≤ m) (h x : ℕ → ℝ) {t : ℕ} (ht : t < T) :
    (1 / (m : ℂ)) *
      ∑ freq ∈ Finset.range m,
        ((∑ k ∈ Finset.range m,
            (zeroPad T h k : ℂ) *
              Complex.exp (-2 * Real.pi * Complex.I * ((freq * k : ℝ) / m : ℝ))) *
         (∑ j ∈ Finset.range m,
            (zeroPad T x j : ℂ) *
              Complex.exp (-2 * Real.pi * Complex.I * ((freq * j : ℝ) / m : ℝ)))) *
        Complex.exp (2 * Real.pi * Complex.I * ((freq * t : ℝ) / m : ℝ)) =
      (causalLinearConv h x t : ℂ) := by
  have hm : 0 < m := by omega
  have ht_m : t < m := by omega
  have hconv (freq : ℕ) := dft_cyclicConv_eq_mul hm (zeroPad T h) (zeroPad T x) freq
  simp_rw [← hconv]
  rw [idft_dft_eq hm (fun s => (cyclicConv m (zeroPad T h) (zeroPad T x) s : ℂ)) ht_m]
  exact_mod_cast cyclicConv_zeroPad_eq_causalLinearConv hm_conv h x ht

/-- Bounded time-domain causal FIR equivalence (certifying `CausalKernelCouplingNode`'s
`shared_event_impulse` `unfold` + `einsum` path, which avoids FFT altogether): if `h k = 0`
for all `k ≥ K`, the `K`-tap causal FIR sum equals `causalLinearConv h x t`. -/
theorem firConv_eq_causalLinearConv (K : ℕ) (h x : ℕ → ℝ)
    (hsupp : ∀ k, K ≤ k → h k = 0) (t : ℕ) :
    (∑ k ∈ Finset.range K, if k ≤ t then h k * x (t - k) else 0) = causalLinearConv h x t := by
  unfold causalLinearConv
  rw [← Finset.sum_filter]
  have hfilt : (Finset.range K).filter (· ≤ t) = Finset.range (min K (t + 1)) := by
    ext k; simp only [Finset.mem_filter, Finset.mem_range]; omega
  rw [hfilt]
  refine Finset.sum_subset (Finset.range_mono (Nat.min_le_right K (t + 1))) fun k hk hknot => ?_
  simp only [Finset.mem_range] at hk hknot
  have hkK : K ≤ k := by omega
  simp [hsupp k hkK]

end Aiono.GP
