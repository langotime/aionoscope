module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Shared real-valued clamping and finite-sum inequalities intended for reuse across Aiono proofs. -/
open Finset

@[expose] public section

namespace Aiono

/-- Two-sided clamp `min hi (max lo x)` (matching `torch.clamp` for `lo ≤ hi`, and returning `hi` when `lo > hi`). -/
def clip (lo hi x : ℝ) : ℝ :=
  min hi (max lo x)

theorem clip_le_hi (lo hi x : ℝ) : clip lo hi x ≤ hi :=
  min_le_left hi (max lo x)

theorem lo_le_clip {lo hi : ℝ} (h : lo ≤ hi) (x : ℝ) : lo ≤ clip lo hi x :=
  le_min h (le_max_left lo x)

theorem clip_eq_self {lo hi x : ℝ} (hlo : lo ≤ x) (hhi : x ≤ hi) : clip lo hi x = x := by
  unfold clip
  rw [max_eq_right hlo, min_eq_right hhi]

theorem clip_eq_lo_of_le {lo hi x : ℝ} (h : lo ≤ hi) (hx : x ≤ lo) : clip lo hi x = lo := by
  unfold clip
  rw [max_eq_left hx, min_eq_right h]

theorem clip_eq_hi_of_le {lo hi x : ℝ} (hx : hi ≤ x) : clip lo hi x = hi := by
  unfold clip
  exact min_eq_left (le_trans hx (le_max_right lo x))

theorem clip_idempotent (lo hi x : ℝ) : clip lo hi (clip lo hi x) = clip lo hi x := by
  by_cases h : lo ≤ hi
  · exact clip_eq_self (lo_le_clip h x) (clip_le_hi lo hi x)
  · have hhi : hi ≤ lo := le_of_not_ge h
    have hx : clip lo hi x = hi := by
      unfold clip
      exact min_eq_left (le_trans hhi (le_max_left lo x))
    rw [hx]
    unfold clip
    rw [max_eq_left hhi, min_eq_left hhi]

theorem clip_monotone (lo hi : ℝ) : Monotone (clip lo hi) :=
  fun _ _ hxy => min_le_min_left hi (max_le_max_left lo hxy)

/-- Composing two clamps collapses to a single clamp with clipped inner bounds (unconditional on bound order). -/
theorem clip_comp_clip (lo₁ hi₁ lo₂ hi₂ x : ℝ) :
    clip lo₂ hi₂ (clip lo₁ hi₁ x) = clip (clip lo₂ hi₂ lo₁) (clip lo₂ hi₂ hi₁) x := by
  by_cases h₂ : lo₂ ≤ hi₂
  · by_cases h₁ : lo₁ ≤ hi₁
    · have hord : clip lo₂ hi₂ lo₁ ≤ clip lo₂ hi₂ hi₁ := clip_monotone lo₂ hi₂ h₁
      by_cases hlo : x ≤ lo₁
      · rw [clip_eq_lo_of_le h₁ hlo]
        by_cases hhi₂ : lo₁ ≤ hi₂
        · have hcl : x ≤ clip lo₂ hi₂ lo₁ :=
            le_trans hlo (by unfold clip; rw [min_eq_right (max_le h₂ hhi₂)]; exact le_max_right _ _)
          exact (clip_eq_lo_of_le hord hcl).symm
        · have hhi₂' : hi₂ ≤ lo₁ := le_of_not_ge hhi₂
          have h1 : clip lo₂ hi₂ lo₁ = hi₂ := clip_eq_hi_of_le hhi₂'
          have h2 : clip lo₂ hi₂ hi₁ = hi₂ := clip_eq_hi_of_le (le_trans hhi₂' h₁)
          rw [h1, h2]
          unfold clip
          exact (min_eq_left (le_max_left hi₂ x)).symm
      · have hlo' : lo₁ ≤ x := le_of_not_ge hlo
        by_cases hhi : hi₁ ≤ x
        · have hx1 : clip lo₁ hi₁ x = hi₁ := clip_eq_hi_of_le hhi
          rw [hx1]
          by_cases hlo₂ : lo₂ ≤ hi₁
          · have hch : clip lo₂ hi₂ hi₁ ≤ x := le_trans (le_trans (min_le_right _ _) (by
                rw [max_eq_right hlo₂])) hhi
            exact (clip_eq_hi_of_le hch).symm
          · have hlo₂' : hi₁ ≤ lo₂ := le_of_not_ge hlo₂
            have h1 : clip lo₂ hi₂ lo₁ = lo₂ := clip_eq_lo_of_le h₂ (le_trans h₁ hlo₂')
            have h2 : clip lo₂ hi₂ hi₁ = lo₂ := clip_eq_lo_of_le h₂ hlo₂'
            rw [h1, h2]
            unfold clip
            exact (min_eq_left (le_max_left lo₂ x)).symm
        · have hhi' : x ≤ hi₁ := le_of_not_ge hhi
          rw [clip_eq_self hlo' hhi']
          by_cases hxlo : x ≤ lo₂
          · rw [clip_eq_lo_of_le h₂ hxlo]
            have h1 : clip lo₂ hi₂ lo₁ = lo₂ := clip_eq_lo_of_le h₂ (le_trans hlo' hxlo)
            have hord' : lo₂ ≤ clip lo₂ hi₂ hi₁ := lo_le_clip h₂ hi₁
            rw [h1]
            exact (clip_eq_lo_of_le hord' hxlo).symm
          · have hxlo' : lo₂ ≤ x := le_of_not_ge hxlo
            by_cases hxhi : hi₂ ≤ x
            · rw [clip_eq_hi_of_le hxhi]
              have h2 : clip lo₂ hi₂ hi₁ = hi₂ := clip_eq_hi_of_le (le_trans hxhi hhi')
              rw [h2]
              exact (clip_eq_hi_of_le hxhi).symm
            · have hxhi' : x ≤ hi₂ := le_of_not_ge hxhi
              rw [clip_eq_self hxlo' hxhi']
              have hlo_c : clip lo₂ hi₂ lo₁ ≤ x :=
                le_trans (clip_monotone lo₂ hi₂ hlo') (by rw [clip_eq_self hxlo' hxhi'])
              have hhi_c : x ≤ clip lo₂ hi₂ hi₁ :=
                le_trans (by rw [clip_eq_self hxlo' hxhi']) (clip_monotone lo₂ hi₂ hhi')
              exact (clip_eq_self hlo_c hhi_c).symm
    · have hhi₁ : hi₁ ≤ lo₁ := le_of_not_ge h₁
      have hx : clip lo₁ hi₁ x = hi₁ := by
        unfold clip
        exact min_eq_left (le_trans hhi₁ (le_max_left lo₁ x))
      rw [hx]
      have hord_rev : clip lo₂ hi₂ hi₁ ≤ clip lo₂ hi₂ lo₁ := clip_monotone lo₂ hi₂ hhi₁
      unfold clip
      exact (min_eq_left (le_trans hord_rev (le_max_left _ x))).symm
  · have hhi₂ : hi₂ ≤ lo₂ := le_of_not_ge h₂
    have const_hi₂ (y : ℝ) : clip lo₂ hi₂ y = hi₂ := by
      unfold clip
      exact min_eq_left (le_trans hhi₂ (le_max_left lo₂ y))
    rw [const_hi₂, const_hi₂, const_hi₂]
    unfold clip
    exact (min_eq_left (le_max_left hi₂ x)).symm

/-- Nonnegative affine scaling pushes through `clip`, preserving bound order. -/
theorem mul_clip_add_of_nonneg {a b lo hi x : ℝ} (ha : 0 ≤ a) :
    a * clip lo hi x + b = clip (a * lo + b) (a * hi + b) (a * x + b) := by
  unfold clip
  rw [mul_min_of_nonneg _ _ ha, mul_max_of_nonneg _ _ ha, min_add, max_add]

/-- Nonpositive affine scaling pushes through `clip`, reversing the endpoints. -/
theorem mul_clip_add_of_nonpos {a b lo hi x : ℝ} (ha : a ≤ 0) (h : lo ≤ hi) :
    a * clip lo hi x + b = clip (a * hi + b) (a * lo + b) (a * x + b) := by
  have h1 : a * min hi (max lo x) = max (a * hi) (a * max lo x) := by
    rcases le_total hi (max lo x) with hle | hle
    · rw [min_eq_left hle, max_eq_left (mul_le_mul_of_nonpos_left hle ha)]
    · rw [min_eq_right hle, max_eq_right (mul_le_mul_of_nonpos_left hle ha)]
  have h2 : a * max lo x = min (a * lo) (a * x) := by
    rcases le_total lo x with hle | hle
    · rw [max_eq_right hle, min_eq_right (mul_le_mul_of_nonpos_left hle ha)]
    · rw [max_eq_left hle, min_eq_left (mul_le_mul_of_nonpos_left hle ha)]
  unfold clip
  rw [h1, h2, max_add, min_add]
  have hord : a * hi + b ≤ a * lo + b := by nlinarith
  rw [max_min_distrib_left, max_eq_right hord]

/-- Composition of two clamped affine maps when the outer slope is nonnegative (for the planned two-sided clamped-affine scan). -/
theorem clip_comp_affine_nonneg {a₁ b₁ lo₁ hi₁ a₂ b₂ lo₂ hi₂ : ℝ}
    (ha₂ : 0 ≤ a₂) (x : ℝ) :
    clip lo₂ hi₂ (a₂ * clip lo₁ hi₁ (a₁ * x + b₁) + b₂) =
      clip (clip lo₂ hi₂ (a₂ * lo₁ + b₂)) (clip lo₂ hi₂ (a₂ * hi₁ + b₂))
        ((a₂ * a₁) * x + (a₂ * b₁ + b₂)) := by
  rw [mul_clip_add_of_nonneg ha₂, clip_comp_clip]
  ring_nf

/-- Composition of two clamped affine maps when the outer slope is nonpositive (for the planned two-sided clamped-affine scan). -/
theorem clip_comp_affine_nonpos {a₁ b₁ lo₁ hi₁ a₂ b₂ lo₂ hi₂ : ℝ}
    (ha₂ : a₂ ≤ 0) (h₁ : lo₁ ≤ hi₁) (x : ℝ) :
    clip lo₂ hi₂ (a₂ * clip lo₁ hi₁ (a₁ * x + b₁) + b₂) =
      clip (clip lo₂ hi₂ (a₂ * hi₁ + b₂)) (clip lo₂ hi₂ (a₂ * lo₁ + b₂))
        ((a₂ * a₁) * x + (a₂ * b₁ + b₂)) := by
  rw [mul_clip_add_of_nonpos ha₂ h₁, clip_comp_clip]
  ring_nf

/-- Cauchy–Schwarz upper bound `(∑ w_i)^2 ≤ n · ∑ w_i^2` over `Fin n`. -/
theorem sq_sum_le_card_mul_sum_sq {n : ℕ} (w : Fin n → ℝ) :
    (∑ i, w i) ^ 2 ≤ (n : ℝ) * ∑ i, w i ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin n)) (fun _ => (1 : ℝ)) w
  simpa [Finset.sum_const, Fintype.card_fin] using h

/-- Nonnegative weights satisfy `∑ w_i^2 ≤ (∑ w_i)^2` (unit-lower-bound helper for `L₁ / L₂`). -/
theorem sum_sq_le_sq_sum_of_nonneg {n : ℕ} {w : Fin n → ℝ} (hw : ∀ i, 0 ≤ w i) :
    ∑ i, w i ^ 2 ≤ (∑ i, w i) ^ 2 := by
  rw [sq, Finset.sum_mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  calc
    w i ^ 2 = w i * w i := sq (w i)
    _ ≤ ∑ j, w i * w j :=
      Finset.single_le_sum (fun j _ => mul_nonneg (hw i) (hw j)) (mem_univ i)

/-- Any real weight vector summing to `1` has strictly positive squared `L₂` norm (no nonnegativity required). -/
theorem sum_sq_pos_of_simplex {n : ℕ} {w : Fin n → ℝ} (hsum : ∑ i, w i = 1) :
    0 < ∑ i, w i ^ 2 := by
  have hcs := sq_sum_le_card_mul_sum_sq w
  rw [hsum, one_pow] at hcs
  by_contra hle
  push Not at hle
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  nlinarith

end Aiono
