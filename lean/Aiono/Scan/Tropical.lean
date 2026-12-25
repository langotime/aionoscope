module

public import Aiono.Common
public import Aiono.Scan.HillisSteele
public import Mathlib.Algebra.Group.WithOne.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Tropical Lindley queue scan, nonnegative reflected-affine scan (plus `a < 0` counterexample),
signed two-sided clamped-affine 4-tuple semigroup (mirroring `blelloch_clamped_affine_scan`), and
`FluidQueueNode` conservation laws. -/

@[expose] public section

namespace Aiono.Scan

/-! ### 1. Tropical `(max, +)` Lindley Queue Scan (`blelloch_lindley_scan`) -/

/-- Tropical `(max, +)` element representing `x ↦ max (x + a) b`. -/
@[ext]
structure LindleyOp where
  a : ℝ
  b : ℝ

namespace LindleyOp

def eval (op : LindleyOp) (x : ℝ) : ℝ :=
  max (x + op.a) op.b

/-- Diagrammatic composition matching `blelloch_lindley_scan`: apply `op₁` first, then `op₂`. -/
instance : Mul LindleyOp := ⟨fun op₁ op₂ => ⟨op₁.a + op₂.a, max (op₁.b + op₂.a) op₂.b⟩⟩

@[simp] theorem mul_a (op₁ op₂ : LindleyOp) : (op₁ * op₂).a = op₁.a + op₂.a := rfl
@[simp] theorem mul_b (op₁ op₂ : LindleyOp) :
    (op₁ * op₂).b = max (op₁.b + op₂.a) op₂.b := rfl

instance : Semigroup LindleyOp where
  mul_assoc x y z := by
    ext
    · exact add_assoc x.a y.a z.a
    · simp only [mul_a, mul_b, max_add, max_assoc, add_assoc]

theorem eval_mul (op₁ op₂ : LindleyOp) (x : ℝ) :
    (op₁ * op₂).eval x = op₂.eval (op₁.eval x) := by
  simp only [eval, mul_a, mul_b, max_add, max_assoc, add_assoc]

def stepOp (δ : ℝ) : LindleyOp := ⟨δ, 0⟩

end LindleyOp

/-- Sequential Lindley queue recurrence `Q_0 = max 0 (y0 + δ_0)`, `Q_{t+1} = max 0 (Q_t + δ_{t+1})`. -/
def seqLindley (δ : ℕ → ℝ) (y0 : ℝ) : ℕ → ℝ
  | 0 => max 0 (y0 + δ 0)
  | t + 1 => max 0 (seqLindley δ y0 t + δ (t + 1))

theorem seqLindley_eq_seqRec (δ : ℕ → ℝ) (y0 : ℝ) (t : ℕ) :
    seqLindley δ y0 t = seqRec LindleyOp.eval (fun s => LindleyOp.stepOp (δ s)) y0 t := by
  induction t with
  | zero => simp [seqLindley, seqRec, LindleyOp.eval, LindleyOp.stepOp, max_comm]
  | succ t ih => simp [seqLindley, seqRec, LindleyOp.eval, LindleyOp.stepOp, max_comm, ih]

/-- Exact equivalence of `blelloch_lindley_scan` with `Q_t = max 0 (Q_{t-1} + δ_t)`. -/
theorem hillisSteele_lindley_eq_seq (δ : ℕ → ℝ) (y0 : ℝ) {T t : ℕ} (ht : t < T) :
    (hillisSteele (fun s => LindleyOp.stepOp (δ s)) (Nat.clog 2 T) t).eval y0 =
      seqLindley δ y0 t := by
  rw [seqLindley_eq_seqRec]
  exact act_hillisSteele_clog_eq_seqRec LindleyOp.eval LindleyOp.eval_mul _ y0 ht

theorem seqLindley_nonneg (δ : ℕ → ℝ) (y0 : ℝ) (t : ℕ) : 0 ≤ seqLindley δ y0 t := by
  cases t with
  | zero => exact le_max_left 0 _
  | succ t => exact le_max_left 0 _

theorem seqLindley_mono_y0 (δ : ℕ → ℝ) {y0 y0' : ℝ} (hy : y0 ≤ y0') (t : ℕ) :
    seqLindley δ y0 t ≤ seqLindley δ y0' t := by
  induction t with
  | zero => exact max_le_max_left 0 (by linarith)
  | succ t ih => exact max_le_max_left 0 (by linarith)

/-! ### 2. Nonnegative Reflected-Affine Scan (`blelloch_reflected_affine_scan`) -/

/-- Nonnegative reflected-affine map `x ↦ max (a * x + b) c` with `0 ≤ a`. -/
@[ext]
structure ReflectedAffineOp where
  a : ℝ
  b : ℝ
  c : ℝ
  ha : 0 ≤ a

namespace ReflectedAffineOp

def eval (op : ReflectedAffineOp) (x : ℝ) : ℝ :=
  max (op.a * x + op.b) op.c

/-- Diagrammatic composition matching `blelloch_reflected_affine_scan`: apply `op₁` first, then `op₂`. -/
instance : Mul ReflectedAffineOp :=
  ⟨fun op₁ op₂ =>
    ⟨op₂.a * op₁.a, op₂.a * op₁.b + op₂.b, max (op₂.a * op₁.c + op₂.b) op₂.c,
      mul_nonneg op₂.ha op₁.ha⟩⟩

@[simp] theorem mul_a (op₁ op₂ : ReflectedAffineOp) : (op₁ * op₂).a = op₂.a * op₁.a := rfl
@[simp] theorem mul_b (op₁ op₂ : ReflectedAffineOp) :
    (op₁ * op₂).b = op₂.a * op₁.b + op₂.b := rfl
@[simp] theorem mul_c (op₁ op₂ : ReflectedAffineOp) :
    (op₁ * op₂).c = max (op₂.a * op₁.c + op₂.b) op₂.c := rfl

instance : Semigroup ReflectedAffineOp where
  mul_assoc x y z := by
    ext
    · simp; ring
    · simp; ring
    · simp only [mul_a, mul_b, mul_c]
      rw [mul_max_of_nonneg _ _ z.ha, max_add, max_assoc]
      ring_nf

theorem eval_mul (op₁ op₂ : ReflectedAffineOp) (x : ℝ) :
    (op₁ * op₂).eval x = op₂.eval (op₁.eval x) := by
  simp only [eval, mul_a, mul_b, mul_c]
  rw [mul_max_of_nonneg _ _ op₂.ha, max_add, max_assoc]
  ring_nf

def stepOp (a b : ℝ) (ha : 0 ≤ a) : ReflectedAffineOp := ⟨a, b, 0, ha⟩

end ReflectedAffineOp

/-- Sequential reflected-affine recurrence `Q_0 = max 0 (a_0 * y0 + b_0)`, `Q_{t+1} = max 0 (a_{t+1} * Q_t + b_{t+1})`. -/
def seqReflectedAffine (a b : ℕ → ℝ) (y0 : ℝ) : ℕ → ℝ
  | 0 => max 0 (a 0 * y0 + b 0)
  | t + 1 => max 0 (a (t + 1) * seqReflectedAffine a b y0 t + b (t + 1))

theorem seqReflectedAffine_eq_seqRec (a b : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s) (y0 : ℝ) (t : ℕ) :
    seqReflectedAffine a b y0 t =
      seqRec ReflectedAffineOp.eval (fun s => ReflectedAffineOp.stepOp (a s) (b s) (ha s)) y0 t := by
  induction t with
  | zero => simp [seqReflectedAffine, seqRec, ReflectedAffineOp.eval, ReflectedAffineOp.stepOp, max_comm]
  | succ t ih => simp [seqReflectedAffine, seqRec, ReflectedAffineOp.eval, ReflectedAffineOp.stepOp, max_comm, ih]

/-- Exact equivalence of `blelloch_reflected_affine_scan` with `Q_t = max 0 (a_t Q_{t-1} + b_t)` for `a_t ≥ 0`. -/
theorem hillisSteele_reflectedAffine_eq_seq (a b : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s) (y0 : ℝ)
    {T t : ℕ} (ht : t < T) :
    (hillisSteele (fun s => ReflectedAffineOp.stepOp (a s) (b s) (ha s)) (Nat.clog 2 T) t).eval y0 =
      seqReflectedAffine a b y0 t := by
  rw [seqReflectedAffine_eq_seqRec a b ha]
  exact act_hillisSteele_clog_eq_seqRec ReflectedAffineOp.eval ReflectedAffineOp.eval_mul _ y0 ht

theorem seqReflectedAffine_nonneg (a b : ℕ → ℝ) (y0 : ℝ) (t : ℕ) :
    0 ≤ seqReflectedAffine a b y0 t := by
  cases t with
  | zero => exact le_max_left 0 _
  | succ t => exact le_max_left 0 _

theorem seqReflectedAffine_mono_y0 (a b : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s) {y0 y0' : ℝ}
    (hy : y0 ≤ y0') (t : ℕ) :
    seqReflectedAffine a b y0 t ≤ seqReflectedAffine a b y0' t := by
  induction t with
  | zero =>
    exact max_le_max_left 0 (by linarith [mul_le_mul_of_nonneg_left hy (ha 0)])
  | succ t ih =>
    exact max_le_max_left 0 (by linarith [mul_le_mul_of_nonneg_left ih (ha (t + 1))])

/-- Counterexample showing the 3-tuple reflected-affine class is NOT closed under negative slopes:
`x ↦ max 0 (1 - max 0 (x - 1))` cannot be written as `max (a * x + b) c` for any `a, b, c : ℝ`. -/
theorem reflectedAffine_neg_counterexample :
    ¬ ∃ a b c : ℝ, ∀ x : ℝ, max (0 : ℝ) (1 - max (0 : ℝ) (x - 1)) = max (a * x + b) c := by
  rintro ⟨a, b, c, h⟩
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  have h0' : max (a * 0 + b) c = 1 := by
    have : max (0 : ℝ) (1 - max (0 : ℝ) ((0 : ℝ) - 1)) = 1 := by norm_num
    linarith [h0]
  have h1' : max (a * 1 + b) c = 1 := by
    have : max (0 : ℝ) (1 - max (0 : ℝ) ((1 : ℝ) - 1)) = 1 := by norm_num
    linarith [h1]
  have h2' : max (a * 2 + b) c = 0 := by
    have : max (0 : ℝ) (1 - max (0 : ℝ) ((2 : ℝ) - 1)) = 0 := by norm_num
    linarith [h2]
  have hc : c ≤ 0 := le_trans (le_max_right _ _) h2'.le
  have h2le : 2 * a + b ≤ 0 := by
    have := le_trans (le_max_left (a * 2 + b) c) h2'.le
    linarith
  have hb : b = 1 := by
    have hlt : c < 1 := by linarith
    have : max (a * 0 + b) c = a * 0 + b := by
      by_contra hne
      have hge : a * 0 + b ≤ c := by
        rcases le_total (a * 0 + b) c with hle | hle
        · exact hle
        · exact (hne (max_eq_left hle)).elim
      rw [max_eq_right hge] at h0'
      linarith
    linarith
  have hab : a + b = 1 := by
    have : max (a * 1 + b) c = a * 1 + b := by
      by_contra hne
      have hge : a * 1 + b ≤ c := by
        rcases le_total (a * 1 + b) c with hle | hle
        · exact hle
        · exact (hne (max_eq_left hle)).elim
      rw [max_eq_right hge] at h1'
      linarith
    linarith
  linarith

/-! ### 3. Signed Two-Sided Clamped-Affine 4-Tuple Semigroup (`blelloch_clamped_affine_scan`) -/

/-- Two-sided clamped affine map `x ↦ clip lo hi (a * x + b)` with `lo ≤ hi` and **arbitrary signed
`a ∈ ℝ`** (positive, zero, or negative). Mirrors `aiono/processes/_scan.py::blelloch_clamped_affine_scan`. -/
@[ext]
structure ClampedAffineOp where
  a : ℝ
  b : ℝ
  lo : ℝ
  hi : ℝ
  hle : lo ≤ hi

namespace ClampedAffineOp

def eval (op : ClampedAffineOp) (x : ℝ) : ℝ :=
  clip op.lo op.hi (op.a * x + op.b)

/-- Diagrammatic composition matching `blelloch_clamped_affine_scan`: swaps `(lo₁, hi₁)` when `a₂ < 0`. -/
noncomputable def mul (op₁ op₂ : ClampedAffineOp) : ClampedAffineOp where
  a := op₂.a * op₁.a
  b := op₂.a * op₁.b + op₂.b
  lo := clip op₂.lo op₂.hi (op₂.a * (if 0 ≤ op₂.a then op₁.lo else op₁.hi) + op₂.b)
  hi := clip op₂.lo op₂.hi (op₂.a * (if 0 ≤ op₂.a then op₁.hi else op₁.lo) + op₂.b)
  hle := by
    by_cases ha : 0 ≤ op₂.a
    · simp only [ha, ↓reduceIte]
      exact clip_monotone op₂.lo op₂.hi (by nlinarith [op₁.hle])
    · simp only [ha, ↓reduceIte]
      have hneg : op₂.a ≤ 0 := le_of_not_ge ha
      exact clip_monotone op₂.lo op₂.hi (by nlinarith [op₁.hle])

noncomputable instance : Mul ClampedAffineOp := ⟨ClampedAffineOp.mul⟩

@[simp] theorem mul_a (op₁ op₂ : ClampedAffineOp) : (op₁ * op₂).a = op₂.a * op₁.a := rfl
@[simp] theorem mul_b (op₁ op₂ : ClampedAffineOp) :
    (op₁ * op₂).b = op₂.a * op₁.b + op₂.b := rfl
@[simp] theorem mul_lo (op₁ op₂ : ClampedAffineOp) :
    (op₁ * op₂).lo =
      clip op₂.lo op₂.hi (op₂.a * (if 0 ≤ op₂.a then op₁.lo else op₁.hi) + op₂.b) := rfl
@[simp] theorem mul_hi (op₁ op₂ : ClampedAffineOp) :
    (op₁ * op₂).hi =
      clip op₂.lo op₂.hi (op₂.a * (if 0 ≤ op₂.a then op₁.hi else op₁.lo) + op₂.b) := rfl

/-- Exact functional closure over `ℝ` reusing `Aiono.clip_comp_affine_nonneg` and
`Aiono.clip_comp_affine_nonpos`. -/
theorem eval_mul (op₁ op₂ : ClampedAffineOp) (x : ℝ) :
    (op₁ * op₂).eval x = op₂.eval (op₁.eval x) := by
  by_cases ha₂ : 0 ≤ op₂.a
  · simp only [eval, mul_a, mul_b, mul_lo, mul_hi, ha₂, ↓reduceIte]
    exact (clip_comp_affine_nonneg ha₂ x).symm
  · have hneg : op₂.a ≤ 0 := le_of_not_ge ha₂
    simp only [eval, mul_a, mul_b, mul_lo, mul_hi, ha₂, ↓reduceIte]
    exact (clip_comp_affine_nonpos hneg op₁.hle x).symm

/-- Tuple-level associativity holds identically on all four fields `(a, b, lo, hi)` for all signed
slopes `a₁, a₂, a₃ ∈ ℝ` (including zero and sign flips). -/
noncomputable instance : Semigroup ClampedAffineOp where
  mul_assoc x y z := by
    ext
    · simp; ring
    · simp; ring
    · simp only [mul_a, mul_b, mul_lo, mul_hi]
      by_cases hz : 0 ≤ z.a
      · simp only [hz, ↓reduceIte]
        have hstep :
            clip z.lo z.hi
              (z.a * clip y.lo y.hi (y.a * (if 0 ≤ y.a then x.lo else x.hi) + y.b) + z.b) =
            clip (clip z.lo z.hi (z.a * y.lo + z.b)) (clip z.lo z.hi (z.a * y.hi + z.b))
              ((z.a * y.a) * (if 0 ≤ y.a then x.lo else x.hi) + (z.a * y.b + z.b)) := by
          simpa using (clip_comp_affine_nonneg (a₁ := y.a) (b₁ := y.b) (lo₁ := y.lo) (hi₁ := y.hi)
            (a₂ := z.a) (b₂ := z.b) (lo₂ := z.lo) (hi₂ := z.hi) hz
            (if 0 ≤ y.a then x.lo else x.hi))
        rw [hstep]
        by_cases hy : 0 ≤ y.a
        · simp only [hy, mul_nonneg hz hy, ↓reduceIte]
        · have hyneg : y.a < 0 := lt_of_not_ge hy
          simp only [hy, ↓reduceIte]
          rcases eq_or_lt_of_le hz with hz0 | hzpos
          · simp [← hz0]
          · simp only [not_le_of_gt (mul_neg_of_pos_of_neg hzpos hyneg), ↓reduceIte]
      · have hzneg : z.a < 0 := lt_of_not_ge hz
        simp only [hz, ↓reduceIte]
        have hstep :
            clip z.lo z.hi
              (z.a * clip y.lo y.hi (y.a * (if 0 ≤ y.a then x.hi else x.lo) + y.b) + z.b) =
            clip (clip z.lo z.hi (z.a * y.hi + z.b)) (clip z.lo z.hi (z.a * y.lo + z.b))
              ((z.a * y.a) * (if 0 ≤ y.a then x.hi else x.lo) + (z.a * y.b + z.b)) := by
          simpa using (clip_comp_affine_nonpos (a₁ := y.a) (b₁ := y.b) (lo₁ := y.lo) (hi₁ := y.hi)
            (a₂ := z.a) (b₂ := z.b) (lo₂ := z.lo) (hi₂ := z.hi) hzneg.le y.hle
            (if 0 ≤ y.a then x.hi else x.lo))
        rw [hstep]
        by_cases hy : 0 ≤ y.a
        · simp only [hy, ↓reduceIte]
          rcases eq_or_lt_of_le hy with hy0 | hypos
          · simp only [← hy0, mul_zero, zero_mul, zero_add, le_refl, ↓reduceIte]
          · simp only [not_le_of_gt (mul_neg_of_neg_of_pos hzneg hypos), ↓reduceIte]
        · have hyneg : y.a < 0 := lt_of_not_ge hy
          simp only [hy, le_of_lt (mul_pos_of_neg_of_neg hzneg hyneg), ↓reduceIte]
    · simp only [mul_a, mul_b, mul_lo, mul_hi]
      by_cases hz : 0 ≤ z.a
      · simp only [hz, ↓reduceIte]
        have hstep :
            clip z.lo z.hi
              (z.a * clip y.lo y.hi (y.a * (if 0 ≤ y.a then x.hi else x.lo) + y.b) + z.b) =
            clip (clip z.lo z.hi (z.a * y.lo + z.b)) (clip z.lo z.hi (z.a * y.hi + z.b))
              ((z.a * y.a) * (if 0 ≤ y.a then x.hi else x.lo) + (z.a * y.b + z.b)) := by
          simpa using (clip_comp_affine_nonneg (a₁ := y.a) (b₁ := y.b) (lo₁ := y.lo) (hi₁ := y.hi)
            (a₂ := z.a) (b₂ := z.b) (lo₂ := z.lo) (hi₂ := z.hi) hz
            (if 0 ≤ y.a then x.hi else x.lo))
        rw [hstep]
        by_cases hy : 0 ≤ y.a
        · simp only [hy, mul_nonneg hz hy, ↓reduceIte]
        · have hyneg : y.a < 0 := lt_of_not_ge hy
          simp only [hy, ↓reduceIte]
          rcases eq_or_lt_of_le hz with hz0 | hzpos
          · simp [← hz0]
          · simp only [not_le_of_gt (mul_neg_of_pos_of_neg hzpos hyneg), ↓reduceIte]
      · have hzneg : z.a < 0 := lt_of_not_ge hz
        simp only [hz, ↓reduceIte]
        have hstep :
            clip z.lo z.hi
              (z.a * clip y.lo y.hi (y.a * (if 0 ≤ y.a then x.lo else x.hi) + y.b) + z.b) =
            clip (clip z.lo z.hi (z.a * y.hi + z.b)) (clip z.lo z.hi (z.a * y.lo + z.b))
              ((z.a * y.a) * (if 0 ≤ y.a then x.lo else x.hi) + (z.a * y.b + z.b)) := by
          simpa using (clip_comp_affine_nonpos (a₁ := y.a) (b₁ := y.b) (lo₁ := y.lo) (hi₁ := y.hi)
            (a₂ := z.a) (b₂ := z.b) (lo₂ := z.lo) (hi₂ := z.hi) hzneg.le y.hle
            (if 0 ≤ y.a then x.lo else x.hi))
        rw [hstep]
        by_cases hy : 0 ≤ y.a
        · simp only [hy, ↓reduceIte]
          rcases eq_or_lt_of_le hy with hy0 | hypos
          · simp only [← hy0, mul_zero, zero_mul, zero_add, le_refl, ↓reduceIte]
          · simp only [not_le_of_gt (mul_neg_of_neg_of_pos hzneg hypos), ↓reduceIte]
        · have hyneg : y.a < 0 := lt_of_not_ge hy
          simp only [hy, le_of_lt (mul_pos_of_neg_of_neg hzneg hyneg), ↓reduceIte]

/-- Action lifted to the `WithOne ClampedAffineOp` monoid (`1` acts as the identity on `ℝ`). -/
def evalWithOne : WithOne ClampedAffineOp → ℝ → ℝ
  | (1 : WithOne ClampedAffineOp), x => x
  | (op : ClampedAffineOp), x => op.eval x

theorem evalWithOne_one (x : ℝ) : evalWithOne 1 x = x := rfl

theorem evalWithOne_mul (u v : WithOne ClampedAffineOp) (x : ℝ) :
    evalWithOne (u * v) x = evalWithOne v (evalWithOne u x) := by
  induction u using WithOne.recOneCoe with
  | one => simp [evalWithOne]
  | coe op₁ =>
    induction v using WithOne.recOneCoe with
    | one => simp [evalWithOne]
    | coe op₂ =>
      change (op₁ * op₂).eval x = op₂.eval (op₁.eval x)
      exact eval_mul op₁ op₂ x

end ClampedAffineOp

/-- Sequential two-sided clamped-affine recurrence `y_t = clip lo_t hi_t (a_t * y_{t-1} + b_t)`. -/
def seqClampedAffine (a b lo hi : ℕ → ℝ) (y0 : ℝ) : ℕ → ℝ
  | 0 => clip (lo 0) (hi 0) (a 0 * y0 + b 0)
  | t + 1 => clip (lo (t + 1)) (hi (t + 1)) (a (t + 1) * seqClampedAffine a b lo hi y0 t + b (t + 1))

theorem seqClampedAffine_eq_seqRec (a b lo hi : ℕ → ℝ) (hle : ∀ s, lo s ≤ hi s)
    (y0 : ℝ) (t : ℕ) :
    seqClampedAffine a b lo hi y0 t =
      seqRec ClampedAffineOp.eval
        (fun s => ⟨a s, b s, lo s, hi s, hle s⟩) y0 t := by
  induction t with
  | zero => rfl
  | succ t ih => simp [seqClampedAffine, seqRec, ClampedAffineOp.eval, ih]

/-- Exact equivalence of `blelloch_clamped_affine_scan` with the sequential two-sided
clamped-affine recurrence for **arbitrary signed `a_t ∈ ℝ`** and `lo_t ≤ hi_t`. -/
theorem hillisSteele_clampedAffine_eq_seq (a b lo hi : ℕ → ℝ) (hle : ∀ s, lo s ≤ hi s)
    (y0 : ℝ) {T t : ℕ} (ht : t < T) :
    (hillisSteele (fun s => ClampedAffineOp.mk (a s) (b s) (lo s) (hi s) (hle s))
        (Nat.clog 2 T) t).eval y0 =
      seqClampedAffine a b lo hi y0 t := by
  rw [seqClampedAffine_eq_seqRec a b lo hi hle]
  exact act_hillisSteele_clog_eq_seqRec ClampedAffineOp.eval ClampedAffineOp.eval_mul _ y0 ht

/-- No finite-bound `ClampedAffineOp` acts as the identity on unrestricted `ℝ`. -/
theorem clampedAffine_no_eval_id :
    ¬ ∃ e : ClampedAffineOp, ∀ x : ℝ, e.eval x = x := by
  rintro ⟨e, he⟩
  have h1 := he (e.hi + 1)
  have hle := clip_le_hi e.lo e.hi (e.a * (e.hi + 1) + e.b)
  change clip e.lo e.hi (e.a * (e.hi + 1) + e.b) = e.hi + 1 at h1
  linarith

/-- Consequently, `ClampedAffineOp` has no multiplicative identity (requiring `WithOne` lifting). -/
theorem clampedAffine_no_identity :
    ¬ ∃ e : ClampedAffineOp, ∀ op : ClampedAffineOp, e * op = op ∧ op * e = op := by
  rintro ⟨e, he⟩
  let probe : ClampedAffineOp := ⟨1, 0, e.hi + 1, e.hi + 1, le_rfl⟩
  have hmul := (he probe).2
  have hhi := congrArg ClampedAffineOp.hi hmul
  have hbound : (probe * e).hi ≤ e.hi := by
    rw [ClampedAffineOp.mul_hi]
    exact clip_le_hi e.lo e.hi _
  have hp : probe.hi = e.hi + 1 := rfl
  linarith

/-! ### 4. `FluidQueueNode` Conservation Law (`aiono/processes/roots_v2.py:242`) -/

/-- Fluid queue backlog after `t` steps (`queueState A S q0 0 = q0`,
`queueState A S q0 (t + 1) = max 0 (queueState A S q0 t + A t - S t)`). -/
def queueState (A S : ℕ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => q0
  | t + 1 => max 0 (queueState A S q0 t + A t - S t)

/-- Served flow at step `t`: `min S_t (Q_t + A_t)`. -/
def queueServed (A S : ℕ → ℝ) (q0 : ℝ) (t : ℕ) : ℝ :=
  min (S t) (queueState A S q0 t + A t)

theorem queueState_succ_eq_seqLindley (A S : ℕ → ℝ) (q0 : ℝ) (t : ℕ) :
    queueState A S q0 (t + 1) = seqLindley (fun s => A s - S s) q0 t := by
  induction t with
  | zero =>
    simp [queueState, seqLindley, add_sub_assoc]
  | succ t ih =>
    change max 0 (queueState A S q0 (t + 1) + A (t + 1) - S (t + 1)) =
      max 0 (seqLindley (fun s => A s - S s) q0 t + (A (t + 1) - S (t + 1)))
    rw [ih, add_sub_assoc]

theorem queueState_succ_eq_hillisSteele (A S : ℕ → ℝ) (q0 : ℝ) {T t : ℕ} (ht : t < T) :
    queueState A S q0 (t + 1) =
      (hillisSteele (fun s => LindleyOp.stepOp (A s - S s)) (Nat.clog 2 T) t).eval q0 := by
  rw [queueState_succ_eq_seqLindley, hillisSteele_lindley_eq_seq _ q0 ht]

/-- Exact single-step flow conservation: `Q_{t+1} + served_t = Q_t + A_t`. -/
theorem fluidQueue_conservation (A S : ℕ → ℝ) (q0 : ℝ) (t : ℕ) :
    queueState A S q0 (t + 1) + queueServed A S q0 t = queueState A S q0 t + A t := by
  simp only [queueState, queueServed]
  set w := queueState A S q0 t + A t
  have hsub : w - S t = queueState A S q0 t + A t - S t := rfl
  rw [← hsub]
  rcases le_total w (S t) with hle | hle
  · rw [max_eq_left (by linarith), min_eq_right hle, zero_add]
  · rw [max_eq_right (by linarith), min_eq_left hle]; ring

theorem queueState_nonneg (A S : ℕ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0) (t : ℕ) :
    0 ≤ queueState A S q0 t := by
  cases t with
  | zero => exact hq0
  | succ t => exact le_max_left 0 _

/-- Service bounds: `0 ≤ served_t ≤ S_t` when `Q_0 ≥ 0`, `A_t ≥ 0`, and `S_t ≥ 0`. -/
theorem fluidQueue_served_bounds (A S : ℕ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0)
    (hA : ∀ t, 0 ≤ A t) (hS : ∀ t, 0 ≤ S t) (t : ℕ) :
    0 ≤ queueServed A S q0 t ∧ queueServed A S q0 t ≤ S t := by
  refine ⟨le_min (hS t) (add_nonneg (queueState_nonneg A S hq0 t) (hA t)), min_le_left _ _⟩

/-- Utilization bounds: `served_t / S_t ∈ [0, 1]` for `S_t > 0`, and `served_t / (S_t + ε) ∈ [0, 1]`
for any `ε ≥ 0` (matching `FluidQueueNode`'s `eps_div = 1e-8`). -/
theorem fluidQueue_utilization_bounds (A S : ℕ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0)
    (hA : ∀ t, 0 ≤ A t) (hS : ∀ t, 0 ≤ S t) {t : ℕ} (hSt : 0 < S t) {ε : ℝ} (hε : 0 ≤ ε) :
    (0 ≤ queueServed A S q0 t / S t ∧ queueServed A S q0 t / S t ≤ 1) ∧
    (0 ≤ queueServed A S q0 t / (S t + ε) ∧ queueServed A S q0 t / (S t + ε) ≤ 1) := by
  have ⟨hs0, hsle⟩ := fluidQueue_served_bounds A S hq0 hA hS t
  have hden : 0 < S t + ε := by linarith
  refine ⟨⟨div_nonneg hs0 hSt.le, (div_le_one hSt).2 hsle⟩,
    ⟨div_nonneg hs0 hden.le, (div_le_one hden).2 (by linarith)⟩⟩

/-- Cumulative conservation balance: `Q_T - Q_0 = (∑_{t < T} A_t) - (∑_{t < T} served_t)`. -/
theorem fluidQueue_cumulative_balance (A S : ℕ → ℝ) (q0 : ℝ) (T : ℕ) :
    queueState A S q0 T - q0 =
      (∑ t ∈ Finset.range T, A t) - (∑ t ∈ Finset.range T, queueServed A S q0 t) := by
  induction T with
  | zero => simp [queueState]
  | succ T ih =>
    have hcons := fluidQueue_conservation A S q0 T
    rw [Finset.sum_range_succ, Finset.sum_range_succ]
    linarith

end Aiono.Scan
