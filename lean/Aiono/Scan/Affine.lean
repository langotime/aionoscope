module

public import Aiono.Common
public import Aiono.Scan.HillisSteele
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Affine, matrix-affine (`AdditiveETSNode` 2×2 decoupling), strided seasonal doubling (`AdditiveETSNode._sample_strided_seasonal`), and causal zero-run envelope scan (`_causal_envelope_scan_f64`) proofs. -/

@[expose] public section

namespace Aiono.Scan

/-- First-order real affine map `x ↦ a * x + b` with arbitrary signed slope `a ∈ ℝ` (including `a ≤ 0`).
Mirrors `aiono/processes/_scan.py::blelloch_affine_scan`. -/
@[ext]
structure AffineOp where
  a : ℝ
  b : ℝ

namespace AffineOp

def eval (op : AffineOp) (x : ℝ) : ℝ :=
  op.a * x + op.b

instance : One AffineOp := ⟨⟨1, 0⟩⟩

/-- Diagrammatic composition matching `blelloch_affine_scan`: apply `op₁` first, then `op₂`. -/
instance : Mul AffineOp := ⟨fun op₁ op₂ => ⟨op₂.a * op₁.a, op₂.a * op₁.b + op₂.b⟩⟩

@[simp] theorem one_a : (1 : AffineOp).a = 1 := rfl
@[simp] theorem one_b : (1 : AffineOp).b = 0 := rfl
@[simp] theorem mul_a (op₁ op₂ : AffineOp) : (op₁ * op₂).a = op₂.a * op₁.a := rfl
@[simp] theorem mul_b (op₁ op₂ : AffineOp) : (op₁ * op₂).b = op₂.a * op₁.b + op₂.b := rfl

instance : Monoid AffineOp where
  mul_assoc x y z := by ext <;> simp <;> ring
  one_mul x := by ext <;> simp
  mul_one x := by ext <;> simp

theorem eval_one (x : ℝ) : (1 : AffineOp).eval x = x := by
  simp [eval]

theorem eval_mul (op₁ op₂ : AffineOp) (x : ℝ) :
    (op₁ * op₂).eval x = op₂.eval (op₁.eval x) := by
  simp [eval]
  ring

end AffineOp

/-- Sequential affine recurrence `y_0 = a_0 * y0 + b_0`, `y_{t+1} = a_{t+1} * y_t + b_{t+1}`. -/
def seqAffine (a b : ℕ → ℝ) (y0 : ℝ) : ℕ → ℝ
  | 0 => a 0 * y0 + b 0
  | t + 1 => a (t + 1) * seqAffine a b y0 t + b (t + 1)

theorem seqAffine_eq_seqRec (a b : ℕ → ℝ) (y0 : ℝ) (t : ℕ) :
    seqAffine a b y0 t = seqRec AffineOp.eval (fun s => ⟨a s, b s⟩) y0 t := by
  induction t with
  | zero => rfl
  | succ t ih => simp [seqAffine, seqRec, AffineOp.eval, ih]

/-- `ceil(log₂ T)` Hillis–Steele doubling steps solve `y_t = a_t y_{t-1} + b_t` for arbitrary signed `a_t ∈ ℝ`. -/
theorem hillisSteele_affine_eq_seq (a b : ℕ → ℝ) (y0 : ℝ) {T t : ℕ} (ht : t < T) :
    (hillisSteele (fun s => AffineOp.mk (a s) (b s)) (Nat.clog 2 T) t).eval y0 =
      seqAffine a b y0 t := by
  rw [seqAffine_eq_seqRec]
  exact act_hillisSteele_clog_eq_seqRec AffineOp.eval AffineOp.eval_mul _ y0 ht

/-- Absorbing `y0` into index `0` (`b'[0] = b[0] + a[0] * y0`, matching `blelloch_affine_scan`'s initial-condition fold). -/
def absorbAffineInit (a b : ℕ → ℝ) (y0 : ℝ) : ℕ → AffineOp
  | 0 => ⟨a 0, b 0 + a 0 * y0⟩
  | t + 1 => ⟨a (t + 1), b (t + 1)⟩

theorem hillisSteele_absorbAffineInit_eq_seq (a b : ℕ → ℝ) (y0 : ℝ) {T t : ℕ} (ht : t < T) :
    (hillisSteele (absorbAffineInit a b y0) (Nat.clog 2 T) t).b = seqAffine a b y0 t := by
  have heval0 : (hillisSteele (absorbAffineInit a b y0) (Nat.clog 2 T) t).eval 0 =
      (hillisSteele (absorbAffineInit a b y0) (Nat.clog 2 T) t).b := by
    simp [AffineOp.eval]
  rw [← heval0, act_hillisSteele_clog_eq_seqRec AffineOp.eval AffineOp.eval_mul _ 0 ht]
  clear ht heval0
  induction t with
  | zero =>
    simp [seqRec, absorbAffineInit, seqAffine, AffineOp.eval]
    ring
  | succ t ih =>
    simp [seqRec, absorbAffineInit, seqAffine, AffineOp.eval, ih]

/-- Generic `d × d` matrix-affine map `x ↦ M x + v` over `ℝ`. -/
@[ext]
structure MatrixAffineOp (d : ℕ) where
  mat : Matrix (Fin d) (Fin d) ℝ
  vec : Fin d → ℝ

namespace MatrixAffineOp

variable {d : ℕ}

def eval (op : MatrixAffineOp d) (x : Fin d → ℝ) : Fin d → ℝ :=
  op.mat.mulVec x + op.vec

instance : One (MatrixAffineOp d) := ⟨⟨1, 0⟩⟩

/-- Diagrammatic composition: apply `op₁` first, then `op₂`. -/
instance : Mul (MatrixAffineOp d) :=
  ⟨fun op₁ op₂ => ⟨op₂.mat * op₁.mat, op₂.mat.mulVec op₁.vec + op₂.vec⟩⟩

@[simp] theorem one_mat : (1 : MatrixAffineOp d).mat = 1 := rfl
@[simp] theorem one_vec : (1 : MatrixAffineOp d).vec = 0 := rfl
@[simp] theorem mul_mat (op₁ op₂ : MatrixAffineOp d) :
    (op₁ * op₂).mat = op₂.mat * op₁.mat := rfl
@[simp] theorem mul_vec (op₁ op₂ : MatrixAffineOp d) :
    (op₁ * op₂).vec = op₂.mat.mulVec op₁.vec + op₂.vec := rfl

instance : Monoid (MatrixAffineOp d) where
  mul_assoc x y z := by
    ext : 1
    · simp [Matrix.mul_assoc]
    · simp [Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]
  one_mul x := by
    ext : 1
    · simp
    · simp
  mul_one x := by
    ext : 1
    · simp
    · simp [Matrix.one_mulVec]

theorem eval_one (x : Fin d → ℝ) : (1 : MatrixAffineOp d).eval x = x := by
  simp [eval, Matrix.one_mulVec]

theorem eval_mul (op₁ op₂ : MatrixAffineOp d) (x : Fin d → ℝ) :
    (op₁ * op₂).eval x = op₂.eval (op₁.eval x) := by
  simp [eval, Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]

end MatrixAffineOp

theorem hillisSteele_matrixAffine_eq_seq {d : ℕ} (ops : ℕ → MatrixAffineOp d)
    (x0 : Fin d → ℝ) {T t : ℕ} (ht : t < T) :
    (hillisSteele ops (Nat.clog 2 T) t).eval x0 =
      seqRec MatrixAffineOp.eval ops x0 t :=
  act_hillisSteele_clog_eq_seqRec MatrixAffineOp.eval MatrixAffineOp.eval_mul ops x0 ht

/-- Upper-triangular 2×2 damped-trend ETS step matrix `[[α_l, φ], [0, φ]]`
(matching `AdditiveETSNode`, which sets `α_l = 0.995`). -/
def etsStepOp (α_l φ α β ε : ℝ) : MatrixAffineOp 2 where
  mat := Matrix.of fun i j =>
    match i, j with
    | 0, 0 => α_l
    | 0, 1 => φ
    | 1, 0 => 0
    | 1, 1 => φ
  vec := fun i =>
    match i with
    | 0 => α * ε
    | 1 => β * ε

/-- Previous trend series `prevTrend 0 = b0`, `prevTrend (s + 1) = trend s` matching
`prev_trend = cat([0, trend[:-1]])` when `b0 = 0`. -/
def etsPrevTrend (φ β : ℝ) (ε : ℕ → ℝ) (b0 : ℝ) : ℕ → ℝ
  | 0 => b0
  | s + 1 => seqAffine (fun _ => φ) (fun k => β * ε k) b0 s

private theorem etsStepOp_eval_0 (α_l φ α β ε : ℝ) (x : Fin 2 → ℝ) :
    (etsStepOp α_l φ α β ε).eval x 0 = α_l * x 0 + φ * x 1 + α * ε := by
  simp [etsStepOp, MatrixAffineOp.eval, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

private theorem etsStepOp_eval_1 (α_l φ α β ε : ℝ) (x : Fin 2 → ℝ) :
    (etsStepOp α_l φ α β ε).eval x 1 = φ * x 1 + β * ε := by
  simp [etsStepOp, MatrixAffineOp.eval, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-- Exact decoupling of the 2×2 upper-triangular damped-trend ETS matrix scan into two
sequential 1D scalar affine scans (trend first, then level forced by `φ * prevTrend + α * ε`). -/
theorem ets_2x2_decouples (α_l φ α β : ℝ) (ε : ℕ → ℝ) (l0 b0 : ℝ) (t : ℕ) :
    let x0 : Fin 2 → ℝ := fun i => match i with | 0 => l0 | 1 => b0
    let state := seqRec MatrixAffineOp.eval (fun s => etsStepOp α_l φ α β (ε s)) x0 t
    let trend := seqAffine (fun _ => φ) (fun s => β * ε s) b0 t
    let level := seqAffine (fun _ => α_l)
      (fun s => φ * etsPrevTrend φ β ε b0 s + α * ε s) l0 t
    state 0 = level ∧ state 1 = trend := by
  induction t with
  | zero =>
    constructor
    · simp [seqRec, etsStepOp_eval_0, seqAffine, etsPrevTrend]; ring
    · simp [seqRec, etsStepOp_eval_1, seqAffine]
  | succ t ih =>
    rcases ih with ⟨ih0, ih1⟩
    constructor
    · simp only [seqRec, etsStepOp_eval_0, seqAffine]
      rw [ih0, ih1]
      change _ = α_l * seqAffine (fun _ => α_l)
          (fun s => φ * etsPrevTrend φ β ε b0 s + α * ε s) l0 t +
          (φ * seqAffine (fun _ => φ) (fun s => β * ε s) b0 t + α * ε (t + 1))
      ring
    · simp only [seqRec, etsStepOp_eval_1, seqAffine]
      rw [ih1]

/-- Parallel Hillis–Steele form of `ets_2x2_decouples`: the 2×2 matrix scan equals two 1D
Hillis–Steele scalar affine scans (matching `AdditiveETSNode.forward`). -/
theorem hillisSteele_ets_2x2_eq_two_1d_scans (α_l φ α β : ℝ) (ε : ℕ → ℝ)
    {T t : ℕ} (ht : t < T) :
    let x0 : Fin 2 → ℝ := fun _ => 0
    let trendOps := fun s => AffineOp.mk φ (β * ε s)
    let trendScan := fun s => (hillisSteele trendOps (Nat.clog 2 T) s).eval 0
    let prevTrend := fun s => match s with | 0 => 0 | s' + 1 => trendScan s'
    let levelOps := fun s => AffineOp.mk α_l (φ * prevTrend s + α * ε s)
    let matState := (hillisSteele (fun s => etsStepOp α_l φ α β (ε s)) (Nat.clog 2 T) t).eval x0
    matState 0 = (hillisSteele levelOps (Nat.clog 2 T) t).eval 0 ∧
      matState 1 = trendScan t := by
  have hdec := ets_2x2_decouples α_l φ α β ε 0 0 t
  have hmat := hillisSteele_matrixAffine_eq_seq (fun s => etsStepOp α_l φ α β (ε s)) (fun _ => 0) ht
  have htr : ∀ s, s < T →
      (hillisSteele (fun k => AffineOp.mk φ (β * ε k)) (Nat.clog 2 T) s).eval 0 =
        seqAffine (fun _ => φ) (fun k => β * ε k) 0 s :=
    fun s hs => hillisSteele_affine_eq_seq _ _ 0 hs
  have hx0_eq : (fun _ : Fin 2 => (0 : ℝ)) = (fun i : Fin 2 => match i with | 0 => 0 | 1 => 0) := by
    funext ⟨i, hi⟩
    match i, hi with
    | 0, _ => rfl
    | 1, _ => rfl
  refine ⟨?_, ?_⟩
  · rw [show (hillisSteele (fun s => etsStepOp α_l φ α β (ε s)) (Nat.clog 2 T) t).eval
        (fun _ => 0) 0 =
        seqRec MatrixAffineOp.eval (fun s => etsStepOp α_l φ α β (ε s))
          (fun i => match i with | 0 => 0 | 1 => 0) t 0 by
      simpa [hx0_eq] using congrFun hmat 0]
    rw [hdec.1]
    rw [hillisSteele_affine_eq_seq (fun _ => α_l) _ 0 ht]
    have heq : ∀ s, s ≤ t →
        φ * (match s with
          | 0 => 0
          | s' + 1 => (hillisSteele (fun k => AffineOp.mk φ (β * ε k)) (Nat.clog 2 T) s').eval 0) +
          α * ε s =
        φ * etsPrevTrend φ β ε 0 s + α * ε s := by
      intro s hs
      cases s with
      | zero => rfl
      | succ s' =>
        simp only [etsPrevTrend]
        rw [htr s' (by omega)]
    clear hmat hdec htr ht hx0_eq
    induction t with
    | zero => simp [seqAffine, etsPrevTrend]
    | succ t ih =>
      simp only [seqAffine]
      rw [ih (fun s hs => heq s (by omega)), heq (t + 1) le_rfl]
  · rw [show (hillisSteele (fun s => etsStepOp α_l φ α β (ε s)) (Nat.clog 2 T) t).eval
        (fun _ => 0) 1 =
        seqRec MatrixAffineOp.eval (fun s => etsStepOp α_l φ α β (ε s))
          (fun i => match i with | 0 => 0 | 1 => 0) t 1 by
      simpa [hx0_eq] using congrFun hmat 1]
    rw [hdec.2]
    exact (htr t ht).symm

/-! ### Strided seasonal doubling scan (`AdditiveETSNode._sample_strided_seasonal`) -/

/-- Initial seasonal buffer: `if t < p then φ * sInit t + u t else u t`. -/
def stridedInit (p : ℕ) (φ : ℝ) (u sInit : ℕ → ℝ) (t : ℕ) : ℝ :=
  if t < p then φ * sInit t + u t else u t

/-- One period-`p` strided doubling step with lag `p * 2 ^ k`. -/
def stridedSeasonalStep (p : ℕ) (φ : ℝ) (buf : ℕ → ℝ) (k t : ℕ) : ℝ :=
  if p * 2 ^ k ≤ t then buf t + φ ^ (2 ^ k) * buf (t - p * 2 ^ k) else buf t

/-- Output after `k` period-`p` strided doubling steps. -/
def stridedSeasonal (p : ℕ) (φ : ℝ) (u sInit : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0, t => stridedInit p φ u sInit t
  | k + 1, t => stridedSeasonalStep p φ (stridedSeasonal p φ u sInit k) k t

/-- Residue-`r` affine operator sequence feeding `HillisSteele`. -/
def seasonalResidueOps (p : ℕ) (φ : ℝ) (u sInit : ℕ → ℝ) (r j : ℕ) : AffineOp :=
  ⟨φ, stridedInit p φ u sInit (j * p + r)⟩

private theorem hillisSteele_affine_const_a (φ : ℝ) (b : ℕ → ℝ) (k q : ℕ) :
    (hillisSteele (fun j => AffineOp.mk φ (b j)) k q).a =
      φ ^ min (q + 1) (2 ^ k) := by
  induction k generalizing q with
  | zero =>
    simp [hillisSteele]
  | succ k ih =>
    simp only [hillisSteele, hillisSteeleStep]
    by_cases hq : 2 ^ k ≤ q
    · simp only [hq, ↓reduceIte, AffineOp.mul_a, ih q, ih (q - 2 ^ k), ← pow_add]
      congr 1
      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ, Nat.mul_two]
      omega
    · simp only [hq, ↓reduceIte, ih q]
      congr 1
      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ, Nat.mul_two]
      omega

/-- The period-`p` strided doubling buffer equals the `.b` component of `hillisSteele` along residue class `r = t % p`. -/
theorem stridedSeasonal_eq_hillisSteele_residue (p : ℕ) (φ : ℝ) (u sInit : ℕ → ℝ)
    (k q r : ℕ) (hr : r < p) :
    stridedSeasonal p φ u sInit k (q * p + r) =
      (hillisSteele (seasonalResidueOps p φ u sInit r) k q).b := by
  induction k generalizing q with
  | zero => rfl
  | succ k ih =>
    simp only [stridedSeasonal, stridedSeasonalStep, hillisSteele, hillisSteeleStep]
    have hcond : p * 2 ^ k ≤ q * p + r ↔ 2 ^ k ≤ q := by
      constructor
      · intro h
        by_contra hlt
        have hq : q + 1 ≤ 2 ^ k := by omega
        have hmul : (q + 1) * p ≤ 2 ^ k * p := Nat.mul_le_mul_right p hq
        rw [Nat.add_mul, one_mul, Nat.mul_comm (2 ^ k) p] at hmul
        omega
      · intro h
        have hmul : 2 ^ k * p ≤ q * p := Nat.mul_le_mul_right p h
        rw [Nat.mul_comm (2 ^ k) p] at hmul
        omega
    by_cases hq : 2 ^ k ≤ q
    · have hcond' : p * 2 ^ k ≤ q * p + r := hcond.mpr hq
      simp only [hcond', hq, ↓reduceIte, AffineOp.mul_b]
      have hsub : q * p + r - p * 2 ^ k = (q - 2 ^ k) * p + r := by
        have hmul : 2 ^ k * p ≤ q * p := Nat.mul_le_mul_right p hq
        calc
          q * p + r - p * 2 ^ k = q * p + r - 2 ^ k * p := by rw [Nat.mul_comm p (2 ^ k)]
          _ = q * p - 2 ^ k * p + r := by omega
          _ = (q - 2 ^ k) * p + r := by rw [Nat.sub_mul]
      have hcoeff : (hillisSteele (seasonalResidueOps p φ u sInit r) k q).a = φ ^ (2 ^ k) := by
        have := hillisSteele_affine_const_a φ (fun j => stridedInit p φ u sInit (j * p + r)) k q
        have hmin : min (q + 1) (2 ^ k) = 2 ^ k := by omega
        rw [hmin] at this
        exact this
      rw [hsub, ih q, ih (q - 2 ^ k), hcoeff]
      ring
    · have hcond' : ¬ p * 2 ^ k ≤ q * p + r := fun h => hq (hcond.mp h)
      simp only [hcond', hq, ↓reduceIte, ih q]

/-- Per-residue sequential seasonal recurrence `s_t = φ * s_{t - p} + u_t` (`s_t = φ * sInit_t + u_t` for `t < p`). -/
def seqSeasonal (p : ℕ) (hp : 0 < p) (φ : ℝ) (u sInit : ℕ → ℝ) (t : ℕ) : ℝ :=
  if t < p then φ * sInit t + u t
  else φ * seqSeasonal p hp φ u sInit (t - p) + u t
termination_by t
decreasing_by omega

theorem seqSeasonal_eq_residue_seqAffine (p : ℕ) (hp : 0 < p) (φ : ℝ) (u sInit : ℕ → ℝ)
    (q r : ℕ) (hr : r < p) :
    seqSeasonal p hp φ u sInit (q * p + r) =
      seqAffine (fun _ => φ) (fun j => u (j * p + r)) (sInit r) q := by
  induction q with
  | zero =>
    unfold seqSeasonal
    simp [hr, seqAffine]
  | succ q ih =>
    have hge : ¬ (q + 1) * p + r < p := by
      have : p ≤ (q + 1) * p := by simpa using Nat.mul_le_mul_right p (Nat.succ_pos q)
      omega
    have hsub : (q + 1) * p + r - p = q * p + r := by
      rw [Nat.add_mul, one_mul]; omega
    conv_lhs => unfold seqSeasonal
    simp only [hge, ↓reduceIte]
    rw [hsub, ih, seqAffine]

/-- Exact equivalence of `AdditiveETSNode._sample_strided_seasonal` (`p_lo << shift_step`) with
the per-residue sequential seasonal recurrence `s_t = φ s_{t - p} + u_t` once `T ≤ p_lo * 2 ^ K`. -/
theorem stridedSeasonal_eq_seqSeasonal {p p_lo T K t : ℕ}
    (hp_lo : 0 < p_lo) (hle : p_lo ≤ p) (hstop : T ≤ p_lo * 2 ^ K) (ht : t < T)
    (φ : ℝ) (u sInit : ℕ → ℝ) :
    stridedSeasonal p φ u sInit K t = seqSeasonal p (lt_of_lt_of_le hp_lo hle) φ u sInit t := by
  have hp : 0 < p := lt_of_lt_of_le hp_lo hle
  set q := t / p
  set r := t % p
  have hr : r < p := Nat.mod_lt t hp
  have ht_eq : q * p + r = t := by
    have := Nat.div_add_mod t p
    rw [Nat.mul_comm] at this
    exact this
  have hq_lt : q < 2 ^ K := by
    have h1 : q * p < p * 2 ^ K := calc
      q * p ≤ q * p + r := Nat.le_add_right _ _
      _ = t := ht_eq
      _ < T := ht
      _ ≤ p_lo * 2 ^ K := hstop
      _ ≤ p * 2 ^ K := Nat.mul_le_mul_right _ hle
    rw [Nat.mul_comm p (2 ^ K)] at h1
    exact Nat.lt_of_mul_lt_mul_right h1
  rw [← ht_eq, stridedSeasonal_eq_hillisSteele_residue p φ u sInit K q r hr,
    hillisSteele_eq_seqPrefix _ hq_lt, seqSeasonal_eq_residue_seqAffine p hp φ u sInit q r hr]
  clear ht_eq hq_lt ht hstop
  have heq : (seqPrefix (seasonalResidueOps p φ u sInit r) q).eval 0 =
      (seqPrefix (seasonalResidueOps p φ u sInit r) q).b := by simp [AffineOp.eval]
  rw [← heq, act_seqPrefix_eq_seqRec AffineOp.eval AffineOp.eval_mul]
  induction q with
  | zero =>
    simp [seqRec, seasonalResidueOps, stridedInit, hr, seqAffine, AffineOp.eval]
  | succ q ih =>
    have hge : ¬ (q + 1) * p + r < p := by
      have : p ≤ (q + 1) * p := by simpa using Nat.mul_le_mul_right p (Nat.succ_pos q)
      omega
    simp [seqRec, seasonalResidueOps, stridedInit, hge, seqAffine, AffineOp.eval, ih]

/-- ETS specialization matching `AdditiveETSNode._sample_strided_seasonal` with independent
damping `φ_s` and innovation weight `γ` (`s_t = φ_s * s_{t - p} + γ * ε_t`). -/
theorem stridedSeasonal_ets_eq_seq {p p_lo T K t : ℕ}
    (hp_lo : 0 < p_lo) (hle : p_lo ≤ p) (hstop : T ≤ p_lo * 2 ^ K) (ht : t < T)
    (φ_s γ : ℝ) (ε sInit : ℕ → ℝ) :
    stridedSeasonal p φ_s (fun s => γ * ε s) sInit K t =
      seqSeasonal p (lt_of_lt_of_le hp_lo hle) φ_s (fun s => γ * ε s) sInit t :=
  stridedSeasonal_eq_seqSeasonal hp_lo hle hstop ht φ_s (fun s => γ * ε s) sInit

/-- Textbook specialization `s_t = (1 - γ) * s_{t - p} + γ * ε_t` (note: `AdditiveETSNode`
samples `φ_s` independently of `γ`; use `stridedSeasonal_ets_eq_seq` for the runtime node). -/
theorem stridedSeasonal_coupled_gamma_eq_seq {p p_lo T K t : ℕ}
    (hp_lo : 0 < p_lo) (hle : p_lo ≤ p) (hstop : T ≤ p_lo * 2 ^ K) (ht : t < T)
    (γ : ℝ) (ε sInit : ℕ → ℝ) :
    stridedSeasonal p (1 - γ) (fun s => γ * ε s) sInit K t =
      seqSeasonal p (lt_of_lt_of_le hp_lo hle) (1 - γ) (fun s => γ * ε s) sInit t :=
  stridedSeasonal_ets_eq_seq hp_lo hle hstop ht (1 - γ) γ ε sInit

/-! ### Causal zero-run envelope scan (`aiono/processes/long_range.py::_causal_envelope_scan_f64`) -/

/-- Exact integer zero-run update matching `is_zero = (u == 0.0)` and `zero_run` scan. -/
noncomputable def zeroRunStep (zPrev : ℕ) (u_t : ℝ) : ℕ :=
  if u_t = 0 then zPrev + 1 else 0

/-- Sequential zero-run counter of length `n` starting from carry `zPrev`. -/
noncomputable def zeroRunSeq (u : ℕ → ℝ) (zPrev : ℕ) : ℕ → ℕ
  | 0 => zPrev
  | t + 1 => zeroRunStep (zeroRunSeq u zPrev t) (u t)

/-- `blelloch_affine_scan(is_zero, is_zero, y0=zPrev)` computes exact `(zeroRunSeq u zPrev (t+1) : ℝ)`. -/
theorem hillisSteele_zeroRun_eq_nat (u : ℕ → ℝ) (zPrev : ℕ) {T t : ℕ} (ht : t < T) :
    let isZero : ℕ → ℝ := fun s => if u s = 0 then 1 else 0
    (hillisSteele (fun s => AffineOp.mk (isZero s) (isZero s)) (Nat.clog 2 T) t).eval
        (zPrev : ℝ) =
      (zeroRunSeq u zPrev (t + 1) : ℝ) := by
  dsimp only
  rw [hillisSteele_affine_eq_seq _ _ (zPrev : ℝ) ht]
  induction t with
  | zero =>
    by_cases h : u 0 = 0 <;> simp [seqAffine, zeroRunSeq, zeroRunStep, h]
  | succ t ih =>
    by_cases h : u (t + 1) = 0
    · simp [seqAffine, zeroRunSeq, zeroRunStep, h, ih (by omega)]
    · simp [seqAffine, zeroRunSeq, zeroRunStep, h]

/-- One step of the fixed causal envelope recurrence with both `expired_prev` and `expired_here`. -/
noncomputable def envStep (effTail : ℕ) (ρ envPrev : ℝ) (zPrev : ℕ) (u_t : ℝ) : ℝ × ℕ :=
  let zHere := zeroRunStep zPrev u_t
  let rawCoeff := (1 - clip 0 1 |u_t|) * ρ
  let coeff := if zPrev > effTail ∨ zHere > effTail then 0 else rawCoeff
  let rawEnv := coeff * envPrev + u_t
  let envHere := if zHere > effTail then 0 else rawEnv
  (envHere, zHere)

/-- Variant using only `expired_here` (no `expired_prev` guard). -/
noncomputable def envStepHereOnly (effTail : ℕ) (ρ envPrev : ℝ) (zPrev : ℕ) (u_t : ℝ) : ℝ × ℕ :=
  let zHere := zeroRunStep zPrev u_t
  let rawCoeff := (1 - clip 0 1 |u_t|) * ρ
  let coeff := if zHere > effTail then 0 else rawCoeff
  let rawEnv := coeff * envPrev + u_t
  let envHere := if zHere > effTail then 0 else rawEnv
  (envHere, zHere)

/-- Carry consistency predicate: an expired zero-run always carries zero envelope. -/
def CarryConsistent (effTail : ℕ) (env : ℝ) (z : ℕ) : Prop :=
  z > effTail → env = 0

/-- `envStep` preserves carry consistency for all inputs. -/
theorem envStep_preserves_consistency (effTail : ℕ) (ρ envPrev : ℝ) (zPrev : ℕ) (u_t : ℝ) :
    CarryConsistent effTail (envStep effTail ρ envPrev zPrev u_t).1
      (envStep effTail ρ envPrev zPrev u_t).2 := by
  intro hgt
  simp only [envStep] at hgt ⊢
  simp only [hgt, ↓reduceIte]

/-- Under consistent carries, `expired_here` alone yields the exact same transition as
`expired_prev ∨ expired_here`. The `expired_prev` guard exists strictly to neutralize arbitrary
inconsistent external carries with `zPrev > effTail` and `envPrev ≠ 0`. -/
theorem envStep_eq_hereOnly_of_consistent (effTail : ℕ) (ρ envPrev : ℝ) (zPrev : ℕ) (u_t : ℝ)
    (hcons : CarryConsistent effTail envPrev zPrev) :
    envStep effTail ρ envPrev zPrev u_t = envStepHereOnly effTail ρ envPrev zPrev u_t := by
  by_cases hprev : zPrev > effTail
  · have henv : envPrev = 0 := hcons hprev
    simp [envStep, envStepHereOnly, henv]
  · simp [envStep, envStepHereOnly, hprev]

/-- Run the fixed causal envelope recurrence over `n` steps starting at `(envPrev, zPrev)`. -/
noncomputable def envelopeRun (effTail : ℕ) (ρ : ℝ) (u : ℕ → ℝ) (envPrev : ℝ) (zPrev : ℕ) : ℕ → ℝ × ℕ
  | 0 => (envPrev, zPrev)
  | t + 1 =>
    let st := envelopeRun effTail ρ u envPrev zPrev t
    envStep effTail ρ st.1 st.2 (u t)

/-- Two-pass parallel formulation mirroring `_causal_envelope_scan_f64` verbatim. -/
noncomputable def causalEnvelopeScan (u : ℕ → ℝ) (ρ envPrev : ℝ) (zPrev effTail n t : ℕ) : ℝ :=
  let isZero : ℕ → ℝ := fun s => if u s = 0 then 1 else 0
  let zScan : ℕ → ℝ := fun s =>
    (hillisSteele (fun j => AffineOp.mk (isZero j) (isZero j)) (Nat.clog 2 n) s).eval (zPrev : ℝ)
  let prevZ : ℕ → ℝ := fun s => match s with | 0 => (zPrev : ℝ) | s' + 1 => zScan s'
  let decayCoeff : ℕ → ℝ := fun s =>
    if (effTail : ℝ) < prevZ s ∨ (effTail : ℝ) < zScan s then 0
    else (1 - clip 0 1 |u s|) * ρ
  let envRaw :=
    (hillisSteele (fun j => AffineOp.mk (decayCoeff j) (u j)) (Nat.clog 2 n) t).eval envPrev
  if (effTail : ℝ) < zScan t then 0 else envRaw

/-- The two-pass Hillis–Steele `_causal_envelope_scan_f64` matches `envelopeRun` at every `t < n`. -/
theorem causalEnvelopeScan_eq_envelopeRun (u : ℕ → ℝ) (ρ envPrev : ℝ) (zPrev effTail : ℕ)
    {n t : ℕ} (ht : t < n) :
    causalEnvelopeScan u ρ envPrev zPrev effTail n t =
      (envelopeRun effTail ρ u envPrev zPrev (t + 1)).1 := by
  unfold causalEnvelopeScan
  dsimp only
  have hz : ∀ s, s < n →
      (hillisSteele (fun j => AffineOp.mk (if u j = 0 then 1 else 0) (if u j = 0 then 1 else 0))
        (Nat.clog 2 n) s).eval (zPrev : ℝ) = (zeroRunSeq u zPrev (s + 1) : ℝ) :=
    fun s hs => hillisSteele_zeroRun_eq_nat u zPrev hs
  have hzRun : ∀ s, (envelopeRun effTail ρ u envPrev zPrev s).2 = zeroRunSeq u zPrev s := by
    intro s
    induction s with
    | zero => rfl
    | succ s ih => simp [envelopeRun, envStep, zeroRunSeq, ih]
  rw [hillisSteele_affine_eq_seq _ _ envPrev ht]
  have hraw : ∀ s, s < n →
      seqAffine (fun j =>
          if (effTail : ℝ) < (match j with
            | 0 => (zPrev : ℝ)
            | j' + 1 => (hillisSteele
                (fun i => AffineOp.mk (if u i = 0 then 1 else 0) (if u i = 0 then 1 else 0))
                (Nat.clog 2 n) j').eval (zPrev : ℝ)) ∨
            (effTail : ℝ) < (hillisSteele
                (fun i => AffineOp.mk (if u i = 0 then 1 else 0) (if u i = 0 then 1 else 0))
                (Nat.clog 2 n) j).eval (zPrev : ℝ)
          then 0
          else (1 - clip 0 1 |u j|) * ρ)
        u envPrev s =
      (let st := envelopeRun effTail ρ u envPrev zPrev s
       let zHere := zeroRunStep st.2 (u s)
       let coeff := if st.2 > effTail ∨ zHere > effTail then 0
                    else (1 - clip 0 1 |u s|) * ρ
       coeff * st.1 + u s) := by
    intro s hs
    induction s with
    | zero =>
      simp only [seqAffine, hz 0 hs, zeroRunSeq, envelopeRun, Nat.cast_lt, gt_iff_lt]
    | succ s ih =>
      have hzs : (hillisSteele
          (fun i => AffineOp.mk (if u i = 0 then 1 else 0) (if u i = 0 then 1 else 0))
          (Nat.clog 2 n) s).eval (zPrev : ℝ) = (zeroRunSeq u zPrev (s + 1) : ℝ) := hz s (by omega)
      have hzs1 : (hillisSteele
          (fun i => AffineOp.mk (if u i = 0 then 1 else 0) (if u i = 0 then 1 else 0))
          (Nat.clog 2 n) (s + 1)).eval (zPrev : ℝ) = (zeroRunSeq u zPrev (s + 2) : ℝ) := hz (s + 1) hs
      simp only [seqAffine, hzs, hzs1, Nat.cast_lt, gt_iff_lt]
      rw [ih (by omega)]
      simp only [envelopeRun, envStep, hzRun]
      by_cases hgt : effTail < zeroRunSeq u zPrev (s + 1)
      · simp only [zeroRunSeq, gt_iff_lt] at hgt ⊢
        simp only [hgt, true_or, ↓reduceIte]
        ring
      · simp only [zeroRunSeq, gt_iff_lt] at hgt ⊢
        simp only [hgt, ↓reduceIte]
  simp only [hz t ht, hraw t ht, Nat.cast_lt, envelopeRun, envStep, hzRun, zeroRunSeq, gt_iff_lt]

/-- Exact chunk-invariance of `envelopeRun` for any split boundary `k ≤ n` and any carry. -/
theorem envelopeRun_chunk_invariant (effTail : ℕ) (ρ : ℝ) (u : ℕ → ℝ) (envPrev : ℝ) (zPrev : ℕ)
    (k m : ℕ) :
    envelopeRun effTail ρ u envPrev zPrev (k + m) =
      let carry := envelopeRun effTail ρ u envPrev zPrev k
      envelopeRun effTail ρ (fun j => u (k + j)) carry.1 carry.2 m := by
  induction m with
  | zero => simp [envelopeRun]
  | succ m ih =>
    have hadd : k + (m + 1) = (k + m) + 1 := by omega
    rw [hadd]
    simp only [envelopeRun]
    rw [ih]

/-- `envelopeRun` preserves carry consistency across any prefix length `k : ℕ`. -/
theorem envelopeRun_preserves_consistency (effTail : ℕ) (ρ : ℝ) (u : ℕ → ℝ)
    (envPrev : ℝ) (zPrev : ℕ) (hcons : CarryConsistent effTail envPrev zPrev) (k : ℕ) :
    let carry := envelopeRun effTail ρ u envPrev zPrev k
    CarryConsistent effTail carry.1 carry.2 := by
  cases k with
  | zero => exact hcons
  | succ k' => exact envStep_preserves_consistency _ _ _ _ _

/-- Exact chunk-invariance of the two-pass `causalEnvelopeScan` for any `effTail`, split boundary
`k < n`, offset `j < n - k`, and any carry (iteration splits unconditionally; see
`envStep_eq_hereOnly_of_consistent` for the equivalence between `expired_here` and
`expired_prev ∨ expired_here` under consistent carries, and `envelopeRun_preserves_consistency`
for propagating consistency to the split carry). -/
theorem causalEnvelopeScan_chunk_invariant (u : ℕ → ℝ) (ρ envPrev : ℝ) (zPrev effTail : ℕ)
    {n k j : ℕ} (hkj : k + j < n) :
    let carry := envelopeRun effTail ρ u envPrev zPrev k
    causalEnvelopeScan u ρ envPrev zPrev effTail n (k + j) =
      causalEnvelopeScan (fun s => u (k + s)) ρ carry.1 carry.2 effTail (n - k) j := by
  dsimp only
  rw [causalEnvelopeScan_eq_envelopeRun u ρ envPrev zPrev effTail hkj]
  rw [causalEnvelopeScan_eq_envelopeRun (fun s => u (k + s)) ρ _ _ effTail (by omega)]
  have h := congrArg Prod.fst (envelopeRun_chunk_invariant effTail ρ u envPrev zPrev k (j + 1))
  simpa [Nat.add_assoc] using h

/-- Post-masking-only recurrence (the buggy pre-fix baseline): keeps unmasked `rawEnv` in the scan
and zeros only the emitted output when `zHere > effTail`. -/
noncomputable def postMaskOnlyStep (effTail : ℕ) (ρ rawEnvPrev : ℝ) (zPrev : ℕ) (u_t : ℝ) : ℝ × ℝ × ℕ :=
  let zHere := zeroRunStep zPrev u_t
  let rawCoeff := (1 - clip 0 1 |u_t|) * ρ
  let rawEnv := rawCoeff * rawEnvPrev + u_t
  let envOut := if zHere > effTail then 0 else rawEnv
  (envOut, rawEnv, zHere)

noncomputable def postMaskOnlyRun (effTail : ℕ) (ρ : ℝ) (u : ℕ → ℝ) (envPrev : ℝ) (zPrev : ℕ) :
    ℕ → ℝ × ℝ × ℕ
  | 0 => (envPrev, envPrev, zPrev)
  | t + 1 =>
    let st := postMaskOnlyRun effTail ρ u envPrev zPrev t
    postMaskOnlyStep effTail ρ st.2.1 st.2.2 (u t)

/-- Minimal R2 counterexample sequence: `u = [1, 0, 0, 1/2]`. -/
noncomputable def r2Input : ℕ → ℝ
  | 0 => 1
  | 1 => 0
  | 2 => 0
  | 3 => 1 / 2
  | _ => 0

/-- Minimal R2 counterexample: with `u = [1, 0, 0, 1/2]`, `ρ = 1/2`, `effTail = 1`,
post-masking-only produces `9/16` unsplit vs `1/2` split at index `3`, whereas the fixed
`causalEnvelopeScan` produces `1/2` under both partitions. -/
theorem r2_postMaskOnly_counterexample_and_fix :
    let ρ : ℝ := 1 / 2
    let effTail : ℕ := 1
    let carryBug := postMaskOnlyRun effTail ρ r2Input 0 0 3
    let carryFix := envelopeRun effTail ρ r2Input 0 0 3
    (postMaskOnlyRun effTail ρ r2Input 0 0 4).1 = 9 / 16 ∧
      (postMaskOnlyRun effTail ρ (fun j => r2Input (3 + j)) carryBug.1 carryBug.2.2 1).1 = 1 / 2 ∧
      causalEnvelopeScan r2Input ρ 0 0 effTail 4 3 = 1 / 2 ∧
      causalEnvelopeScan (fun j => r2Input (3 + j)) ρ carryFix.1 carryFix.2 effTail 1 0 = 1 / 2 := by
  have hclip0 : clip 0 1 (0 : ℝ) = 0 := by norm_num [clip]
  have hclip1 : clip 0 1 (1 : ℝ) = 1 := by norm_num [clip]
  have hclipHalf : clip 0 1 (1 / 2 : ℝ) = 1 / 2 := by norm_num [clip]
  refine ⟨?_, ?_, ?_, ?_⟩
  · norm_num [postMaskOnlyRun, postMaskOnlyStep, r2Input, zeroRunStep, hclip0, hclip1, hclipHalf]
  · norm_num [postMaskOnlyRun, postMaskOnlyStep, r2Input, zeroRunStep, hclip0, hclip1, hclipHalf]
  · rw [causalEnvelopeScan_eq_envelopeRun r2Input (1 / 2) 0 0 1 (by omega : 3 < 4)]
    norm_num [envelopeRun, envStep, r2Input, zeroRunStep, hclip0, hclip1, hclipHalf]
  · rw [causalEnvelopeScan_eq_envelopeRun (fun j => r2Input (3 + j)) (1 / 2) _ _ 1 (by omega : 0 < 1)]
    norm_num [envelopeRun, envStep, r2Input, zeroRunStep, hclip0, hclip1, hclipHalf]

/-! ### Complex 1-pole affine scan (`blelloch_complex_affine_scan` & `resonator_pole_scan`) -/

/-- First-order complex affine map `z ↦ a * z + b` stored explicitly as `(re, im)` pairs
(mirroring `aiono/processes/_scan.py::blelloch_complex_affine_scan`). -/
@[ext]
structure ComplexAffineOp where
  a_re : ℝ
  a_im : ℝ
  b_re : ℝ
  b_im : ℝ

namespace ComplexAffineOp

def eval (op : ComplexAffineOp) (z : ℝ × ℝ) : ℝ × ℝ :=
  (op.a_re * z.1 - op.a_im * z.2 + op.b_re, op.a_re * z.2 + op.a_im * z.1 + op.b_im)

instance : One ComplexAffineOp := ⟨⟨1, 0, 0, 0⟩⟩

/-- Diagrammatic composition matching `blelloch_complex_affine_scan`: apply `op₁` first, then `op₂`. -/
instance : Mul ComplexAffineOp :=
  ⟨fun op₁ op₂ =>
    ⟨op₂.a_re * op₁.a_re - op₂.a_im * op₁.a_im,
     op₂.a_re * op₁.a_im + op₂.a_im * op₁.a_re,
     op₂.a_re * op₁.b_re - op₂.a_im * op₁.b_im + op₂.b_re,
     op₂.a_re * op₁.b_im + op₂.a_im * op₁.b_re + op₂.b_im⟩⟩

@[simp] theorem one_a_re : (1 : ComplexAffineOp).a_re = 1 := rfl
@[simp] theorem one_a_im : (1 : ComplexAffineOp).a_im = 0 := rfl
@[simp] theorem one_b_re : (1 : ComplexAffineOp).b_re = 0 := rfl
@[simp] theorem one_b_im : (1 : ComplexAffineOp).b_im = 0 := rfl
@[simp] theorem mul_a_re (x y : ComplexAffineOp) :
    (x * y).a_re = y.a_re * x.a_re - y.a_im * x.a_im := rfl
@[simp] theorem mul_a_im (x y : ComplexAffineOp) :
    (x * y).a_im = y.a_re * x.a_im + y.a_im * x.a_re := rfl
@[simp] theorem mul_b_re (x y : ComplexAffineOp) :
    (x * y).b_re = y.a_re * x.b_re - y.a_im * x.b_im + y.b_re := rfl
@[simp] theorem mul_b_im (x y : ComplexAffineOp) :
    (x * y).b_im = y.a_re * x.b_im + y.a_im * x.b_re + y.b_im := rfl

instance : Monoid ComplexAffineOp where
  mul_assoc x y z := by ext <;> simp <;> ring
  one_mul x := by ext <;> simp
  mul_one x := by ext <;> simp

theorem eval_one (z : ℝ × ℝ) : (1 : ComplexAffineOp).eval z = z := by
  cases z; simp [eval]

theorem eval_mul (op₁ op₂ : ComplexAffineOp) (z : ℝ × ℝ) :
    (op₁ * op₂).eval z = op₂.eval (op₁.eval z) := by
  cases z; ext <;> simp [eval] <;> ring

/-- Exact embedding into `MatrixAffineOp 2` via the 2×2 real rotation-scaling representation. -/
def toMatrixAffine (op : ComplexAffineOp) : MatrixAffineOp 2 where
  mat := Matrix.of fun i j =>
    match i, j with
    | 0, 0 => op.a_re
    | 0, 1 => -op.a_im
    | 1, 0 => op.a_im
    | 1, 1 => op.a_re
  vec := fun i =>
    match i with
    | 0 => op.b_re
    | 1 => op.b_im

theorem toMatrixAffine_one : toMatrixAffine 1 = 1 := by
  ext i j
  · fin_cases i <;> fin_cases j <;> simp [toMatrixAffine, MatrixAffineOp.one_mat]
  · fin_cases i <;> simp [toMatrixAffine, MatrixAffineOp.one_vec]

theorem toMatrixAffine_mul (op₁ op₂ : ComplexAffineOp) :
    toMatrixAffine (op₁ * op₂) = toMatrixAffine op₁ * toMatrixAffine op₂ := by
  ext i j
  · fin_cases i <;> fin_cases j <;>
      simp [toMatrixAffine, Matrix.mul_apply, Fin.sum_univ_two] <;> ring
  · fin_cases i <;>
      simp [toMatrixAffine, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring

theorem toMatrixAffine_eval (op : ComplexAffineOp) (z : ℝ × ℝ) :
    let v : Fin 2 → ℝ := fun i => match i with | 0 => z.1 | 1 => z.2
    (toMatrixAffine op).eval v 0 = (op.eval z).1 ∧
      (toMatrixAffine op).eval v 1 = (op.eval z).2 := by
  constructor <;>
    simp [toMatrixAffine, MatrixAffineOp.eval, eval, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;>
    ring

theorem hillisSteele_toMatrixAffine (ops : ℕ → ComplexAffineOp) (k t : ℕ) :
    hillisSteele (fun s => toMatrixAffine (ops s)) k t = toMatrixAffine (hillisSteele ops k t) := by
  induction k generalizing t with
  | zero => rfl
  | succ k ih =>
    simp only [hillisSteele, hillisSteeleStep]
    by_cases h : 2 ^ k ≤ t
    · simp only [h, ↓reduceIte, ih t, ih (t - 2 ^ k), toMatrixAffine_mul]
    · simp only [h, ↓reduceIte, ih t]

end ComplexAffineOp

/-- Sequential complex affine recurrence `z_0 = a_0 z0 + b_0`, `z_{t+1} = a_{t+1} z_t + b_{t+1}`. -/
def seqComplexAffine (a b : ℕ → ℝ × ℝ) (z0 : ℝ × ℝ) : ℕ → ℝ × ℝ
  | 0 => (ComplexAffineOp.mk (a 0).1 (a 0).2 (b 0).1 (b 0).2).eval z0
  | t + 1 =>
    (ComplexAffineOp.mk (a (t + 1)).1 (a (t + 1)).2 (b (t + 1)).1 (b (t + 1)).2).eval
      (seqComplexAffine a b z0 t)

theorem seqComplexAffine_eq_matrixSeq (a b : ℕ → ℝ × ℝ) (z0 : ℝ × ℝ) (t : ℕ) :
    let v0 : Fin 2 → ℝ := fun i => match i with | 0 => z0.1 | 1 => z0.2
    let mseq := seqRec MatrixAffineOp.eval
      (fun s => ComplexAffineOp.toMatrixAffine ⟨(a s).1, (a s).2, (b s).1, (b s).2⟩) v0 t
    mseq 0 = (seqComplexAffine a b z0 t).1 ∧ mseq 1 = (seqComplexAffine a b z0 t).2 := by
  induction t with
  | zero =>
    simpa [seqRec, seqComplexAffine] using
      ComplexAffineOp.toMatrixAffine_eval ⟨(a 0).1, (a 0).2, (b 0).1, (b 0).2⟩ z0
  | succ t ih =>
    rcases ih with ⟨ih0, ih1⟩
    simp only [seqRec, seqComplexAffine]
    have hv : seqRec MatrixAffineOp.eval
        (fun s => ComplexAffineOp.toMatrixAffine ⟨(a s).1, (a s).2, (b s).1, (b s).2⟩)
        (fun i : Fin 2 => match i with | 0 => z0.1 | 1 => z0.2) t =
      (fun i : Fin 2 => match i with
        | 0 => (seqComplexAffine a b z0 t).1
        | 1 => (seqComplexAffine a b z0 t).2) := by
      funext ⟨i, hi⟩
      match i, hi with
      | 0, _ => exact ih0
      | 1, _ => exact ih1
    rw [hv]
    exact ComplexAffineOp.toMatrixAffine_eval
      ⟨(a (t + 1)).1, (a (t + 1)).2, (b (t + 1)).1, (b (t + 1)).2⟩
      (seqComplexAffine a b z0 t)

/-- `ceil(log₂ T)` Hillis–Steele complex affine scan matches `seqComplexAffine`, proved by
bridging through `ComplexAffineOp.toMatrixAffine` to `hillisSteele_matrixAffine_eq_seq`. -/
theorem hillisSteele_complexAffine_eq_seq (a b : ℕ → ℝ × ℝ) (z0 : ℝ × ℝ)
    {T t : ℕ} (ht : t < T) :
    (hillisSteele (fun s => ComplexAffineOp.mk (a s).1 (a s).2 (b s).1 (b s).2)
      (Nat.clog 2 T) t).eval z0 = seqComplexAffine a b z0 t := by
  let ops : ℕ → ComplexAffineOp := fun s => ⟨(a s).1, (a s).2, (b s).1, (b s).2⟩
  let v0 : Fin 2 → ℝ := fun i => match i with | 0 => z0.1 | 1 => z0.2
  have hmat := hillisSteele_matrixAffine_eq_seq (fun s => ComplexAffineOp.toMatrixAffine (ops s)) v0 ht
  rw [ComplexAffineOp.hillisSteele_toMatrixAffine] at hmat
  have hev := ComplexAffineOp.toMatrixAffine_eval (hillisSteele ops (Nat.clog 2 T) t) z0
  have hseq := seqComplexAffine_eq_matrixSeq a b z0 t
  ext
  · calc
      ((hillisSteele ops (Nat.clog 2 T) t).eval z0).1
        = (ComplexAffineOp.toMatrixAffine (hillisSteele ops (Nat.clog 2 T) t)).eval v0 0 := hev.1.symm
      _ = seqRec MatrixAffineOp.eval (fun s => ComplexAffineOp.toMatrixAffine (ops s)) v0 t 0 := congrFun hmat 0
      _ = (seqComplexAffine a b z0 t).1 := hseq.1
  · calc
      ((hillisSteele ops (Nat.clog 2 T) t).eval z0).2
        = (ComplexAffineOp.toMatrixAffine (hillisSteele ops (Nat.clog 2 T) t)).eval v0 1 := hev.2.symm
      _ = seqRec MatrixAffineOp.eval (fun s => ComplexAffineOp.toMatrixAffine (ops s)) v0 t 1 := congrFun hmat 1
      _ = (seqComplexAffine a b z0 t).2 := hseq.2

/-- Squared Euclidean norm `re² + im²` of a complex pair. -/
def cNormSq (z : ℝ × ℝ) : ℝ := z.1 ^ 2 + z.2 ^ 2

/-- Euclidean norm `√(re² + im²)` of a complex pair. -/
noncomputable def cNorm (z : ℝ × ℝ) : ℝ := Real.sqrt (cNormSq z)

/-- Explicit complex multiplication on `ℝ × ℝ`. -/
def cMul (a z : ℝ × ℝ) : ℝ × ℝ := (a.1 * z.1 - a.2 * z.2, a.1 * z.2 + a.2 * z.1)

theorem cNormSq_nonneg (z : ℝ × ℝ) : 0 ≤ cNormSq z := by unfold cNormSq; positivity

theorem cNorm_nonneg (z : ℝ × ℝ) : 0 ≤ cNorm z := Real.sqrt_nonneg _

theorem cNorm_mul (a z : ℝ × ℝ) : cNorm (cMul a z) = cNorm a * cNorm z := by
  unfold cNorm cNormSq cMul
  rw [← Real.sqrt_mul (by positivity : 0 ≤ a.1 ^ 2 + a.2 ^ 2)]
  congr 1
  ring

theorem cNorm_add_le (u v : ℝ × ℝ) : cNorm (u.1 + v.1, u.2 + v.2) ≤ cNorm u + cNorm v := by
  have hsq : cNormSq (u.1 + v.1, u.2 + v.2) ≤ (cNorm u + cNorm v) ^ 2 := by
    have hdot : (u.1 * v.1 + u.2 * v.2) ^ 2 ≤ cNormSq u * cNormSq v := by
      have : cNormSq u * cNormSq v - (u.1 * v.1 + u.2 * v.2) ^ 2 = (u.1 * v.2 - u.2 * v.1) ^ 2 := by
        unfold cNormSq; ring
      nlinarith [sq_nonneg (u.1 * v.2 - u.2 * v.1)]
    have hprod : u.1 * v.1 + u.2 * v.2 ≤ cNorm u * cNorm v := by
      have hnn : 0 ≤ cNorm u * cNorm v := mul_nonneg (cNorm_nonneg u) (cNorm_nonneg v)
      have hprod_sq : (cNorm u * cNorm v) ^ 2 = cNormSq u * cNormSq v := by
        unfold cNorm
        rw [mul_pow, Real.sq_sqrt (cNormSq_nonneg u), Real.sq_sqrt (cNormSq_nonneg v)]
      nlinarith
    have hcu : cNorm u ^ 2 = cNormSq u := Real.sq_sqrt (cNormSq_nonneg u)
    have hcv : cNorm v ^ 2 = cNormSq v := Real.sq_sqrt (cNormSq_nonneg v)
    unfold cNormSq at hcu hcv ⊢
    nlinarith
  have hrhs_nn : 0 ≤ cNorm u + cNorm v := add_nonneg (cNorm_nonneg u) (cNorm_nonneg v)
  exact (Real.sqrt_le_iff).2 ⟨hrhs_nn, hsq⟩

/-- **BIBO Stability Bound for Time-Varying 1-Pole Complex Affine Recurrences:**
if `0 ≤ r_max < 1`, `‖a_t‖ ≤ r_max`, and `‖b_t‖ ≤ M` for all `t`, then starting at `0`,
`‖z_t‖ ≤ M / (1 - r_max)` for every `t : ℕ`. -/
theorem complexAffine_bibo_bound (a b : ℕ → ℝ × ℝ) {r_max M : ℝ}
    (hr_nn : 0 ≤ r_max) (hr_lt : r_max < 1) (hM_nn : 0 ≤ M)
    (ha : ∀ t, cNorm (a t) ≤ r_max) (hb : ∀ t, cNorm (b t) ≤ M) (t : ℕ) :
    cNorm (seqComplexAffine a b (0, 0) t) ≤ M / (1 - r_max) := by
  have hden_pos : 0 < 1 - r_max := by linarith
  induction t with
  | zero =>
    have hz : seqComplexAffine a b (0, 0) 0 = b 0 := by
      ext <;> simp [seqComplexAffine, ComplexAffineOp.eval]
    rw [hz]
    have hle : M ≤ M / (1 - r_max) := by
      rw [le_div_iff₀ hden_pos]
      nlinarith
    exact le_trans (hb 0) hle
  | succ t ih =>
    have hstep : seqComplexAffine a b (0, 0) (t + 1) =
        ((cMul (a (t + 1)) (seqComplexAffine a b (0, 0) t)).1 + (b (t + 1)).1,
         (cMul (a (t + 1)) (seqComplexAffine a b (0, 0) t)).2 + (b (t + 1)).2) := by
      ext <;> simp [seqComplexAffine, ComplexAffineOp.eval, cMul]
    rw [hstep]
    calc
      cNorm _ ≤ cNorm (cMul (a (t + 1)) (seqComplexAffine a b (0, 0) t)) + cNorm (b (t + 1)) :=
        cNorm_add_le _ _
      _ = cNorm (a (t + 1)) * cNorm (seqComplexAffine a b (0, 0) t) + cNorm (b (t + 1)) := by
        rw [cNorm_mul]
      _ ≤ r_max * (M / (1 - r_max)) + M := by
        have hmul : cNorm (a (t + 1)) * cNorm (seqComplexAffine a b (0, 0) t) ≤
            r_max * (M / (1 - r_max)) :=
          mul_le_mul (ha (t + 1)) ih (cNorm_nonneg _) hr_nn
        linarith [hb (t + 1)]
      _ = M / (1 - r_max) := by
        have hne : 1 - r_max ≠ 0 := ne_of_gt hden_pos
        field_simp [hne]
        ring

/-- Sharp `(1 - r_t)` gain-normalized BIBO bound: when `‖a_t‖ ≤ r_t ∈ [0, 1)` and
`‖b_t‖ ≤ (1 - r_t) * U`, the resonator state obeys `‖z_t‖ ≤ U` uniformly for all `t`. -/
theorem resonator_bibo_unit_bound (a b : ℕ → ℝ × ℝ) (r : ℕ → ℝ) {U : ℝ}
    (hU_nn : 0 ≤ U) (hr_nn : ∀ t, 0 ≤ r t) (_hr_lt : ∀ t, r t < 1)
    (ha : ∀ t, cNorm (a t) ≤ r t) (hb : ∀ t, cNorm (b t) ≤ (1 - r t) * U) (t : ℕ) :
    cNorm (seqComplexAffine a b (0, 0) t) ≤ U := by
  induction t with
  | zero =>
    have hz : seqComplexAffine a b (0, 0) 0 = b 0 := by
      ext <;> simp [seqComplexAffine, ComplexAffineOp.eval]
    rw [hz]
    have : (1 - r 0) * U ≤ U := by nlinarith [hr_nn 0]
    exact le_trans (hb 0) this
  | succ t ih =>
    have hstep : seqComplexAffine a b (0, 0) (t + 1) =
        ((cMul (a (t + 1)) (seqComplexAffine a b (0, 0) t)).1 + (b (t + 1)).1,
         (cMul (a (t + 1)) (seqComplexAffine a b (0, 0) t)).2 + (b (t + 1)).2) := by
      ext <;> simp [seqComplexAffine, ComplexAffineOp.eval, cMul]
    rw [hstep]
    calc
      cNorm _ ≤ cNorm (cMul (a (t + 1)) (seqComplexAffine a b (0, 0) t)) + cNorm (b (t + 1)) :=
        cNorm_add_le _ _
      _ = cNorm (a (t + 1)) * cNorm (seqComplexAffine a b (0, 0) t) + cNorm (b (t + 1)) := by
        rw [cNorm_mul]
      _ ≤ r (t + 1) * U + (1 - r (t + 1)) * U := by
        have hmul : cNorm (a (t + 1)) * cNorm (seqComplexAffine a b (0, 0) t) ≤ r (t + 1) * U :=
          mul_le_mul (ha (t + 1)) ih (cNorm_nonneg _) (hr_nn (t + 1))
        linarith [hb (t + 1)]
      _ = U := by ring

/-- Constant-`(r, ω)` 1-pole complex resonator sequence with real forcing `x` and gain `(1 - r)`. -/
noncomputable def constResonator (r ω : ℝ) (x : ℕ → ℝ) : ℕ → ℝ × ℝ :=
  seqComplexAffine
    (fun _ => (r * Real.cos ω, r * Real.sin ω))
    (fun t => ((1 - r) * x t, 0))
    (0, 0)

/-- Constant-`(r, ω)` **real part** obeys the 2-pole/1-zero difference equation
`Re(z_{t+2}) - 2r cos(ω) Re(z_{t+1}) + r² Re(z_t) = (1 - r) (x_{t+2} - r cos(ω) x_{t+1})`. -/
theorem resonator_re_pole_zero_eq (r ω : ℝ) (x : ℕ → ℝ) (t : ℕ) :
    let z := constResonator r ω x
    (z (t + 2)).1 - 2 * r * Real.cos ω * (z (t + 1)).1 + r ^ 2 * (z t).1 =
      (1 - r) * (x (t + 2) - r * Real.cos ω * x (t + 1)) := by
  dsimp only
  have hsin_sq : Real.sin ω ^ 2 = 1 - Real.cos ω ^ 2 := by
    linarith [Real.cos_sq_add_sin_sq ω]
  change (constResonator r ω x (t + 1 + 1)).1 - 2 * r * Real.cos ω * (constResonator r ω x (t + 1)).1 +
      r ^ 2 * (constResonator r ω x t).1 =
    (1 - r) * (x (t + 1 + 1) - r * Real.cos ω * x (t + 1))
  simp only [constResonator, seqComplexAffine, ComplexAffineOp.eval]
  set zr := (seqComplexAffine (fun _ => (r * Real.cos ω, r * Real.sin ω))
    (fun s => ((1 - r) * x s, 0)) (0, 0) t).1
  set zi := (seqComplexAffine (fun _ => (r * Real.cos ω, r * Real.sin ω))
    (fun s => ((1 - r) * x s, 0)) (0, 0) t).2
  calc
    r * Real.cos ω * (r * Real.cos ω * zr - r * Real.sin ω * zi + (1 - r) * x (t + 1)) -
        r * Real.sin ω * (r * Real.cos ω * zi + r * Real.sin ω * zr + 0) + (1 - r) * x (t + 1 + 1) -
        2 * r * Real.cos ω * (r * Real.cos ω * zr - r * Real.sin ω * zi + (1 - r) * x (t + 1)) +
        r ^ 2 * zr
      = -r ^ 2 * zr * Real.sin ω ^ 2 + r ^ 2 * zr * (1 - Real.cos ω ^ 2) +
          (1 - r) * (x (t + 1 + 1) - r * Real.cos ω * x (t + 1)) := by ring
    _ = (1 - r) * (x (t + 1 + 1) - r * Real.cos ω * x (t + 1)) := by rw [hsin_sq]; ring

/-- Constant-`(r, ω)` **imaginary part** obeys the pure 2-pole Klatt all-pole difference equation
`Im(z_{t+2}) - 2r cos(ω) Im(z_{t+1}) + r² Im(z_t) = (1 - r) r sin(ω) x_{t+1}`. -/
theorem resonator_im_allpole_eq (r ω : ℝ) (x : ℕ → ℝ) (t : ℕ) :
    let z := constResonator r ω x
    (z (t + 2)).2 - 2 * r * Real.cos ω * (z (t + 1)).2 + r ^ 2 * (z t).2 =
      (1 - r) * r * Real.sin ω * x (t + 1) := by
  dsimp only
  have hsin_sq : Real.sin ω ^ 2 = 1 - Real.cos ω ^ 2 := by
    linarith [Real.cos_sq_add_sin_sq ω]
  change (constResonator r ω x (t + 1 + 1)).2 - 2 * r * Real.cos ω * (constResonator r ω x (t + 1)).2 +
      r ^ 2 * (constResonator r ω x t).2 =
    (1 - r) * r * Real.sin ω * x (t + 1)
  simp only [constResonator, seqComplexAffine, ComplexAffineOp.eval]
  set zr := (seqComplexAffine (fun _ => (r * Real.cos ω, r * Real.sin ω))
    (fun s => ((1 - r) * x s, 0)) (0, 0) t).1
  set zi := (seqComplexAffine (fun _ => (r * Real.cos ω, r * Real.sin ω))
    (fun s => ((1 - r) * x s, 0)) (0, 0) t).2
  calc
    r * Real.cos ω * (r * Real.cos ω * zi + r * Real.sin ω * zr + 0) +
        r * Real.sin ω * (r * Real.cos ω * zr - r * Real.sin ω * zi + (1 - r) * x (t + 1)) + 0 -
        2 * r * Real.cos ω * (r * Real.cos ω * zi + r * Real.sin ω * zr + 0) +
        r ^ 2 * zi
      = -r ^ 2 * zi * Real.sin ω ^ 2 + r ^ 2 * zi * (1 - Real.cos ω ^ 2) +
          (1 - r) * r * Real.sin ω * x (t + 1) := by ring
    _ = (1 - r) * r * Real.sin ω * x (t + 1) := by rw [hsin_sq]; ring

/-- Divided `imag_allpole` corollary matching `resonator_pole_scan(output_mode="imag_allpole")`:
when `r * sin ω ≠ 0`, `y_t = Im(z_t) / (r sin ω)` satisfies
`y_{t+2} - 2r cos(ω) y_{t+1} + r² y_t = (1 - r) x_{t+1}`. -/
theorem resonator_imag_allpole_div_eq (r ω : ℝ) (x : ℕ → ℝ)
    (hden : r * Real.sin ω ≠ 0) (t : ℕ) :
    let y : ℕ → ℝ := fun s => (constResonator r ω x s).2 / (r * Real.sin ω)
    y (t + 2) - 2 * r * Real.cos ω * y (t + 1) + r ^ 2 * y t = (1 - r) * x (t + 1) := by
  dsimp only
  have him := resonator_im_allpole_eq r ω x t
  dsimp only at him
  calc
    (constResonator r ω x (t + 2)).2 / (r * Real.sin ω) -
        2 * r * Real.cos ω * ((constResonator r ω x (t + 1)).2 / (r * Real.sin ω)) +
        r ^ 2 * ((constResonator r ω x t).2 / (r * Real.sin ω))
      = ((constResonator r ω x (t + 2)).2 -
          2 * r * Real.cos ω * (constResonator r ω x (t + 1)).2 +
          r ^ 2 * (constResonator r ω x t).2) / (r * Real.sin ω) := by ring
    _ = ((1 - r) * r * Real.sin ω * x (t + 1)) / (r * Real.sin ω) := by rw [him]
    _ = ((1 - r) * x (t + 1)) * (r * Real.sin ω) / (r * Real.sin ω) := by ring
    _ = (1 - r) * x (t + 1) := mul_div_cancel_right₀ _ hden

/-- Absorbing complex initial state `z0` into index `0`, matching `blelloch_complex_affine_scan`. -/
def absorbComplexAffineInit (a b : ℕ → ℝ × ℝ) (z0 : ℝ × ℝ) : ℕ → ComplexAffineOp
  | 0 =>
    ⟨(a 0).1, (a 0).2,
     (b 0).1 + ((a 0).1 * z0.1 - (a 0).2 * z0.2),
     (b 0).2 + ((a 0).1 * z0.2 + (a 0).2 * z0.1)⟩
  | t + 1 => ⟨(a (t + 1)).1, (a (t + 1)).2, (b (t + 1)).1, (b (t + 1)).2⟩

theorem hillisSteele_absorbComplexAffineInit_eq_seq (a b : ℕ → ℝ × ℝ) (z0 : ℝ × ℝ)
    {T t : ℕ} (ht : t < T) :
    let op := hillisSteele (absorbComplexAffineInit a b z0) (Nat.clog 2 T) t
    (op.b_re, op.b_im) = seqComplexAffine a b z0 t := by
  dsimp only
  have h1 : (hillisSteele (absorbComplexAffineInit a b z0) (Nat.clog 2 T) t).eval (0, 0) =
      ((hillisSteele (absorbComplexAffineInit a b z0) (Nat.clog 2 T) t).b_re,
       (hillisSteele (absorbComplexAffineInit a b z0) (Nat.clog 2 T) t).b_im) := by
    ext <;> simp [ComplexAffineOp.eval]
  rw [← h1, act_hillisSteele_clog_eq_seqRec ComplexAffineOp.eval ComplexAffineOp.eval_mul _ (0, 0) ht]
  clear ht h1
  induction t with
  | zero =>
    ext <;> simp [seqRec, absorbComplexAffineInit, seqComplexAffine, ComplexAffineOp.eval] <;> ring
  | succ t ih =>
    ext <;> simp [seqRec, absorbComplexAffineInit, seqComplexAffine, ComplexAffineOp.eval, ih]

/-- Divided `imag_allpole` output bound: when `|r_t sin ω_t| ≥ δ > 0`,
`|Im(z_t) / (r_t sin ω_t)| ≤ U / δ` (state bound alone does not bound division by small `δ`). -/
theorem resonator_imag_allpole_bibo_bound (r ω x : ℕ → ℝ) {U δ : ℝ}
    (hU_nn : 0 ≤ U) (hδ_pos : 0 < δ)
    (hr_nn : ∀ t, 0 ≤ r t) (hr_lt : ∀ t, r t < 1)
    (hx : ∀ t, |x t| ≤ U) (hden : ∀ t, δ ≤ |r t * Real.sin (ω t)|) (t : ℕ) :
    |(seqComplexAffine
      (fun s => (r s * Real.cos (ω s), r s * Real.sin (ω s)))
      (fun s => ((1 - r s) * x s, 0)) (0, 0) t).2 / (r t * Real.sin (ω t))| ≤ U / δ := by
  have ha : ∀ s, cNorm (r s * Real.cos (ω s), r s * Real.sin (ω s)) ≤ r s := by
    intro s
    unfold cNorm cNormSq
    have htrig : Real.cos (ω s) ^ 2 + Real.sin (ω s) ^ 2 = 1 := Real.cos_sq_add_sin_sq (ω s)
    have hsq : (r s * Real.cos (ω s)) ^ 2 + (r s * Real.sin (ω s)) ^ 2 = r s ^ 2 := by
      nlinarith [htrig]
    rw [hsq, Real.sqrt_sq (hr_nn s)]
  have hb : ∀ s, cNorm ((1 - r s) * x s, 0) ≤ (1 - r s) * U := by
    intro s
    unfold cNorm cNormSq
    have h1r : 0 ≤ 1 - r s := by linarith [hr_lt s]
    have hsq : ((1 - r s) * x s) ^ 2 + (0 : ℝ) ^ 2 = ((1 - r s) * |x s|) ^ 2 := by
      simp [mul_pow, sq_abs]
    rw [hsq, Real.sqrt_sq (mul_nonneg h1r (abs_nonneg _))]
    exact mul_le_mul_of_nonneg_left (hx s) h1r
  have hstate : cNorm (seqComplexAffine
      (fun s => (r s * Real.cos (ω s), r s * Real.sin (ω s)))
      (fun s => ((1 - r s) * x s, 0)) (0, 0) t) ≤ U :=
    resonator_bibo_unit_bound _ _ r hU_nn hr_nn hr_lt ha hb t
  have him_le : |(seqComplexAffine
      (fun s => (r s * Real.cos (ω s), r s * Real.sin (ω s)))
      (fun s => ((1 - r s) * x s, 0)) (0, 0) t).2| ≤ U := by
    set z := seqComplexAffine
      (fun s => (r s * Real.cos (ω s), r s * Real.sin (ω s)))
      (fun s => ((1 - r s) * x s, 0)) (0, 0) t
    have hle : |z.2| ≤ cNorm z := by
      unfold cNorm cNormSq
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg z.1])
    exact le_trans hle hstate
  rw [abs_div]
  calc
    |(seqComplexAffine
      (fun s => (r s * Real.cos (ω s), r s * Real.sin (ω s)))
      (fun s => ((1 - r s) * x s, 0)) (0, 0) t).2| / |r t * Real.sin (ω t)|
      ≤ U / |r t * Real.sin (ω t)| := div_le_div_of_nonneg_right him_le (abs_nonneg _)
    _ ≤ U / δ := div_le_div_of_nonneg_left hU_nn hδ_pos (hden t)

/-- Time-varying 2-pole companion matrix `[[1.8, -0.81], [1, 0]]` (frozen double pole at `+0.9`). -/
noncomputable def companionPos : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of fun i j =>
    match i, j with
    | 0, 0 => 9 / 5
    | 0, 1 => -(81 / 100)
    | 1, 0 => 1
    | 1, 1 => 0

/-- Time-varying 2-pole companion matrix `[[-1.8, -0.81], [1, 0]]` (frozen double pole at `-0.9`). -/
noncomputable def companionNeg : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of fun i j =>
    match i, j with
    | 0, 0 => -(9 / 5)
    | 0, 1 => -(81 / 100)
    | 1, 0 => 1
    | 1, 1 => 0

/-- **Time-Varying 2-Pole Companion-Matrix Instability Counterexample:**
both `companionPos` and `companionNeg` have frozen double poles of radius `0.9 < 1`
(characteristic polynomials `(λ ∓ 0.9)²`), yet their 2-step product
`P = companionNeg * companionPos` has trace `-4.86`, determinant `0.6561`, and a real
eigenvalue `λ < -4.7` (`|λ| > 4.7`), causing unbounded exponential blow-up. -/
theorem companion_two_step_instability_counterexample :
    (∀ μ : ℝ, μ ^ 2 - (companionPos 0 0 + companionPos 1 1) * μ +
        (companionPos 0 0 * companionPos 1 1 - companionPos 0 1 * companionPos 1 0) =
      (μ - 9 / 10) ^ 2) ∧
    (∀ μ : ℝ, μ ^ 2 - (companionNeg 0 0 + companionNeg 1 1) * μ +
        (companionNeg 0 0 * companionNeg 1 1 - companionNeg 0 1 * companionNeg 1 0) =
      (μ + 9 / 10) ^ 2) ∧
    (let P := companionNeg * companionPos
     P 0 0 + P 1 1 = -(243 / 50) ∧
     P 0 0 * P 1 1 - P 0 1 * P 1 0 = 6561 / 10000 ∧
     ∃ μ : ℝ,
       μ ^ 2 - (P 0 0 + P 1 1) * μ + (P 0 0 * P 1 1 - P 0 1 * P 1 0) = 0 ∧
       |μ| > 47 / 10) := by
  refine ⟨?_, ?_, ?_⟩
  · intro μ; simp [companionPos]; ring
  · intro μ; simp [companionNeg]; ring
  · dsimp only
    have htr : (companionNeg * companionPos) 0 0 + (companionNeg * companionPos) 1 1 = -(243 / 50) := by
      simp [companionNeg, companionPos, Matrix.mul_apply, Fin.sum_univ_two]; norm_num
    have hdet :
        (companionNeg * companionPos) 0 0 * (companionNeg * companionPos) 1 1 -
          (companionNeg * companionPos) 0 1 * (companionNeg * companionPos) 1 0 =
        6561 / 10000 := by
      simp [companionNeg, companionPos, Matrix.mul_apply, Fin.sum_univ_two]; norm_num
    refine ⟨htr, hdet, ?_⟩
    -- Exact largest-magnitude root: μ = (-2.43 - √(2.43² - 0.6561)) < -4.7.
    let disc : ℝ := (243 / 100) ^ 2 - 6561 / 10000
    have hdisc_gt : (227 / 100 : ℝ) ^ 2 < disc := by
      dsimp only [disc]; norm_num
    have hsqrt_gt : (227 / 100 : ℝ) < Real.sqrt disc := by
      exact Real.lt_sqrt_of_sq_lt hdisc_gt
    have hdisc_nn : 0 ≤ disc := by dsimp only [disc]; norm_num
    refine ⟨-(243 / 100) - Real.sqrt disc, ?_, ?_⟩
    · rw [htr, hdet]
      have hsq : Real.sqrt disc ^ 2 = disc := Real.sq_sqrt hdisc_nn
      dsimp only [disc] at hsq
      nlinarith
    · rw [abs_of_neg (by linarith)]
      linarith

end Aiono.Scan
