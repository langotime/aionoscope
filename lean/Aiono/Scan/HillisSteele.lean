module

public import Mathlib.Algebra.Group.Defs
public import Mathlib.Data.Nat.Log

/-! Generic Hillis–Steele inclusive parallel prefix scan over any `[Semigroup α]` (no identity required), plus recurrence-evaluation and causality bridge lemmas reused by `Affine`, `Tropical`, and `Markov`. -/

@[expose] public section

namespace Aiono.Scan

/-- Left-associated inclusive sequential prefix product `xs 0 * xs 1 * ... * xs t`. -/
def seqPrefix {α : Type*} [Semigroup α] (xs : ℕ → α) : ℕ → α
  | 0 => xs 0
  | t + 1 => seqPrefix xs t * xs (t + 1)

/-- Non-empty contiguous product `xs start * xs (start + 1) * ... * xs (start + len)`. -/
def rangeProd {α : Type*} [Semigroup α] (xs : ℕ → α) (start : ℕ) : ℕ → α
  | 0 => xs start
  | len + 1 => rangeProd xs start len * xs (start + (len + 1))

theorem rangeProd_zero_eq_seqPrefix {α : Type*} [Semigroup α] (xs : ℕ → α) (t : ℕ) :
    rangeProd xs 0 t = seqPrefix xs t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp [rangeProd, seqPrefix, ih]

theorem rangeProd_split {α : Type*} [Semigroup α] (xs : ℕ → α) (start m n : ℕ) :
    rangeProd xs start m * rangeProd xs (start + m + 1) n =
      rangeProd xs start (m + n + 1) := by
  induction n with
  | zero =>
    have hidx : start + (m + 0 + 1) = start + m + 1 := by omega
    simp [rangeProd, hidx]
  | succ n ih =>
    have h1 : start + m + 1 + (n + 1) = start + (m + (n + 1) + 1) := by omega
    calc
      rangeProd xs start m * (rangeProd xs (start + m + 1) n * xs (start + m + 1 + (n + 1)))
          = (rangeProd xs start m * rangeProd xs (start + m + 1) n) *
              xs (start + (m + (n + 1) + 1)) := by rw [← mul_assoc, h1]
      _ = rangeProd xs start (m + n + 1) * xs (start + (m + (n + 1) + 1)) := by rw [ih]
      _ = rangeProd xs start (m + (n + 1) + 1) := by
            have h2 : m + (n + 1) + 1 = (m + n + 1) + 1 := by omega
            rw [h2]; rfl

theorem rangeProd_congr {α : Type*} [Semigroup α] {xs ys : ℕ → α} {start len : ℕ}
    (h : ∀ s, start ≤ s → s ≤ start + len → xs s = ys s) :
    rangeProd xs start len = rangeProd ys start len := by
  induction len with
  | zero => exact h start le_rfl (by omega)
  | succ len ih =>
    simp only [rangeProd]
    rw [ih (fun s hs1 hs2 => h s hs1 (by omega)), h (start + (len + 1)) (by omega) le_rfl]

theorem seqPrefix_congr {α : Type*} [Semigroup α] {xs ys : ℕ → α} {t : ℕ}
    (h : ∀ s, s ≤ t → xs s = ys s) :
    seqPrefix xs t = seqPrefix ys t := by
  rw [← rangeProd_zero_eq_seqPrefix, ← rangeProd_zero_eq_seqPrefix]
  exact rangeProd_congr (fun s _ hs => h s (by omega))

/-- One Hillis–Steele inclusive doubling step with stride `stride` (diagrammatic order `prev * curr`). -/
def hillisSteeleStep {α : Type*} [Semigroup α] (buf : ℕ → α) (stride t : ℕ) : α :=
  if stride ≤ t then buf (t - stride) * buf t else buf t

/-- Output buffer after `k` Hillis–Steele doubling steps (`stride = 1, 2, ..., 2^(k-1)`). -/
def hillisSteele {α : Type*} [Semigroup α] (xs : ℕ → α) : ℕ → ℕ → α
  | 0, t => xs t
  | k + 1, t => hillisSteeleStep (hillisSteele xs k) (2 ^ k) t

/-- Exact loop invariant: after `k` doubling steps, position `t` holds the product of the last `min (t + 1) (2 ^ k)` elements ending at `t`. -/
theorem hillisSteele_invariant {α : Type*} [Semigroup α] (xs : ℕ → α) (k t : ℕ) :
    hillisSteele xs k t = rangeProd xs (t + 1 - 2 ^ k) (t - (t + 1 - 2 ^ k)) := by
  induction k generalizing t with
  | zero =>
    simp [hillisSteele, rangeProd]
  | succ k ih =>
    simp only [hillisSteele, hillisSteeleStep]
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ, Nat.mul_two]
    have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
    by_cases ht : 2 ^ k ≤ t
    · simp only [ht, ↓reduceIte, ih (t - 2 ^ k), ih t]
      let s₁ := t - 2 ^ k + 1 - 2 ^ k
      let m₁ := t - 2 ^ k - s₁
      let s₂ := t + 1 - 2 ^ k
      let m₂ := t - s₂
      have hs1 : s₁ = t + 1 - 2 ^ (k + 1) := by dsimp [s₁]; omega
      have hs2 : s₂ = s₁ + m₁ + 1 := by dsimp [s₁, m₁, s₂]; omega
      have hlen : m₁ + m₂ + 1 = t - s₁ := by dsimp [s₁, m₁, s₂, m₂]; omega
      change rangeProd xs s₁ m₁ * rangeProd xs s₂ m₂ =
        rangeProd xs (t + 1 - 2 ^ (k + 1)) (t - (t + 1 - 2 ^ (k + 1)))
      rw [hs2, rangeProd_split xs s₁ m₁ m₂, hlen, hs1]
    · simp only [ht, ↓reduceIte, ih t]
      have hz1 : t + 1 - 2 ^ k = 0 := by omega
      have hz2 : t + 1 - 2 ^ (k + 1) = 0 := by omega
      rw [hz1, hz2]

/-- Once `t < 2 ^ k`, `k` Hillis–Steele doubling steps equal the sequential prefix product at `t`. -/
theorem hillisSteele_eq_seqPrefix {α : Type*} [Semigroup α] (xs : ℕ → α)
    {k t : ℕ} (ht : t < 2 ^ k) :
    hillisSteele xs k t = seqPrefix xs t := by
  rw [hillisSteele_invariant]
  have hz : t + 1 - 2 ^ k = 0 := by omega
  simp [hz, rangeProd_zero_eq_seqPrefix]

/-- `Nat.clog 2 T` is the exact `ceil(log₂ T)` step count. -/
theorem clog_two_spec (T : ℕ) :
    T ≤ 2 ^ Nat.clog 2 T ∧ ∀ k, T ≤ 2 ^ k → Nat.clog 2 T ≤ k := by
  refine ⟨Nat.le_pow_clog (by omega : 1 < 2) T, fun k hk => ?_⟩
  exact (Nat.clog_le_iff_le_pow (by omega : 1 < 2)).2 hk

/-- `ceil(log₂ T)` Hillis–Steele inclusive doubling steps compute the exact sequential prefix product for every `0 ≤ t < T`. -/
theorem hillisSteele_clog_eq_seqPrefix {α : Type*} [Semigroup α] (xs : ℕ → α)
    {T t : ℕ} (ht : t < T) :
    hillisSteele xs (Nat.clog 2 T) t = seqPrefix xs t := by
  have hpow : T ≤ 2 ^ Nat.clog 2 T := Nat.le_pow_clog (by omega : 1 < 2) T
  exact hillisSteele_eq_seqPrefix xs (lt_of_lt_of_le ht hpow)

/-- `Fin T`-indexed wrapper around `hillisSteele_clog_eq_seqPrefix` (padding outside `t < T` with `pad`). -/
theorem hillisSteele_fin_eq_seqPrefix {α : Type*} [Semigroup α] {T : ℕ}
    (xs : Fin T → α) (pad : α) (t : Fin T) :
    let ext : ℕ → α := fun i => if h : i < T then xs ⟨i, h⟩ else pad
    hillisSteele ext (Nat.clog 2 T) t.val = seqPrefix ext t.val :=
  hillisSteele_clog_eq_seqPrefix _ t.isLt

/-- `hillisSteele` is strictly causal: position `t` depends only on indices `s ≤ t` (see `seqPrefix_congr` for `seqPrefix`). -/
theorem hillisSteele_causal {α : Type*} [Semigroup α] {xs ys : ℕ → α} (k t : ℕ)
    (h : ∀ s, s ≤ t → xs s = ys s) :
    hillisSteele xs k t = hillisSteele ys k t := by
  rw [hillisSteele_invariant, hillisSteele_invariant]
  have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  exact rangeProd_congr (fun s _ hs => h s (by omega))

/-- Sequential right-fold recurrence `y_0 = act (xs 0) y0`, `y_{t+1} = act (xs (t+1)) y_t`. -/
def seqRec {α β : Type*} (act : α → β → β) (xs : ℕ → α) (y0 : β) : ℕ → β
  | 0 => act (xs 0) y0
  | t + 1 => act (xs (t + 1)) (seqRec act xs y0 t)

/-- Bridge from diagrammatic prefix product to sequential recurrence under any anti-homomorphic action `act (a * b) y = act b (act a y)`. -/
theorem act_seqPrefix_eq_seqRec {α β : Type*} [Semigroup α] (act : α → β → β)
    (hact : ∀ a b y, act (a * b) y = act b (act a y))
    (xs : ℕ → α) (y0 : β) (t : ℕ) :
    act (seqPrefix xs t) y0 = seqRec act xs y0 t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [seqPrefix, seqRec, hact, ih]

/-- One-line instantiation bridge: `ceil(log₂ T)` Hillis–Steele doubling steps followed by `act · y0` equal the exact sequential recurrence for every `0 ≤ t < T`. -/
theorem act_hillisSteele_clog_eq_seqRec {α β : Type*} [Semigroup α] (act : α → β → β)
    (hact : ∀ a b y, act (a * b) y = act b (act a y))
    (xs : ℕ → α) (y0 : β) {T t : ℕ} (ht : t < T) :
    act (hillisSteele xs (Nat.clog 2 T) t) y0 = seqRec act xs y0 t := by
  rw [hillisSteele_clog_eq_seqPrefix xs ht, act_seqPrefix_eq_seqRec act hact]

end Aiono.Scan
