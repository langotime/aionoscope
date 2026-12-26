module

public import Aiono.Common
public import Aiono.Scan.HillisSteele
public import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Tactic.Linarith

/-! Finite-state Markov transition-map parallel scan and exact CDF-threshold step-map
characterization mirroring `aiono/processes/_scan.py::parallel_markov_chain`. -/

@[expose] public section

namespace Aiono.Scan

/-- Random transition map `Fin R → Fin R` wrapped as a `Monoid` under diagrammatic composition
matching `torch.gather(curr_map, dim=-1, index=prev_map)`. -/
@[ext]
structure TransitionMap (R : ℕ) where
  toFun : Fin R → Fin R

namespace TransitionMap

variable {R : ℕ}

def eval (m : TransitionMap R) (i : Fin R) : Fin R :=
  m.toFun i

instance : One (TransitionMap R) := ⟨⟨id⟩⟩

instance : Mul (TransitionMap R) := ⟨fun prev curr => ⟨fun i => curr.toFun (prev.toFun i)⟩⟩

@[simp] theorem one_apply (i : Fin R) : (1 : TransitionMap R).toFun i = i := rfl
@[simp] theorem mul_apply (prev curr : TransitionMap R) (i : Fin R) :
    (prev * curr).toFun i = curr.toFun (prev.toFun i) := rfl

instance : Monoid (TransitionMap R) where
  mul_assoc _ _ _ := rfl
  one_mul _ := rfl
  mul_one _ := rfl

theorem eval_one (i : Fin R) : (1 : TransitionMap R).eval i = i := rfl

theorem eval_mul (prev curr : TransitionMap R) (i : Fin R) :
    (prev * curr).eval i = curr.eval (prev.eval i) := rfl

end TransitionMap

/-- Sequential Markov state evolution `s_0 = g_0(init)`, `s_{t+1} = g_{t+1}(s_t)`. -/
def seqMarkov {R : ℕ} (maps : ℕ → TransitionMap R) (init : Fin R) : ℕ → Fin R
  | 0 => (maps 0).eval init
  | t + 1 => (maps (t + 1)).eval (seqMarkov maps init t)

theorem seqMarkov_eq_seqRec {R : ℕ} (maps : ℕ → TransitionMap R) (init : Fin R) (t : ℕ) :
    seqMarkov maps init t = seqRec TransitionMap.eval maps init t := by
  induction t with
  | zero => rfl
  | succ t ih => simp [seqMarkov, seqRec, ih]

/-- `ceil(log₂ T)` Hillis–Steele doubling steps compute exact sequential Markov stepping. -/
theorem hillisSteele_markov_eq_seq {R : ℕ} (maps : ℕ → TransitionMap R) (init : Fin R)
    {T t : ℕ} (ht : t < T) :
    (hillisSteele maps (Nat.clog 2 T) t).eval init = seqMarkov maps init t := by
  rw [seqMarkov_eq_seqRec]
  exact act_hillisSteele_clog_eq_seqRec TransitionMap.eval TransitionMap.eval_mul maps init ht

/-! ### Exact CDF-threshold step-map characterization (`aiono/processes/_scan.py::parallel_markov_chain`) -/

/-- Inclusive CDF `cdf p k = ∑_{j ≤ k} p j`. -/
def cdf {R : ℕ} (p : Fin R → ℝ) (k : Fin R) : ℝ :=
  ∑ j ∈ Finset.Iic k, p j

/-- Left-endpoint CDF `cdfPrev p k = ∑_{j < k} p j` (equals `0` at `k = 0`, `cdf p (k - 1)` otherwise). -/
def cdfPrev {R : ℕ} (p : Fin R → ℝ) (k : Fin R) : ℝ :=
  ∑ j ∈ Finset.Iio k, p j

theorem cdf_monotone {R : ℕ} {p : Fin R → ℝ} (hp : ∀ j, 0 ≤ p j) : Monotone (cdf p) := by
  intro a b hab
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.Iic_subset_Iic.mpr hab) (fun j _ _ => hp j)

theorem cdf_eq_cdfPrev_add {R : ℕ} (p : Fin R → ℝ) (k : Fin R) :
    cdf p k = cdfPrev p k + p k := by
  unfold cdf cdfPrev
  have h : Finset.Iic k = insert k (Finset.Iio k) := by
    ext j
    simp [Finset.mem_Iic, le_iff_eq_or_lt]
  rw [h, Finset.sum_insert (by simp [Finset.mem_Iio]), add_comm]

theorem cdfPrev_zero {R : ℕ} (p : Fin R → ℝ) (k : Fin R) (hk : k.val = 0) :
    cdfPrev p k = 0 := by
  unfold cdfPrev
  have hemp : Finset.Iio k = ∅ := by
    ext j
    simp [Finset.mem_Iio, Fin.lt_def, hk]
  simp [hemp]

theorem cdfPrev_succ_eq_cdf {R : ℕ} (p : Fin R → ℝ) (k : Fin R) (hk : 0 < k.val) :
    cdfPrev p k = cdf p ⟨k.val - 1, by omega⟩ := by
  unfold cdfPrev cdf
  congr 1
  ext j
  simp only [Finset.mem_Iio, Finset.mem_Iic, Fin.lt_def, Fin.le_def]
  omega

theorem cdf_last_eq_one {R : ℕ} (hR : 0 < R) {p : Fin R → ℝ} (hsum : ∑ j, p j = 1) :
    cdf p ⟨R - 1, by omega⟩ = 1 := by
  unfold cdf
  have huniv : Finset.Iic (⟨R - 1, by omega⟩ : Fin R) = Finset.univ := by
    ext j
    simp only [Finset.mem_Iic, Finset.mem_univ, iff_true, Fin.le_def]
    omega
  rw [huniv, hsum]

theorem cdfPrev_nonneg {R : ℕ} {p : Fin R → ℝ} (hp : ∀ j, 0 ≤ p j) (k : Fin R) :
    0 ≤ cdfPrev p k :=
  Finset.sum_nonneg (fun j _ => hp j)

/-- Exact threshold count `#{j : cdf p j ≤ u}` matching `(uniform[..., None] >= cdf_expanded).sum(dim=-1)`. -/
noncomputable def cdfCount {R : ℕ} (p : Fin R → ℝ) (u : ℝ) : ℕ :=
  by
    classical
    exact (Finset.univ.filter (fun j : Fin R => cdf p j ≤ u)).card

/-- Over exact `ℝ`, for any probability vector summing to `1` and `u < 1`, `cdfCount p u < R` strictly.
In `parallel_markov_chain` (`aiono/processes/_scan.py`), `cdf[..., -1] = 1.0` with `u ∈ [0, 1)` already
keeps the count `< R` (making `.clamp(max=num_states - 1)` a defensive guard), while `float32` CDF
rounding prior to a trailing zero-probability state can violate `cdfStep_ne_of_prob_eq_zero` at runtime. -/
theorem cdfCount_lt_card {R : ℕ} (hR : 0 < R) {p : Fin R → ℝ} (hsum : ∑ j, p j = 1)
    {u : ℝ} (hu1 : u < 1) :
    cdfCount p u < R := by
  classical
  unfold cdfCount
  let last : Fin R := ⟨R - 1, by omega⟩
  have hnot : last ∉ Finset.univ.filter (fun j : Fin R => cdf p j ≤ u) := by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_le]
    rw [cdf_last_eq_one hR hsum]
    exact hu1
  have hsub : Finset.univ.filter (fun j : Fin R => cdf p j ≤ u) ⊂ Finset.univ := by
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨Finset.subset_univ _, fun heq => hnot (heq.symm ▸ Finset.mem_univ last)⟩
  simpa [Fintype.card_fin] using Finset.card_lt_card hsub

/-- Step-map state selected by `u ∈ [0, 1)`. -/
noncomputable def cdfStep {R : ℕ} (hR : 0 < R) (p : Fin R → ℝ) (hsum : ∑ j, p j = 1)
    (u : ℝ) (hu1 : u < 1) : Fin R :=
  ⟨cdfCount p u, cdfCount_lt_card hR hsum hu1⟩

/-- Exact characterization of `parallel_markov_chain`'s `uniform >= cdf` step map for all
states `k : Fin R` (including zero-probability states `p k = 0`):
`cdfStep p u = k ↔ cdfPrev p k ≤ u ∧ u < cdf p k`. -/
theorem cdfStep_eq_iff {R : ℕ} (hR : 0 < R) {p : Fin R → ℝ}
    (hp : ∀ j, 0 ≤ p j) (hsum : ∑ j, p j = 1)
    {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) (k : Fin R) :
    cdfStep hR p hsum u hu1 = k ↔ cdfPrev p k ≤ u ∧ u < cdf p k := by
  classical
  have hmono := cdf_monotone hp
  constructor
  · intro heq
    have hcard : (Finset.univ.filter (fun j : Fin R => cdf p j ≤ u)).card = k.val := by
      simpa [cdfStep, cdfCount] using congrArg Fin.val heq
    refine ⟨?_, ?_⟩
    · by_cases hk0 : k.val = 0
      · rw [cdfPrev_zero p k hk0]
        exact hu0
      · have hkpos : 0 < k.val := Nat.pos_of_ne_zero hk0
        rw [cdfPrev_succ_eq_cdf p k hkpos]
        by_contra hlt
        push Not at hlt
        let k' : Fin R := ⟨k.val - 1, by omega⟩
        have hsub : Finset.univ.filter (fun j : Fin R => cdf p j ≤ u) ⊆ Finset.Iio k' := by
          intro j hj
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
          simp only [Finset.mem_Iio]
          by_contra hge
          have hle : k' ≤ j := le_of_not_gt hge
          linarith [hmono hle]
        have hcle := Finset.card_le_card hsub
        rw [hcard, Fin.card_Iio] at hcle
        dsimp [k'] at hcle
        omega
    · by_contra hle
      push Not at hle
      have hsub : Finset.Iic k ⊆ Finset.univ.filter (fun j : Fin R => cdf p j ≤ u) := by
        intro j hj
        simp only [Finset.mem_Iic] at hj
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        exact le_trans (hmono hj) hle
      have hcle := Finset.card_le_card hsub
      rw [hcard, Fin.card_Iic] at hcle
      omega
  · rintro ⟨hlo, hhi⟩
    apply Fin.ext
    change (Finset.univ.filter (fun j : Fin R => cdf p j ≤ u)).card = k.val
    have hset : Finset.univ.filter (fun j : Fin R => cdf p j ≤ u) = Finset.Iio k := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_Iio]
      constructor
      · intro hju
        by_contra hge
        have hkj : k ≤ j := le_of_not_gt hge
        linarith [hmono hkj]
      · intro hjk
        have hsub : Finset.Iic j ⊆ Finset.Iio k := by
          intro x hx
          exact Finset.mem_Iio.mpr (lt_of_le_of_lt (Finset.mem_Iic.mp hx) hjk)
        have hle : cdf p j ≤ cdfPrev p k :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub (fun x _ _ => hp x)
        exact le_trans hle hlo
    rw [hset, Fin.card_Iio]

/-- Zero-probability states (`p k = 0`) are never selected by `cdfStep` for any `u ∈ [0, 1)`. -/
theorem cdfStep_ne_of_prob_eq_zero {R : ℕ} (hR : 0 < R) {p : Fin R → ℝ}
    (hp : ∀ j, 0 ≤ p j) (hsum : ∑ j, p j = 1)
    {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) {k : Fin R} (hpk : p k = 0) :
    cdfStep hR p hsum u hu1 ≠ k := by
  intro heq
  have ⟨hlo, hhi⟩ := (cdfStep_eq_iff hR hp hsum hu0 hu1 k).1 heq
  rw [cdf_eq_cdfPrev_add, hpk, add_zero] at hhi
  linarith

/-- Deterministic transitions (`p k = 1`) select state `k` for every `u ∈ [0, 1)`. -/
theorem cdfStep_eq_of_prob_eq_one {R : ℕ} (hR : 0 < R) {p : Fin R → ℝ}
    (hp : ∀ j, 0 ≤ p j) (hsum : ∑ j, p j = 1)
    {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) {k : Fin R} (hpk : p k = 1) :
    cdfStep hR p hsum u hu1 = k := by
  rw [cdfStep_eq_iff hR hp hsum hu0 hu1 k]
  have hcdf_eq : cdf p k = 1 := by
    have h1 : p k ≤ cdf p k :=
      Finset.single_le_sum (fun j _ => hp j) (Finset.mem_Iic.mpr le_rfl)
    have h2 : cdf p k ≤ ∑ j, p j :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun j _ _ => hp j)
    linarith
  have hprev_eq : cdfPrev p k = 0 := by
    have := cdf_eq_cdfPrev_add p k
    linarith
  rw [hprev_eq, hcdf_eq]
  exact ⟨hu0, hu1⟩

end Aiono.Scan
