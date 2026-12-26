module

public import Aiono.Causal.Interventions
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! `d`-first placement feasibility bounds, constructive sorted-gap extra historical event
placement, nearest-precedent-distance preservation, and end-to-end discharge of the
`NonOverlapping` hypothesis of `Aiono.Causal.Interventions` (`sparse = dense`) mirroring
`aiono/processes/long_range.py::LongRangePrecedentNode`. -/

open Finset
open Aiono.Scan
open scoped BigOperators

@[expose] public section

namespace Aiono.Causal

/-! ## 1. `d`-First Placement Feasibility Bounds (`LongRangePrecedentNode`) -/

/-- Validated configuration bounds matching `LongRangePrecedentNode.__init__`. -/
structure PlacementConfig where
  seqLen : ℕ
  origin : ℕ
  width : ℕ
  dMin : ℕ
  dMax : ℕ
  effTail : ℕ
  width_pos : 0 < width
  width_le_origin : width ≤ origin
  width_le_horizon : width ≤ seqLen - origin
  origin_le_seqLen : origin ≤ seqLen
  dMin_le_dMax : dMin ≤ dMax
  dMin_le_seqLen_sub_width : dMin ≤ seqLen - width
  width_le_dMax : width ≤ dMax

/-- Effective distance lower bound `d_lo = max d_min width`. -/
def PlacementConfig.dLo (cfg : PlacementConfig) : ℕ := max cfg.dMin cfg.width

/-- Effective distance upper bound `d_hi = min d_max (seq_len - width)`. -/
def PlacementConfig.dHi (cfg : PlacementConfig) : ℕ := min cfg.dMax (cfg.seqLen - cfg.width)

/-- Effective post-event start lower bound `post_lo = max origin d`. -/
def PlacementConfig.postLo (cfg : PlacementConfig) (d : ℕ) : ℕ := max cfg.origin d

/-- Effective post-event start upper bound `post_hi = min (seq_len - width) (origin - width + d)`. -/
def PlacementConfig.postHi (cfg : PlacementConfig) (d : ℕ) : ℕ :=
  min (cfg.seqLen - cfg.width) (cfg.origin - cfg.width + d)

/-- Minimum start-to-start spacing between extra historical events and before `primary_hist_start`. -/
def PlacementConfig.minGap (cfg : PlacementConfig) : ℕ := cfg.width + cfg.effTail

/-- Validated `d`-first placement interval `[d_lo, d_hi]` is always nonempty. -/
theorem PlacementConfig.dLo_le_dHi (cfg : PlacementConfig) : cfg.dLo ≤ cfg.dHi := by
  unfold dLo dHi
  have h1 := cfg.dMin_le_dMax
  have h2 := cfg.dMin_le_seqLen_sub_width
  have h3 := cfg.width_le_dMax
  have h4 := cfg.width_le_origin
  have h5 := cfg.width_le_horizon
  have h6 := cfg.origin_le_seqLen
  omega

/-- For any feasible distance `d ∈ [d_lo, d_hi]`, `[post_lo(d), post_hi(d)]` is always nonempty. -/
theorem PlacementConfig.postLo_le_postHi (cfg : PlacementConfig) {d : ℕ}
    (hdLo : cfg.dLo ≤ d) (hdHi : d ≤ cfg.dHi) :
    cfg.postLo d ≤ cfg.postHi d := by
  unfold dLo dHi postLo postHi at *
  have h4 := cfg.width_le_origin
  have h5 := cfg.width_le_horizon
  have h6 := cfg.origin_le_seqLen
  omega

/-- Validated primary `(primary_distance, post_start)` draw from `LongRangePrecedentNode.forward`. -/
structure PrimaryPlacement (cfg : PlacementConfig) where
  d : ℕ
  postStart : ℕ
  d_ge_dLo : cfg.dLo ≤ d
  d_le_dHi : d ≤ cfg.dHi
  post_ge_postLo : cfg.postLo d ≤ postStart
  post_le_postHi : postStart ≤ cfg.postHi d

/-- `primary_hist_start = post_start - d`. -/
def PrimaryPlacement.histStart {cfg : PlacementConfig} (p : PrimaryPlacement cfg) : ℕ :=
  p.postStart - p.d

/-- Complete feasibility bounds for the primary historical and post-origin events. -/
theorem PrimaryPlacement.bounds {cfg : PlacementConfig} (p : PrimaryPlacement cfg) :
    cfg.postLo p.d ≤ cfg.postHi p.d ∧
    p.d ≤ p.postStart ∧
    p.postStart - p.d = p.histStart ∧
    p.postStart - p.histStart = p.d ∧
    p.histStart + cfg.width ≤ cfg.origin ∧
    cfg.origin ≤ p.postStart ∧
    p.postStart + cfg.width ≤ cfg.seqLen ∧
    p.histStart + cfg.width ≤ p.postStart := by
  have hpost_ne := cfg.postLo_le_postHi p.d_ge_dLo p.d_le_dHi
  have hlo := p.post_ge_postLo
  have hhi := p.post_le_postHi
  have hdlo := p.d_ge_dLo
  unfold PlacementConfig.dLo at hdlo
  unfold PlacementConfig.postLo at hlo
  unfold PlacementConfig.postHi at hhi
  unfold histStart
  have hw_o := cfg.width_le_origin
  have hw_h := cfg.width_le_horizon
  have ho_s := cfg.origin_le_seqLen
  refine ⟨hpost_ne, ?_, rfl, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- Integer-cast version explicitly showing `0 ≤ (primary_hist_start : ℤ)` and
`(post_start : ℤ) - (primary_hist_start : ℤ) = (d : ℤ)`. -/
theorem PrimaryPlacement.int_bounds {cfg : PlacementConfig} (p : PrimaryPlacement cfg) :
    (0 : ℤ) ≤ (p.histStart : ℤ) ∧
    (p.histStart : ℤ) + (cfg.width : ℤ) ≤ (cfg.origin : ℤ) ∧
    (p.postStart : ℤ) + (cfg.width : ℤ) ≤ (cfg.seqLen : ℤ) ∧
    (p.postStart : ℤ) - (p.histStart : ℤ) = (p.d : ℤ) := by
  have hb := p.bounds
  omega

/-! ## 2. Constructive Sorted-Gap Extra Historical Event Placement -/

/-- Actual extra historical event count `k_actual = min k_req (primary_hist_start / min_gap)`. -/
def actualExtraCount {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ) : ℕ :=
  min kReq (p.histStart / cfg.minGap)

/-- Slack budget `primary_hist_start - k_actual * min_gap` matching `long_range.py`. -/
def extraSlack {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ) : ℕ :=
  p.histStart - actualExtraCount p kReq * cfg.minGap

/-- Constructive sorted-gap extra historical event start index:
`placed[j] = sortedOffset[j] + j * min_gap` where `sortedOffset` is nondecreasing in `[0, slack]`
(matching `floor(sorted_u * (slack + 1))` clamped to `slack`). -/
def extraHistStart {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (j : Fin (actualExtraCount p kReq)) : ℕ :=
  sortedOffset j + j.val * cfg.minGap

theorem actualExtraCount_mul_minGap_le {cfg : PlacementConfig} (p : PrimaryPlacement cfg)
    (kReq : ℕ) :
    actualExtraCount p kReq * cfg.minGap ≤ p.histStart := by
  unfold actualExtraCount
  have h1 : min kReq (p.histStart / cfg.minGap) ≤ p.histStart / cfg.minGap := min_le_right _ _
  calc min kReq (p.histStart / cfg.minGap) * cfg.minGap
      ≤ (p.histStart / cfg.minGap) * cfg.minGap := Nat.mul_le_mul_right _ h1
    _ ≤ p.histStart := Nat.div_mul_le_self _ _

/-- Adjacent extra historical events respect `extra[j + 1] ≥ extra[j] + width + eff_tail`. -/
theorem extraHistStart_step_gap {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hmono : Monotone sortedOffset)
    {j : ℕ} (hj : j + 1 < actualExtraCount p kReq) :
    extraHistStart p kReq sortedOffset ⟨j, by omega⟩ + cfg.width + cfg.effTail ≤
      extraHistStart p kReq sortedOffset ⟨j + 1, hj⟩ := by
  unfold extraHistStart PlacementConfig.minGap
  have hle : sortedOffset ⟨j, by omega⟩ ≤ sortedOffset ⟨j + 1, hj⟩ :=
    hmono (show (⟨j, by omega⟩ : Fin (actualExtraCount p kReq)) ≤ ⟨j + 1, hj⟩ by simp [Fin.le_def])
  calc sortedOffset ⟨j, by omega⟩ + j * (cfg.width + cfg.effTail) + cfg.width + cfg.effTail
      = sortedOffset ⟨j, by omega⟩ + (j + 1) * (cfg.width + cfg.effTail) := by ring
    _ ≤ sortedOffset ⟨j + 1, hj⟩ + (j + 1) * (cfg.width + cfg.effTail) :=
        Nat.add_le_add_right hle _

/-- Every extra historical event satisfies `extra[j] + min_gap ≤ primary_hist_start`
(in particular for the last event `j = k_actual - 1`). -/
theorem extraHistStart_le_histStart {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hub : ∀ j, sortedOffset j ≤ extraSlack p kReq)
    (j : Fin (actualExtraCount p kReq)) :
    extraHistStart p kReq sortedOffset j + cfg.minGap ≤ p.histStart := by
  have hfit := actualExtraCount_mul_minGap_le p kReq
  have ho := hub j
  unfold extraSlack at ho
  unfold extraHistStart
  have hj1 : j.val + 1 ≤ actualExtraCount p kReq := j.isLt
  have hmul : (j.val + 1) * cfg.minGap ≤ actualExtraCount p kReq * cfg.minGap :=
    Nat.mul_le_mul_right _ hj1
  have hstep : j.val * cfg.minGap + cfg.minGap = (j.val + 1) * cfg.minGap := by ring
  omega

/-- Specialization at the last extra event `k_actual - 1` when `k_actual > 0`:
`extra[k_actual - 1] + min_gap ≤ primary_hist_start` and
`extra[k_actual - 1] + width < primary_hist_start` whenever `eff_tail ≥ 1`. -/
theorem extraHistStart_last_le_histStart {cfg : PlacementConfig} (p : PrimaryPlacement cfg)
    (kReq : ℕ) (hk : 0 < actualExtraCount p kReq)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hub : ∀ j, sortedOffset j ≤ extraSlack p kReq) :
    extraHistStart p kReq sortedOffset ⟨actualExtraCount p kReq - 1, by omega⟩ + cfg.minGap ≤
      p.histStart ∧
    extraHistStart p kReq sortedOffset ⟨actualExtraCount p kReq - 1, by omega⟩ + cfg.width ≤
      p.histStart ∧
    (0 < cfg.effTail →
      extraHistStart p kReq sortedOffset ⟨actualExtraCount p kReq - 1, by omega⟩ + cfg.width <
        p.histStart) := by
  have h := extraHistStart_le_histStart p kReq sortedOffset hub ⟨actualExtraCount p kReq - 1, by omega⟩
  unfold PlacementConfig.minGap at h
  exact ⟨h, by omega, fun ht => by omega⟩

/-! ## 3. Assembled Pulse Train, Nearest-Precedent Preservation & L2 Parity Discharge -/

/-- Number of placed events for a channel (`k_actual` extra + `1` primary + optional `post`). -/
def placedEventCount {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (postFires : Bool) : ℕ :=
  actualExtraCount p kReq + 1 + if postFires then 1 else 0

/-- Full chronologically ordered pulse sequence `[extra_0, ..., extra_{k-1}, primary, (post)]`
emitted by `LongRangePrecedentNode`. -/
def placedEvents {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ) (postFires : Bool) :
    Fin (placedEventCount p kReq postFires) → PulseEvent :=
  fun i =>
    if h : i.val < actualExtraCount p kReq then
      ⟨extraHistStart p kReq sortedOffset ⟨i.val, h⟩, cfg.width, cfg.width_pos⟩
    else if i.val = actualExtraCount p kReq then
      ⟨p.histStart, cfg.width, cfg.width_pos⟩
    else
      ⟨p.postStart, cfg.width, cfg.width_pos⟩

/-- Python's exact extra-event offset formula `min(floor(u * (slack + 1)), slack)`. -/
noncomputable def pythonExtraOffset (slack : ℕ) (u : ℝ) : ℕ :=
  min (Nat.floor (u * ((slack + 1 : ℕ) : ℝ))) slack

/-- For any sorted uniform draws `u : Fin k → ℝ` in `[0, 1]`, Python's `pythonExtraOffset`
automatically satisfies monotonicity (`hmono`) and the slack upper bound (`hub`). -/
theorem pythonExtraOffset_valid {k : ℕ} (slack : ℕ) (u : Fin k → ℝ)
    (hmono : Monotone u) :
    Monotone (fun j => pythonExtraOffset slack (u j)) ∧
      ∀ j, pythonExtraOffset slack (u j) ≤ slack := by
  refine ⟨fun i j hij => ?_, fun j => Nat.min_le_right _ _⟩
  unfold pythonExtraOffset
  have hf : Nat.floor (u i * ((slack + 1 : ℕ) : ℝ)) ≤
      Nat.floor (u j * ((slack + 1 : ℕ) : ℝ)) :=
    Nat.floor_mono (mul_le_mul_of_nonneg_right (hmono hij) (Nat.cast_nonneg _))
  exact min_le_min_right slack hf

/-- Every extra historical event ends at or before `primary_hist_start` (strictly before when
`eff_tail ≥ 1`), so `primary_hist_start` achieves the nearest historical event distance before
`origin` and `post_start - primary_hist_start = primary_distance`. -/
theorem placedEvents_nearest_precedent_distance {cfg : PlacementConfig} (p : PrimaryPlacement cfg)
    (kReq : ℕ) (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hub : ∀ j, sortedOffset j ≤ extraSlack p kReq) (postFires : Bool) :
    let k := actualExtraCount p kReq
    let evs := placedEvents p kReq sortedOffset postFires
    (∀ j : Fin k,
      extraHistStart p kReq sortedOffset j + cfg.width ≤ p.histStart ∧
      (0 < cfg.effTail → extraHistStart p kReq sortedOffset j + cfg.width < p.histStart)) ∧
    (∀ i : Fin (placedEventCount p kReq postFires),
      (evs i).start < cfg.origin → (evs i).start ≤ p.histStart) ∧
    p.histStart < cfg.origin ∧
    p.postStart - p.histStart = p.d := by
  have hb := p.bounds
  have hw := cfg.width_pos
  have hextra : ∀ j : Fin (actualExtraCount p kReq),
      extraHistStart p kReq sortedOffset j + cfg.width ≤ p.histStart ∧
      (0 < cfg.effTail → extraHistStart p kReq sortedOffset j + cfg.width < p.histStart) := by
    intro j
    have h := extraHistStart_le_histStart p kReq sortedOffset hub j
    unfold PlacementConfig.minGap at h
    exact ⟨by omega, fun ht => by omega⟩
  refine ⟨hextra, ?_, by omega, hb.2.2.2.1⟩
  intro i hi
  unfold placedEvents at hi ⊢
  split_ifs at hi ⊢ with h1 h2
  · have := (hextra ⟨i.val, h1⟩).1; dsimp only at hi ⊢; omega
  · exact le_rfl
  · dsimp only at hi; omega

/-- **End-to-End Discharge of `NonOverlapping`:**
for every validated `PlacementConfig`, feasible `PrimaryPlacement`, and monotone
`sortedOffset ∈ [0, slack]`, `placedEvents` satisfies `Aiono.Causal.NonOverlapping`. -/
theorem placedEvents_nonOverlapping {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hmono : Monotone sortedOffset)
    (hub : ∀ j, sortedOffset j ≤ extraSlack p kReq)
    (postFires : Bool) :
    NonOverlapping (placedEvents p kReq sortedOffset postFires) := by
  have hstep_adj : ∀ i : Fin (placedEventCount p kReq postFires),
      ∀ hi : i.val + 1 < placedEventCount p kReq postFires,
      (placedEvents p kReq sortedOffset postFires i).stop ≤
        (placedEvents p kReq sortedOffset postFires ⟨i.val + 1, hi⟩).start := by
    intro i hi
    unfold placedEvents PulseEvent.stop
    by_cases h1 : i.val < actualExtraCount p kReq
    · by_cases h2 : i.val + 1 < actualExtraCount p kReq
      · simp only [h1, h2, ↓reduceDIte]
        have hs := extraHistStart_step_gap p kReq sortedOffset hmono h2
        omega
      · have heq : i.val + 1 = actualExtraCount p kReq := by omega
        simp only [h1, ↓reduceDIte, heq, lt_self_iff_false, ↓reduceIte]
        have hl := extraHistStart_le_histStart p kReq sortedOffset hub ⟨i.val, h1⟩
        unfold PlacementConfig.minGap at hl
        omega
    · have heq : i.val = actualExtraCount p kReq := by
        unfold placedEventCount at hi
        split_ifs at hi <;> omega
      simp only [heq, lt_self_iff_false, ↓reduceDIte, ↓reduceIte,
        show ¬ (actualExtraCount p kReq + 1 < actualExtraCount p kReq) by omega,
        show actualExtraCount p kReq + 1 ≠ actualExtraCount p kReq by omega]
      have hb := p.bounds
      exact hb.2.2.2.2.2.2.2
  intro i j hij
  have hchain : ∀ d : ℕ, ∀ h : i.val + 1 + d < placedEventCount p kReq postFires,
      (placedEvents p kReq sortedOffset postFires i).stop ≤
        (placedEvents p kReq sortedOffset postFires ⟨i.val + 1 + d, h⟩).start := by
    intro d
    induction d with
    | zero =>
      intro h
      simpa using hstep_adj i h
    | succ d ih =>
      intro h
      have hprev : i.val + 1 + d < placedEventCount p kReq postFires := by omega
      have h1 := ih hprev
      have h2 := hstep_adj ⟨i.val + 1 + d, hprev⟩ (by simpa [Nat.add_assoc] using h)
      have hstop_le : (placedEvents p kReq sortedOffset postFires ⟨i.val + 1 + d, hprev⟩).start ≤
          (placedEvents p kReq sortedOffset postFires ⟨i.val + 1 + d, hprev⟩).stop :=
        Nat.le_add_right _ _
      exact le_trans h1 (le_trans hstop_le h2)
  have hd_eq : i.val + 1 + (j.val - (i.val + 1)) = j.val := by omega
  have hres := hchain (j.val - (i.val + 1)) (by omega)
  have hj_eq : (⟨i.val + 1 + (j.val - (i.val + 1)), by omega⟩ :
      Fin (placedEventCount p kReq postFires)) = j := Fin.ext hd_eq
  rwa [hj_eq] at hres

/-- Every extra historical event slot has full un-truncated tail length `slotTailCap = effTail`
(only the primary-to-post gap can truncate `prim_tail_cap`). -/
theorem placedEvents_extra_full_tailCap {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hmono : Monotone sortedOffset)
    (hub : ∀ j, sortedOffset j ≤ extraSlack p kReq)
    (postFires : Bool) (i : Fin (placedEventCount p kReq postFires))
    (hi : i.val < actualExtraCount p kReq) :
    slotTailCap (placedEvents p kReq sortedOffset postFires) cfg.effTail i = cfg.effTail := by
  unfold slotTailCap
  have hnext : i.val + 1 < placedEventCount p kReq postFires := by
    unfold placedEventCount; omega
  simp only [hnext, ↓reduceDIte]
  refine min_eq_left ?_
  unfold placedEvents PulseEvent.stop
  by_cases h2 : i.val + 1 < actualExtraCount p kReq
  · simp only [hi, h2, ↓reduceDIte]
    have hs := extraHistStart_step_gap p kReq sortedOffset hmono h2
    omega
  · have heq : i.val + 1 = actualExtraCount p kReq := by omega
    simp only [hi, ↓reduceDIte, heq, lt_self_iff_false, ↓reduceIte]
    have hl := extraHistStart_le_histStart p kReq sortedOffset hub ⟨i.val, hi⟩
    unfold PlacementConfig.minGap at hl
    omega

/-- **End-to-End Sparse-vs-Dense Parity (discharging L2 `Aiono.Causal.Interventions`):**
for every placed `LongRangePrecedentNode` event train, `_causal_envelope_scan_f64` equals
`sparseEnvelope` and all four effect modes (`step_shift`, `exp_decay`, `rebound_pulse`,
`multiplicative_dip`) satisfy exact sparse-vs-dense parity without any external
`NonOverlapping` assumption. -/
theorem placedEvents_sparse_eq_dense {cfg : PlacementConfig} (p : PrimaryPlacement cfg) (kReq : ℕ)
    (sortedOffset : Fin (actualExtraCount p kReq) → ℕ)
    (hmono : Monotone sortedOffset)
    (hub : ∀ j, sortedOffset j ≤ extraSlack p kReq)
    (postFires : Bool)
    (ρ signedAmp reboundFrac dipSignedAlpha : ℝ)
    {n t : ℕ} (ht : t < n) :
    let evs := placedEvents p kReq sortedOffset postFires
    let u := pulseTrain evs t
    let envScan := causalEnvelopeScan (pulseTrain evs) ρ 0 0 cfg.effTail n t
    let inPulse (i : Fin (placedEventCount p kReq postFires)) : Prop :=
      (evs i).start ≤ t ∧ t < (evs i).stop
    let inTail (i : Fin (placedEventCount p kReq postFires)) : Prop :=
      (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs cfg.effTail i
    causalEnvelopeScan (pulseTrain evs) ρ 0 0 cfg.effTail n t =
        sparseEnvelope evs ρ cfg.effTail t ∧
      signedAmp * u = (∑ i, if inPulse i then signedAmp else 0) ∧
      signedAmp * envScan = (∑ i,
        if inPulse i then signedAmp
        else if inTail i then signedAmp * ρ ^ (t - (evs i).stop + 1)
        else 0) ∧
      signedAmp * (u - reboundFrac * (envScan - u)) = (∑ i,
        if inPulse i then signedAmp
        else if inTail i then -signedAmp * reboundFrac * ρ ^ (t - (evs i).stop + 1)
        else 0) ∧
      1 + clip (-0.7) 1.5 (dipSignedAlpha * u) = (∏ i,
        if inPulse i then 1 + clip (-0.7) 1.5 dipSignedAlpha else 1) := by
  have hno := placedEvents_nonOverlapping p kReq sortedOffset hmono hub postFires
  have henv := causalEnvelopeScan_eq_sparseEnvelope
    (placedEvents p kReq sortedOffset postFires) hno ρ cfg.effTail ht
  have hmodes := effect_modes_sparse_eq_dense
    (placedEvents p kReq sortedOffset postFires) hno ρ signedAmp reboundFrac dipSignedAlpha
    cfg.effTail ht
  exact ⟨henv, hmodes⟩

end Aiono.Causal
