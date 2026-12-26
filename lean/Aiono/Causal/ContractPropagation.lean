module

public import Aiono.Causal.Contract
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.SpecialFunctions.Arsinh
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Data.List.Sort
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! End-to-end causal contract propagation, streaming firewall counterexamples,
causal view composition laws, affine/`asinh` invertibility, and forward-time
convolution orientation proofs.

Mirrors:
- `aiono/views/v2_views.py::LeadingHistoryPadView`
- `aiono/processes/coupling.py::_propagate_contract_linear_mix`, `CointegrationCouplingNode`
- `aiono/views/sampling.py::SamplingAggregationView`, `_rescale_process_sample_rate`
- `aiono/views/artifacts.py::PersistentSampleHoldView`, `DiscretizationView`
- `aiono/core/grouped_adapter.py::GroupedForecastBatch.inverse_transform`
- `aiono/views/events.py::KernelConvView` -/

open Finset

@[expose] public section

namespace Aiono.Causal

/-! ### 1. `LeadingHistoryPadView` H1 counterexample & streaming firewall soundness -/

/-- History-window validity mask mirroring `LeadingHistoryPadView.forward`. -/
def validHistEntry {C L : ℕ} (ct : ChannelContract C L)
    (xRaw : Fin C → Fin L → Option ℝ) (c : Fin C) (t : Fin L) : Bool :=
  ct.obsMask c t && ct.channelMask c && decide (t.val < min ct.origin (ct.futureCutoff c)) &&
    (xRaw c t).isSome

/-- Suffix count of valid observed history entries on `[t, L)`. -/
def suffixObsCount {C L : ℕ} (ct : ChannelContract C L)
    (xRaw : Fin C → Fin L → Option ℝ) (c : Fin C) (t : Fin L) : ℕ :=
  (univ.filter fun s : Fin L => t.val ≤ s.val ∧ validHistEntry ct xRaw c s = true).card

/-- Data-independent upper bound `min(floor(origin * max_pad_frac), max(0, origin - min_history_len))`.
Note: modeled over exact `ℝ`; Python computes `floor(origin * max_pad_frac)` in `float32`, so
boundary values can differ by 1 at exact integers. -/
noncomputable def baseMaxPad (origin minHistoryLen : ℕ) (maxPadFrac : ℝ) : ℕ :=
  min ⌊(origin : ℝ) * maxPadFrac⌋₊ (origin - minHistoryLen)

/-- Predicate indicating whether `pad_len = t` leaves at least `minHistoryLen` valid observed
entries in `[t, min(origin, futureCutoff c))` for every active channel `c`. -/
noncomputable def padRowOk {C L : ℕ} (ct : ChannelContract C L)
    (xRaw : Fin C → Fin L → Option ℝ) (minHistoryLen : ℕ) (maxPadFrac : ℝ) (t : Fin L) : Bool :=
  decide (∀ c : Fin C, ct.channelMask c = true → suffixObsCount ct xRaw c t ≥ minHistoryLen) &&
    decide (t.val ≤ baseMaxPad ct.origin minHistoryLen maxPadFrac)

/-- Largest `t` satisfying `padRowOk`, defaulting to `0` when none qualify
(mirroring `t_scores.amax(dim=1).clamp(min=0)` in `LeadingHistoryPadView.forward`). -/
noncomputable def maxPadObs {C L : ℕ} (ct : ChannelContract C L)
    (xRaw : Fin C → Fin L → Option ℝ) (minHistoryLen : ℕ) (maxPadFrac : ℝ) : ℕ :=
  (univ.filter fun s : Fin L => padRowOk ct xRaw minHistoryLen maxPadFrac s = true).sup Fin.val

/-- Sampled leading pad length from RNG draw `(applyPad, uPad)` and upper bound `maxPad`.
Note: modeled over exact `ℝ`; Python computes `floor(uPad * (maxPad + 1))` in `float32`. -/
noncomputable def padLenFromMax (applyPad : Bool) (uPad : ℝ) (maxPad : ℕ) : ℕ :=
  if applyPad then min ⌊uPad * ((maxPad + 1 : ℕ) : ℝ)⌋₊ maxPad else 0

/-- Effective `pad_len` computed by `LeadingHistoryPadView.forward`. -/
noncomputable def leadingPadLen {C L : ℕ} (ct : ChannelContract C L)
    (xRaw : Fin C → Fin L → Option ℝ) (requireObserved : Bool) (minHistoryLen : ℕ)
    (maxPadFrac : ℝ) (applyPad : Bool) (uPad : ℝ) : ℕ :=
  let maxPad :=
    if requireObserved && decide (minHistoryLen > 0) && decide (L > 0) then
      maxPadObs ct xRaw minHistoryLen maxPadFrac
    else
      baseMaxPad ct.origin minHistoryLen maxPadFrac
  padLenFromMax applyPad uPad maxPad

/-- Output observation produced by `LeadingHistoryPadView.forward` (sticky firewall flag
set whenever `requireObserved = true` and `minHistoryLen > 0`). -/
noncomputable def leadingHistoryPadObs {C L : ℕ} (obs : Observation C L) (ct : ChannelContract C L)
    (requireObserved : Bool) (minHistoryLen : ℕ) (maxPadFrac : ℝ)
    (applyPad : Bool) (uPad : ℝ) (fill : Option ℝ) : Observation C L :=
  let padLen := leadingPadLen ct obs.xRaw requireObserved minHistoryLen maxPadFrac applyPad uPad
  let outObs : Fin C → Fin L → Bool := fun c t => ct.obsMask c t && decide (padLen ≤ t.val)
  let outX : Fin C → Fin L → Option ℝ := fun c t =>
    if t.val < padLen && ct.channelMask c && ct.obsMask c t then fill else obs.xRaw c t
  {
    xRaw := outX
    contract := some { ct with obsMask := outObs }
    contractDropped := obs.contractDropped
    contractOmitted := obs.contractOmitted
    hasOriginFittedTransform :=
      obs.hasOriginFittedTransform || (requireObserved && decide (minHistoryLen > 0))
  }

/-- Single-channel length-4 contract used in the H1 counterexample (`origin = 4`, `cutoff = 4`). -/
def h1Contract : ChannelContract 1 4 where
  channelMask := fun _ => true
  targetMask := fun _ => true
  knownFutureMask := fun _ => false
  isBinary := fun _ => false
  isCategorical := fun _ => false
  obsMask := fun _ _ => true
  origin := 4
  futureCutoff := fun _ => 4
  target_sub := fun _ _ => rfl
  known_sub := fun _ h => by simp at h
  target_known_disjoint := fun _ h => by simp at h
  cat_sub := fun _ h => by simp at h
  cat_bin_disjoint := fun _ h => by simp at h
  cat_tgt_disjoint := fun _ h => by simp at h
  origin_le := le_rfl
  cutoff_le := fun _ => le_rfl

/-- H1 complete signal `[1, 2, 3, 4]`. -/
def h1SignalFull : Fin 1 → Fin 4 → Option ℝ :=
  fun _ t => some ((t.val + 1 : ℕ) : ℝ)

/-- H1 tail-missing signal `[1, 2, NaN, NaN]` (identical to `h1SignalFull` on `t < 2`). -/
def h1SignalMissing : Fin 1 → Fin 4 → Option ℝ :=
  fun _ t => if t.val < 2 then some ((t.val + 1 : ℕ) : ℝ) else none

/-- **H1 Counterexample:** `LeadingHistoryPadView(require_observed=True)` computes suffix
observation counts across `[0, origin)`. Replacing entries at indices `2, 3` with `NaN`
changes `max_pad` from `2` to `0`, changes `pad_len` from `1` to `0` under the same RNG draw
`u_pad = 1/2`, and alters visibility at the earlier index `t = 0`. -/
theorem leadingHistoryPad_h1_counterexample :
    (∀ c t, t.val < 2 → h1SignalFull c t = h1SignalMissing c t) ∧
    maxPadObs h1Contract h1SignalFull 2 (1 / 2) = 2 ∧
    maxPadObs h1Contract h1SignalMissing 2 (1 / 2) = 0 ∧
    leadingPadLen h1Contract h1SignalFull true 2 (1 / 2) true (1 / 2) = 1 ∧
    leadingPadLen h1Contract h1SignalMissing true 2 (1 / 2) true (1 / 2) = 0 ∧
    ((leadingHistoryPadObs
        { xRaw := h1SignalFull, contract := some h1Contract,
          contractDropped := false, contractOmitted := false,
          hasOriginFittedTransform := false }
        h1Contract true 2 (1 / 2) true (1 / 2) none).contract.map (fun ct => ct.obsMask 0 0))
      = some false ∧
    ((leadingHistoryPadObs
        { xRaw := h1SignalMissing, contract := some h1Contract,
          contractDropped := false, contractOmitted := false,
          hasOriginFittedTransform := false }
        h1Contract true 2 (1 / 2) true (1 / 2) none).contract.map (fun ct => ct.obsMask 0 0))
      = some true := by
  have hbase : baseMaxPad h1Contract.origin 2 (1 / 2 : ℝ) = 2 := by
    unfold baseMaxPad h1Contract
    have hfl : ⌊((4 : ℕ) : ℝ) * (1 / 2 : ℝ)⌋₊ = 2 := by
      have : ((4 : ℕ) : ℝ) * (1 / 2 : ℝ) = (2 : ℝ) := by norm_num
      rw [this]
      exact Nat.floor_natCast 2
    rw [hfl]
    norm_num
  have hfull_max : maxPadObs h1Contract h1SignalFull 2 (1 / 2) = 2 := by
    apply le_antisymm
    · refine Finset.sup_le fun s hs => ?_
      simp only [mem_filter, mem_univ, true_and, padRowOk, Bool.and_eq_true, decide_eq_true_eq] at hs
      rw [hbase] at hs
      exact hs.2
    · have h2 : padRowOk h1Contract h1SignalFull 2 (1 / 2) ⟨2, by omega⟩ = true := by
        unfold padRowOk
        simp only [Bool.and_eq_true, decide_eq_true_eq, hbase]
        refine ⟨fun c _ => ?_, le_rfl⟩
        have hc : c = 0 := Subsingleton.elim c 0
        subst hc
        have hset :
            univ.filter (fun s : Fin 4 =>
              2 ≤ s.val ∧ validHistEntry h1Contract h1SignalFull 0 s = true) =
            {⟨2, by omega⟩, ⟨3, by omega⟩} := by
          ext s
          fin_cases s <;> simp [validHistEntry, h1Contract, h1SignalFull]
        change 2 ≤ (univ.filter fun s : Fin 4 =>
          2 ≤ s.val ∧ validHistEntry h1Contract h1SignalFull 0 s = true).card
        rw [hset]
        have hne : (⟨2, by omega⟩ : Fin 4) ≠ ⟨3, by omega⟩ := by decide
        rw [Finset.card_pair hne]
      exact Finset.le_sup (f := Fin.val) (mem_filter.mpr ⟨mem_univ (⟨2, by omega⟩ : Fin 4), h2⟩)
  have hmiss_max : maxPadObs h1Contract h1SignalMissing 2 (1 / 2) = 0 := by
    apply le_antisymm
    · refine Finset.sup_le fun s hs => ?_
      simp only [mem_filter, mem_univ, true_and, padRowOk, Bool.and_eq_true, decide_eq_true_eq] at hs
      have hs0 := hs.1 0 rfl
      fin_cases s
      · exact le_rfl
      · exfalso
        have hset :
            univ.filter (fun u : Fin 4 =>
              1 ≤ u.val ∧ validHistEntry h1Contract h1SignalMissing 0 u = true) =
            {⟨1, by omega⟩} := by
          ext u
          fin_cases u <;> simp [validHistEntry, h1Contract, h1SignalMissing]
        unfold suffixObsCount at hs0
        rw [hset] at hs0
        norm_num at hs0
      · exfalso
        have hset :
            univ.filter (fun u : Fin 4 =>
              2 ≤ u.val ∧ validHistEntry h1Contract h1SignalMissing 0 u = true) = ∅ := by
          ext u
          fin_cases u <;> simp [validHistEntry, h1Contract, h1SignalMissing]
        unfold suffixObsCount at hs0
        rw [hset] at hs0
        norm_num at hs0
      · exfalso
        have hset :
            univ.filter (fun u : Fin 4 =>
              3 ≤ u.val ∧ validHistEntry h1Contract h1SignalMissing 0 u = true) = ∅ := by
          ext u
          fin_cases u <;> simp [validHistEntry, h1Contract, h1SignalMissing]
        unfold suffixObsCount at hs0
        rw [hset] at hs0
        norm_num at hs0
    · exact Nat.zero_le _
  have hfull_pad : leadingPadLen h1Contract h1SignalFull true 2 (1 / 2) true (1 / 2) = 1 := by
    unfold leadingPadLen padLenFromMax
    simp only [show (true && decide (2 > 0) && decide (4 > 0)) = true by decide, ↓reduceIte,
      hfull_max]
    have hfl : ⌊(1 / 2 : ℝ) * ((2 + 1 : ℕ) : ℝ)⌋₊ = 1 := by
      rw [Nat.floor_eq_iff (by norm_num : (0 : ℝ) ≤ (1 / 2 : ℝ) * ((2 + 1 : ℕ) : ℝ))]
      norm_num
    rw [hfl]
    norm_num
  have hmiss_pad : leadingPadLen h1Contract h1SignalMissing true 2 (1 / 2) true (1 / 2) = 0 := by
    unfold leadingPadLen padLenFromMax
    simp only [show (true && decide (2 > 0) && decide (4 > 0)) = true by decide, ↓reduceIte,
      hmiss_max]
    norm_num
  refine ⟨?_, hfull_max, hmiss_max, hfull_pad, hmiss_pad, ?_, ?_⟩
  · intro _ t ht
    simp [h1SignalFull, h1SignalMissing, ht]
  · dsimp only [leadingHistoryPadObs, Option.map_some]
    rw [hfull_pad]
    simp [h1Contract]
  · dsimp only [leadingHistoryPadObs, Option.map_some]
    rw [hmiss_pad]
    simp [h1Contract]

/-- Setting `firewall_has_origin_fitted_transform = true` when `require_observed = true` and
`min_history_len > 0` unconditionally blocks `require_streaming = true`. -/
theorem leadingHistoryPad_firewall_blocks_streaming {C L : ℕ}
    (obs : Observation C L) (ct : ChannelContract C L)
    (minHistoryLen : ℕ) (maxPadFrac : ℝ) (applyPad : Bool) (uPad : ℝ)
    (fill padFill : Option ℝ) (hmin : 0 < minHistoryLen) :
    fromObservation
      (leadingHistoryPadObs obs ct true minHistoryLen maxPadFrac applyPad uPad padFill)
      true fill true = .error .streamingOriginFitted := by
  simp [fromObservation, leadingHistoryPadObs, hmin]

/-- When `require_observed = false`, `leadingPadLen` depends strictly on `(origin, minHistoryLen,
maxPadFrac, applyPad, uPad)` and is completely independent of `xRaw` and `obsMask`. -/
theorem leadingHistoryPad_non_observed_padLen_indep {C L : ℕ}
    (ct₁ ct₂ : ChannelContract C L) (x₁ x₂ : Fin C → Fin L → Option ℝ)
    (minHistoryLen : ℕ) (maxPadFrac : ℝ) (applyPad : Bool) (uPad : ℝ)
    (horig : ct₁.origin = ct₂.origin) :
    leadingPadLen ct₁ x₁ false minHistoryLen maxPadFrac applyPad uPad =
      leadingPadLen ct₂ x₂ false minHistoryLen maxPadFrac applyPad uPad := by
  simp [leadingPadLen, horig]

/-- End-to-end streaming non-interference for `LeadingHistoryPadView(require_observed=False)`
under a fixed contract `ct`: perturbing any entry at `t ≥ origin` leaves the entire masked
`ModelInput` returned by `fromObservation` strictly identical. -/
theorem leadingHistoryPad_non_observed_streaming_noninterference {C L : ℕ}
    (obs₁ obs₂ : Observation C L) (ct : ChannelContract C L)
    (minHistoryLen : ℕ) (maxPadFrac : ℝ) (applyPad : Bool) (uPad : ℝ)
    (fill padFill : Option ℝ)
    (hof₁ : obs₁.hasOriginFittedTransform = false)
    (hof₂ : obs₂.hasOriginFittedTransform = false)
    (hagree : ∀ c t, t.val < ct.origin → obs₁.xRaw c t = obs₂.xRaw c t) :
    fromObservation
      (leadingHistoryPadObs obs₁ ct false minHistoryLen maxPadFrac applyPad uPad padFill)
      true fill true =
    fromObservation
      (leadingHistoryPadObs obs₂ ct false minHistoryLen maxPadFrac applyPad uPad padFill)
      true fill true := by
  set padLen := padLenFromMax applyPad uPad (baseMaxPad ct.origin minHistoryLen maxPadFrac)
  set outCt : ChannelContract C L := { ct with obsMask := fun c t => ct.obsMask c t && decide (padLen ≤ t.val) }
  have hpad1 : leadingPadLen ct obs₁.xRaw false minHistoryLen maxPadFrac applyPad uPad = padLen := by
    simp [leadingPadLen, padLen]
  have hpad2 : leadingPadLen ct obs₂.xRaw false minHistoryLen maxPadFrac applyPad uPad = padLen := by
    simp [leadingPadLen, padLen]
  by_cases hkf : hasActiveKnownFuture outCt = true
  · simp [fromObservation, leadingHistoryPadObs, hof₁, hof₂, hpad1, hpad2, outCt, hkf]
  · have hkf_false : hasActiveKnownFuture outCt = false := by
      cases h : hasActiveKnownFuture outCt <;> simp_all
    have hno_kf := (hasActiveKnownFuture_eq_false_iff outCt).mp hkf_false
    have hx_ag : ∀ c t, outCt.avail c t = true →
        (leadingHistoryPadObs obs₁ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw c t =
        (leadingHistoryPadObs obs₂ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw c t := by
      intro c t ha
      have hact : outCt.channelMask c = true := by
        unfold ChannelContract.avail at ha
        simp only [Bool.and_eq_true] at ha
        exact ha.1.1
      have hkf_c : outCt.knownFutureMask c = false := by
        cases h : outCt.knownFutureMask c
        · rfl
        · exfalso; exact hno_kf c ⟨hact, h⟩
      have ht_lt : t.val < outCt.origin := by
        unfold ChannelContract.avail at ha
        simp only [Bool.and_eq_true, decide_eq_true_eq] at ha
        exact lt_of_lt_of_le ha.2 (outCt.effCutoff_le_origin_of_not_knownFuture c hkf_c)
      have ht_orig : t.val < ct.origin := ht_lt
      simp only [leadingHistoryPadObs, hpad1, hpad2]
      split_ifs
      · rfl
      · exact hagree c t ht_orig
    have hmask := outCt.maskSignal_congr fill hx_ag
    have hfa := outCt.finiteAvail_congr hx_ag
    have hsan := outCt.sanitizeContract_congr hx_ag
    have h1 :
        fromObservation
          (leadingHistoryPadObs obs₁ ct false minHistoryLen maxPadFrac applyPad uPad padFill)
          true fill true =
        .ok {
          x := outCt.maskSignal fill
            (leadingHistoryPadObs obs₁ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw
          contract := some (outCt.sanitizeContract
            (leadingHistoryPadObs obs₁ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          availableMask := some (outCt.finiteAvail
            (leadingHistoryPadObs obs₁ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          hasOriginFittedTransform := false
        } := by
      simp [fromObservation, leadingHistoryPadObs, hof₁, hpad1, outCt, hkf_false]
    have h2 :
        fromObservation
          (leadingHistoryPadObs obs₂ ct false minHistoryLen maxPadFrac applyPad uPad padFill)
          true fill true =
        .ok {
          x := outCt.maskSignal fill
            (leadingHistoryPadObs obs₂ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw
          contract := some (outCt.sanitizeContract
            (leadingHistoryPadObs obs₂ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          availableMask := some (outCt.finiteAvail
            (leadingHistoryPadObs obs₂ ct false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          hasOriginFittedTransform := false
        } := by
      simp [fromObservation, leadingHistoryPadObs, hof₂, hpad2, outCt, hkf_false]
    rw [h1, h2, hmask, hfa, hsan]

/-- Pointwise prefix non-interference for `LeadingHistoryPadView(require_observed=False)`
at an arbitrary cutoff `t₀ : ℕ` (including `t₀ < origin`, directly covering the H1 class):
if two observations agree on `xRaw` and `obsMask` on `[0, t₀)` and share `origin`, `channelMask`,
`knownFutureMask`, and `futureCutoff` (with `hasOriginFittedTransform = false`), then their
streamed `ModelInput` values and `availableMask` agree pointwise at every `t < t₀`. -/
theorem leadingHistoryPad_non_observed_pointwise_noninterference {C L : ℕ}
    (obs₁ obs₂ : Observation C L) (ct₁ ct₂ : ChannelContract C L)
    (minHistoryLen : ℕ) (maxPadFrac : ℝ) (applyPad : Bool) (uPad : ℝ)
    (fill padFill : Option ℝ) (t₀ : ℕ)
    (hof₁ : obs₁.hasOriginFittedTransform = false)
    (hof₂ : obs₂.hasOriginFittedTransform = false)
    (horig : ct₁.origin = ct₂.origin)
    (hch : ct₁.channelMask = ct₂.channelMask)
    (hkf : ct₁.knownFutureMask = ct₂.knownFutureMask)
    (hfc : ct₁.futureCutoff = ct₂.futureCutoff)
    (hobs_ag : ∀ c (t : Fin L), t.val < t₀ → ct₁.obsMask c t = ct₂.obsMask c t)
    (hx_ag : ∀ c (t : Fin L), t.val < t₀ → obs₁.xRaw c t = obs₂.xRaw c t) :
    match
      fromObservation
        (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill)
        true fill true,
      fromObservation
        (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill)
        true fill true
    with
    | .ok m₁, .ok m₂ =>
      ∀ c (t : Fin L), t.val < t₀ →
        m₁.x c t = m₂.x c t ∧
        m₁.availableMask.map (fun am => am c t) = m₂.availableMask.map (fun am => am c t) ∧
        m₁.contract.map (fun c' => c'.obsMask c t) = m₂.contract.map (fun c' => c'.obsMask c t)
    | .error e₁, .error e₂ => e₁ = e₂
    | _, _ => False := by
  have hpad :
      leadingPadLen ct₁ obs₁.xRaw false minHistoryLen maxPadFrac applyPad uPad =
      leadingPadLen ct₂ obs₂.xRaw false minHistoryLen maxPadFrac applyPad uPad :=
    leadingHistoryPad_non_observed_padLen_indep ct₁ ct₂ obs₁.xRaw obs₂.xRaw
      minHistoryLen maxPadFrac applyPad uPad horig
  set padLen := leadingPadLen ct₁ obs₁.xRaw false minHistoryLen maxPadFrac applyPad uPad
  set outCt₁ : ChannelContract C L := { ct₁ with obsMask := fun c t => ct₁.obsMask c t && decide (padLen ≤ t.val) }
  set outCt₂ : ChannelContract C L := { ct₂ with obsMask := fun c t => ct₂.obsMask c t && decide (padLen ≤ t.val) }
  have hkf_eq : hasActiveKnownFuture outCt₁ = hasActiveKnownFuture outCt₂ := by
    simp only [hasActiveKnownFuture, outCt₁, outCt₂, hch, hkf]
  by_cases hkf_on : hasActiveKnownFuture outCt₁ = true
  · have hkf_on2 : hasActiveKnownFuture outCt₂ = true := by rwa [← hkf_eq]
    simp [fromObservation, leadingHistoryPadObs, hof₁, hof₂, ← hpad, padLen, outCt₁, outCt₂,
      hkf_on, hkf_on2]
  · have hkf_off1 : hasActiveKnownFuture outCt₁ = false := by
      cases h : hasActiveKnownFuture outCt₁ <;> simp_all
    have hkf_off2 : hasActiveKnownFuture outCt₂ = false := by rwa [← hkf_eq]
    have hno_kf1 := (hasActiveKnownFuture_eq_false_iff outCt₁).mp hkf_off1
    have h1 :
        fromObservation
          (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill)
          true fill true =
        .ok {
          x := outCt₁.maskSignal fill
            (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw
          contract := some (outCt₁.sanitizeContract
            (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          availableMask := some (outCt₁.finiteAvail
            (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          hasOriginFittedTransform := false
        } := by
      simp [fromObservation, leadingHistoryPadObs, hof₁, padLen, outCt₁, hkf_off1]
    have h2 :
        fromObservation
          (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill)
          true fill true =
        .ok {
          x := outCt₂.maskSignal fill
            (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw
          contract := some (outCt₂.sanitizeContract
            (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          availableMask := some (outCt₂.finiteAvail
            (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw)
          hasOriginFittedTransform := false
        } := by
      simp [fromObservation, leadingHistoryPadObs, hof₂, ← hpad, padLen, outCt₂, hkf_off2]
    rw [h1, h2]
    intro c t ht
    have hch_c : ct₁.channelMask c = ct₂.channelMask c := congrFun hch c
    have hobs_c : ct₁.obsMask c t = ct₂.obsMask c t := hobs_ag c t ht
    have hcut_eq : outCt₁.effCutoff c = outCt₂.effCutoff c := by
      cases hact : ct₁.channelMask c
      · have hkf1_f : ct₁.knownFutureMask c = false := by
          cases hk : ct₁.knownFutureMask c
          · rfl
          · exfalso
            have hsub := ct₁.known_sub c hk
            simp [hact] at hsub
        have hkf2_f : ct₂.knownFutureMask c = false := by rw [← congrFun hkf c, hkf1_f]
        simp [ChannelContract.effCutoff, outCt₁, outCt₂, hkf1_f, hkf2_f, horig, hfc]
      · have hkf1_f : ct₁.knownFutureMask c = false := by
          cases hk : ct₁.knownFutureMask c
          · rfl
          · exfalso; exact hno_kf1 c ⟨hact, hk⟩
        have hkf2_f : ct₂.knownFutureMask c = false := by rw [← congrFun hkf c, hkf1_f]
        simp [ChannelContract.effCutoff, outCt₁, outCt₂, hkf1_f, hkf2_f, horig, hfc]
    have hav_eq : outCt₁.avail c t = outCt₂.avail c t := by
      simp only [ChannelContract.avail, outCt₁, outCt₂, hch_c, hobs_c, hcut_eq]
    have hraw_eq :
        (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw c t =
        (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw c t := by
      simp only [leadingHistoryPadObs, ← hpad, padLen, hch_c, hobs_c, hx_ag c t ht]
    have hfa_eq :
        outCt₁.finiteAvail
          (leadingHistoryPadObs obs₁ ct₁ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw c t =
        outCt₂.finiteAvail
          (leadingHistoryPadObs obs₂ ct₂ false minHistoryLen maxPadFrac applyPad uPad padFill).xRaw c t := by
      simp only [ChannelContract.finiteAvail, hav_eq, hraw_eq]
    refine ⟨?_, ?_, ?_⟩
    · simp only [ChannelContract.maskSignal, hfa_eq, hraw_eq]
    · exact congrArg some hfa_eq
    · exact congrArg some hfa_eq

/-! ### 2. Linear-mix & `CointegrationCouplingNode` contract propagation -/

/-- Minimum `future_cutoff` across all sources `k` active for output channel `c`
(returns `L` if none are active). -/
def linearMixCutoff {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (c : Fin C) : ℕ :=
  if h : (univ.filter fun k : Fin C => active c k = true).Nonempty then
    (univ.filter fun k : Fin C => active c k = true).inf' h ct.futureCutoff
  else L

theorem linearMixCutoff_le_L {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (c : Fin C) :
    linearMixCutoff ct active c ≤ L := by
  unfold linearMixCutoff
  split_ifs with h
  · obtain ⟨k, hk⟩ := h
    exact le_trans (Finset.inf'_le ct.futureCutoff hk) (ct.cutoff_le k)
  · exact le_rfl

theorem linearMixCutoff_le_of_active {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) {c k : Fin C} (hk : active c k = true) :
    linearMixCutoff ct active c ≤ ct.futureCutoff k := by
  have hmem : k ∈ univ.filter fun j : Fin C => active c j = true := by simp [hk]
  unfold linearMixCutoff
  rw [dite_eq_left ⟨k, hmem⟩]
  exact Finset.inf'_le ct.futureCutoff hmem

theorem le_linearMixCutoff_of_forall {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (c : Fin C) (m : ℕ)
    (hne : ∃ k : Fin C, active c k = true)
    (hle : ∀ k : Fin C, active c k = true → m ≤ ct.futureCutoff k) :
    m ≤ linearMixCutoff ct active c := by
  obtain ⟨k0, hk0⟩ := hne
  have hmem : k0 ∈ univ.filter fun j : Fin C => active c j = true := by simp [hk0]
  unfold linearMixCutoff
  rw [dite_eq_left ⟨k0, hmem⟩]
  refine Finset.le_inf' _ _ fun k hk => hle k (by simpa using hk)

/-- Mirror of `aiono/processes/coupling.py::_propagate_contract_linear_mix`. -/
def propagateContractLinearMix {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (srcObs : Fin C → Fin L → Bool) :
    ChannelContract C L :=
  let outCh : Fin C → Bool := fun c =>
    decide (∃ k : Fin C, active c k = true) && ct.channelMask c
  let outTgt : Fin C → Bool := fun c =>
    decide (∃ k : Fin C, active c k = true ∧ ct.targetMask k = true) && outCh c
  let allKnown : Fin C → Bool := fun c =>
    decide (∀ k : Fin C, active c k = true → ct.knownFutureMask k = true)
  let outKF : Fin C → Bool := fun c => outCh c && !outTgt c && allKnown c
  let outObs : Fin C → Fin L → Bool := fun c t =>
    outCh c && decide (∀ k : Fin C, active c k = true → srcObs k t = true ∧ ct.channelMask k = true)
  let outCutoff : Fin C → ℕ := fun c =>
    if outCh c then linearMixCutoff ct active c else 0
  {
    channelMask := outCh
    targetMask := outTgt
    knownFutureMask := outKF
    isBinary := fun _ => false
    isCategorical := fun _ => false
    obsMask := outObs
    origin := ct.origin
    futureCutoff := outCutoff
    target_sub := fun c h => by
      simp only [outTgt, Bool.and_eq_true] at h
      exact h.2
    known_sub := fun c h => by
      simp only [outKF, Bool.and_eq_true] at h
      exact h.1.1
    target_known_disjoint := fun c h => by
      simp only [outKF, Bool.and_eq_true, Bool.not_eq_true'] at h
      rw [h.1] at h
      cases h.2.1.2
    cat_sub := fun _ h => by simp at h
    cat_bin_disjoint := fun _ h => by simp at h
    cat_tgt_disjoint := fun _ h => by simp at h
    origin_le := ct.origin_le
    cutoff_le := fun c => by
      simp only [outCutoff]
      split_ifs
      · exact linearMixCutoff_le_L ct active c
      · exact Nat.zero_le L
  }

/-- Whenever an output channel mixes with any active `target` or `past_only` source,
`_propagate_contract_linear_mix` clears `known_future_mask` to `false`. -/
theorem propagateContractLinearMix_clears_kf {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (srcObs : Fin C → Fin L → Bool)
    {c k : Fin C} (hact : active c k = true)
    (hnonkf : ct.targetMask k = true ∨ ct.knownFutureMask k = false) :
    (propagateContractLinearMix ct active srcObs).knownFutureMask c = false := by
  simp only [propagateContractLinearMix, Bool.and_eq_false_iff, Bool.not_eq_false',
    decide_eq_false_iff_not]
  cases hnonkf with
  | inl ht =>
    cases hch : (decide (∃ j : Fin C, active c j = true) && ct.channelMask c)
    · left; left
      rw [Bool.and_eq_false_iff, decide_eq_false_iff_not] at hch
      exact hch
    · left; right
      exact Bool.and_eq_true _ _ |>.mpr ⟨decide_eq_true ⟨k, hact, ht⟩, rfl⟩
  | inr hkf =>
    right
    intro hall
    have := hall k hact
    simp [hkf] at this

/-- Output `future_cutoff` is contracted to at most the cutoff of every mixed source `k`
(and equals the exact minimum across mixed sources whenever the output channel is active). -/
theorem propagateContractLinearMix_cutoff_le {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (srcObs : Fin C → Fin L → Bool)
    {c k : Fin C} (hact : active c k = true) :
    (propagateContractLinearMix ct active srcObs).futureCutoff c ≤ ct.futureCutoff k := by
  simp only [propagateContractLinearMix]
  split_ifs
  · exact linearMixCutoff_le_of_active ct active hact
  · exact Nat.zero_le _

/-- Active output channels have `future_cutoff` equal to the greatest lower bound across mixed sources. -/
theorem propagateContractLinearMix_cutoff_exact_min {C L : ℕ} (ct : ChannelContract C L)
    (active : Fin C → Fin C → Bool) (srcObs : Fin C → Fin L → Bool)
    (c : Fin C) (hch : (propagateContractLinearMix ct active srcObs).channelMask c = true) :
    (∀ k : Fin C, active c k = true →
      (propagateContractLinearMix ct active srcObs).futureCutoff c ≤ ct.futureCutoff k) ∧
    (∀ m : ℕ, (∀ k : Fin C, active c k = true → m ≤ ct.futureCutoff k) →
      m ≤ (propagateContractLinearMix ct active srcObs).futureCutoff c) := by
  simp only [propagateContractLinearMix] at hch ⊢
  simp only [hch, ↓reduceIte]
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hch
  exact ⟨fun k hk => linearMixCutoff_le_of_active ct active hk,
    fun m hm => le_linearMixCutoff_of_forall ct active c m hch.1 hm⟩

/-- Cumulative missingness propagation mirroring `torch.cummax(src_miss, dim=-1).values > 0`
in `CointegrationCouplingNode(preserve_residuals=True)`. -/
def cumMissObs {C L : ℕ} (validSrc : Fin C → Bool) (obs : Fin C → Fin L → Bool)
    (c : Fin C) (t : Fin L) : Bool :=
  obs c t && !decide (∃ s : Fin L, s.val ≤ t.val ∧ validSrc c = true ∧ obs c s = false)

/-- Contract transformation of `CointegrationCouplingNode.forward` for both
`preserve_residuals = false` and `preserve_residuals = true`.
Note: `dxObs` abstracts the per-step increment observability mask (`obs[:, t] & obs[:, t-1]`
for `t ≥ 1` and `obs[:, 0]` at `t = 0` in Python) as an arbitrary boolean mask. -/
def cointegrationContract {C L : ℕ} (preserveResiduals : Bool)
    (ct : ChannelContract C L) (dxObs : Fin C → Fin L → Bool) : ChannelContract C L :=
  let activeCount := (univ.filter fun c : Fin C => ct.channelMask c = true).card
  if activeCount < 2 then ct
  else
    let activeWeights : Fin C → Fin C → Bool := fun c k => ct.channelMask c && ct.channelMask k
    if preserveResiduals then
      let mixed := propagateContractLinearMix ct activeWeights dxObs
      { mixed with obsMask := cumMissObs ct.channelMask mixed.obsMask }
    else
      propagateContractLinearMix ct activeWeights (fun _ _ => true)

/-- Both `CointegrationCouplingNode(preserve_residuals=False)` and
`CointegrationCouplingNode(preserve_residuals=True)` clear `known_future_mask` on every channel
and contract `future_cutoff` to at most the cutoff of any active `target` or `past_only` channel
whenever the row is coupled (`≥ 2` active channels) and contains such a source `k`.
Scope: contract metadata only (does not formalize tensor arithmetic or `dxObs` construction). -/
theorem cointegrationContract_no_future_leak_both_modes {C L : ℕ}
    (preserveResiduals : Bool) (ct : ChannelContract C L) (dxObs : Fin C → Fin L → Bool)
    (hcoupled : 2 ≤ (univ.filter fun c : Fin C => ct.channelMask c = true).card)
    {k : Fin C} (hk_act : ct.channelMask k = true)
    (hnonkf : ct.targetMask k = true ∨ ct.knownFutureMask k = false) (c : Fin C) :
    (cointegrationContract preserveResiduals ct dxObs).knownFutureMask c = false ∧
    (cointegrationContract preserveResiduals ct dxObs).futureCutoff c ≤ ct.futureCutoff k := by
  have hnotlt : ¬ (univ.filter fun j : Fin C => ct.channelMask j = true).card < 2 := by omega
  unfold cointegrationContract
  simp only [hnotlt, ↓reduceIte]
  cases hc : ct.channelMask c
  · cases preserveResiduals <;>
      simp [propagateContractLinearMix, hc]
  · have hact : (ct.channelMask c && ct.channelMask k) = true := by simp [hc, hk_act]
    cases preserveResiduals
    · exact ⟨propagateContractLinearMix_clears_kf ct (fun c k => ct.channelMask c && ct.channelMask k)
          (fun _ _ => true) hact hnonkf,
        propagateContractLinearMix_cutoff_le ct (fun c k => ct.channelMask c && ct.channelMask k)
          (fun _ _ => true) hact⟩
    · exact ⟨propagateContractLinearMix_clears_kf ct (fun c k => ct.channelMask c && ct.channelMask k)
          dxObs hact hnonkf,
        propagateContractLinearMix_cutoff_le ct (fun c k => ct.channelMask c && ct.channelMask k)
          dxObs hact⟩

/-- In `preserve_residuals = true` mode, any unobserved active source at `s ≤ t` forces
`obsMask c t = false` for all active channels `c` and all `t ≥ s` (cumulative OU spread mask). -/
theorem cointegrationContract_cumMiss_propagates {C L : ℕ}
    (ct : ChannelContract C L) (dxObs : Fin C → Fin L → Bool)
    (hcoupled : 2 ≤ (univ.filter fun c : Fin C => ct.channelMask c = true).card)
    {c k : Fin C} {s t : Fin L}
    (hc : ct.channelMask c = true) (hk : ct.channelMask k = true)
    (hst : s.val ≤ t.val) (hmiss : dxObs k s = false) :
    (cointegrationContract true ct dxObs).obsMask c t = false := by
  have hnotlt : ¬ (univ.filter fun j : Fin C => ct.channelMask j = true).card < 2 := by omega
  unfold cointegrationContract
  simp only [hnotlt, ↓reduceIte, cumMissObs, Bool.and_eq_false_iff, Bool.not_eq_false',
    decide_eq_true_eq]
  right
  refine ⟨s, hst, hc, ?_⟩
  simp only [propagateContractLinearMix, Bool.and_eq_false_iff, decide_eq_false_iff_not, not_forall]
  right
  exact ⟨k, by simp [hc, hk], by simp [hmiss]⟩

/-! ### 3. Causal view composition & invertibility laws -/

/-- `ceil(t / stride)` clamped to `[0, newLen]`, matching `SamplingAggregationView(mode="downsample")`. -/
def downsampleRescale (stride t newLen : ℕ) : ℕ :=
  min newLen ((t + stride - 1) / stride)

/-- Every raw index `j * stride` selected by `j < downsampleRescale stride origin newLen`
lies strictly before `origin` (zero future leakage). -/
theorem downsample_index_lt_cutoff {stride origin newLen j : ℕ}
    (hs : 0 < stride) (hj : j < downsampleRescale stride origin newLen) :
    j * stride < origin := by
  have hdiv : j < (origin + stride - 1) / stride := lt_of_lt_of_le hj (min_le_right _ _)
  have hmul : (j + 1) * stride ≤ origin + stride - 1 := by
    have hle : j + 1 ≤ (origin + stride - 1) / stride := hdiv
    exact le_trans (Nat.mul_le_mul_right stride hle) (Nat.div_mul_le_self _ _)
  have hexp : (j + 1) * stride = j * stride + stride := by ring
  omega

/-- Exact converse characterization: any output index `j < newLen` sampling a raw index `< origin`
stays below `downsampleRescale stride origin newLen`. -/
theorem downsample_index_lt_iff {stride origin newLen j : ℕ}
    (hs : 0 < stride) (hj_len : j < newLen) :
    j < downsampleRescale stride origin newLen ↔ j * stride < origin := by
  constructor
  · exact downsample_index_lt_cutoff hs
  · intro hlt
    unfold downsampleRescale
    refine lt_min hj_len ?_
    have hexp : (j + 1) * stride = j * stride + stride := by ring
    have hle : (j + 1) * stride ≤ origin + stride - 1 := by omega
    exact Nat.lt_of_succ_le ((Nat.le_div_iff_mul_le hs).mpr hle)

/-- Every raw index `j * window + r` (`r < window`) entering aggregation bucket
`j < origin / window` lies strictly before `origin`. -/
theorem agg_bucket_lt_cutoff {window origin j r : ℕ}
    (_hw : 0 < window) (hj : j < origin / window) (hr : r < window) :
    j * window + r < origin := by
  have hmul : (j + 1) * window ≤ origin :=
    le_trans (Nat.mul_le_mul_right window hj) (Nat.div_mul_le_self origin window)
  have hmul' : j * window + window ≤ origin := by
    calc j * window + window = (j + 1) * window := by ring
      _ ≤ origin := hmul
  omega

/-- Sample-rate metadata consistency under `_rescale_process_sample_rate`: downsampling by `s`
scales normalized digital frequency `f / f_s` by exact factor `s` at fixed physical frequency `f`
(pure algebraic rescaling; does not address aliasing or Nyquist folding). -/
theorem normalizedFreq_downsample_invariant (f fs : ℝ) (s : ℕ)
    (hfs : fs ≠ 0) (hs : (s : ℝ) ≠ 0) :
    f / (fs / (s : ℝ)) = (s : ℝ) * (f / fs) := by
  field_simp [hfs, hs]

/-- Causal `cummax` selecting the most recent valid sample index `≤ t` (mirroring
`PersistentSampleHoldView.forward`). -/
def lastValidIdx {L : ℕ} (sampleMask : Fin L → Bool) (t : Fin L) : Option (Fin L) :=
  let s : Finset (Fin L) := univ.filter fun u : Fin L => u.val ≤ t.val ∧ sampleMask u = true
  if h : s.Nonempty then some (s.max' h) else none

/-- Explicit integer sentinel `cummax` matching `torch.cummax(cand_idx, dim=-1)` with `-1` sentinel. -/
def cummaxCandIdx {L : ℕ} (sampleMask : Fin L → Bool) : (k : ℕ) → k < L → ℤ
  | 0, h0 => if sampleMask ⟨0, h0⟩ then 0 else -1
  | k + 1, hk =>
    max (cummaxCandIdx sampleMask k (Nat.lt_of_succ_lt hk))
      (if sampleMask ⟨k + 1, hk⟩ then (k + 1 : ℤ) else -1)

/-- `cummaxCandIdx` agrees identically with `lastValidIdx` (sentinel `-1` ↔ `none`). -/
theorem cummaxCandIdx_eq_lastValidIdx {L : ℕ} (sampleMask : Fin L → Bool) (t : Fin L) :
    cummaxCandIdx sampleMask t.val t.isLt =
      match lastValidIdx sampleMask t with
      | none => -1
      | some s => (s.val : ℤ) := by
  rcases t with ⟨k, hk⟩
  induction k with
  | zero =>
    unfold cummaxCandIdx lastValidIdx
    dsimp only
    cases hm : sampleMask ⟨0, hk⟩
    · have hempty : ¬ (univ.filter fun u : Fin L => u.val ≤ 0 ∧ sampleMask u = true).Nonempty := by
        rintro ⟨u, hu⟩
        simp only [mem_filter, mem_univ, true_and] at hu
        have : u = ⟨0, hk⟩ := Fin.ext (Nat.le_zero.mp hu.1)
        simp [this, hm] at hu
      rw [ite_eq_right (by simp), dite_eq_right hempty]
    · have hne : (univ.filter fun u : Fin L => u.val ≤ 0 ∧ sampleMask u = true).Nonempty :=
        ⟨⟨0, hk⟩, by simp [hm]⟩
      have hmax : (univ.filter fun u : Fin L => u.val ≤ 0 ∧ sampleMask u = true).max' hne = ⟨0, hk⟩ := by
        apply le_antisymm
        · refine Finset.max'_le _ _ _ fun u hu => ?_
          exact Fin.mk_le_mk.mpr (mem_filter.mp hu).2.1
        · exact Finset.le_max' _ _ (by simp [hm])
      rw [ite_eq_left rfl, dite_eq_left hne, hmax]
      norm_num
  | succ k ih =>
    unfold cummaxCandIdx
    rw [ih (Nat.lt_of_succ_lt hk)]
    set sPrev := univ.filter fun u : Fin L => u.val ≤ k ∧ sampleMask u = true
    set sCur := univ.filter fun u : Fin L => u.val ≤ k + 1 ∧ sampleMask u = true
    have hprev_def : lastValidIdx sampleMask ⟨k, Nat.lt_of_succ_lt hk⟩ =
        if h : sPrev.Nonempty then some (sPrev.max' h) else none := rfl
    have hcur_def : lastValidIdx sampleMask ⟨k + 1, hk⟩ =
        if h : sCur.Nonempty then some (sCur.max' h) else none := rfl
    rw [hprev_def, hcur_def]
    cases hm : sampleMask ⟨k + 1, hk⟩
    · have heq : sCur = sPrev := by
        ext u
        simp only [sCur, sPrev, mem_filter, mem_univ, true_and]
        constructor
        · rintro ⟨hu, hmu⟩
          refine ⟨?_, hmu⟩
          by_contra hgt
          have hEq : u = ⟨k + 1, hk⟩ := Fin.ext (show u.val = k + 1 by omega)
          simp [hEq, hm] at hmu
        · rintro ⟨hu, hmu⟩
          exact ⟨Nat.le_succ_of_le hu, hmu⟩
      rw [ite_eq_right (by simp)]
      by_cases hne : sPrev.Nonempty
      · have hneC : sCur.Nonempty := heq ▸ hne
        rw [dite_eq_left hne, dite_eq_left hneC]
        have hmx : sCur.max' hneC = sPrev.max' hne := by
          apply le_antisymm
          · exact Finset.max'_le _ _ _ fun u hu => Finset.le_max' _ _ (heq ▸ hu)
          · exact Finset.max'_le _ _ _ fun u hu => Finset.le_max' _ _ (heq.symm ▸ hu)
        rw [hmx]
        change max ((sPrev.max' hne).val : ℤ) (-1) = ((sPrev.max' hne).val : ℤ)
        exact max_eq_left (by omega)
      · have hneC : ¬ sCur.Nonempty := by rwa [heq]
        rw [dite_eq_right hne, dite_eq_right hneC]
        exact max_eq_left le_rfl
    · have hne : sCur.Nonempty := ⟨⟨k + 1, hk⟩, by simp [sCur, hm]⟩
      have hmax : sCur.max' hne = ⟨k + 1, hk⟩ := by
        apply le_antisymm
        · refine Finset.max'_le _ _ _ fun u hu => ?_
          exact Fin.mk_le_mk.mpr (mem_filter.mp hu).2.1
        · exact Finset.le_max' _ _ (by simp [sCur, hm])
      rw [ite_eq_left rfl, dite_eq_left hne, hmax]
      by_cases hneP : sPrev.Nonempty
      · rw [dite_eq_left hneP]
        have hle : (sPrev.max' hneP).val ≤ k := (mem_filter.mp (Finset.max'_mem sPrev hneP)).2.1
        change max ((sPrev.max' hneP).val : ℤ) ((k + 1 : ℕ) : ℤ) = ((k + 1 : ℕ) : ℤ)
        exact max_eq_right (by omega)
      · rw [dite_eq_right hneP]
        change max (-1 : ℤ) ((k + 1 : ℕ) : ℤ) = ((k + 1 : ℕ) : ℤ)
        exact max_eq_right (by omega)

/-- Output of `PersistentSampleHoldView.forward` at time `t`.
Note: modeled over exact `ℝ`; Python's optional `NaN` leading fill is outside `ℝ`. -/
def persistentSampleHold {L : ℕ} (sampleMask : Fin L → Bool) (x : Fin L → ℝ)
    (leadFill : ℝ) (t : Fin L) : ℝ :=
  match lastValidIdx sampleMask t with
  | none => leadFill
  | some s => x s

/-- Selected index satisfies `s ≤ t`, `sampleMask s = true`, and is maximal among valid causal indices. -/
theorem lastValidIdx_spec {L : ℕ} (sampleMask : Fin L → Bool) {t s : Fin L}
    (hs : lastValidIdx sampleMask t = some s) :
    s.val ≤ t.val ∧ sampleMask s = true ∧
      ∀ u : Fin L, s.val < u.val → u.val ≤ t.val → sampleMask u = false := by
  unfold lastValidIdx at hs
  dsimp only at hs
  by_cases hne : (univ.filter fun u : Fin L => u.val ≤ t.val ∧ sampleMask u = true).Nonempty
  · rw [dite_eq_left hne] at hs
    simp only [Option.some.injEq] at hs
    subst hs
    have hmem := Finset.max'_mem _ hne
    simp only [mem_filter, mem_univ, true_and] at hmem
    refine ⟨hmem.1, hmem.2, fun u hgt hle => ?_⟩
    cases hm : sampleMask u
    · rfl
    · exfalso
      have hule : u ≤ _ := Finset.le_max' (univ.filter fun u : Fin L => u.val ≤ t.val ∧ sampleMask u = true)
        u (mem_filter.mpr ⟨mem_univ u, hle, hm⟩)
      exact not_lt_of_ge hule hgt
  · rw [dite_eq_right hne] at hs
    cases hs

/-- Sampled positions (`sampleMask t = true`) are preserved verbatim by `PersistentSampleHoldView`
(note: observed positions that are *not* sampled are overwritten with the held sample in Python). -/
theorem persistentSampleHold_preserves_observed {L : ℕ} (sampleMask : Fin L → Bool)
    (x : Fin L → ℝ) (leadFill : ℝ) {t : Fin L} (ht : sampleMask t = true) :
    persistentSampleHold sampleMask x leadFill t = x t := by
  have hne : (univ.filter fun u : Fin L => u.val ≤ t.val ∧ sampleMask u = true).Nonempty :=
    ⟨t, by simp [ht]⟩
  have hmax : (univ.filter fun u : Fin L => u.val ≤ t.val ∧ sampleMask u = true).max' hne = t := by
    apply le_antisymm
    · refine Finset.max'_le _ _ _ fun u hu => ?_
      exact Fin.mk_le_mk.mpr (mem_filter.mp hu).2.1
    · exact Finset.le_max' _ _ (by simp [ht])
  have hlv : lastValidIdx sampleMask t = some t := by
    unfold lastValidIdx; dsimp only
    rw [dite_eq_left hne, hmax]
  rw [persistentSampleHold, hlv]

/-- Strict causality: perturbing `x` at any `u > t` leaves `PersistentSampleHoldView` at `t` unchanged. -/
theorem persistentSampleHold_causal {L : ℕ} (sampleMask : Fin L → Bool)
    {x₁ x₂ : Fin L → ℝ} (leadFill : ℝ) (t : Fin L)
    (hagree : ∀ u : Fin L, u.val ≤ t.val → x₁ u = x₂ u) :
    persistentSampleHold sampleMask x₁ leadFill t =
      persistentSampleHold sampleMask x₂ leadFill t := by
  unfold persistentSampleHold
  cases h : lastValidIdx sampleMask t with
  | none => rfl
  | some s => exact hagree s (lastValidIdx_spec sampleMask h).1

/-- Causal running min/max bounds over `{s ≤ t | obs s = true}` (mirroring
`DiscretizationView(mode="causal_minmax")`). -/
def causalMinmaxBounds {L : ℕ} (obs : Fin L → Bool) (x : Fin L → ℝ) (t : Fin L) :
    Option (ℝ × ℝ) :=
  let pref := univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs s = true
  if h : pref.Nonempty then some (pref.inf' h x, pref.sup' h x) else none

/-- Non-interference of `causal_minmax` bucket bounds with any perturbation at `s > t`. -/
theorem causalMinmaxBounds_noninterference {L : ℕ}
    {obs₁ obs₂ : Fin L → Bool} {x₁ x₂ : Fin L → ℝ} (t : Fin L)
    (hobs : ∀ s : Fin L, s.val ≤ t.val → obs₁ s = obs₂ s)
    (hx : ∀ s : Fin L, s.val ≤ t.val → x₁ s = x₂ s) :
    causalMinmaxBounds obs₁ x₁ t = causalMinmaxBounds obs₂ x₂ t := by
  have hfilt :
      (univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs₁ s = true) =
      (univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs₂ s = true) := by
    ext s
    simp only [mem_filter, mem_univ, true_and]
    constructor <;> rintro ⟨hle, ho⟩
    · exact ⟨hle, (hobs s hle).symm.trans ho⟩
    · exact ⟨hle, (hobs s hle).trans ho⟩
  unfold causalMinmaxBounds
  by_cases h1 : (univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs₁ s = true).Nonempty
  · have h2 : (univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs₂ s = true).Nonempty := hfilt ▸ h1
    rw [dite_eq_left h1, dite_eq_left h2]
    congr 1
    refine Prod.ext ?_ ?_
    · rw [Finset.inf'_congr h2 hfilt.symm (fun s hs => (hx s (mem_filter.mp hs).2.1).symm)]
    · rw [Finset.sup'_congr h2 hfilt.symm (fun s hs => (hx s (mem_filter.mp hs).2.1).symm)]
  · have h2 : ¬ (univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs₂ s = true).Nonempty := by
      rwa [← hfilt]
    rw [dite_eq_right h1, dite_eq_right h2]

/-- Dyadic checkpoint `t_k = 2 ^ Nat.log 2 t` for `t ≥ 8`, matching the doubling loop
`t_k = 8; while t_k < seq_len: t_next = min(seq_len, 2 * t_k)` in `DiscretizationView`. -/
def dyadicCheckpoint (t : ℕ) : ℕ :=
  if t < 8 then 0 else 2 ^ Nat.log 2 t

theorem dyadicCheckpoint_bounds {t : ℕ} (ht : 8 ≤ t) :
    8 ≤ dyadicCheckpoint t ∧ dyadicCheckpoint t ≤ t ∧ t < 2 * dyadicCheckpoint t := by
  have hnot : ¬ t < 8 := by omega
  simp only [dyadicCheckpoint, hnot, ↓reduceIte]
  have hlog : 3 ≤ Nat.log 2 t := by
    have : 2 ^ 3 ≤ t := by norm_num; exact ht
    exact Nat.le_log_of_pow_le (by omega) this
  refine ⟨?_, Nat.pow_log_le_self 2 (by omega), ?_⟩
  · have h8 : 2 ^ 3 ≤ 2 ^ Nat.log 2 t := Nat.pow_le_pow_right (by omega) hlog
    norm_num at h8
    exact h8
  · have hlt : t < 2 ^ (Nat.log 2 t + 1) := Nat.lt_pow_succ_log_self (by omega) t
    have hmul : 2 ^ (Nat.log 2 t + 1) = 2 * 2 ^ Nat.log 2 t := by
      rw [pow_succ]; ring
    omega

/-- Prefix indices feeding the dyadic `causal_quantile` estimator at time `t`.
For `t ≥ 8`, uses `[0, dyadicCheckpoint t)`; for `t < 8`, falls back to `causal_minmax` on `[0, t]`. -/
def causalQuantilePrefix {L : ℕ} (obs : Fin L → Bool) (t : Fin L) : Finset (Fin L) :=
  if t.val < 8 then
    univ.filter fun s : Fin L => s.val ≤ t.val ∧ obs s = true
  else
    univ.filter fun s : Fin L => s.val < dyadicCheckpoint t.val ∧ obs s = true

/-- Every index contributing to `causalQuantile` bucket statistics at `t` lies in `[0, t]`
(and strictly `< t` whenever `t ≥ 8`; see `causalQuantilePrefix_lt_of_ge_eight`).
Note: in Python, `DiscretizationView` falls back to `causal_minmax` when `n_valid < 8`, which
can include the current index `t` even when `t ≥ 8`. -/
theorem causalQuantilePrefix_le {L : ℕ} (obs : Fin L → Bool) {t s : Fin L}
    (hs : s ∈ causalQuantilePrefix obs t) : s.val ≤ t.val := by
  unfold causalQuantilePrefix at hs
  split_ifs at hs with h8
  · exact (mem_filter.mp hs).2.1
  · have hle := (dyadicCheckpoint_bounds (by omega : 8 ≤ t.val)).2.1
    exact le_trans (le_of_lt (mem_filter.mp hs).2.1) hle

/-- Strict-past guarantee for the dyadic branch (`t ≥ 8` and `n_valid ≥ 8` in Python):
every index in `causalQuantilePrefix obs t` satisfies `s < t`. -/
theorem causalQuantilePrefix_lt_of_ge_eight {L : ℕ} (obs : Fin L → Bool) {t s : Fin L}
    (h8 : 8 ≤ t.val) (hs : s ∈ causalQuantilePrefix obs t) : s.val < t.val := by
  have hnot : ¬ t.val < 8 := by omega
  unfold causalQuantilePrefix at hs
  simp only [hnot, ↓reduceIte, mem_filter, mem_univ, true_and] at hs
  exact lt_of_lt_of_le hs.1 (dyadicCheckpoint_bounds h8).2.1

/-- Prefix-set, sample-multiset, and fallback-bound non-interference for
`DiscretizationView(mode="causal_quantile")`: for any `t`, perturbing `(obs, x)` at any index
`s > t` leaves the dyadic prefix sample multiset (and hence any deterministic function of its
sorted order statistics / quantile interpolation / bin edges) and `causal_minmax` fallback
bounds strictly identical. Does not directly formalize quantile interpolation or the `n_valid < 8`
fallback branch. -/
theorem causalQuantile_noninterference {L : ℕ}
    {obs₁ obs₂ : Fin L → Bool} {x₁ x₂ : Fin L → ℝ} (t : Fin L)
    (hobs : ∀ s : Fin L, s.val ≤ t.val → obs₁ s = obs₂ s)
    (hx : ∀ s : Fin L, s.val ≤ t.val → x₁ s = x₂ s) :
    causalQuantilePrefix obs₁ t = causalQuantilePrefix obs₂ t ∧
      (causalQuantilePrefix obs₁ t).val.map x₁ = (causalQuantilePrefix obs₂ t).val.map x₂ ∧
      causalMinmaxBounds obs₁ x₁ t = causalMinmaxBounds obs₂ x₂ t := by
  have hpref : causalQuantilePrefix obs₁ t = causalQuantilePrefix obs₂ t := by
    ext s
    unfold causalQuantilePrefix
    split_ifs with h8
    · simp only [mem_filter, mem_univ, true_and]
      constructor <;> rintro ⟨hle, ho⟩
      · exact ⟨hle, (hobs s hle).symm.trans ho⟩
      · exact ⟨hle, (hobs s hle).trans ho⟩
    · simp only [mem_filter, mem_univ, true_and]
      have hcp := (dyadicCheckpoint_bounds (by omega : 8 ≤ t.val)).2.1
      constructor <;> rintro ⟨hlt, ho⟩
      · exact ⟨hlt, (hobs s (le_trans (le_of_lt hlt) hcp)).symm.trans ho⟩
      · exact ⟨hlt, (hobs s (le_trans (le_of_lt hlt) hcp)).trans ho⟩
  have hmap :
      (causalQuantilePrefix obs₁ t).val.map x₁ =
      (causalQuantilePrefix obs₂ t).val.map x₂ := by
    rw [hpref]
    refine Multiset.map_congr rfl fun s hs => ?_
    exact hx s (causalQuantilePrefix_le obs₂ hs)
  exact ⟨hpref, hmap, causalMinmaxBounds_noninterference t hobs hx⟩

/-- Forward scaling of `GroupedForecastBatch` (`asinh((x - loc) / scale)` or `(x - loc) / scale`).
Note: exact `ℝ` model for transformed rows (`transformed_mask = True`) and `scale > 0`.
Python additionally skips untransformed rows, runs in `float64`, saturates to the output dtype
range after affine restoration (preserving `NaN`), and casts back to `out_dtype`. -/
noncomputable def groupedForward (useArcsinh : Bool) (loc scale x : ℝ) : ℝ :=
  let z := (x - loc) / scale
  if useArcsinh then Real.arsinh z else z

/-- Exact inverse transform mirroring `GroupedForecastBatch.inverse_transform` (unclamped `ℝ`,
transformed rows only, `scale > 0`). -/
noncomputable def groupedInverse (useArcsinh : Bool) (loc scale y : ℝ) : ℝ :=
  (if useArcsinh then Real.sinh y else y) * scale + loc

/-- Clamped inverse transform mirroring `sinh(clamp(y, -sinhClamp, sinhClamp)) * scale + loc`
(excludes Python's post-affine dtype saturation, `transformed_mask = False` bypass, and
`float64`/output-dtype rounding). -/
noncomputable def groupedInverseClamped (useArcsinh : Bool) (sinhClamp loc scale y : ℝ) : ℝ :=
  let y' := if useArcsinh then max (-sinhClamp) (min sinhClamp y) else y
  groupedInverse useArcsinh loc scale y'

/-- Exact round-trip invertibility: `inverse_transform(transform(x)) = x` for all `scale > 0`. -/
theorem groupedInverse_groupedForward (useArcsinh : Bool) (loc scale x : ℝ)
    (hscale : 0 < scale) :
    groupedInverse useArcsinh loc scale (groupedForward useArcsinh loc scale x) = x := by
  have hne : scale ≠ 0 := ne_of_gt hscale
  cases useArcsinh
  · simp [groupedInverse, groupedForward]
    field_simp [hne]
    ring
  · simp [groupedInverse, groupedForward, Real.sinh_arsinh]
    field_simp [hne]
    ring

/-- Converse round-trip invertibility: `transform(inverse_transform(y)) = y` for all `scale > 0`. -/
theorem groupedForward_groupedInverse (useArcsinh : Bool) (loc scale y : ℝ)
    (hscale : 0 < scale) :
    groupedForward useArcsinh loc scale (groupedInverse useArcsinh loc scale y) = y := by
  have hne : scale ≠ 0 := ne_of_gt hscale
  cases useArcsinh
  · simp [groupedInverse, groupedForward]
    field_simp [hne]
  · simp [groupedInverse, groupedForward]
    have hsimp : Real.sinh y * scale / scale = Real.sinh y := by
      field_simp [hne]
    rw [hsimp, Real.arsinh_sinh]

/-- Clamped inverse matches exact round-trip over `ℝ` when `scale > 0` and (if `useArcsinh = true`)
`|groupedForward ... x| ≤ sinhClamp` (excludes Python's post-affine dtype saturation, float
rounding, and `transformed_mask = False` bypass). -/
theorem groupedInverseClamped_groupedForward (useArcsinh : Bool) (sinhClamp loc scale x : ℝ)
    (hscale : 0 < scale)
    (hbound : useArcsinh = true → |groupedForward useArcsinh loc scale x| ≤ sinhClamp) :
    groupedInverseClamped useArcsinh sinhClamp loc scale (groupedForward useArcsinh loc scale x) = x := by
  unfold groupedInverseClamped
  cases h : useArcsinh
  · exact groupedInverse_groupedForward false loc scale x hscale
  · subst h
    have ⟨hlo, hhi⟩ := abs_le.mp (hbound rfl)
    simp only [↓reduceIte]
    rw [min_eq_right hhi, max_eq_right hlo]
    exact groupedInverse_groupedForward true loc scale x hscale

/-- Unit impulse `δ_{t₀}` on `Fin L`. -/
def unitImpulse {L : ℕ} (t₀ : Fin L) (t : Fin L) : ℝ :=
  if t = t₀ then 1 else 0

/-- Reverse an odd-length kernel `h : Fin (2*k + 1) → ℝ` along the time axis
(mirroring `torch.flip(self.kernels, dims=(-1,))` in `KernelConvView.forward`). -/
def flipKernel {k : ℕ} (h : Fin (2 * k + 1) → ℝ) : Fin (2 * k + 1) → ℝ :=
  fun j => h ⟨2 * k - j.val, by omega⟩

/-- 1D cross-correlation with `padding = k`, `stride = 1`, `dilation = 1`
(mirroring `F.conv1d(signal, weight, padding=k)`). -/
def crossCorr1d {L k : ℕ} (sig : Fin L → ℝ) (w : Fin (2 * k + 1) → ℝ) (t : Fin L) : ℝ :=
  ∑ j : Fin (2 * k + 1),
    if h : k ≤ t.val + j.val ∧ t.val + j.val - k < L then
      sig ⟨t.val + j.val - k, h.2⟩ * w j
    else 0

/-- Exact unflipped cross-correlation on a unit impulse `δ_{t₀}` at offset `Δ ∈ [-k, k]`:
reverses orientation to `h[k - Δ]`. -/
theorem crossCorr1d_unflipped_impulse {L k : ℕ} (t₀ : ℕ) (h : Fin (2 * k + 1) → ℝ) (Δ : ℤ)
    (hlo₀ : k ≤ t₀) (hhi₀ : t₀ + k < L) (hΔlo : -(k : ℤ) ≤ Δ) (hΔhi : Δ ≤ (k : ℤ)) :
    crossCorr1d (unitImpulse (⟨t₀, by omega⟩ : Fin L)) h
      ⟨((t₀ : ℤ) + Δ).toNat, by
        have ht : ((t₀ : ℤ) + Δ).toNat < L := by omega
        exact ht⟩ =
      h ⟨((k : ℤ) - Δ).toNat, by omega⟩ := by
  set tNat : ℕ := ((t₀ : ℤ) + Δ).toNat
  set jNat : ℕ := ((k : ℤ) - Δ).toNat
  unfold crossCorr1d
  have hj_lt : jNat < 2 * k + 1 := by omega
  let j₀ : Fin (2 * k + 1) := ⟨jNat, hj_lt⟩
  rw [Finset.sum_eq_single j₀]
  · have hcond : k ≤ tNat + j₀.val ∧ tNat + j₀.val - k < L := by
      change k ≤ tNat + jNat ∧ tNat + jNat - k < L
      omega
    rw [dite_eq_left hcond]
    have hidx : (⟨tNat + j₀.val - k, hcond.2⟩ : Fin L) = ⟨t₀, by omega⟩ := by
      apply Fin.ext
      change tNat + jNat - k = t₀
      omega
    rw [hidx]
    simp only [unitImpulse, ↓reduceIte, one_mul]
    rfl
  · intro j _ hne
    split_ifs with hcond
    · have hneq : (⟨tNat + j.val - k, hcond.2⟩ : Fin L) ≠ ⟨t₀, by omega⟩ := by
        intro heq
        have hv : tNat + j.val - k = t₀ := congrArg Fin.val heq
        apply hne
        apply Fin.ext
        change j.val = jNat
        omega
      have hu : unitImpulse (⟨t₀, by omega⟩ : Fin L) ⟨tNat + j.val - k, hcond.2⟩ = 0 := by
        unfold unitImpulse
        exact ite_eq_right hneq
      change unitImpulse (⟨t₀, by omega⟩ : Fin L) ⟨tNat + j.val - k, hcond.2⟩ * h j = 0
      rw [hu, zero_mul]
    · rfl
  · intro habs; exact absurd (mem_univ j₀) habs

/-- **H2 Certificate:** Flipping an odd-length kernel `h : Fin (2*k + 1) → ℝ` prior to
`F.conv1d(..., padding=k)` yields exact forward-time convolution: at `t = t₀ + Δ` (`-k ≤ Δ ≤ k`),
the output equals `h[k + Δ]` (so pre-anchor waves at `Δ < 0` render before `t₀` and post-anchor
waves at `Δ > 0` render after `t₀`).
Scope: odd kernel width `2k + 1`, centered `padding = k`, `stride = 1`, `dilation = 1`, single
channel, no bias, and interior impulse (`k ≤ t₀`, `t₀ + k < L`). Python also supports other widths
and padding modes. -/
theorem kernelConv_flipped_impulse {L k : ℕ} (t₀ : ℕ) (h : Fin (2 * k + 1) → ℝ) (Δ : ℤ)
    (hlo₀ : k ≤ t₀) (hhi₀ : t₀ + k < L) (hΔlo : -(k : ℤ) ≤ Δ) (hΔhi : Δ ≤ (k : ℤ)) :
    crossCorr1d (unitImpulse (⟨t₀, by omega⟩ : Fin L)) (flipKernel h)
      ⟨((t₀ : ℤ) + Δ).toNat, by
        have ht : ((t₀ : ℤ) + Δ).toNat < L := by omega
        exact ht⟩ =
      h ⟨((k : ℤ) + Δ).toNat, by omega⟩ := by
  rw [crossCorr1d_unflipped_impulse t₀ (flipKernel h) Δ hlo₀ hhi₀ hΔlo hΔhi]
  unfold flipKernel
  congr 1
  apply Fin.ext
  change 2 * k - ((k : ℤ) - Δ).toNat = ((k : ℤ) + Δ).toNat
  omega

/-- Concrete ECG orientation corollary (`k = 25`, `L = 100`, `t₀ = 50`):
a P-wave at offset `-20` (`h[k - 20] = h[5]`) renders at `t₀ - 20 = 30` and a T-wave at offset
`+25` (`h[k + 25] = h[50]`) renders at `t₀ + 25 = 75` under `flipKernel`. -/
theorem kernelConv_ecg_p_t_orientation (h : Fin (2 * 25 + 1) → ℝ) :
    crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) (flipKernel h) ⟨30, by omega⟩ =
      h ⟨5, by omega⟩ ∧
    crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) (flipKernel h) ⟨75, by omega⟩ =
      h ⟨50, by omega⟩ := by
  constructor
  · have hP := kernelConv_flipped_impulse (L := 100) (k := 25) 50 h (-20)
      (by omega) (by omega) (by omega) (by omega)
    simpa using hP
  · have hT := kernelConv_flipped_impulse (L := 100) (k := 25) 50 h 25
      (by omega) (by omega) (by omega) (by omega)
    simpa using hT

/-- Explicit H2 counterexample showing unflipped `F.conv1d` reverses `h[k + Δ]` to `h[k - Δ]`:
for `k = 25, L = 100, t₀ = 50, Δ = -20` and a kernel with P-wave `h[5] = 1`, T-wave `h[45] = 2`,
unflipped cross-correlation renders `h[45] = 2 ≠ 1 = h[5]` at `t₀ - 20 = 30`. -/
theorem kernelConv_unflipped_reversal_counterexample :
    let h : Fin (2 * 25 + 1) → ℝ := fun j => if j.val = 5 then 1 else if j.val = 45 then 2 else 0
    crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) h ⟨30, by omega⟩ = 2 ∧
    crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) (flipKernel h) ⟨30, by omega⟩ = 1 ∧
    crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) h ⟨30, by omega⟩ ≠
      h ⟨5, by omega⟩ := by
  intro h
  have hraw := crossCorr1d_unflipped_impulse (L := 100) (k := 25) 50 h (-20)
    (by omega) (by omega) (by omega) (by omega)
  have hflip := kernelConv_flipped_impulse (L := 100) (k := 25) 50 h (-20)
    (by omega) (by omega) (by omega) (by omega)
  change crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) h ⟨30, by omega⟩ = h ⟨45, by omega⟩ at hraw
  change crossCorr1d (unitImpulse (⟨50, by omega⟩ : Fin 100)) (flipKernel h) ⟨30, by omega⟩ = h ⟨5, by omega⟩ at hflip
  have h45 : h ⟨45, by omega⟩ = 2 := by simp [h]
  have h5 : h ⟨5, by omega⟩ = 1 := by simp [h]
  rw [hraw, hflip, h45, h5]
  norm_num

/-! ### 4. `ObservationLinkView` inverse Box–Cox (`aiono/views/v2_views.py::ObservationLinkView`) -/

/-- Forward Box–Cox transform `(x^λ - 1) / λ` on `x > 0`, `λ > 0`. -/
noncomputable def boxCoxFwd (lam x : ℝ) : ℝ :=
  (x ^ lam - 1) / lam

/-- Unclamped inverse Box–Cox transform `exp(log(1 + λ y) / λ)` matching
`ObservationLinkView.forward` (`torch.exp(torch.log1p(lam * cur) / lam)`). -/
noncomputable def boxCoxInv (lam y : ℝ) : ℝ :=
  Real.exp (Real.log (1 + lam * y) / lam)

/-- Clamped inverse Box–Cox transform for the `λ ≥ 1e-4` logarithmic branch of
`ObservationLinkView.forward`: clamps `λ * y` below at `-1 + eps` and the
exponent to `[-maxLog, maxLog]`. (For `λ < 1e-4`, Python switches to
`exp(clamp(y, -maxLog, maxLog))`, formalized in `boxCoxInvRuntime`.) -/
noncomputable def boxCoxInvClamped (lam eps maxLog y : ℝ) : ℝ :=
  Real.exp (max (-maxLog) (min maxLog (Real.log (1 + max (-1 + eps) (lam * y)) / lam)))

/-- Full piecewise clamped inverse Box–Cox transform matching
`ObservationLinkView.forward` across both `λ < 1e-4` and `λ ≥ 1e-4`. -/
noncomputable def boxCoxInvRuntime (lam eps maxLog y : ℝ) : ℝ :=
  if lam < (1e-4 : ℝ) then
    Real.exp (max (-maxLog) (min maxLog y))
  else
    boxCoxInvClamped lam eps maxLog y

/-- Inverse Box–Cox is strictly positive everywhere on `ℝ`. -/
theorem boxCoxInv_pos (lam y : ℝ) : 0 < boxCoxInv lam y :=
  Real.exp_pos _

/-- Inverse Box–Cox is strictly increasing on the unclamped domain `{y | -1 / λ < y}` for `λ > 0`. -/
theorem boxCoxInv_strictMonoOn {lam : ℝ} (hlam : 0 < lam) :
    StrictMonoOn (boxCoxInv lam) {y : ℝ | -1 / lam < y} := by
  intro y₁ hy₁ y₂ hy₂ hlt
  have hpos1 : 0 < 1 + lam * y₁ := by
    have hmul : -1 < lam * y₁ := by
      have := (div_lt_iff₀ hlam).mp hy₁
      linarith
    linarith
  have harg_lt : 1 + lam * y₁ < 1 + lam * y₂ := by nlinarith
  have hlog_lt : Real.log (1 + lam * y₁) < Real.log (1 + lam * y₂) :=
    Real.log_lt_log hpos1 harg_lt
  exact Real.exp_lt_exp.mpr (div_lt_div_of_pos_right hlog_lt hlam)

/-- Exact left inverse on `x > 0`, `λ > 0`: `boxCoxInv λ (boxCoxFwd λ x) = x`. -/
theorem boxCoxInv_boxCoxFwd {lam x : ℝ} (hlam : 0 < lam) (hx : 0 < x) :
    boxCoxInv lam (boxCoxFwd lam x) = x := by
  unfold boxCoxInv boxCoxFwd
  have hne : lam ≠ 0 := ne_of_gt hlam
  have harg : 1 + lam * ((x ^ lam - 1) / lam) = x ^ lam := by
    field_simp [hne]
    ring
  rw [harg, Real.rpow_def_of_pos hx, Real.log_exp]
  have hdiv : Real.log x * lam / lam = Real.log x := by field_simp [hne]
  rw [hdiv, Real.exp_log hx]

/-- Exact right inverse on `-1 / λ < y`, `λ > 0`: `boxCoxFwd λ (boxCoxInv λ y) = y`. -/
theorem boxCoxFwd_boxCoxInv {lam y : ℝ} (hlam : 0 < lam) (hy : -1 / lam < y) :
    boxCoxFwd lam (boxCoxInv lam y) = y := by
  unfold boxCoxFwd boxCoxInv
  have hne : lam ≠ 0 := ne_of_gt hlam
  have hpos : 0 < 1 + lam * y := by
    have hmul : -1 < lam * y := by
      have := (div_lt_iff₀ hlam).mp hy
      linarith
    linarith
  rw [Real.rpow_def_of_pos (Real.exp_pos _), Real.log_exp]
  have hmul : Real.log (1 + lam * y) / lam * lam = Real.log (1 + lam * y) := by
    field_simp [hne]
  rw [hmul, Real.exp_log hpos]
  field_simp [hne]
  ring

/-- Limit continuity as `λ → 0⁺`: `boxCoxInv λ y → exp(y)` for every `y : ℝ`
(justifying the `lam < 1e-4` switch to `exp(y)` in `ObservationLinkView.forward`). -/
theorem boxCoxInv_tendsto_exp (y : ℝ) :
    Filter.Tendsto (fun lam : ℝ => boxCoxInv lam y)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (Real.exp y)) := by
  have hderiv : HasDerivAt (fun lam : ℝ => Real.log (1 + lam * y)) y 0 := by
    have hlin : HasDerivAt (fun lam : ℝ => 1 + lam * y) y 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const y).const_add (1 : ℝ)
    have hlog := HasDerivAt.log hlin (by norm_num : (1 + (0 : ℝ) * y) ≠ 0)
    simpa using hlog
  have hslope : Filter.Tendsto (fun lam : ℝ => Real.log (1 + lam * y) / lam)
      (nhdsWithin 0 {0}ᶜ) (nhds y) := by
    have hs := hderiv.tendsto_slope_zero
    refine hs.congr fun lam => ?_
    simp [smul_eq_mul, div_eq_inv_mul]
  have hsub : nhdsWithin (0 : ℝ) (Set.Ioi 0) ≤ nhdsWithin (0 : ℝ) {0}ᶜ :=
    nhdsWithin_mono 0 fun _ hx => ne_of_gt hx
  exact (Real.continuous_exp.tendsto y).comp (hslope.mono_left hsub)

/-- Under the input/exponent clamps used in `ObservationLinkView.forward` (`λ ≥ 1e-4` branch),
`boxCoxInvClamped λ eps maxLog` is globally non-decreasing on all of `ℝ` for any `λ > 0`,
`eps > 0` (the exponent clamp `[-maxLog, maxLog]` is separate from the `λ → 0⁺` limit). -/
theorem boxCoxInvClamped_monotone {lam eps maxLog : ℝ} (hlam : 0 < lam) (heps : 0 < eps) :
    Monotone (boxCoxInvClamped lam eps maxLog) := by
  intro y₁ y₂ hle
  unfold boxCoxInvClamped
  have harg_pos : 0 < 1 + max (-1 + eps) (lam * y₁) := by
    have h1 : -1 + eps ≤ max (-1 + eps) (lam * y₁) := le_max_left _ _
    linarith
  have harg_le : 1 + max (-1 + eps) (lam * y₁) ≤ 1 + max (-1 + eps) (lam * y₂) := by
    have : lam * y₁ ≤ lam * y₂ := mul_le_mul_of_nonneg_left hle (le_of_lt hlam)
    linarith [max_le_max_left (-1 + eps) this]
  have hlog_le :
      Real.log (1 + max (-1 + eps) (lam * y₁)) ≤ Real.log (1 + max (-1 + eps) (lam * y₂)) :=
    Real.log_le_log harg_pos harg_le
  have hdiv_le :
      Real.log (1 + max (-1 + eps) (lam * y₁)) / lam ≤
        Real.log (1 + max (-1 + eps) (lam * y₂)) / lam :=
    div_le_div_of_nonneg_right hlog_le (le_of_lt hlam)
  exact Real.exp_le_exp.mpr (max_le_max_left (-maxLog) (min_le_min_left maxLog hdiv_le))

/-- Global monotonicity of the full piecewise runtime inverse Box–Cox transform
(`λ < 1e-4` exponential branch and `λ ≥ 1e-4` clamped logarithmic branch). -/
theorem boxCoxInvRuntime_monotone {lam eps maxLog : ℝ} (_hlam : 0 ≤ lam) (heps : 0 < eps) :
    Monotone (boxCoxInvRuntime lam eps maxLog) := by
  unfold boxCoxInvRuntime
  split_ifs with hsmall
  · intro y₁ y₂ hle
    exact Real.exp_le_exp.mpr (max_le_max_left (-maxLog) (min_le_min_left maxLog hle))
  · have hpos : 0 < lam := by linarith
    exact boxCoxInvClamped_monotone hpos heps

end Aiono.Causal
