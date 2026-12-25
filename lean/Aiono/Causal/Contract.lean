module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Logic.Equiv.Defs
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Causal firewall proofs mirroring `aiono/core/types.py::ChannelContract`, `ModelInput`,
`aiono/core/grouped_adapter.py::GroupedForecastBatch`, and
`aiono/views/artifacts.py::TargetEncodeCategoricalView(mode="causal_expanding")`.

All theorems are stated per batch row (width `C`, length `L`) because every contract check,
masking rule, permutation, window gather, and target-encoding statistic operates independently
across batch rows. -/

open Finset

@[expose] public section

namespace Aiono.Causal

/-- Exact three active channel roles matching `ChannelContract` and `GroupedForecastBatch`. -/
inductive ChannelRole where
  | target
  | pastOnly
  | knownFuture
  deriving DecidableEq, Repr

/-- Per-row mirror of `aiono/core/types.py::ChannelContract` with all subset,
disjointness, and bounds invariants carried as proof fields. -/
@[ext]
structure ChannelContract (C L : ℕ) where
  channelMask : Fin C → Bool
  targetMask : Fin C → Bool
  knownFutureMask : Fin C → Bool
  isBinary : Fin C → Bool
  isCategorical : Fin C → Bool
  obsMask : Fin C → Fin L → Bool
  origin : ℕ
  futureCutoff : Fin C → ℕ
  target_sub : ∀ c, targetMask c = true → channelMask c = true
  known_sub : ∀ c, knownFutureMask c = true → channelMask c = true
  target_known_disjoint : ∀ c, ¬ (targetMask c = true ∧ knownFutureMask c = true)
  cat_sub : ∀ c, isCategorical c = true → channelMask c = true
  cat_bin_disjoint : ∀ c, ¬ (isCategorical c = true ∧ isBinary c = true)
  cat_tgt_disjoint : ∀ c, ¬ (isCategorical c = true ∧ targetMask c = true)
  origin_le : origin ≤ L
  cutoff_le : ∀ c, futureCutoff c ≤ L

namespace ChannelContract

variable {C L : ℕ}

/-- Partition of active channels into the three disjoint roles `target`, `pastOnly`, `knownFuture`. -/
def channelRole (ct : ChannelContract C L) (c : Fin C) : Option ChannelRole :=
  if ct.channelMask c then
    if ct.targetMask c then some .target
    else if ct.knownFutureMask c then some .knownFuture
    else some .pastOnly
  else none

/-- Mirror of `GroupedForecastBatch`'s 3-way row role flags (`target_mask`,
`future_covariate_mask`, `past_covariate_mask`). -/
def isTargetRole (ct : ChannelContract C L) (c : Fin C) : Bool :=
  ct.channelMask c && ct.targetMask c

def isKnownFutureRole (ct : ChannelContract C L) (c : Fin C) : Bool :=
  ct.channelMask c && ct.knownFutureMask c && !ct.targetMask c

def isPastOnlyRole (ct : ChannelContract C L) (c : Fin C) : Bool :=
  ct.channelMask c && !ct.targetMask c && !ct.knownFutureMask c

/-- Every active channel belongs to exactly one of the three roles. -/
theorem active_role_partition (ct : ChannelContract C L) (c : Fin C)
    (hact : ct.channelMask c = true) :
    (ct.isTargetRole c = true ∧ ct.isKnownFutureRole c = false ∧ ct.isPastOnlyRole c = false) ∨
    (ct.isTargetRole c = false ∧ ct.isKnownFutureRole c = true ∧ ct.isPastOnlyRole c = false) ∨
    (ct.isTargetRole c = false ∧ ct.isKnownFutureRole c = false ∧ ct.isPastOnlyRole c = true) := by
  have hdisj := ct.target_known_disjoint c
  cases ht : ct.targetMask c <;> cases hk : ct.knownFutureMask c
  · right; right; simp [isTargetRole, isKnownFutureRole, isPastOnlyRole, hact, ht, hk]
  · right; left; simp [isTargetRole, isKnownFutureRole, isPastOnlyRole, hact, ht, hk]
  · left; simp [isTargetRole, isKnownFutureRole, isPastOnlyRole, hact, ht, hk]
  · exfalso; exact hdisj ⟨ht, hk⟩

theorem channelRole_isSome_eq_channelMask (ct : ChannelContract C L) (c : Fin C) :
    (ct.channelRole c).isSome = ct.channelMask c := by
  unfold channelRole
  cases h : ct.channelMask c
  · simp
  · simp only [↓reduceIte]
    split_ifs <;> rfl

/-- Effective availability cutoff: `futureCutoff c` for `known_future`, else `min origin (futureCutoff c)`. -/
def effCutoff (ct : ChannelContract C L) (c : Fin C) : ℕ :=
  if ct.knownFutureMask c then ct.futureCutoff c else min ct.origin (ct.futureCutoff c)

theorem effCutoff_le_cutoff (ct : ChannelContract C L) (c : Fin C) :
    ct.effCutoff c ≤ ct.futureCutoff c := by
  unfold effCutoff
  split_ifs
  · exact le_rfl
  · exact min_le_right _ _

theorem effCutoff_le_origin_of_not_knownFuture (ct : ChannelContract C L) (c : Fin C)
    (h : ct.knownFutureMask c = false) :
    ct.effCutoff c ≤ ct.origin := by
  simp [effCutoff, h]

theorem effCutoff_le_origin_of_target (ct : ChannelContract C L) (c : Fin C)
    (ht : ct.targetMask c = true) :
    ct.effCutoff c ≤ ct.origin := by
  have hkf : ct.knownFutureMask c = false := by
    cases hk : ct.knownFutureMask c
    · rfl
    · exfalso; exact ct.target_known_disjoint c ⟨ht, hk⟩
  exact ct.effCutoff_le_origin_of_not_knownFuture c hkf

/-- Contract-level structural availability mask (before finiteness check on `x_raw`). -/
def avail (ct : ChannelContract C L) (c : Fin C) (t : Fin L) : Bool :=
  ct.channelMask c && ct.obsMask c t && decide (t.val < ct.effCutoff c)

/-- Full model-visible availability mask matching `ModelInput.from_observation`, where
`Option.none` models missing/`NaN`/`inf` floating-point values. -/
def finiteAvail (ct : ChannelContract C L) (xRaw : Fin C → Fin L → Option ℝ)
    (c : Fin C) (t : Fin L) : Bool :=
  ct.avail c t && (xRaw c t).isSome

/-- Masked signal tensor: exposes `xRaw c t` strictly where `finiteAvail = true`, else `fill`.
(`fill = none` models `unavailable_fill="nan"`; `fill = some 0` models `unavailable_fill="zero"`.) -/
def maskSignal (fill : Option ℝ) (ct : ChannelContract C L)
    (xRaw : Fin C → Fin L → Option ℝ) (c : Fin C) (t : Fin L) : Option ℝ :=
  if ct.finiteAvail xRaw c t then xRaw c t else fill

/-- Sanitized contract stored on `ModelInput`: replaces `obsMask` with `finiteAvail`. -/
def sanitizeContract (ct : ChannelContract C L) (xRaw : Fin C → Fin L → Option ℝ) :
    ChannelContract C L :=
  { ct with obsMask := ct.finiteAvail xRaw }

theorem avail_false_of_inactive (ct : ChannelContract C L) {c : Fin C} {t : Fin L}
    (h : ct.channelMask c = false) : ct.avail c t = false := by
  simp [avail, h]

theorem avail_false_of_unobs (ct : ChannelContract C L) {c : Fin C} {t : Fin L}
    (h : ct.obsMask c t = false) : ct.avail c t = false := by
  simp [avail, h]

theorem avail_false_of_future_target (ct : ChannelContract C L) {c : Fin C} {t : Fin L}
    (ht : ct.targetMask c = true) (hfut : ct.origin ≤ t.val) : ct.avail c t = false := by
  have hle : ct.effCutoff c ≤ ct.origin := ct.effCutoff_le_origin_of_target c ht
  have hnotlt : ¬ (t.val < ct.effCutoff c) := by omega
  simp [avail, hnotlt]

theorem avail_false_of_future_pastOnly (ct : ChannelContract C L) {c : Fin C} {t : Fin L}
    (hkf : ct.knownFutureMask c = false) (hfut : ct.origin ≤ t.val) : ct.avail c t = false := by
  have hle : ct.effCutoff c ≤ ct.origin := ct.effCutoff_le_origin_of_not_knownFuture c hkf
  have hnotlt : ¬ (t.val < ct.effCutoff c) := by omega
  simp [avail, hnotlt]

theorem avail_false_of_post_cutoff (ct : ChannelContract C L) {c : Fin C} {t : Fin L}
    (hpost : ct.futureCutoff c ≤ t.val) : ct.avail c t = false := by
  have hle : ct.effCutoff c ≤ ct.futureCutoff c := ct.effCutoff_le_cutoff c
  have hnotlt : ¬ (t.val < ct.effCutoff c) := by omega
  simp [avail, hnotlt]

/-! ### 1. Zero future leakage (non-interference) for `ModelInput` -/

theorem finiteAvail_congr (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t) :
    ct.finiteAvail x₁ = ct.finiteAvail x₂ := by
  funext c t
  unfold finiteAvail
  cases ha : ct.avail c t
  · simp
  · simp [h c t ha]

theorem maskSignal_congr (fill : Option ℝ) (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t) :
    ct.maskSignal fill x₁ = ct.maskSignal fill x₂ := by
  funext c t
  have hfa := congrFun (congrFun (ct.finiteAvail_congr h) c) t
  unfold maskSignal
  rw [hfa]
  cases ha : ct.avail c t
  · simp [finiteAvail, ha]
  · simp [h c t ha]

theorem sanitizeContract_congr (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t) :
    ct.sanitizeContract x₁ = ct.sanitizeContract x₂ := by
  unfold sanitizeContract
  rw [ct.finiteAvail_congr h]

/-- Perturbing any future target entry (`t ≥ origin`) leaves masked `ModelInput` strictly identical. -/
theorem maskSignal_indep_future_target (fill : Option ℝ) (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ¬ (ct.targetMask c = true ∧ ct.origin ≤ t.val) → x₁ c t = x₂ c t) :
    ct.maskSignal fill x₁ = ct.maskSignal fill x₂ ∧
      ct.finiteAvail x₁ = ct.finiteAvail x₂ ∧
      ct.sanitizeContract x₁ = ct.sanitizeContract x₂ := by
  have hag : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t := by
    intro c t ha
    refine h c t ?_
    rintro ⟨ht, hfut⟩
    have := ct.avail_false_of_future_target ht hfut
    simp_all
  exact ⟨ct.maskSignal_congr fill hag, ct.finiteAvail_congr hag, ct.sanitizeContract_congr hag⟩

/-- Perturbing any future `past_only` (or target) entry (`t ≥ origin`) leaves masked `ModelInput` identical. -/
theorem maskSignal_indep_future_pastOnly (fill : Option ℝ) (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ¬ (ct.knownFutureMask c = false ∧ ct.origin ≤ t.val) → x₁ c t = x₂ c t) :
    ct.maskSignal fill x₁ = ct.maskSignal fill x₂ ∧
      ct.finiteAvail x₁ = ct.finiteAvail x₂ ∧
      ct.sanitizeContract x₁ = ct.sanitizeContract x₂ := by
  have hag : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t := by
    intro c t ha
    refine h c t ?_
    rintro ⟨hkf, hfut⟩
    have := ct.avail_false_of_future_pastOnly hkf hfut
    simp_all
  exact ⟨ct.maskSignal_congr fill hag, ct.finiteAvail_congr hag, ct.sanitizeContract_congr hag⟩

/-- Perturbing any post-cutoff `known_future` entry (`t ≥ futureCutoff c`) leaves masked `ModelInput` identical. -/
theorem maskSignal_indep_post_cutoff_knownFuture (fill : Option ℝ) (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ¬ (ct.knownFutureMask c = true ∧ ct.futureCutoff c ≤ t.val) → x₁ c t = x₂ c t) :
    ct.maskSignal fill x₁ = ct.maskSignal fill x₂ ∧
      ct.finiteAvail x₁ = ct.finiteAvail x₂ ∧
      ct.sanitizeContract x₁ = ct.sanitizeContract x₂ := by
  have hag : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t := by
    intro c t ha
    refine h c t ?_
    rintro ⟨_, hpost⟩
    have := ct.avail_false_of_post_cutoff hpost
    simp_all
  exact ⟨ct.maskSignal_congr fill hag, ct.finiteAvail_congr hag, ct.sanitizeContract_congr hag⟩

/-- Perturbing any inactive or unobserved position leaves masked `ModelInput` strictly identical. -/
theorem maskSignal_indep_inactive_or_unobs (fill : Option ℝ) (ct : ChannelContract C L)
    {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (h : ∀ c t, ct.channelMask c = true → ct.obsMask c t = true → x₁ c t = x₂ c t) :
    ct.maskSignal fill x₁ = ct.maskSignal fill x₂ ∧
      ct.finiteAvail x₁ = ct.finiteAvail x₂ ∧
      ct.sanitizeContract x₁ = ct.sanitizeContract x₂ := by
  have hag : ∀ c t, ct.avail c t = true → x₁ c t = x₂ c t := by
    intro c t ha
    unfold avail at ha
    simp only [Bool.and_eq_true] at ha
    exact h c t ha.1.1 ha.1.2
  exact ⟨ct.maskSignal_congr fill hag, ct.finiteAvail_congr hag, ct.sanitizeContract_congr hag⟩

/-! ### 2. `permute_channels` equivariance -/

/-- Mirror of `ChannelContract.permute_channels(perm)`: `out[i] = self[σ i]`. -/
def permuteChannels (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C)) :
    ChannelContract C L where
  channelMask := ct.channelMask ∘ σ
  targetMask := ct.targetMask ∘ σ
  knownFutureMask := ct.knownFutureMask ∘ σ
  isBinary := ct.isBinary ∘ σ
  isCategorical := ct.isCategorical ∘ σ
  obsMask := fun i t => ct.obsMask (σ i) t
  origin := ct.origin
  futureCutoff := ct.futureCutoff ∘ σ
  target_sub := fun i h => ct.target_sub (σ i) h
  known_sub := fun i h => ct.known_sub (σ i) h
  target_known_disjoint := fun i h => ct.target_known_disjoint (σ i) h
  cat_sub := fun i h => ct.cat_sub (σ i) h
  cat_bin_disjoint := fun i h => ct.cat_bin_disjoint (σ i) h
  cat_tgt_disjoint := fun i h => ct.cat_tgt_disjoint (σ i) h
  origin_le := ct.origin_le
  cutoff_le := fun i => ct.cutoff_le (σ i)

theorem permuteChannels_channelRole (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C)) (i : Fin C) :
    (ct.permuteChannels σ).channelRole i = ct.channelRole (σ i) := rfl

theorem permuteChannels_partition (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C)) (i : Fin C) :
    (ct.permuteChannels σ).isTargetRole i = ct.isTargetRole (σ i) ∧
      (ct.permuteChannels σ).isKnownFutureRole i = ct.isKnownFutureRole (σ i) ∧
      (ct.permuteChannels σ).isPastOnlyRole i = ct.isPastOnlyRole (σ i) :=
  ⟨rfl, rfl, rfl⟩

theorem permuteChannels_effCutoff (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C)) (i : Fin C) :
    (ct.permuteChannels σ).effCutoff i = ct.effCutoff (σ i) := rfl

theorem permuteChannels_avail (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C))
    (i : Fin C) (t : Fin L) :
    (ct.permuteChannels σ).avail i t = ct.avail (σ i) t := rfl

theorem permuteChannels_finiteAvail (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C))
    (xRaw : Fin C → Fin L → Option ℝ) (i : Fin C) (t : Fin L) :
    (ct.permuteChannels σ).finiteAvail (fun j => xRaw (σ j)) i t = ct.finiteAvail xRaw (σ i) t := rfl

theorem permuteChannels_maskSignal (fill : Option ℝ) (ct : ChannelContract C L)
    (σ : Equiv.Perm (Fin C)) (xRaw : Fin C → Fin L → Option ℝ) (i : Fin C) (t : Fin L) :
    (ct.permuteChannels σ).maskSignal fill (fun j => xRaw (σ j)) i t =
      ct.maskSignal fill xRaw (σ i) t := rfl

theorem permuteChannels_sanitize (ct : ChannelContract C L) (σ : Equiv.Perm (Fin C))
    (xRaw : Fin C → Fin L → Option ℝ) :
    (ct.permuteChannels σ).sanitizeContract (fun j => xRaw (σ j)) =
      (ct.sanitizeContract xRaw).permuteChannels σ := rfl

theorem permuteChannels_comp (ct : ChannelContract C L) (σ τ : Equiv.Perm (Fin C)) :
    (ct.permuteChannels σ).permuteChannels τ = ct.permuteChannels (τ.trans σ) := rfl

theorem permuteChannels_hasActiveKnownFuture_iff (ct : ChannelContract C L)
    (σ : Equiv.Perm (Fin C)) :
    (∃ i, (ct.permuteChannels σ).channelMask i = true ∧
        (ct.permuteChannels σ).knownFutureMask i = true) ↔
      (∃ c, ct.channelMask c = true ∧ ct.knownFutureMask c = true) := by
  constructor
  · rintro ⟨i, h1, h2⟩; exact ⟨σ i, h1, h2⟩
  · rintro ⟨c, h1, h2⟩
    refine ⟨σ.symm c, ?_, ?_⟩ <;> simpa [permuteChannels]

end ChannelContract

/-! ### 3. Unconditional fail-closed `ModelInput.from_observation` guard -/

inductive ContractError where
  | missingContract
  | droppedContract
  | omittedContract
  | streamingRequiresMask
  | streamingOriginFitted
  | streamingRequiresContract
  | streamingActiveKnownFuture
  deriving DecidableEq, Repr

structure Observation (C L : ℕ) where
  xRaw : Fin C → Fin L → Option ℝ
  contract : Option (ChannelContract C L)
  contractDropped : Bool
  contractOmitted : Bool
  hasOriginFittedTransform : Bool

structure ModelInput (C L : ℕ) where
  x : Fin C → Fin L → Option ℝ
  contract : Option (ChannelContract C L)
  availableMask : Option (Fin C → Fin L → Bool)
  hasOriginFittedTransform : Bool

/-- Decidable check for any active `known_future` channel. -/
def hasActiveKnownFuture {C L : ℕ} (ct : ChannelContract C L) : Bool :=
  decide (∃ c : Fin C, ct.channelMask c = true ∧ ct.knownFutureMask c = true)

theorem hasActiveKnownFuture_eq_true_iff {C L : ℕ} (ct : ChannelContract C L) :
    hasActiveKnownFuture ct = true ↔
      ∃ c : Fin C, ct.channelMask c = true ∧ ct.knownFutureMask c = true := by
  simp [hasActiveKnownFuture]

theorem hasActiveKnownFuture_eq_false_iff {C L : ℕ} (ct : ChannelContract C L) :
    hasActiveKnownFuture ct = false ↔
      ∀ c : Fin C, ¬ (ct.channelMask c = true ∧ ct.knownFutureMask c = true) := by
  simp [hasActiveKnownFuture]

/-- Mirror of `aiono/core/types.py::ModelInput.from_observation` with unconditional fail-closed
contract enforcement whenever `maskUnavailable = true`. -/
def fromObservation {C L : ℕ} (obs : Observation C L) (maskUnavailable : Bool)
    (fill : Option ℝ) (requireStreaming : Bool) : Except ContractError (ModelInput C L) :=
  if requireStreaming then
    if !maskUnavailable then .error .streamingRequiresMask
    else if obs.hasOriginFittedTransform then .error .streamingOriginFitted
    else match obs.contract with
      | none =>
        if obs.contractDropped then .error .droppedContract
        else if obs.contractOmitted then .error .omittedContract
        else .error .streamingRequiresContract
      | some ct =>
        if hasActiveKnownFuture ct then .error .streamingActiveKnownFuture
        else .ok {
          x := ct.maskSignal fill obs.xRaw
          contract := some (ct.sanitizeContract obs.xRaw)
          availableMask := some (ct.finiteAvail obs.xRaw)
          hasOriginFittedTransform := obs.hasOriginFittedTransform
        }
  else
    if maskUnavailable then
      match obs.contract with
      | none =>
        if obs.contractDropped then .error .droppedContract
        else if obs.contractOmitted then .error .omittedContract
        else .error .missingContract
      | some ct =>
        .ok {
          x := ct.maskSignal fill obs.xRaw
          contract := some (ct.sanitizeContract obs.xRaw)
          availableMask := some (ct.finiteAvail obs.xRaw)
          hasOriginFittedTransform := obs.hasOriginFittedTransform
        }
    else
      .ok {
        x := obs.xRaw
        contract := obs.contract.map (fun ct => ct)
        availableMask := obs.contract.map (fun ct => ct.finiteAvail obs.xRaw)
        hasOriginFittedTransform := obs.hasOriginFittedTransform
      }

/-- Unconditional fail-closed guarantee: `maskUnavailable = true` and `contract = none` always
returns `Except.error`, even with empty metadata (no `dropped`/`omitted` markers). -/
theorem fromObservation_mask_none_fails {C L : ℕ} (obs : Observation C L)
    (fill : Option ℝ) (requireStreaming : Bool) (hnone : obs.contract = none) :
    ∃ err : ContractError, fromObservation obs true fill requireStreaming = .error err := by
  unfold fromObservation
  cases requireStreaming <;> cases obs.hasOriginFittedTransform <;>
    simp [hnone] <;> split_ifs <;> exact ⟨_, rfl⟩

/-- Exact error returned for bare contractless observations (no dropped/omitted markers). -/
theorem fromObservation_bare_none_missing {C L : ℕ} (obs : Observation C L)
    (fill : Option ℝ)
    (hnone : obs.contract = none) (hd : obs.contractDropped = false)
    (ho : obs.contractOmitted = false) :
    fromObservation obs true fill false = .error .missingContract := by
  simp [fromObservation, hnone, hd, ho]

/-- Every successful masked `fromObservation` call has a validated `ChannelContract` and emits
exclusively masked values (zero path to expose unmasked future targets). -/
theorem fromObservation_mask_ok_sanitized {C L : ℕ} (obs : Observation C L)
    (fill : Option ℝ) (requireStreaming : Bool) (mi : ModelInput C L)
    (hok : fromObservation obs true fill requireStreaming = .ok mi) :
    ∃ ct : ChannelContract C L,
      obs.contract = some ct ∧
      mi.x = ct.maskSignal fill obs.xRaw ∧
      mi.contract = some (ct.sanitizeContract obs.xRaw) ∧
      mi.availableMask = some (ct.finiteAvail obs.xRaw) := by
  unfold fromObservation at hok
  cases hreq : requireStreaming
  · simp [hreq] at hok
    cases hct : obs.contract with
    | none =>
      simp [hct] at hok
      split_ifs at hok
    | some ct =>
      simp [hct] at hok
      refine ⟨ct, rfl, ?_, ?_, ?_⟩ <;> simp [← hok]
  · simp [hreq] at hok
    cases hof : obs.hasOriginFittedTransform with
    | true => simp [hof] at hok
    | false =>
      simp [hof] at hok
      cases hct : obs.contract with
      | none =>
        simp [hct] at hok
        split_ifs at hok
      | some ct =>
        simp [hct] at hok
        cases hkf : hasActiveKnownFuture ct with
        | true => simp [hkf] at hok
        | false =>
          simp [hkf] at hok
          refine ⟨ct, rfl, ?_, ?_, ?_⟩ <;> simp [← hok]

/-- Successful `requireStreaming = true` call guarantees non-origin-fitted transforms, zero active
`known_future` channels, and every visible entry satisfies `t < origin`. -/
theorem fromObservation_streaming_ok_firewall {C L : ℕ} (obs : Observation C L)
    (fill : Option ℝ) (mi : ModelInput C L)
    (hok : fromObservation obs true fill true = .ok mi) :
    obs.hasOriginFittedTransform = false ∧
      ∃ ct : ChannelContract C L,
        obs.contract = some ct ∧
        (∀ c, ¬ (ct.channelMask c = true ∧ ct.knownFutureMask c = true)) ∧
        (∀ c t, ct.finiteAvail obs.xRaw c t = true → t.val < ct.origin) := by
  unfold fromObservation at hok
  cases hof : obs.hasOriginFittedTransform with
  | true => simp [hof] at hok
  | false =>
    cases hct : obs.contract with
    | none =>
      simp [hof, hct] at hok
      split_ifs at hok
    | some ct =>
      cases hkf : hasActiveKnownFuture ct with
      | true => simp [hof, hct, hkf] at hok
      | false =>
        refine ⟨rfl, ct, rfl, (hasActiveKnownFuture_eq_false_iff ct).mp hkf, ?_⟩
        intro c t hfa
        unfold ChannelContract.finiteAvail ChannelContract.avail at hfa
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hfa
        have hkf_c : ct.knownFutureMask c = false := by
          cases hc : ct.knownFutureMask c
          · rfl
          · exfalso; exact (hasActiveKnownFuture_eq_false_iff ct).mp hkf c ⟨hfa.1.1.1, hc⟩
        exact lt_of_lt_of_le hfa.1.2 (ct.effCutoff_le_origin_of_not_knownFuture c hkf_c)

/-- End-to-end `fromObservation` non-interference: two observations sharing contract and metadata
whose signals agree on all `ct.avail c t = true` entries yield strictly identical
`fromObservation obs true fill req` results. (Note: Python also carries an opaque UUID
`alignment_token` and `event_mask` which must agree across compared observations.) -/
theorem fromObservation_mask_noninterference {C L : ℕ}
    (obs₁ obs₂ : Observation C L) (ct : ChannelContract C L)
    (fill : Option ℝ) (requireStreaming : Bool)
    (hct₁ : obs₁.contract = some ct) (hct₂ : obs₂.contract = some ct)
    (hof : obs₁.hasOriginFittedTransform = obs₂.hasOriginFittedTransform)
    (hag : ∀ c t, ct.avail c t = true → obs₁.xRaw c t = obs₂.xRaw c t) :
    fromObservation obs₁ true fill requireStreaming =
      fromObservation obs₂ true fill requireStreaming := by
  have hm := ct.maskSignal_congr fill hag
  have hs := ct.sanitizeContract_congr hag
  have hf := ct.finiteAvail_congr hag
  simp only [fromObservation, hct₁, hct₂, hof, hm, hs, hf, ↓reduceIte]

/-! ### 4. `GroupedForecastBatch` streaming firewall (projection of Python guards) -/

inductive GroupedNormScope where
  | history
  | allAvailable
  | none
  deriving DecidableEq, Repr

inductive BinaryDetectionMode where
  | declared
  | valueBased
  deriving DecidableEq, Repr

inductive GroupedError where
  | missingContract
  | missingAvailableMask
  | arcsinhRequiresNorm
  | streamingOriginFitted
  | streamingRequiresNormNone
  | streamingRequiresDeclaredBinary
  | streamingActiveKnownFuture
  deriving DecidableEq, Repr

/-- Window source index `src = origin - contextLen + j` matching `grouped_adapter.py`. -/
def windowSrc (origin contextLen j : ℕ) : ℤ :=
  (origin : ℤ) - (contextLen : ℤ) + (j : ℤ)

/-- Re-applied strict availability mask on a grouped window entry `(c, j)` (independent of
`ModelInput.mask_unavailable`). -/
def groupedPresent {C L : ℕ} (ct : ChannelContract C L) (miAvail : Fin C → Fin L → Bool)
    (xRaw : Fin C → Fin L → Option ℝ) (contextLen : ℕ) (c : Fin C) (j : ℕ) : Bool :=
  let src := windowSrc ct.origin contextLen j
  if h : 0 ≤ src ∧ src < (L : ℤ) then
    let t : Fin L := ⟨src.toNat, by omega⟩
    miAvail c t && ct.finiteAvail xRaw c t
  else false

/-- Re-masked grouped window value: exposes `xRaw` strictly where `groupedPresent = true`, even
when the caller constructed `ModelInput` with `mask_unavailable = false`. -/
def groupedValue {C L : ℕ} (fill : Option ℝ) (ct : ChannelContract C L)
    (miAvail : Fin C → Fin L → Bool) (xRaw : Fin C → Fin L → Option ℝ)
    (contextLen : ℕ) (c : Fin C) (j : ℕ) : Option ℝ :=
  if h : 0 ≤ windowSrc ct.origin contextLen j ∧ windowSrc ct.origin contextLen j < (L : ℤ) then
    let t : Fin L := ⟨(windowSrc ct.origin contextLen j).toNat, by omega⟩
    if groupedPresent ct miAvail xRaw contextLen c j then xRaw c t else fill
  else fill

/-- Even on `mask_unavailable = false` inputs, perturbing any entry outside `ct.avail` leaves
`groupedPresent` and `groupedValue` strictly identical. -/
theorem grouped_noninterference {C L : ℕ} (fill : Option ℝ) (ct : ChannelContract C L)
    (miAvail : Fin C → Fin L → Bool) {x₁ x₂ : Fin C → Fin L → Option ℝ}
    (contextLen : ℕ) (c : Fin C) (j : ℕ)
    (hag : ∀ c' t', ct.avail c' t' = true → x₁ c' t' = x₂ c' t') :
    groupedPresent ct miAvail x₁ contextLen c j = groupedPresent ct miAvail x₂ contextLen c j ∧
      groupedValue fill ct miAvail x₁ contextLen c j =
        groupedValue fill ct miAvail x₂ contextLen c j := by
  have hfa := congrFun (congrFun (ct.finiteAvail_congr hag) c)
  have hpres :
      groupedPresent ct miAvail x₁ contextLen c j =
        groupedPresent ct miAvail x₂ contextLen c j := by
    unfold groupedPresent
    dsimp only
    split_ifs with hb
    · rw [hfa ⟨(windowSrc ct.origin contextLen j).toNat, by omega⟩]
    · rfl
  refine ⟨hpres, ?_⟩
  unfold groupedValue
  dsimp only
  by_cases hb : 0 ≤ windowSrc ct.origin contextLen j ∧ windowSrc ct.origin contextLen j < (L : ℤ)
  · simp only [hb, and_self, ↓reduceDIte]
    rw [hpres]
    cases hp : groupedPresent ct miAvail x₂ contextLen c j
    · rfl
    · simp only [↓reduceIte]
      unfold groupedPresent at hp
      dsimp only at hp
      simp only [hb, and_self, ↓reduceDIte, Bool.and_eq_true] at hp
      have hf := hp.2
      unfold ChannelContract.finiteAvail at hf
      simp only [Bool.and_eq_true] at hf
      exact hag c ⟨(windowSrc ct.origin contextLen j).toNat, by omega⟩ hf.1
  · simp only [hb, ↓reduceDIte]

/-- Projection of `to_grouped_forecast_batch(..., streaming=true)` validation guards
(omits `reject_raw_categorical`, tensor shape, and device checks). -/
def checkGroupedStreaming {C L : ℕ} (mi : ModelInput C L)
    (normScope : GroupedNormScope) (binaryMode : BinaryDetectionMode)
    (useArcsinh : Bool := false) :
    Except GroupedError (ChannelContract C L) :=
  match mi.contract, mi.availableMask with
  | none, _ => .error .missingContract
  | some _, none => .error .missingAvailableMask
  | some ct, some _ =>
    if normScope == .none && useArcsinh then .error .arcsinhRequiresNorm
    else if mi.hasOriginFittedTransform then .error .streamingOriginFitted
    else if normScope != .none then .error .streamingRequiresNormNone
    else if binaryMode != .declared then .error .streamingRequiresDeclaredBinary
    else if hasActiveKnownFuture ct then .error .streamingActiveKnownFuture
    else .ok ct

theorem groupedStreaming_rejects_arcsinh_no_norm {C L : ℕ} (mi : ModelInput C L)
    (ct : ChannelContract C L) (am : Fin C → Fin L → Bool)
    (binaryMode : BinaryDetectionMode)
    (hct : mi.contract = some ct) (ham : mi.availableMask = some am) :
    checkGroupedStreaming mi .none binaryMode true = .error .arcsinhRequiresNorm := by
  simp [checkGroupedStreaming, hct, ham]

/-- When `streaming = true`, active `known_future` channels are unconditionally rejected. -/
theorem groupedStreaming_rejects_knownFuture {C L : ℕ} (mi : ModelInput C L)
    (ct : ChannelContract C L) (am : Fin C → Fin L → Bool)
    (normScope : GroupedNormScope) (binaryMode : BinaryDetectionMode)
    (hct : mi.contract = some ct) (ham : mi.availableMask = some am)
    (hof : mi.hasOriginFittedTransform = false)
    (hns : normScope = .none) (hbm : binaryMode = .declared)
    (hkf : ∃ c, ct.channelMask c = true ∧ ct.knownFutureMask c = true) :
    checkGroupedStreaming mi normScope binaryMode false = .error .streamingActiveKnownFuture := by
  have hkft : hasActiveKnownFuture ct = true := (hasActiveKnownFuture_eq_true_iff ct).mpr hkf
  simp [checkGroupedStreaming, hct, ham, hof, hns, hbm, hkft]

/-- When `checkGroupedStreaming` accepts a batch, every visible window entry `(c, j)` maps to
a strictly pre-origin source index `0 ≤ src < origin` (zero future target or covariate exposure). -/
theorem groupedStreaming_visible_lt_origin {C L : ℕ} (mi : ModelInput C L)
    (ct : ChannelContract C L) (am : Fin C → Fin L → Bool)
    (xRaw : Fin C → Fin L → Option ℝ)
    (normScope : GroupedNormScope) (binaryMode : BinaryDetectionMode) (useArcsinh : Bool)
    (contextLen : ℕ)
    (hok : checkGroupedStreaming mi normScope binaryMode useArcsinh = .ok ct)
    (ham : mi.availableMask = some am)
    (c : Fin C) (j : ℕ)
    (hpres : groupedPresent ct am xRaw contextLen c j = true) :
    0 ≤ windowSrc ct.origin contextLen j ∧
      windowSrc ct.origin contextLen j < (ct.origin : ℤ) := by
  unfold checkGroupedStreaming at hok
  cases hct : mi.contract with
  | none => simp [hct] at hok
  | some ct' =>
    rw [hct, ham] at hok
    dsimp only at hok
    cases hwa : (normScope == .none && useArcsinh) with
    | true => simp [hwa] at hok
    | false =>
      simp only [hwa, Bool.false_eq_true, ↓reduceIte] at hok
      cases hof : mi.hasOriginFittedTransform with
      | true => simp [hof] at hok
      | false =>
        simp only [hof, Bool.false_eq_true, ↓reduceIte] at hok
        cases hns : normScope with
        | history => simp [hns] at hok
        | allAvailable => simp [hns] at hok
        | none =>
          simp only [hns, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at hok
          cases hbm : binaryMode with
          | valueBased => simp [hbm] at hok
          | declared =>
            simp only [hbm, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at hok
            cases hkf : hasActiveKnownFuture ct' with
            | true => simp [hkf] at hok
            | false =>
              simp only [hkf, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hok
              subst hok
              unfold groupedPresent at hpres
              dsimp only at hpres
              split_ifs at hpres with hb
              · simp only [Bool.and_eq_true] at hpres
                have hfa := hpres.2
                unfold ChannelContract.finiteAvail ChannelContract.avail at hfa
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hfa
                have hkf_c : ct'.knownFutureMask c = false := by
                  cases hc : ct'.knownFutureMask c
                  · rfl
                  · exfalso; exact (hasActiveKnownFuture_eq_false_iff ct').mp hkf c ⟨hfa.1.1.1, hc⟩
                have hlt : (windowSrc ct'.origin contextLen j).toNat < ct'.origin :=
                  lt_of_lt_of_le hfa.1.2 (ct'.effCutoff_le_origin_of_not_knownFuture c hkf_c)
                exact ⟨hb.1, by omega⟩

/-! ### 5. `TargetEncodeCategoricalView(mode = "causal_expanding")` causality -/

/-- Target observation eligibility at `(c, s)` matching `tgt_allowed` in
`aiono/views/artifacts.py::TargetEncodeCategoricalView`. -/
def tgtAllowed {C L : ℕ} (ct : ChannelContract C L) (y : Fin C → Fin L → Option ℝ)
    (c : Fin C) (s : Fin L) : Bool :=
  ct.channelMask c && ct.targetMask c && ct.obsMask c s && (y c s).isSome &&
    decide (s.val < min ct.origin (ct.futureCutoff c))

/-- Categorical observation eligibility at `(catC, s)` matching `cat_obs_allowed`. -/
def catObsAllowed {C L : ℕ} (ct : ChannelContract C L) (codes : Fin C → Fin L → Option ℕ)
    (catC : Fin C) (s : Fin L) : Bool :=
  ct.channelMask catC && ct.isCategorical catC && ct.obsMask catC s &&
    (codes catC s).isSome && decide (s.val < ct.effCutoff catC)

/-- Mean across active observed targets at step `s` (`step_val` and `step_valid`). -/
noncomputable def stepTargetStats {C L : ℕ} (ct : ChannelContract C L)
    (y : Fin C → Fin L → Option ℝ) (s : Fin L) : ℕ × ℝ :=
  let cnt := (Finset.univ.filter fun c => tgtAllowed ct y c s).card
  let sumY := ∑ c : Fin C, if tgtAllowed ct y c s then (y c s).getD 0 else 0
  (cnt, if cnt > 0 then sumY / (cnt : ℝ) else 0)

/-- Strictly causal expanding raw target encoding matching `TargetEncodeCategoricalView`
(`mode="causal_expanding"`, single-target / `standardize_targets=false` branch). -/
noncomputable def targetEncodeCausalExpanding {C L : ℕ} (pw : ℝ) (ct : ChannelContract C L)
    (y : Fin C → Fin L → Option ℝ) (codes : Fin C → Fin L → Option ℕ)
    (catC : Fin C) (t : Fin L) : ℝ :=
  let gCnt : ℝ := ∑ s : Fin L,
    if s.val < t.val ∧ (stepTargetStats ct y s).1 > 0 then 1 else 0
  let gSum : ℝ := ∑ s : Fin L,
    if s.val < t.val ∧ (stepTargetStats ct y s).1 > 0 then (stepTargetStats ct y s).2 else 0
  if gCnt = 0 then 0
  else
    let gMean := gSum / gCnt
    match codes catC t with
    | none => gMean
    | some k =>
      let sumK : ℝ := ∑ s : Fin L,
        if s.val < t.val ∧ catObsAllowed ct codes catC s = true ∧
            (stepTargetStats ct y s).1 > 0 ∧ codes catC s = some k
        then (stepTargetStats ct y s).2 else 0
      let cntK : ℝ := ∑ s : Fin L,
        if s.val < t.val ∧ catObsAllowed ct codes catC s = true ∧
            (stepTargetStats ct y s).1 > 0 ∧ codes catC s = some k
        then 1 else 0
      (pw * gMean + sumK) / (pw + cntK)

/-- Strict causality for `TargetEncodeCategoricalView(mode="causal_expanding")`: the encoded
value at `t` depends strictly on:
- the current category code `codes catC t` (on visible timestamp `t`),
- historical category codes at `s < min t (effCutoff catC)`, and
- historical target values at `s < min t (min origin (futureCutoff c))`. -/
theorem targetEncodeCausalExpanding_noninterference {C L : ℕ} (pw : ℝ) (ct : ChannelContract C L)
    {y₁ y₂ : Fin C → Fin L → Option ℝ} {codes₁ codes₂ : Fin C → Fin L → Option ℕ}
    (catC : Fin C) (t : Fin L)
    (hcode_now : codes₁ catC t = codes₂ catC t)
    (hcode_past : ∀ s : Fin L, s.val < t.val → s.val < ct.effCutoff catC →
      codes₁ catC s = codes₂ catC s)
    (hy_past : ∀ c s, ct.targetMask c = true →
      s.val < min t.val (min ct.origin (ct.futureCutoff c)) → y₁ c s = y₂ c s) :
    targetEncodeCausalExpanding pw ct y₁ codes₁ catC t =
      targetEncodeCausalExpanding pw ct y₂ codes₂ catC t := by
  have htgt_eq : ∀ c (s : Fin L), s.val < t.val →
      tgtAllowed ct y₁ c s = tgtAllowed ct y₂ c s := by
    intro c s hs
    unfold tgtAllowed
    cases htm : ct.targetMask c
    · simp
    · by_cases hcut : s.val < min ct.origin (ct.futureCutoff c)
      · have hmin : s.val < min t.val (min ct.origin (ct.futureCutoff c)) := lt_min hs hcut
        rw [hy_past c s htm hmin]
      · simp [hcut]
  have hstep_eq : ∀ s : Fin L, s.val < t.val →
      stepTargetStats ct y₁ s = stepTargetStats ct y₂ s := by
    intro s hs
    unfold stepTargetStats
    have hfilt : (Finset.univ.filter fun c => tgtAllowed ct y₁ c s) =
        (Finset.univ.filter fun c => tgtAllowed ct y₂ c s) := by
      ext c; simp [htgt_eq c s hs]
    have hsum : (∑ c : Fin C, if tgtAllowed ct y₁ c s then (y₁ c s).getD 0 else 0) =
        (∑ c : Fin C, if tgtAllowed ct y₂ c s then (y₂ c s).getD 0 else 0) := by
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [htgt_eq c s hs]
      cases ha : tgtAllowed ct y₂ c s
      · rfl
      · simp only [tgtAllowed, Bool.and_eq_true, decide_eq_true_eq] at ha
        rw [hy_past c s ha.1.1.1.2 (lt_min hs ha.2)]
    simp [hfilt, hsum]
  have hcat_eq : ∀ s : Fin L, s.val < t.val →
      catObsAllowed ct codes₁ catC s = catObsAllowed ct codes₂ catC s := by
    intro s hs
    unfold catObsAllowed
    by_cases hcut : s.val < ct.effCutoff catC
    · rw [hcode_past s hs hcut]
    · simp [hcut]
  unfold targetEncodeCausalExpanding
  dsimp only
  have hgCnt : (∑ s : Fin L, if s.val < t.val ∧ (stepTargetStats ct y₁ s).1 > 0 then (1 : ℝ) else 0) =
      (∑ s : Fin L, if s.val < t.val ∧ (stepTargetStats ct y₂ s).1 > 0 then (1 : ℝ) else 0) := by
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : s.val < t.val
    · rw [hstep_eq s hs]
    · simp [hs]
  have hgSum : (∑ s : Fin L, if s.val < t.val ∧ (stepTargetStats ct y₁ s).1 > 0
        then (stepTargetStats ct y₁ s).2 else 0) =
      (∑ s : Fin L, if s.val < t.val ∧ (stepTargetStats ct y₂ s).1 > 0
        then (stepTargetStats ct y₂ s).2 else 0) := by
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : s.val < t.val
    · rw [hstep_eq s hs]
    · simp [hs]
  rw [hgCnt, hgSum, hcode_now]
  split_ifs with h0
  · rfl
  · cases codes₂ catC t with
    | none => rfl
    | some k =>
      have hsumK : (∑ s : Fin L,
            if s.val < t.val ∧ catObsAllowed ct codes₁ catC s = true ∧
                (stepTargetStats ct y₁ s).1 > 0 ∧ codes₁ catC s = some k
            then (stepTargetStats ct y₁ s).2 else 0) =
          (∑ s : Fin L,
            if s.val < t.val ∧ catObsAllowed ct codes₂ catC s = true ∧
                (stepTargetStats ct y₂ s).1 > 0 ∧ codes₂ catC s = some k
            then (stepTargetStats ct y₂ s).2 else 0) := by
        refine Finset.sum_congr rfl fun s _ => ?_
        by_cases hs : s.val < t.val
        · rw [hcat_eq s hs, hstep_eq s hs]
          by_cases hc : s.val < ct.effCutoff catC
          · rw [hcode_past s hs hc]
          · simp [catObsAllowed, hc]
        · simp [hs]
      have hcntK : (∑ s : Fin L,
            if s.val < t.val ∧ catObsAllowed ct codes₁ catC s = true ∧
                (stepTargetStats ct y₁ s).1 > 0 ∧ codes₁ catC s = some k
            then (1 : ℝ) else 0) =
          (∑ s : Fin L,
            if s.val < t.val ∧ catObsAllowed ct codes₂ catC s = true ∧
                (stepTargetStats ct y₂ s).1 > 0 ∧ codes₂ catC s = some k
            then (1 : ℝ) else 0) := by
        refine Finset.sum_congr rfl fun s _ => ?_
        by_cases hs : s.val < t.val
        · rw [hcat_eq s hs, hstep_eq s hs]
          by_cases hc : s.val < ct.effCutoff catC
          · rw [hcode_past s hs hc]
          · simp [catObsAllowed, hc]
        · simp [hs]
      dsimp only
      rw [hsumK, hcntK]

/-- Exact anchor-shift invariance in `ℝ` for the centered numerator `(sc_k - nc_k * mu_c)`,
two-pass variance, AND one-pass variance `(s2 / n - mu ^ 2)` used in
`TargetEncodeCategoricalView(mode="causal_expanding", standardize_targets=true)`.
Note: the final standardized output is NOT strictly anchor-invariant over `float64` (or even
exact `ℝ` when Python's `min_std_c = 16 * eps64 * max(excl_maxabs, |anchor|)` guard triggers). -/
theorem causalExpandingStd_anchor_invariant {n : ℕ} (y : Fin n → ℝ) (m mc : Fin n → ℝ)
    (anchor : ℝ)
    (hn : ∑ i : Fin n, m i ≠ 0) :
    let totN := ∑ i : Fin n, m i
    let mu := (∑ i : Fin n, m i * y i) / totN
    let muA := (∑ i : Fin n, m i * (y i - anchor)) / totN
    let nc := ∑ i : Fin n, mc i * m i
    let sc := ∑ i : Fin n, mc i * m i * y i
    let scA := ∑ i : Fin n, mc i * m i * (y i - anchor)
    let varTwo := (∑ i : Fin n, m i * (y i - mu) ^ 2) / totN
    let varTwoA := (∑ i : Fin n, m i * ((y i - anchor) - muA) ^ 2) / totN
    let varOne := (∑ i : Fin n, m i * y i ^ 2) / totN - mu ^ 2
    let varOneA := (∑ i : Fin n, m i * (y i - anchor) ^ 2) / totN - muA ^ 2
    scA - nc * muA = sc - nc * mu ∧ varTwoA = varTwo ∧ varOne = varTwo ∧ varOneA = varTwo := by
  dsimp only
  have hmu : (∑ i : Fin n, m i * (y i - anchor)) / (∑ i : Fin n, m i) =
      (∑ i : Fin n, m i * y i) / (∑ i : Fin n, m i) - anchor := by
    have hsplit : (∑ i : Fin n, m i * (y i - anchor)) =
        (∑ i : Fin n, m i * y i) - (∑ i : Fin n, m i) * anchor := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [hsplit]
    field_simp [hn]
  have hsc : (∑ i : Fin n, mc i * m i * (y i - anchor)) =
      (∑ i : Fin n, mc i * m i * y i) - (∑ i : Fin n, mc i * m i) * anchor := by
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  have hone_eq_two : ∀ (z : Fin n → ℝ),
      let muZ := (∑ i : Fin n, m i * z i) / (∑ i : Fin n, m i)
      (∑ i : Fin n, m i * z i ^ 2) / (∑ i : Fin n, m i) - muZ ^ 2 =
        (∑ i : Fin n, m i * (z i - muZ) ^ 2) / (∑ i : Fin n, m i) := by
    intro z
    dsimp only
    have hexp :
        ∑ i : Fin n, m i * (z i - (∑ j : Fin n, m j * z j) / ∑ j : Fin n, m j) ^ 2 =
          (∑ i : Fin n, m i * z i ^ 2) -
            2 * ((∑ j : Fin n, m j * z j) / ∑ j : Fin n, m j) * (∑ i : Fin n, m i * z i) +
            ((∑ j : Fin n, m j * z j) / ∑ j : Fin n, m j) ^ 2 * (∑ i : Fin n, m i) := by
      have hterm : ∀ i : Fin n,
          m i * (z i - (∑ j : Fin n, m j * z j) / ∑ j : Fin n, m j) ^ 2 =
            m i * z i ^ 2 -
              2 * ((∑ j : Fin n, m j * z j) / ∑ j : Fin n, m j) * (m i * z i) +
              ((∑ j : Fin n, m j * z j) / ∑ j : Fin n, m j) ^ 2 * m i := by
        intro i; ring
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hexp]
    field_simp [hn]
    ring
  have htwo_eq :
      (∑ i : Fin n, m i * (y i - anchor - (∑ i : Fin n, m i * (y i - anchor)) / ∑ i : Fin n, m i) ^ 2) /
        ∑ i : Fin n, m i =
      (∑ i : Fin n, m i * (y i - (∑ i : Fin n, m i * y i) / ∑ i : Fin n, m i) ^ 2) /
        ∑ i : Fin n, m i := by
    rw [hmu]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  refine ⟨by rw [hsc, hmu]; ring, htwo_eq, hone_eq_two y, ?_⟩
  rw [hone_eq_two (fun i => y i - anchor), htwo_eq]

/-- Per-target exact-`ℝ` standardized expanding encoding matching the `std_enc_acc` summand in
`TargetEncodeCategoricalView(mode="causal_expanding", standardize_targets=true)` (using exact
`std > 0` in place of Python's `float64` `16 * eps64 * max(excl_maxabs, |anchor|)` guard, and
retaining the `excl_n > 0` empty-history guard matching `has_tc_hist_p`). -/
noncomputable def targetEncodeCausalExpandingStdOne {C L : ℕ} (pw : ℝ) (ct : ChannelContract C L)
    (y : Fin C → Fin L → Option ℝ) (codes : Fin C → Fin L → Option ℕ)
    (catC tc : Fin C) (t : Fin L) : ℝ :=
  let mask (s : Fin L) : ℝ := if s.val < t.val ∧ tgtAllowed ct y tc s = true then 1 else 0
  let exclN : ℝ := ∑ s : Fin L, mask s
  if exclN = 0 then 0
  else
    let firstOpt : Option (Fin L) :=
      let S := Finset.univ.filter fun s : Fin L => tgtAllowed ct y tc s = true
      if h : S.Nonempty then some (S.min' h) else none
    let anchor : ℝ := match firstOpt with | none => 0 | some fp => (y tc fp).getD 0
    let yc (s : Fin L) : ℝ := (y tc s).getD 0 - anchor
    let muC : ℝ := (∑ s : Fin L, mask s * yc s) / exclN
    let varC : ℝ := (∑ s : Fin L, mask s * (yc s) ^ 2) / exclN - muC ^ 2
    let stdC : ℝ := max 0 varC
    let scaleC : ℝ := if exclN > 1 ∧ stdC > 0 then Real.sqrt stdC else 1
    match codes catC t with
    | none => 0
    | some k =>
      let mCat (s : Fin L) : ℝ :=
        if s.val < t.val ∧ catObsAllowed ct codes catC s = true ∧
            tgtAllowed ct y tc s = true ∧ codes catC s = some k
        then 1 else 0
      let ncK : ℝ := ∑ s : Fin L, mCat s
      let scK : ℝ := ∑ s : Fin L, mCat s * yc s
      ((scK - ncK * muC) / scaleC) / (pw + ncK)

/-- Strict causality for the exact-`ℝ` standardized multi-target expanding encoder: even though
`first_pos` / `anchor` are computed across the entire row, whenever `excl_n(t) > 0` the anchor
cancels algebraically (leaving zero dependence on `y tc s` for `s ≥ min t (min origin (futureCutoff tc))`),
and when `excl_n(t) = 0` the `has_tc_hist_p` guard returns `0` unconditionally. -/
theorem targetEncodeCausalExpandingStdOne_noninterference {C L : ℕ} (pw : ℝ)
    (ct : ChannelContract C L)
    {y₁ y₂ : Fin C → Fin L → Option ℝ} {codes₁ codes₂ : Fin C → Fin L → Option ℕ}
    (catC tc : Fin C) (t : Fin L)
    (hcode_now : codes₁ catC t = codes₂ catC t)
    (hcode_past : ∀ s : Fin L, s.val < t.val → s.val < ct.effCutoff catC →
      codes₁ catC s = codes₂ catC s)
    (hy_past : ∀ s : Fin L, s.val < min t.val (min ct.origin (ct.futureCutoff tc)) →
      y₁ tc s = y₂ tc s) :
    targetEncodeCausalExpandingStdOne pw ct y₁ codes₁ catC tc t =
      targetEncodeCausalExpandingStdOne pw ct y₂ codes₂ catC tc t := by
  have htgt_eq : ∀ s : Fin L, s.val < t.val →
      tgtAllowed ct y₁ tc s = tgtAllowed ct y₂ tc s := by
    intro s hs
    unfold tgtAllowed
    by_cases hcut : s.val < min ct.origin (ct.futureCutoff tc)
    · rw [hy_past s (lt_min hs hcut)]
    · simp [hcut]
  have hmask_eq : ∀ s : Fin L,
      (if s.val < t.val ∧ tgtAllowed ct y₁ tc s = true then (1 : ℝ) else 0) =
        (if s.val < t.val ∧ tgtAllowed ct y₂ tc s = true then (1 : ℝ) else 0) := by
    intro s
    by_cases hs : s.val < t.val
    · simp [hs, htgt_eq s hs]
    · simp [hs]
  unfold targetEncodeCausalExpandingStdOne
  dsimp only
  have hn_eq : (∑ s : Fin L, if s.val < t.val ∧ tgtAllowed ct y₁ tc s = true then (1 : ℝ) else 0) =
      (∑ s : Fin L, if s.val < t.val ∧ tgtAllowed ct y₂ tc s = true then (1 : ℝ) else 0) :=
    Finset.sum_congr rfl fun s _ => hmask_eq s
  rw [hn_eq]
  by_cases hn0 : (∑ s : Fin L, if s.val < t.val ∧ tgtAllowed ct y₂ tc s = true then (1 : ℝ) else 0) = 0
  · simp only [hn0, ↓reduceIte]
  · simp only [hn0, ↓reduceIte]
    let m : Fin L → ℝ := fun s => if s.val < t.val ∧ tgtAllowed ct y₂ tc s = true then 1 else 0
    let yStd (y : Fin C → Fin L → Option ℝ) (s : Fin L) : ℝ := (y tc s).getD 0
    have hsum_m_y : ∑ s : Fin L, m s * yStd y₁ s = ∑ s : Fin L, m s * yStd y₂ s := by
      refine Finset.sum_congr rfl fun s _ => ?_
      dsimp only [m, yStd]
      split_ifs with hcond
      · have hta := hcond.2
        unfold tgtAllowed at hta
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hta
        rw [hy_past s (lt_min hcond.1 hta.2)]
      · simp
    have hvar_eq : ∀ (y : Fin C → Fin L → Option ℝ) (anc : ℝ),
        let muA := (∑ s : Fin L, m s * (yStd y s - anc)) / ∑ s : Fin L, m s
        (∑ s : Fin L, m s * (yStd y s - anc) ^ 2) / ∑ s : Fin L, m s - muA ^ 2 =
          (∑ s : Fin L, m s * (yStd y s - (∑ j : Fin L, m j * yStd y j) / ∑ j : Fin L, m j) ^ 2) /
            ∑ s : Fin L, m s :=
      fun y anc => (causalExpandingStd_anchor_invariant (yStd y) m (fun _ => 0) anc hn0).2.2.2
    have hvar_y12 :
        (∑ s : Fin L, m s * (yStd y₁ s - (∑ j : Fin L, m j * yStd y₁ j) / ∑ j : Fin L, m j) ^ 2) /
            ∑ s : Fin L, m s =
        (∑ s : Fin L, m s * (yStd y₂ s - (∑ j : Fin L, m j * yStd y₂ j) / ∑ j : Fin L, m j) ^ 2) /
            ∑ s : Fin L, m s := by
      rw [hsum_m_y]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      dsimp only [m, yStd]
      split_ifs with hcond
      · have hta := hcond.2
        unfold tgtAllowed at hta
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hta
        rw [hy_past s (lt_min hcond.1 hta.2)]
      · simp
    have hm_rw : ∀ (s : Fin L),
        (if s.val < t.val ∧ tgtAllowed ct y₁ tc s = true then (1 : ℝ) else 0) = m s := hmask_eq
    have hstep_var :
        ∀ (y : Fin C → Fin L → Option ℝ) (anc : ℝ),
          ((∑ x : Fin L, m x * ((y tc x).getD 0 - anc) ^ 2) / ∑ s : Fin L, m s) -
              ((∑ x : Fin L, m x * ((y tc x).getD 0 - anc)) / ∑ s : Fin L, m s) ^ 2 =
            (∑ s : Fin L, m s * (yStd y s - (∑ j : Fin L, m j * yStd y j) / ∑ j : Fin L, m j) ^ 2) /
              ∑ s : Fin L, m s := hvar_eq
    simp_rw [hm_rw]
    rw [hstep_var y₁, hstep_var y₂, hvar_y12, hcode_now]
    cases codes₂ catC t with
    | none => rfl
    | some k =>
      dsimp only
      let mc : Fin L → ℝ := fun s =>
        if s.val < t.val ∧ catObsAllowed ct codes₂ catC s = true ∧
            tgtAllowed ct y₂ tc s = true ∧ codes₂ catC s = some k
        then 1 else 0
      have hmc_eq : ∀ s : Fin L,
          (if s.val < t.val ∧ catObsAllowed ct codes₁ catC s = true ∧
              tgtAllowed ct y₁ tc s = true ∧ codes₁ catC s = some k
          then (1 : ℝ) else 0) = mc s := by
        intro s
        dsimp only [mc]
        by_cases hs : s.val < t.val
        · have hcat : catObsAllowed ct codes₁ catC s = catObsAllowed ct codes₂ catC s := by
            unfold catObsAllowed
            by_cases hc : s.val < ct.effCutoff catC
            · rw [hcode_past s hs hc]
            · simp [hc]
          have htgt := htgt_eq s hs
          by_cases hc : s.val < ct.effCutoff catC
          · rw [hcat, htgt, hcode_past s hs hc]
          · simp [catObsAllowed, hc]
        · simp [hs]
      have hmc_m : ∀ s : Fin L, mc s * m s = mc s := by
        intro s; dsimp only [mc, m]; split_ifs <;> simp_all
      have hnum : ∀ (y : Fin C → Fin L → Option ℝ) (anc : ℝ),
          (∑ s : Fin L, mc s * ((y tc s).getD 0 - anc)) -
            (∑ s : Fin L, mc s) *
              ((∑ s : Fin L, m s * ((y tc s).getD 0 - anc)) / ∑ s : Fin L, m s) =
          (∑ s : Fin L, mc s * yStd y s) -
            (∑ s : Fin L, mc s) * ((∑ s : Fin L, m s * yStd y s) / ∑ s : Fin L, m s) := by
        intro y anc
        have h := (causalExpandingStd_anchor_invariant (yStd y) m mc anc hn0).1
        dsimp only [yStd] at h ⊢
        simpa [hmc_m] using h
      simp_rw [hmc_eq]
      rw [hnum y₁, hnum y₂]
      have hsum_mc_y : ∑ s : Fin L, mc s * yStd y₁ s = ∑ s : Fin L, mc s * yStd y₂ s := by
        refine Finset.sum_congr rfl fun s _ => ?_
        dsimp only [mc, yStd]
        split_ifs with hcond
        · have hta := hcond.2.2.1
          unfold tgtAllowed at hta
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hta
          rw [hy_past s (lt_min hcond.1 hta.2)]
        · simp
      rw [hsum_mc_y, hsum_m_y]

end Aiono.Causal
