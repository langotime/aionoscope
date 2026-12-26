module

public import Aiono.Common
public import Aiono.Scan.Affine
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Order.Archimedean.Real.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Logic.Equiv.Defs
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Intervention, sparse/dense event parity, factual prefix parity, `CausalTimeWarpView`
properties & compositional metadata counterexample, slot-accumulation permutation invariance,
multiplicative dip bounds, and stateless chunk-invariance proofs.

Mirrors `aiono/core/types.py::InterventionSpec`, `aiono/processes/covariates.py`,
`aiono/processes/long_range.py`, `aiono/processes/coupling.py`, and
`aiono/views/v2_views.py::CausalTimeWarpView`. -/

open Finset
open Aiono.Scan

@[expose] public section

namespace Aiono.Causal

/-! ### 1. `InterventionSpec` and distractor (`independent_decoy`) invariance -/

inductive InterventionMode where
  | zero
  | constant
  | scale
  | shift
  | replaceTensor
  | permuteBatch
  deriving DecidableEq, Repr

structure InterventionSpec (B L : ℕ) where
  targetChannel : ℕ
  mode : InterventionMode
  value : ℝ
  replacement : Fin B → Fin L → ℝ
  tStart : ℕ
  tEnd : ℕ

/-- Apply one `InterventionSpec` out-of-place to `x : Fin B → Fin C → Fin L → ℝ`. -/
def applyChannelIntervention {B C L : ℕ}
    (x : Fin B → Fin C → Fin L → ℝ)
    (channelMask : Fin B → Fin C → Bool)
    (batchPerm : Equiv.Perm (Fin B))
    (spec : InterventionSpec B L) : Fin B → Fin C → Fin L → ℝ :=
  fun b c t =>
    if c.val = spec.targetChannel ∧ channelMask b c = true ∧ spec.tStart ≤ t.val ∧ t.val < spec.tEnd then
      match spec.mode with
      | .zero => 0
      | .constant => spec.value
      | .scale => x b c t * spec.value
      | .shift => x b c t + spec.value
      | .replaceTensor => spec.replacement b t
      | .permuteBatch => x (batchPerm b) c t
    else x b c t

/-- Apply a list of `InterventionSpec`s in sequence. -/
def applyInterventions {B C L : ℕ}
    (x : Fin B → Fin C → Fin L → ℝ)
    (channelMask : Fin B → Fin C → Bool)
    (batchPerm : Equiv.Perm (Fin B)) :
    List (InterventionSpec B L) → Fin B → Fin C → Fin L → ℝ
  | [], b, c, t => x b c t
  | s :: rest, b, c, t =>
    applyInterventions (applyChannelIntervention x channelMask batchPerm s) channelMask batchPerm rest b c t

theorem applyInterventions_other_channel {B C L : ℕ}
    (x : Fin B → Fin C → Fin L → ℝ)
    (channelMask : Fin B → Fin C → Bool)
    (batchPerm : Equiv.Perm (Fin B))
    (specs : List (InterventionSpec B L))
    (b : Fin B) (c : Fin C) (t : Fin L)
    (hne : ∀ s ∈ specs, c.val ≠ s.targetChannel) :
    applyInterventions x channelMask batchPerm specs b c t = x b c t := by
  induction specs generalizing x with
  | nil => rfl
  | cons s rest ih =>
    simp only [applyInterventions]
    rw [ih _ (fun s' hs' => hne s' (List.mem_cons_of_mem s hs'))]
    simp [applyChannelIntervention, hne s (by simp)]

theorem applyInterventions_prefix {B C L : ℕ}
    (x : Fin B → Fin C → Fin L → ℝ)
    (channelMask : Fin B → Fin C → Bool)
    (batchPerm : Equiv.Perm (Fin B))
    (specs : List (InterventionSpec B L))
    (t₀ : ℕ) (b : Fin B) (c : Fin C) (t : Fin L)
    (hpre : t.val < t₀)
    (hafter : ∀ s ∈ specs, t₀ ≤ s.tStart) :
    applyInterventions x channelMask batchPerm specs b c t = x b c t := by
  induction specs generalizing x with
  | nil => rfl
  | cons s rest ih =>
    simp only [applyInterventions]
    rw [ih _ (fun s' hs' => hafter s' (List.mem_cons_of_mem s hs'))]
    have hnot : ¬ s.tStart ≤ t.val := by have := hafter s (by simp); omega
    simp [applyChannelIntervention, hnot]

/-- Conditional distractor invariance (frame lemma): for any target structural equation `targetEq`
satisfying `hdeps` (ignoring decoy channels), any sequence of `do(independent_decoy)` interventions
yields `Δ_target = 0`. See `distractor_invariance_genuine_sum` below for a concrete instantiation
that discharges `hdeps` directly. -/
theorem distractor_invariance {B C L : ℕ}
    (isDecoy : Fin C → Bool)
    (targetEq : (Fin B → Fin C → Fin L → ℝ) → Fin B → Fin L → ℝ)
    (hdeps : ∀ x₁ x₂,
      (∀ b c t, isDecoy c = false → x₁ b c t = x₂ b c t) →
      targetEq x₁ = targetEq x₂)
    (x : Fin B → Fin C → Fin L → ℝ)
    (channelMask : Fin B → Fin C → Bool)
    (batchPerm : Equiv.Perm (Fin B))
    (specs : List (InterventionSpec B L))
    (hdecoy : ∀ s ∈ specs, ∀ c : Fin C, c.val = s.targetChannel → isDecoy c = true) :
    targetEq (applyInterventions x channelMask batchPerm specs) - targetEq x = 0 := by
  have heq : targetEq (applyInterventions x channelMask batchPerm specs) = targetEq x := by
    refine hdeps _ _ fun b c t hnd => ?_
    refine applyInterventions_other_channel x channelMask batchPerm specs b c t ?_
    intro s hs heqc
    have hd := hdecoy s hs c heqc
    simp_all
  simp [heq]

/-- Concrete instantiation discharging `hdeps`: a target equation combining background `yBg`,
additive effects summed strictly over non-decoy (`genuine_driver`) channels, and multiplicative
effects multiplied strictly over non-decoy channels is unconditionally invariant under any
sequence of `do(independent_decoy)` interventions. -/
theorem distractor_invariance_genuine_sum {B C L : ℕ}
    (isDecoy : Fin C → Bool)
    (yBg : Fin B → Fin L → ℝ)
    (addEff mulEff : Fin C → ℝ → ℝ)
    (x : Fin B → Fin C → Fin L → ℝ)
    (channelMask : Fin B → Fin C → Bool)
    (batchPerm : Equiv.Perm (Fin B))
    (specs : List (InterventionSpec B L))
    (hdecoy : ∀ s ∈ specs, ∀ c : Fin C, c.val = s.targetChannel → isDecoy c = true) :
    let targetEq (z : Fin B → Fin C → Fin L → ℝ) (b : Fin B) (t : Fin L) : ℝ :=
      (yBg b t + ∑ c : Fin C, if isDecoy c then 0 else addEff c (z b c t)) *
        (∏ c : Fin C, if isDecoy c then 1 else mulEff c (z b c t))
    targetEq (applyInterventions x channelMask batchPerm specs) - targetEq x = 0 := by
  let teq (z : Fin B → Fin C → Fin L → ℝ) (b : Fin B) (t : Fin L) : ℝ :=
    (yBg b t + ∑ c : Fin C, if isDecoy c then 0 else addEff c (z b c t)) *
      (∏ c : Fin C, if isDecoy c then 1 else mulEff c (z b c t))
  change teq (applyInterventions x channelMask batchPerm specs) - teq x = 0
  refine distractor_invariance isDecoy teq ?_ x channelMask batchPerm specs hdecoy
  intro x₁ x₂ hag
  funext b t
  have hadd :
      (∑ c : Fin C, if isDecoy c then 0 else addEff c (x₁ b c t)) =
        (∑ c : Fin C, if isDecoy c then 0 else addEff c (x₂ b c t)) := by
    refine Finset.sum_congr rfl fun c _ => ?_
    cases hd : isDecoy c
    · simp [hag b c t hd]
    · simp
  have hmul :
      (∏ c : Fin C, if isDecoy c then 1 else mulEff c (x₁ b c t)) =
        (∏ c : Fin C, if isDecoy c then 1 else mulEff c (x₂ b c t)) := by
    refine Finset.prod_congr rfl fun c _ => ?_
    cases hd : isDecoy c
    · simp [hag b c t hd]
    · simp
  dsimp only [teq]
  rw [hadd, hmul]

/-! ### 2. Sparse vs. dense event effect parity (`LongRangePrecedentNode`) -/

/-- A binary pulse interval `[start, start + width)` with `width ≥ 1`. -/
structure PulseEvent where
  start : ℕ
  width : ℕ
  width_pos : 0 < width

def PulseEvent.stop (ev : PulseEvent) : ℕ := ev.start + ev.width

/-- Indicator `u(t) ∈ {0, 1}` of a finite sequence of pulses. -/
def pulseTrain {m : ℕ} (evs : Fin m → PulseEvent) (t : ℕ) : ℝ :=
  if ∃ i : Fin m, (evs i).start ≤ t ∧ t < (evs i).stop then 1 else 0

/-- Sorted non-overlapping predicate: `evs i.stop ≤ evs (i+1).start`. -/
def NonOverlapping {m : ℕ} (evs : Fin m → PulseEvent) : Prop :=
  ∀ i j : Fin m, i.val < j.val → (evs i).stop ≤ (evs j).start

/-- Closed-form sparse envelope with optional next-event truncation (`tailCap = min effTail gap`),
matching `_accumulate_sparse_effect_chunk` and `prim_tail_cap` in `long_range.py`. -/
noncomputable def sparseEnvelope {m : ℕ} (evs : Fin m → PulseEvent)
    (ρ : ℝ) (effTail : ℕ) (t : ℕ) : ℝ :=
  ∑ i : Fin m,
    let tailCap :=
      if h : i.val + 1 < m then min effTail ((evs ⟨i.val + 1, h⟩).start - (evs i).stop)
      else effTail
    if (evs i).start ≤ t ∧ t < (evs i).stop then 1
    else if (evs i).stop ≤ t ∧ t < (evs i).stop + tailCap then ρ ^ (t - (evs i).stop + 1)
    else 0

private theorem sparse_tail_disjoint {m : ℕ} {evs : Fin m → PulseEvent}
    (hno : NonOverlapping evs) {i j : Fin m} (hlt : i.val < j.val) :
    let tailCapI :=
      if h : i.val + 1 < m then min effTail ((evs ⟨i.val + 1, h⟩).start - (evs i).stop)
      else effTail
    (evs i).stop + tailCapI ≤ (evs j).start := by
  have hi1 : i.val + 1 < m := by omega
  dsimp only
  simp only [hi1, ↓reduceDIte]
  have h1 : (evs i).stop ≤ (evs ⟨i.val + 1, hi1⟩).start := hno i ⟨i.val + 1, hi1⟩ (by simp)
  have h2 : min effTail ((evs ⟨i.val + 1, hi1⟩).start - (evs i).stop) ≤
      (evs ⟨i.val + 1, hi1⟩).start - (evs i).stop := min_le_right _ _
  have h3 : (evs ⟨i.val + 1, hi1⟩).start ≤ (evs j).start := by
    by_cases heq : i.val + 1 = j.val
    · have : (⟨i.val + 1, hi1⟩ : Fin m) = j := Fin.ext heq
      rw [this]
    · have hj : (evs ⟨i.val + 1, hi1⟩).stop ≤ (evs j).start := hno ⟨i.val + 1, hi1⟩ j (by simp only; omega)
      exact le_trans (Nat.le_add_right _ _) hj
  omega

/-- Exact state invariant linking `envelopeRun` to `(sparseEnvelope, zeroRun)` on sorted
non-overlapping binary pulse trains (covering both full `effTail` gaps and truncated `prim_tail_cap`). -/
theorem envelopeRun_eq_sparseEnvelope {m : ℕ} (evs : Fin m → PulseEvent)
    (hno : NonOverlapping evs) (ρ : ℝ) (effTail : ℕ) (n : ℕ) :
    (envelopeRun effTail ρ (pulseTrain evs) 0 0 n).1 =
      (match n with | 0 => 0 | t + 1 => sparseEnvelope evs ρ effTail t) ∧
    (n = 0 → (envelopeRun effTail ρ (pulseTrain evs) 0 0 n).2 = 0) ∧
    (∀ t, n = t + 1 →
      (∀ i : Fin m, (evs i).start ≤ t → t < (evs i).stop →
        (envelopeRun effTail ρ (pulseTrain evs) 0 0 n).2 = 0) ∧
      (∀ i : Fin m, (evs i).stop ≤ t →
        (∀ j : Fin m, (evs j).start ≤ t → j.val ≤ i.val) →
        (envelopeRun effTail ρ (pulseTrain evs) 0 0 n).2 = t - (evs i).stop + 1) ∧
      ((∀ i : Fin m, t < (evs i).start) →
        (envelopeRun effTail ρ (pulseTrain evs) 0 0 n).2 = t + 1)) := by
  have hclip0 : clip 0 1 |(0 : ℝ)| = 0 := by norm_num [clip]
  have hsparse_single : ∀ (t : ℕ) (i : Fin m),
      ((evs i).start ≤ t ∧ t < (evs i).stop →
        sparseEnvelope evs ρ effTail t = 1) ∧
      ((evs i).stop ≤ t ∧
        (∀ j : Fin m, (evs j).start ≤ t → j.val ≤ i.val) →
        sparseEnvelope evs ρ effTail t =
          if t - (evs i).stop + 1 ≤ effTail then ρ ^ (t - (evs i).stop + 1) else 0) := by
    intro t i
    constructor
    · rintro ⟨hs, he⟩
      unfold sparseEnvelope
      rw [Finset.sum_eq_single i]
      · simp [hs, he]
      · intro j _ hji
        have hlt_or : j.val < i.val ∨ i.val < j.val :=
          Nat.lt_or_gt_of_ne (fun h => hji (Fin.ext h))
        rcases hlt_or with hlt | hgt
        · have htd := sparse_tail_disjoint (effTail := effTail) hno hlt
          dsimp only at htd
          have hlt_i : (evs i).start < (evs i).stop := by
            unfold PulseEvent.stop; have := (evs i).width_pos; omega
          have h1 : ¬ ((evs j).start ≤ t ∧ t < (evs j).stop) := by
            have hs_stop := hno j i hlt; omega
          have h2 : ¬ ((evs j).stop ≤ t ∧
              t < (evs j).stop + (if h : j.val + 1 < m then
                min effTail ((evs ⟨j.val + 1, h⟩).start - (evs j).stop) else effTail)) := by
            omega
          rw [ite_eq_right h1, ite_eq_right h2]
        · have hs_stop := hno i j hgt
          have h1 : ¬ ((evs j).start ≤ t ∧ t < (evs j).stop) := by omega
          have h2 : ¬ ((evs j).stop ≤ t ∧
              t < (evs j).stop + (if h : j.val + 1 < m then
                min effTail ((evs ⟨j.val + 1, h⟩).start - (evs j).stop) else effTail)) := by
            have hlt_j : (evs j).start ≤ (evs j).stop := Nat.le_add_right _ _
            omega
          rw [ite_eq_right h1, ite_eq_right h2]
      · intro h; exact absurd (Finset.mem_univ i) h
    · rintro ⟨hstop, hlast⟩
      unfold sparseEnvelope
      rw [Finset.sum_eq_single i]
      · have hnot_in : ¬ ((evs i).start ≤ t ∧ t < (evs i).stop) := by omega
        simp only [hnot_in, ↓reduceIte]
        have hnext_cond : ∀ (h : i.val + 1 < m), t < (evs ⟨i.val + 1, h⟩).start := by
          intro h
          by_contra hge
          push Not at hge
          have hle : (⟨i.val + 1, h⟩ : Fin m).val ≤ i.val := hlast ⟨i.val + 1, h⟩ hge
          dsimp only at hle
          omega
        by_cases hhi : i.val + 1 < m
        · have htlt := hnext_cond hhi
          have hcond_eq :
              ((evs i).stop ≤ t ∧ t < (evs i).stop + min effTail ((evs ⟨i.val + 1, hhi⟩).start - (evs i).stop)) ↔
                (t - (evs i).stop + 1 ≤ effTail) := by omega
          simp only [hhi, ↓reduceDIte, hcond_eq]
        · have hcond_eq :
              ((evs i).stop ≤ t ∧ t < (evs i).stop + effTail) ↔
                (t - (evs i).stop + 1 ≤ effTail) := by omega
          simp only [hhi, ↓reduceDIte, hcond_eq]
      · intro j _ hji
        have hlt_or : j.val < i.val ∨ i.val < j.val :=
          Nat.lt_or_gt_of_ne (fun h => hji (Fin.ext h))
        rcases hlt_or with hlt | hgt
        · have htd := sparse_tail_disjoint (effTail := effTail) hno hlt
          dsimp only at htd
          have hs_stop := hno j i hlt
          have hlt_i : (evs i).start < (evs i).stop := by
            unfold PulseEvent.stop; have := (evs i).width_pos; omega
          have h1 : ¬ ((evs j).start ≤ t ∧ t < (evs j).stop) := by omega
          have h2 : ¬ ((evs j).stop ≤ t ∧
              t < (evs j).stop + (if h : j.val + 1 < m then
                min effTail ((evs ⟨j.val + 1, h⟩).start - (evs j).stop) else effTail)) := by
            omega
          rw [ite_eq_right h1, ite_eq_right h2]
        · have hnot_le : ¬ (evs j).start ≤ t := by
            intro hsj; have := hlast j hsj; omega
          have hlt_j : (evs j).start ≤ (evs j).stop := Nat.le_add_right _ _
          have h1 : ¬ ((evs j).start ≤ t ∧ t < (evs j).stop) := by omega
          have h2 : ¬ ((evs j).stop ≤ t ∧
              t < (evs j).stop + (if h : j.val + 1 < m then
                min effTail ((evs ⟨j.val + 1, h⟩).start - (evs j).stop) else effTail)) := by
            omega
          rw [ite_eq_right h1, ite_eq_right h2]
      · intro h; exact absurd (Finset.mem_univ i) h
  have hsparse_none : ∀ t : ℕ, (∀ i : Fin m, t < (evs i).start) →
      sparseEnvelope evs ρ effTail t = 0 := by
    intro t hall
    unfold sparseEnvelope
    refine Finset.sum_eq_zero fun i _ => ?_
    have hlt_i : (evs i).start ≤ (evs i).stop := Nat.le_add_right _ _
    have h1 := hall i
    have hc1 : ¬ ((evs i).start ≤ t ∧ t < (evs i).stop) := by omega
    have hc2 : ¬ ((evs i).stop ≤ t ∧
        t < (evs i).stop + (if h : i.val + 1 < m then
          min effTail ((evs ⟨i.val + 1, h⟩).start - (evs i).stop) else effTail)) := by
      omega
    rw [ite_eq_right hc1, ite_eq_right hc2]
  induction n with
  | zero =>
    refine ⟨rfl, fun _ => rfl, fun _ h => by omega⟩
  | succ t ih =>
    rcases ih with ⟨ihEnv, ihZ0, ihZt⟩
    have hstep_eq : envelopeRun effTail ρ (pulseTrain evs) 0 0 (t + 1) =
        envStep effTail ρ (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).1
          (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).2 (pulseTrain evs t) := rfl
    by_cases hhit : ∃ i : Fin m, (evs i).start ≤ t ∧ t < (evs i).stop
    · rcases hhit with ⟨i, hs, he⟩
      have hu : pulseTrain evs t = 1 := by simp [pulseTrain, show ∃ k, (evs k).start ≤ t ∧ t < (evs k).stop from ⟨i, hs, he⟩]
      have hst : envelopeRun effTail ρ (pulseTrain evs) 0 0 (t + 1) = (1, 0) := by
        rw [hstep_eq, hu]
        have hclip1' : clip 0 1 (1 : ℝ) = 1 := by norm_num [clip]
        simp [envStep, zeroRunStep, hclip1']
      rw [hst]
      refine ⟨((hsparse_single t i).1 ⟨hs, he⟩).symm, fun h => by omega, ?_⟩
      intro t' ht'
      have hte : t' = t := by omega
      subst hte
      refine ⟨fun _ _ _ => rfl, fun j hstop hlast => ?_, fun hall => ?_⟩
      · have hile : i.val ≤ j.val := hlast i hs
        by_cases heq : j.val = i.val
        · have : j = i := Fin.ext heq; subst this; omega
        · have hlt : i.val < j.val := by omega
          have hji := hno i j hlt
          have hle_j : (evs j).start ≤ t' := le_trans (Nat.le_add_right _ _) hstop
          exact absurd (show (evs j).start < (evs j).start by omega) (Nat.lt_irrefl _)
      · exfalso; have := hall i; omega
    · have hu : pulseTrain evs t = 0 := by simp [pulseTrain, hhit]
      by_cases hany : ∃ i : Fin m, (evs i).start ≤ t
      · -- There is a latest pulse `i` with `start i ≤ t` (and since ¬hhit, `stop i ≤ t`).
        let S : Finset (Fin m) := Finset.univ.filter fun i => (evs i).start ≤ t
        have hSne : S.Nonempty := by
          rcases hany with ⟨i, hi⟩; exact ⟨i, by simp [S, hi]⟩
        let i : Fin m := S.max' hSne
        have hi_mem : i ∈ S := Finset.max'_mem S hSne
        have hi_start : (evs i).start ≤ t := (Finset.mem_filter.mp hi_mem).2
        have hlast : ∀ j : Fin m, (evs j).start ≤ t → j.val ≤ i.val := by
          intro j hj
          exact Finset.le_max' S j (by simp [S, hj])
        have hi_stop : (evs i).stop ≤ t := by
          by_contra hlt; push Not at hlt; exact hhit ⟨i, hi_start, hlt⟩
        have hprev_cases : t = (evs i).stop ∨ (evs i).stop < t :=
          (eq_or_lt_of_le hi_stop).imp Eq.symm id
        have hz_prev_and_env :
            (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).2 = t - (evs i).stop ∧
            (t - (evs i).stop ≤ effTail →
              (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).1 =
                if t = (evs i).stop then 1 else ρ ^ (t - (evs i).stop)) := by
          cases t with
          | zero =>
            have hstop0 : (evs i).stop = 0 := by omega
            have hwp := (evs i).width_pos
            unfold PulseEvent.stop at hstop0
            omega
          | succ t' =>
            have ht'_z := ihZt t' rfl
            rcases hprev_cases with heq | hgt
            · have hin : (evs i).start ≤ t' ∧ t' < (evs i).stop := by
                have := (evs i).width_pos; unfold PulseEvent.stop at *; omega
              refine ⟨by rw [ht'_z.1 i hin.1 hin.2]; omega, fun _ => ?_⟩
              rw [ihEnv]; dsimp only
              rw [(hsparse_single t' i).1 hin]; simp [heq]
            · have hstop' : (evs i).stop ≤ t' := by omega
              have hlast' : ∀ j : Fin m, (evs j).start ≤ t' → j.val ≤ i.val :=
                fun j hj => hlast j (by omega)
              refine ⟨by rw [ht'_z.2.1 i hstop' hlast']; omega, fun hle => ?_⟩
              rw [ihEnv]; dsimp only
              rw [(hsparse_single t' i).2 ⟨hstop', hlast'⟩]
              have hle' : t' - (evs i).stop + 1 ≤ effTail := by omega
              have hne : t' + 1 ≠ (evs i).stop := by omega
              have hexp : t' - (evs i).stop + 1 = t' + 1 - (evs i).stop := by omega
              rw [ite_eq_left hle', ite_eq_right hne, hexp]
        have hz_eq : zeroRunStep (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).2 0 =
            t - (evs i).stop + 1 := by
          simp [zeroRunStep, hz_prev_and_env.1]
        have hrun_eq : envelopeRun effTail ρ (pulseTrain evs) 0 0 (t + 1) =
            (if t - (evs i).stop + 1 ≤ effTail then ρ ^ (t - (evs i).stop + 1) else 0,
             t - (evs i).stop + 1) := by
          rw [hstep_eq, hu]
          unfold envStep
          dsimp only
          rw [hz_eq, hz_prev_and_env.1, hclip0]
          by_cases hle : t - (evs i).stop + 1 ≤ effTail
          · have hn1 : ¬ (t - (evs i).stop > effTail) := by omega
            have hn2 : ¬ (t - (evs i).stop + 1 > effTail) := by omega
            simp only [hle, hn1, hn2, or_self, ↓reduceIte]
            have henv_prev := hz_prev_and_env.2 (by omega)
            rw [henv_prev]
            rcases hprev_cases with heq | hgt
            · simp [heq]
            · have hne : t ≠ (evs i).stop := by omega
              simp only [hne, ↓reduceIte]
              have hpow : ρ ^ (t - (evs i).stop + 1) = ρ * ρ ^ (t - (evs i).stop) := by
                rw [pow_succ']
              ext <;> simp [hpow]
          · have hgt2 : t - (evs i).stop + 1 > effTail := by omega
            simp [hle, hgt2]
        rw [hrun_eq]
        refine ⟨((hsparse_single t i).2 ⟨hi_stop, hlast⟩).symm, fun h => by omega, ?_⟩
        intro t' ht'
        have hte : t' = t := by omega
        subst hte
        refine ⟨fun j hs he => absurd ⟨j, hs, he⟩ hhit, fun j hstopj hlastj => ?_, fun hall => by
          exfalso; exact absurd hi_start (not_le_of_gt (hall i))⟩
        have hji : j = i := Fin.ext (le_antisymm (hlast j (le_trans (Nat.le_add_right _ _) hstopj))
          (hlastj i hi_start))
        rw [hji]
      · push Not at hany
        have hz_prev : (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).2 = t := by
          cases t with
          | zero => exact ihZ0 rfl
          | succ t' => exact (ihZt t' rfl).2.2 (fun i => by have := hany i; omega)
        have henv_prev : (envelopeRun effTail ρ (pulseTrain evs) 0 0 t).1 = 0 := by
          cases t with
          | zero => exact ihEnv
          | succ t' =>
            rw [ihEnv]
            exact hsparse_none t' (fun i => by have := hany i; omega)
        have hrun_eq : envelopeRun effTail ρ (pulseTrain evs) 0 0 (t + 1) = (0, t + 1) := by
          rw [hstep_eq, hu]
          unfold envStep
          dsimp only
          rw [hz_prev, henv_prev, hclip0]
          simp [zeroRunStep]
        rw [hrun_eq]
        refine ⟨(hsparse_none t hany).symm, fun h => by omega, ?_⟩
        intro t' ht'
        have hte : t' = t := by omega
        subst hte
        refine ⟨fun j hs _ => by exfalso; have := hany j; omega,
          fun j hstopj _ => by
            exfalso
            have := hany j
            have := (evs j).width_pos
            unfold PulseEvent.stop at hstopj
            omega,
          fun _ => rfl⟩

/-- Exact sparse-vs-dense parity certifying the factual/intervention splice in
`LongRangePrecedentNode`: `_causal_envelope_scan_f64` equals closed-form `sparseEnvelope`
on every sorted non-overlapping binary pulse train (both with full `effTail` gaps and with
`prim_tail_cap` truncation up to `effTail`). -/
theorem causalEnvelopeScan_eq_sparseEnvelope {m : ℕ} (evs : Fin m → PulseEvent)
    (hno : NonOverlapping evs) (ρ : ℝ) (effTail : ℕ) {n t : ℕ} (ht : t < n) :
    causalEnvelopeScan (pulseTrain evs) ρ 0 0 effTail n t =
      sparseEnvelope evs ρ effTail t := by
  rw [causalEnvelopeScan_eq_envelopeRun (pulseTrain evs) ρ 0 0 effTail ht]
  exact (envelopeRun_eq_sparseEnvelope evs hno ρ effTail (t + 1)).1

/-- Corollary for the full-gap regime (`evs (i+1).start ≥ evs i.stop + effTail`):
`tailCap = effTail` for every event slot, with zero truncation. -/
theorem sparseEnvelope_full_gap {m : ℕ} (evs : Fin m → PulseEvent)
    (hgap : ∀ i : Fin m, ∀ h : i.val + 1 < m,
      (evs i).stop + effTail ≤ (evs ⟨i.val + 1, h⟩).start)
    (ρ : ℝ) (t : ℕ) :
    sparseEnvelope evs ρ effTail t =
      ∑ i : Fin m,
        if (evs i).start ≤ t ∧ t < (evs i).stop then 1
        else if (evs i).stop ≤ t ∧ t < (evs i).stop + effTail then ρ ^ (t - (evs i).stop + 1)
        else 0 := by
  unfold sparseEnvelope
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i.val + 1 < m
  · have hle : effTail ≤ (evs ⟨i.val + 1, h⟩).start - (evs i).stop := by
      have := hgap i h; omega
    simp [h, min_eq_left hle]
  · simp [h]

/-- Effective truncated tail length for slot `i` matching `prim_tail_cap` in `long_range.py`. -/
def slotTailCap {m : ℕ} (evs : Fin m → PulseEvent) (effTail : ℕ) (i : Fin m) : ℕ :=
  if h : i.val + 1 < m then min effTail ((evs ⟨i.val + 1, h⟩).start - (evs i).stop)
  else effTail

/-- Exact per-slot parity helper: on non-overlapping pulses, at most one slot is in pulse. -/
private theorem pulseTrain_eq_sum_indicators {m : ℕ} (evs : Fin m → PulseEvent)
    (hno : NonOverlapping evs) (t : ℕ) :
    pulseTrain evs t = ∑ i : Fin m, if (evs i).start ≤ t ∧ t < (evs i).stop then (1 : ℝ) else 0 := by
  by_cases hhit : ∃ i : Fin m, (evs i).start ≤ t ∧ t < (evs i).stop
  · rcases hhit with ⟨i, hs, he⟩
    have hpt : pulseTrain evs t = 1 := by simp [pulseTrain, show ∃ k, (evs k).start ≤ t ∧ t < (evs k).stop from ⟨i, hs, he⟩]
    rw [hpt, Finset.sum_eq_single i]
    · simp [hs, he]
    · intro j _ hji
      rcases Nat.lt_or_gt_of_ne (fun h => hji (Fin.ext h)) with hlt | hgt
      · have := hno j i hlt
        exact ite_eq_right (by omega)
      · have := hno i j hgt
        exact ite_eq_right (by omega)
    · intro h; exact absurd (Finset.mem_univ i) h
  · have hpt : pulseTrain evs t = 0 := by simp [pulseTrain, hhit]
    rw [hpt]
    symm
    refine Finset.sum_eq_zero fun i _ => ite_eq_right (fun hi => hhit ⟨i, hi⟩)

/-- Exact mode-by-mode parity between the dense causal envelope scan formulas and the closed-form
slot accumulation sums/products in `_accumulate_sparse_effect_chunk` for all four
`LongRangePrecedentNode` effect modes (`step_shift`, `exp_decay`, `rebound_pulse`,
`multiplicative_dip`) at any `t < n`. -/
theorem effect_modes_sparse_eq_dense {m : ℕ} (evs : Fin m → PulseEvent)
    (hno : NonOverlapping evs) (ρ signedAmp reboundFrac dipSignedAlpha : ℝ)
    (effTail : ℕ) {n t : ℕ} (ht : t < n) :
    let u := pulseTrain evs t
    let envScan := causalEnvelopeScan (pulseTrain evs) ρ 0 0 effTail n t
    let inPulse (i : Fin m) : Prop := (evs i).start ≤ t ∧ t < (evs i).stop
    let inTail (i : Fin m) : Prop :=
      (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
    signedAmp * u = (∑ i : Fin m, if inPulse i then signedAmp else 0) ∧
      signedAmp * envScan = (∑ i : Fin m,
        if inPulse i then signedAmp
        else if inTail i then signedAmp * ρ ^ (t - (evs i).stop + 1)
        else 0) ∧
      signedAmp * (u - reboundFrac * (envScan - u)) = (∑ i : Fin m,
        if inPulse i then signedAmp
        else if inTail i then -signedAmp * reboundFrac * ρ ^ (t - (evs i).stop + 1)
        else 0) ∧
      1 + clip (-0.7) 1.5 (dipSignedAlpha * u) = (∏ i : Fin m,
        if inPulse i then 1 + clip (-0.7) 1.5 dipSignedAlpha else 1) := by
  have henv := causalEnvelopeScan_eq_sparseEnvelope evs hno ρ effTail ht
  have hu_sum := pulseTrain_eq_sum_indicators evs hno t
  have hclip0 : clip (-0.7) 1.5 (0 : ℝ) = 0 := clip_eq_self (by norm_num) (by norm_num)
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hu_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs <;> ring
  · rw [henv]
    have hsp : sparseEnvelope evs ρ effTail t =
        ∑ i : Fin m,
          if (evs i).start ≤ t ∧ t < (evs i).stop then 1
          else if (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
          then ρ ^ (t - (evs i).stop + 1) else 0 := rfl
    rw [hsp, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hp : (evs i).start ≤ t ∧ t < (evs i).stop
    · simp [hp]
    · by_cases htl : (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
      · simp [hp, htl]
      · simp [hp, htl]
  · rw [henv, hu_sum]
    have hsp : sparseEnvelope evs ρ effTail t =
        ∑ i : Fin m,
          if (evs i).start ≤ t ∧ t < (evs i).stop then 1
          else if (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
          then ρ ^ (t - (evs i).stop + 1) else 0 := rfl
    rw [hsp]
    have hcomb :
        (∑ i : Fin m, if (evs i).start ≤ t ∧ t < (evs i).stop then (1 : ℝ) else 0) -
          reboundFrac * ((∑ i : Fin m,
              if (evs i).start ≤ t ∧ t < (evs i).stop then 1
              else if (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
              then ρ ^ (t - (evs i).stop + 1) else 0) -
            (∑ i : Fin m, if (evs i).start ≤ t ∧ t < (evs i).stop then (1 : ℝ) else 0)) =
        ∑ i : Fin m,
          if (evs i).start ≤ t ∧ t < (evs i).stop then 1
          else if (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
          then -reboundFrac * ρ ^ (t - (evs i).stop + 1) else 0 := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hp : (evs i).start ≤ t ∧ t < (evs i).stop
      · simp [hp]
      · by_cases htl : (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
        · simp [hp, htl]
        · simp [hp, htl]
    rw [hcomb, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hp : (evs i).start ≤ t ∧ t < (evs i).stop
    · simp [hp]
    · by_cases htl : (evs i).stop ≤ t ∧ t < (evs i).stop + slotTailCap evs effTail i
      · simp [hp, htl]; ring
      · simp [hp, htl]
  · by_cases hhit : ∃ i : Fin m, (evs i).start ≤ t ∧ t < (evs i).stop
    · rcases hhit with ⟨i, hs, he⟩
      have hpt : pulseTrain evs t = 1 := by simp [pulseTrain, show ∃ k, (evs k).start ≤ t ∧ t < (evs k).stop from ⟨i, hs, he⟩]
      rw [hpt, mul_one, Finset.prod_eq_single i]
      · simp [hs, he]
      · intro j _ hji
        rcases Nat.lt_or_gt_of_ne (fun h => hji (Fin.ext h)) with hlt | hgt
        · have := hno j i hlt
          exact ite_eq_right (by omega)
        · have := hno i j hgt
          exact ite_eq_right (by omega)
      · intro h; exact absurd (Finset.mem_univ i) h
    · have hpt : pulseTrain evs t = 0 := by simp [pulseTrain, hhit]
      rw [hpt, mul_zero, hclip0, add_zero]
      symm
      exact Finset.prod_eq_one fun i _ => ite_eq_right (fun hi => hhit ⟨i, hi⟩)

/-! ### 3. Slot accumulation order-independence & multiplicative dip bounds -/

/-- Separate additive/multiplicative accumulation `(y + ∑_i A_i) · ∏_j M_j` is invariant under
arbitrary slot permutations `σ : Equiv.Perm (Fin S)`. -/
theorem slot_accum_perm_invariant {S : ℕ} (y : ℝ) (addSlots mulSlots : Fin S → ℝ)
    (σ : Equiv.Perm (Fin S)) :
    (y + ∑ i : Fin S, addSlots (σ i)) * (∏ j : Fin S, mulSlots (σ j)) =
      (y + ∑ i : Fin S, addSlots i) * (∏ j : Fin S, mulSlots j) := by
  rw [Equiv.sum_comp σ addSlots, Equiv.prod_comp σ mulSlots]

/-- Unconditional positivity bound for multiplicative dip factor (`_DIP_CLAMP_LOW = -0.7`,
`_DIP_CLAMP_HIGH = 1.5`). -/
theorem dip_factor_ge_point_three (s α u : ℝ) :
    0.3 ≤ 1 + clip (-0.7) 1.5 (s * α * u) ∧ 0 < 1 + clip (-0.7) 1.5 (s * α * u) := by
  have hlo : (-0.7 : ℝ) ≤ clip (-0.7) 1.5 (s * α * u) :=
    lo_le_clip (by norm_num) (s * α * u)
  constructor <;> linarith

/-- Zero saturation whenever `0 ≤ α ≤ 0.7`, `s ∈ {-1, 1}`, and `0 ≤ u ≤ 1`. -/
theorem dip_factor_exact_no_saturation {s α u : ℝ}
    (hs : s = -1 ∨ s = 1) (hα0 : 0 ≤ α) (hα1 : α ≤ 0.7) (hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    1 + clip (-0.7) 1.5 (s * α * u) = 1 + s * α * u := by
  rcases hs with rfl | rfl
  · have hlo : (-0.7 : ℝ) ≤ -1 * α * u := by nlinarith
    have hhi : -1 * α * u ≤ 1.5 := by nlinarith
    rw [clip_eq_self hlo hhi]
  · have hlo : (-0.7 : ℝ) ≤ 1 * α * u := by nlinarith
    have hhi : 1 * α * u ≤ 1.5 := by nlinarith
    rw [clip_eq_self hlo hhi]

/-- Explicit saturation counterexample: `u = 2, α = 0.55, s = -1` clamps to `0.3 ≠ -0.1`. -/
theorem dip_factor_saturation_counterexample :
    1 + clip (-0.7) 1.5 ((-1 : ℝ) * 0.55 * 2) = 0.3 ∧
      1 + (-1 : ℝ) * 0.55 * 2 = -0.1 ∧
      1 + clip (-0.7) 1.5 ((-1 : ℝ) * 0.55 * 2) ≠ 1 + (-1 : ℝ) * 0.55 * 2 := by
  have hcl : clip (-0.7) 1.5 ((-1 : ℝ) * 0.55 * 2) = -0.7 :=
    clip_eq_lo_of_le (by norm_num) (by norm_num)
  rw [hcl]
  norm_num

/-! ### 4. Separated factual prefix parity theorems -/

/-- `causalEnvelopeScan` on `[0, t₀)` is strictly unaffected by changes on `[t₀, ∞)`. -/
theorem causalEnvelopeScan_prefix_parity {u₁ u₂ : ℕ → ℝ} (ρ envPrev : ℝ) (zPrev effTail : ℕ)
    {n t₀ t : ℕ} (ht : t < n) (hpre : t < t₀)
    (hag : ∀ s, s < t₀ → u₁ s = u₂ s) :
    causalEnvelopeScan u₁ ρ envPrev zPrev effTail n t =
      causalEnvelopeScan u₂ ρ envPrev zPrev effTail n t := by
  rw [causalEnvelopeScan_eq_envelopeRun u₁ ρ envPrev zPrev effTail ht,
    causalEnvelopeScan_eq_envelopeRun u₂ ρ envPrev zPrev effTail ht]
  suffices h : ∀ k, k ≤ t₀ →
      envelopeRun effTail ρ u₁ envPrev zPrev k = envelopeRun effTail ρ u₂ envPrev zPrev k by
    exact congrArg Prod.fst (h (t + 1) (by omega))
  intro k hk
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [envelopeRun]
    rw [ih (by omega), hag k (by omega)]

/-- Exact mode enum mirroring `SUPPORTED_LONG_RANGE_EFFECT_MODES`. -/
inductive LongRangeEffectMode where
  | stepShift
  | expDecay
  | reboundPulse
  | multiplicativeDip
  deriving DecidableEq, Repr

/-- `LongRangePrecedentNode` factual prefix parity across `G` genuine drivers with arbitrary
per-driver modes (`step_shift`, `exp_decay`, `rebound_pulse`, `multiplicative_dip`) combined via
`(yBg + ∑_g add_g) * ∏_g mul_g`. Intervening on `[t₀, ∞)` leaves `y_chunk` identical for `t < t₀`. -/
theorem longRange_prefix_parity {G : ℕ}
    (u₁ u₂ : Fin G → ℕ → ℝ)
    (modes : Fin G → LongRangeEffectMode)
    (yBg : ℕ → ℝ)
    (ρ signedAmp reboundFrac dipSignedAlpha : Fin G → ℝ)
    (effTail : ℕ)
    {n t₀ t : ℕ} (ht : t < n) (hpre : t < t₀)
    (hag : ∀ g s, s < t₀ → u₁ g s = u₂ g s) :
    let addEff (u : Fin G → ℕ → ℝ) (g : Fin G) : ℝ :=
      let env := causalEnvelopeScan (u g) (ρ g) 0 0 effTail n t
      match modes g with
      | .stepShift => signedAmp g * u g t
      | .expDecay => signedAmp g * env
      | .reboundPulse => signedAmp g * (u g t - reboundFrac g * (env - u g t))
      | .multiplicativeDip => 0
    let mulEff (u : Fin G → ℕ → ℝ) (g : Fin G) : ℝ :=
      match modes g with
      | .multiplicativeDip => 1 + clip (-0.7) 1.5 (dipSignedAlpha g * u g t)
      | _ => 1
    (yBg t + ∑ g : Fin G, addEff u₁ g) * (∏ g : Fin G, mulEff u₁ g) =
      (yBg t + ∑ g : Fin G, addEff u₂ g) * (∏ g : Fin G, mulEff u₂ g) := by
  have hadd : ∀ g : Fin G,
      (let env := causalEnvelopeScan (u₁ g) (ρ g) 0 0 effTail n t
       match modes g with
       | .stepShift => signedAmp g * u₁ g t
       | .expDecay => signedAmp g * env
       | .reboundPulse => signedAmp g * (u₁ g t - reboundFrac g * (env - u₁ g t))
       | .multiplicativeDip => 0) =
      (let env := causalEnvelopeScan (u₂ g) (ρ g) 0 0 effTail n t
       match modes g with
       | .stepShift => signedAmp g * u₂ g t
       | .expDecay => signedAmp g * env
       | .reboundPulse => signedAmp g * (u₂ g t - reboundFrac g * (env - u₂ g t))
       | .multiplicativeDip => 0) := by
    intro g
    have he := causalEnvelopeScan_prefix_parity (ρ g) 0 0 effTail ht hpre (hag g)
    have hu := hag g t hpre
    cases modes g <;> simp [he, hu]
  have hmul : ∀ g : Fin G,
      (match modes g with
       | .multiplicativeDip => 1 + clip (-0.7) 1.5 (dipSignedAlpha g * u₁ g t)
       | _ => 1) =
      (match modes g with
       | .multiplicativeDip => 1 + clip (-0.7) 1.5 (dipSignedAlpha g * u₂ g t)
       | _ => 1) := by
    intro g
    have hu := hag g t hpre
    cases modes g <;> simp [hu]
  dsimp only
  have hsum :
      (∑ g : Fin G,
          match modes g with
          | .stepShift => signedAmp g * u₁ g t
          | .expDecay => signedAmp g * causalEnvelopeScan (u₁ g) (ρ g) 0 0 effTail n t
          | .reboundPulse =>
            signedAmp g * (u₁ g t - reboundFrac g * (causalEnvelopeScan (u₁ g) (ρ g) 0 0 effTail n t - u₁ g t))
          | .multiplicativeDip => 0) =
      (∑ g : Fin G,
          match modes g with
          | .stepShift => signedAmp g * u₂ g t
          | .expDecay => signedAmp g * causalEnvelopeScan (u₂ g) (ρ g) 0 0 effTail n t
          | .reboundPulse =>
            signedAmp g * (u₂ g t - reboundFrac g * (causalEnvelopeScan (u₂ g) (ρ g) 0 0 effTail n t - u₂ g t))
          | .multiplicativeDip => 0) :=
    Finset.sum_congr rfl fun g _ => hadd g
  have hprod :
      (∏ g : Fin G,
          match modes g with
          | .multiplicativeDip => 1 + clip (-0.7) 1.5 (dipSignedAlpha g * u₁ g t)
          | _ => 1) =
      (∏ g : Fin G,
          match modes g with
          | .multiplicativeDip => 1 + clip (-0.7) 1.5 (dipSignedAlpha g * u₂ g t)
          | _ => 1) :=
    Finset.prod_congr rfl fun g _ => hmul g
  exact congrArg₂ (· * ·) (congrArg (yBg t + ·) hsum) hprod

/-- `CausalKernelCouplingNode` prefix parity across all 3 modes with **independent** child (`x`),
parent (`p`, `pAd`), and exogenous impulse (`zImp`) streams (note: observation/missingness masks
are not modeled here):
1. multi-tap sparse causal integer taps (`numTaps` weighted parents with `lag k ≥ 1`, divided
   by `tapNorm`),
2. infinite-support exponential `adstock` via `blelloch_affine_scan` (distinct parent `pAd`,
   delay `d ≥ 1`),
3. causal exogenous FIR (`unfold` + `einsum`, tap `j ∈ [0, K)`, distinct `zImp₁`, `zImp₂`). -/
theorem causalKernelCoupling_prefix_parity {numTaps K : ℕ}
    {x₁ x₂ : ℕ → ℝ} {p₁ p₂ : Fin numTaps → ℕ → ℝ} {pAd₁ pAd₂ zImp₁ zImp₂ : ℕ → ℝ}
    (selfW parentBeta lam adGain tapNorm : ℝ)
    (lags : Fin numTaps → ℕ) (w : Fin numTaps → ℝ)
    (d : ℕ) (fir : ℕ → ℝ)
    {T t₀ t : ℕ} (hpre : t < t₀)
    (hx : ∀ s, s < t₀ → x₁ s = x₂ s)
    (hp : ∀ k s, s < t₀ → p₁ k s = p₂ k s)
    (hpAd : ∀ s, s < t₀ → pAd₁ s = pAd₂ s)
    (hz : ∀ s, s < t₀ → zImp₁ s = zImp₂ s) :
    let delayed (p : ℕ → ℝ) (s : ℕ) : ℝ := if d ≤ s then p (s - d) else 0
    let tapOut (x : ℕ → ℝ) (p : Fin numTaps → ℕ → ℝ) : ℝ :=
      selfW * x t + parentBeta *
        ((∑ k : Fin numTaps, if lags k ≤ t then w k * p k (t - lags k) else 0) / tapNorm)
    let adOut (x pAd : ℕ → ℝ) : ℝ :=
      selfW * x t + parentBeta *
        ((hillisSteele (fun s => AffineOp.mk lam ((1 - lam) * delayed pAd s))
          (Nat.clog 2 T) t).eval 0 * adGain)
    let firOut (x zImp : ℕ → ℝ) : ℝ :=
      selfW * x t + parentBeta *
        ∑ j : Fin K, if j.val ≤ t then fir j.val * zImp (t - j.val) else 0
    tapOut x₁ p₁ = tapOut x₂ p₂ ∧ adOut x₁ pAd₁ = adOut x₂ pAd₂ ∧
      firOut x₁ zImp₁ = firOut x₂ zImp₂ := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · rw [hx t hpre]
    have hsum :
        (∑ k : Fin numTaps, if lags k ≤ t then w k * p₁ k (t - lags k) else 0) =
          (∑ k : Fin numTaps, if lags k ≤ t then w k * p₂ k (t - lags k) else 0) := by
      refine Finset.sum_congr rfl fun k _ => ?_
      by_cases hlag : lags k ≤ t
      · simp [hlag, hp k (t - lags k) (by omega)]
      · simp [hlag]
    rw [hsum]
  · rw [hx t hpre]
    have hhs :
        (hillisSteele (fun s => AffineOp.mk lam ((1 - lam) * (if d ≤ s then pAd₁ (s - d) else 0)))
          (Nat.clog 2 T) t) =
        (hillisSteele (fun s => AffineOp.mk lam ((1 - lam) * (if d ≤ s then pAd₂ (s - d) else 0)))
          (Nat.clog 2 T) t) := by
      refine hillisSteele_causal (Nat.clog 2 T) t fun s hs => ?_
      by_cases hd : d ≤ s
      · simp [hd, hpAd (s - d) (by omega)]
      · simp [hd]
    rw [hhs]
  · rw [hx t hpre]
    have hfir :
        (∑ j : Fin K, if j.val ≤ t then fir j.val * zImp₁ (t - j.val) else 0) =
          (∑ j : Fin K, if j.val ≤ t then fir j.val * zImp₂ (t - j.val) else 0) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hj : j.val ≤ t
      · simp [hj, hz (t - j.val) (by omega)]
      · simp [hj]
    rw [hfir]

/-- Windowed sample std over `[start, stop)` used by `CausalLaggedSCMNode` (`0` when empty). -/
noncomputable def windowStd (start stop : ℕ) (x : ℕ → ℝ) : ℝ :=
  let len := stop - start
  if len = 0 then 0
  else
    let mean := (∑ s ∈ Finset.Ico start stop, x s) / (len : ℝ)
    let var := (∑ s ∈ Finset.Ico start stop, (x s - mean) ^ 2) / (len : ℝ)
    Real.sqrt var

/-- Simplified single-layer linear `CausalLaggedSCMNode` update matching Python's exact
variance-stabilization guards (`coupling.py::CausalLaggedSCMNode.forward`): `parentBeta = √(1 - selfW²)`,
`inStd > 1e-4`, `rawStd > 1e-4`, count `≥ 2`, and `scale ∈ [0.25, 4.0]` (fallback `1.0`).
Note: nonlinear/gated mechanisms, multi-parent sums, availability masks, latent drives,
and multi-layer depth induction are outside this single-layer model. -/
noncomputable def scmLayerStep (H matureStart : ℕ) (selfW : ℝ) (lag : ℕ)
    (parent x : ℕ → ℝ) (t : ℕ) : ℝ :=
  let parentBeta := Real.sqrt (1 - selfW ^ 2)
  let rawFn (s : ℕ) : ℝ := selfW * x s + parentBeta * (if lag ≤ s then parent (s - lag) else 0)
  let inStd := windowStd 0 H x
  let rawStd := windowStd matureStart H rawFn
  let scale :=
    if H ≥ 2 ∧ H - matureStart ≥ 2 ∧ inStd > 1e-4 ∧ rawStd > 1e-4
    then clip 0.25 4 (inStd / rawStd)
    else 1
  rawFn t * scale

/-- Exact factual prefix parity for `scmLayerStep` under the explicit precondition
`t₀ ≥ historyLen`. -/
theorem causalLaggedSCM_prefix_parity {H matureStart : ℕ} (selfW : ℝ) (lag : ℕ)
    {p₁ p₂ x₁ x₂ : ℕ → ℝ} {t₀ t : ℕ}
    (ht₀ : H ≤ t₀) (hpre : t < t₀)
    (hp : ∀ s, s < t₀ → p₁ s = p₂ s)
    (hx : ∀ s, s < t₀ → x₁ s = x₂ s) :
    scmLayerStep H matureStart selfW lag p₁ x₁ t =
      scmLayerStep H matureStart selfW lag p₂ x₂ t := by
  have hstd_congr : ∀ {a b : ℕ} {f₁ f₂ : ℕ → ℝ}, b ≤ H →
      (∀ s, s < H → f₁ s = f₂ s) →
      windowStd a b f₁ = windowStd a b f₂ := by
    intro a b f₁ f₂ hb hfg
    unfold windowStd
    dsimp only
    by_cases hlen : b - a = 0
    · simp [hlen]
    · simp only [hlen, ↓reduceIte]
      have hsum : ∑ s ∈ Finset.Ico a b, f₁ s = ∑ s ∈ Finset.Ico a b, f₂ s :=
        Finset.sum_congr rfl fun s hs => hfg s (lt_of_lt_of_le (Finset.mem_Ico.mp hs).2 hb)
      have hvar : ∑ s ∈ Finset.Ico a b,
            (f₁ s - (∑ k ∈ Finset.Ico a b, f₁ k) / ((b - a : ℕ) : ℝ)) ^ 2 =
          ∑ s ∈ Finset.Ico a b,
            (f₂ s - (∑ k ∈ Finset.Ico a b, f₂ k) / ((b - a : ℕ) : ℝ)) ^ 2 := by
        rw [hsum]
        refine Finset.sum_congr rfl fun s hs => ?_
        rw [hfg s (lt_of_lt_of_le (Finset.mem_Ico.mp hs).2 hb)]
      rw [hvar]
  unfold scmLayerStep
  dsimp only
  have hraw_t :
      selfW * x₁ t + Real.sqrt (1 - selfW ^ 2) * (if lag ≤ t then p₁ (t - lag) else 0) =
        selfW * x₂ t + Real.sqrt (1 - selfW ^ 2) * (if lag ≤ t then p₂ (t - lag) else 0) := by
    rw [hx t hpre]
    by_cases hlag : lag ≤ t
    · simp [hlag, hp (t - lag) (by omega)]
    · simp [hlag]
  have hraw_pre : ∀ s, s < H →
      selfW * x₁ s + Real.sqrt (1 - selfW ^ 2) * (if lag ≤ s then p₁ (s - lag) else 0) =
        selfW * x₂ s + Real.sqrt (1 - selfW ^ 2) * (if lag ≤ s then p₂ (s - lag) else 0) := by
    intro s hs
    have hst : s < t₀ := lt_of_lt_of_le hs ht₀
    rw [hx s hst]
    by_cases hlag : lag ≤ s
    · simp [hlag, hp (s - lag) (by omega)]
    · simp [hlag]
  rw [hraw_t, hstd_congr le_rfl (fun s hs => hx s (lt_of_lt_of_le hs ht₀)),
    hstd_congr le_rfl hraw_pre]

/-- Python-reachable counterexample showing why `t₀ < historyLen` breaks `CausalLaggedSCMNode`
prefix parity via prefix-`H` variance stabilization: `H = 2, matureStart = 0, selfW = 3/5 ∈ [0, 1),
parentBeta = √(1 - (3/5)²) = 4/5, lag = 1, p = [5, 0]`, `x₁ = [1, 1]` vs `x₂ = [1, 5]`.
`x₁` falls back to `scale = 1` (`inStd = 0 ≤ 1e-4`), yielding `out₁(0) = 3/5 = 0.6`, whereas `x₂`
has `inStd = 2, rawStd = 16/5 = 3.2`, so `scale = 5/8 ∈ [0.25, 4]`, yielding `out₂(0) = 3/8 = 0.375`. -/
theorem causalLaggedSCM_prefix_counterexample :
    let x₁ : ℕ → ℝ := fun _ => 1
    let x₂ : ℕ → ℝ := fun t => if t = 1 then 5 else 1
    let p : ℕ → ℝ := fun t => if t = 0 then 5 else 0
    (0 ≤ (3 / 5 : ℝ) ∧ (3 / 5 : ℝ) < 1) ∧
      (∀ s, s < 1 → x₁ s = x₂ s) ∧
      scmLayerStep 2 0 (3 / 5) 1 p x₁ 0 = 3 / 5 ∧
      scmLayerStep 2 0 (3 / 5) 1 p x₂ 0 = 3 / 8 ∧
      scmLayerStep 2 0 (3 / 5) 1 p x₁ 0 ≠ scmLayerStep 2 0 (3 / 5) 1 p x₂ 0 := by
  have hbeta : Real.sqrt (1 - (3 / 5 : ℝ) ^ 2) = 4 / 5 := by
    rw [show (1 - (3 / 5 : ℝ) ^ 2) = (4 / 5 : ℝ) ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 4 / 5)]
  have hico2 : Finset.Ico 0 2 = ({0, 1} : Finset ℕ) := by decide
  have hx1_std : windowStd 0 2 (fun _ : ℕ => (1 : ℝ)) = 0 := by
    norm_num [windowStd, hico2]
  have hx2_std : windowStd 0 2 (fun t : ℕ => if t = 1 then (5 : ℝ) else 1) = 2 := by
    norm_num [windowStd, hico2]
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
  have hraw2_std : windowStd 0 2 (fun s : ℕ =>
      (3 / 5 : ℝ) * (if s = 1 then 5 else 1) +
        (4 / 5 : ℝ) * (if 1 ≤ s then (if s - 1 = 0 then 5 else 0) else 0)) = 16 / 5 := by
    norm_num [windowStd, hico2]
    rw [show (256 : ℝ) = 16 ^ 2 by norm_num, show (25 : ℝ) = 5 ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 16), Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 5)]
  have hclip_val : clip 0.25 4 ((2 : ℝ) / (16 / 5 : ℝ)) = 5 / 8 := by
    norm_num [clip]
  have h1 : scmLayerStep 2 0 (3 / 5) 1 (fun t => if t = 0 then 5 else 0) (fun _ => 1) 0 = 3 / 5 := by
    unfold scmLayerStep
    dsimp only
    rw [hbeta, hx1_std]
    norm_num
  have h2 : scmLayerStep 2 0 (3 / 5) 1 (fun t => if t = 0 then 5 else 0)
      (fun t => if t = 1 then 5 else 1) 0 = 3 / 8 := by
    unfold scmLayerStep
    dsimp only
    rw [hbeta, hx2_std, hraw2_std, hclip_val]
    norm_num
  refine ⟨by norm_num, fun s hs => by interval_cases s; simp, h1, h2, ?_⟩
  rw [h1, h2]
  norm_num

/-! ### 5. `CausalTimeWarpView` laws & compositional metadata counterexample -/

/-- Mirror of `aiono/views/v2_views.py::CausalTimeWarpView`:
`τ(0) = 0`, `τ(t) = clip (max 0 (t - maxLag)) t (∑_{s < t} dtau s)`. -/
noncomputable def causalWarpTau (maxLag : ℝ) (dtau : ℕ → ℝ) (t : ℕ) : ℝ :=
  if t = 0 then 0
  else clip (max 0 ((t : ℝ) - maxLag)) (t : ℝ) (∑ s ∈ Finset.range t, dtau s)

theorem causalWarpTau_zero (maxLag : ℝ) (dtau : ℕ → ℝ) :
    causalWarpTau maxLag dtau 0 = 0 := by
  simp [causalWarpTau]

theorem causalWarpTau_bounds {maxLag : ℝ} (hml : 0 ≤ maxLag) (dtau : ℕ → ℝ) (t : ℕ) :
    max 0 ((t : ℝ) - maxLag) ≤ causalWarpTau maxLag dtau t ∧
      causalWarpTau maxLag dtau t ≤ (t : ℝ) := by
  unfold causalWarpTau
  by_cases ht : t = 0
  · simp [ht, hml]
  · simp only [ht, ↓reduceIte]
    have hord : max 0 ((t : ℝ) - maxLag) ≤ (t : ℝ) := max_le (Nat.cast_nonneg t) (by linarith)
    exact ⟨lo_le_clip hord _, clip_le_hi _ _ _⟩

theorem causalWarpTau_monotone {maxLag : ℝ} (hml : 0 ≤ maxLag) {dtau : ℕ → ℝ}
    (hnn : ∀ s, 0 ≤ dtau s) : Monotone (causalWarpTau maxLag dtau) := by
  intro t₁ t₂ hle
  by_cases h1 : t₁ = 0
  · rw [h1, causalWarpTau_zero]
    exact le_trans (le_max_left 0 _) (causalWarpTau_bounds hml dtau t₂).1
  · have h2 : t₂ ≠ 0 := by omega
    simp only [causalWarpTau, h1, h2, ↓reduceIte]
    have ht_le : (t₁ : ℝ) ≤ (t₂ : ℝ) := Nat.cast_le.mpr hle
    have hlo_le : max 0 ((t₁ : ℝ) - maxLag) ≤ max 0 ((t₂ : ℝ) - maxLag) :=
      max_le_max_left 0 (by linarith)
    have hsum_le : ∑ s ∈ Finset.range t₁, dtau s ≤ ∑ s ∈ Finset.range t₂, dtau s :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hle) (fun s _ _ => hnn s)
    unfold clip
    exact min_le_min ht_le (max_le_max hlo_le hsum_le)

theorem causalWarpTau_identity {maxLag : ℝ} (hml : 0 ≤ maxLag) {dtau : ℕ → ℝ}
    (hone : ∀ s, dtau s = 1) (t : ℕ) :
    causalWarpTau maxLag dtau t = (t : ℝ) := by
  unfold causalWarpTau
  by_cases ht : t = 0
  · simp [ht]
  · simp only [ht, ↓reduceIte]
    have hsum : ∑ s ∈ Finset.range t, dtau s = (t : ℝ) := by
      simp [hone]
    rw [hsum]
    have hlo : max 0 ((t : ℝ) - maxLag) ≤ (t : ℝ) := max_le (Nat.cast_nonneg t) (by linarith)
    exact clip_eq_self hlo le_rfl

/-- Interpolation kernel used by `CausalTimeWarpView` (discrete channels use `floor` only;
continuous channels linearly interpolate between `floor` and `ceil`). -/
noncomputable def warpInterp (isDiscrete : Bool) (x : ℕ → ℝ) (tau : ℝ) : ℝ :=
  let fi := Nat.floor tau
  let ci := Nat.ceil tau
  let frac := clip 0 1 (tau - (fi : ℝ))
  if isDiscrete then x fi else (1 - frac) * x fi + frac * x ci

/-- Strict backward causality of `CausalTimeWarpView`: at every step `t`, `warpInterp` reads only
indices `s ≤ t` (and only `x 0` at `t = 0`). -/
theorem warpInterp_causal {maxLag : ℝ} (hml : 0 ≤ maxLag) (dtau : ℕ → ℝ)
    (isDiscrete : Bool) {x₁ x₂ : ℕ → ℝ} (t : ℕ)
    (hag : ∀ s, s ≤ t → x₁ s = x₂ s) :
    Nat.floor (causalWarpTau maxLag dtau t) ≤ t ∧
      Nat.ceil (causalWarpTau maxLag dtau t) ≤ t ∧
      warpInterp isDiscrete x₁ (causalWarpTau maxLag dtau t) =
        warpInterp isDiscrete x₂ (causalWarpTau maxLag dtau t) := by
  have hle : causalWarpTau maxLag dtau t ≤ (t : ℝ) := (causalWarpTau_bounds hml dtau t).2
  have hfl : Nat.floor (causalWarpTau maxLag dtau t) ≤ t := Nat.floor_le_of_le hle
  have hcl : Nat.ceil (causalWarpTau maxLag dtau t) ≤ t := Nat.ceil_le.mpr hle
  refine ⟨hfl, hcl, ?_⟩
  unfold warpInterp
  dsimp only
  rw [hag _ hfl, hag _ hcl]

/-- Interpolation sensitivity witness (and compositional `is_binary`-flip mechanism):
in `LongRangePrecedentNode`, a future-only `constant=2` intervention sets the whole-channel flag
`is_binary := false` even on `[0, t₀)`. When composed with
`CausalTimeWarpView(skip_rows_with_known_future=False)`, earlier warped values switch from `floor`
to linear interpolation (`0 ≠ 1/2` at `τ = 1/2`). (Note: `CausalTimeWarpView` defaults to
`skip_rows_with_known_future=True`, which skips `known_future` rows emitted by
`LongRangePrecedentNode`.) -/
theorem causalTimeWarp_isBinary_flip_counterexample :
    let x : ℕ → ℝ := fun k => if k = 0 then 0 else 1
    let tau : ℝ := 1 / 2
    let flagAfter (isNonEmptyFutureInterv : Bool) : Bool := !isNonEmptyFutureInterv
    warpInterp (flagAfter false) x tau = 0 ∧
      warpInterp (flagAfter true) x tau = 1 / 2 ∧
      warpInterp (flagAfter false) x tau ≠ warpInterp (flagAfter true) x tau := by
  have hfl : Nat.floor (1 / 2 : ℝ) = 0 := by
    rw [Nat.floor_eq_zero]; norm_num
  have hcl : Nat.ceil (1 / 2 : ℝ) = 1 := by
    exact Nat.ceil_eq_iff (by norm_num) |>.mpr ⟨by norm_num, by norm_num⟩
  have hfrac : clip 0 1 ((1 / 2 : ℝ) - (0 : ℝ)) = 1 / 2 := by
    rw [sub_zero]; exact clip_eq_self (by norm_num) (by norm_num)
  simp only [warpInterp, hfl, hcl, Nat.cast_zero, hfrac, Bool.not_false, Bool.not_true]
  norm_num

/-! ### 6. Stateless chunk-invariance principle -/

/-- Run a deterministic state-transition step driven by a coordinate-indexed innovation function
`g seed b c t` over `[tStart, tStart + len)`. -/
def runChunk {Carry Seed : Type*} (step : Carry → ℝ → ℝ × Carry)
    (g : Seed → ℕ → ℕ → ℕ → ℝ) (seed : Seed) (b c : ℕ)
    (tStart : ℕ) (carry : Carry) : ℕ → List ℝ × Carry
  | 0 => ([], carry)
  | len + 1 =>
    let (y, carry') := step carry (g seed b c tStart)
    let (rest, carryEnd) := runChunk step g seed b c (tStart + 1) carry' len
    (y :: rest, carryEnd)

/-- Splitting a trajectory at any boundary `k` preserves exact output and final carry. -/
theorem runChunk_split {Carry Seed : Type*} (step : Carry → ℝ → ℝ × Carry)
    (g : Seed → ℕ → ℕ → ℕ → ℝ) (seed : Seed) (b c : ℕ)
    (tStart : ℕ) (carry : Carry) (k m : ℕ) :
    runChunk step g seed b c tStart carry (k + m) =
      let (out₁, carry₁) := runChunk step g seed b c tStart carry k
      let (out₂, carry₂) := runChunk step g seed b c (tStart + k) carry₁ m
      (out₁ ++ out₂, carry₂) := by
  induction k generalizing tStart carry with
  | zero =>
    simp [runChunk]
  | succ k ih =>
    have hadd : k + 1 + m = (k + m) + 1 := by omega
    rw [hadd]
    simp only [runChunk]
    rw [ih (tStart + 1) (step carry (g seed b c tStart)).2]
    have hts : tStart + 1 + k = tStart + (k + 1) := by omega
    rw [hts]
    simp [List.cons_append]

/-- Run across an arbitrary sequence of chunk lengths `chunks : List ℕ`. -/
def runChunks {Carry Seed : Type*} (step : Carry → ℝ → ℝ × Carry)
    (g : Seed → ℕ → ℕ → ℕ → ℝ) (seed : Seed) (b c : ℕ)
    (tStart : ℕ) (carry : Carry) : List ℕ → List ℝ × Carry
  | [] => ([], carry)
  | k :: rest =>
    let (out₁, carry₁) := runChunk step g seed b c tStart carry k
    let (out₂, carry₂) := runChunks step g seed b c (tStart + k) carry₁ rest
    (out₁ ++ out₂, carry₂)

/-- Stateless chunk-invariance principle: any coordinate-indexed innovation `g(seed, b, c, t)`
paired with chunk-invariant carries yields identical trajectories for ANY chunk partition. -/
theorem runChunks_eq_runChunk {Carry Seed : Type*} (step : Carry → ℝ → ℝ × Carry)
    (g : Seed → ℕ → ℕ → ℕ → ℝ) (seed : Seed) (b c : ℕ)
    (tStart : ℕ) (carry : Carry) (chunks : List ℕ) :
    runChunks step g seed b c tStart carry chunks =
      runChunk step g seed b c tStart carry chunks.sum := by
  induction chunks generalizing tStart carry with
  | nil => rfl
  | cons k rest ih =>
    simp only [runChunks, List.sum_cons, runChunk_split, ih]

/-- Any two chunk partitions of the same total length `T` produce strictly identical trajectories
and carries over exact `ℝ`. (Note: in IEEE-754 `float64`, parallel prefix scans can reassociate
across chunk boundaries under extreme cancellation — e.g. `1e16` inputs in
`LongRangePrecedentNode`.) -/
theorem stateless_chunk_invariant {Carry Seed : Type*} (step : Carry → ℝ → ℝ × Carry)
    (g : Seed → ℕ → ℕ → ℕ → ℝ) (seed : Seed) (b c : ℕ)
    (carry : Carry) (chunks₁ chunks₂ : List ℕ) (hsum : chunks₁.sum = chunks₂.sum) :
    runChunks step g seed b c 0 carry chunks₁ =
      runChunks step g seed b c 0 carry chunks₂ := by
  rw [runChunks_eq_runChunk, runChunks_eq_runChunk, hsum]

/-- Concrete instantiation for `LongRangePrecedentNode`'s stationary AR(1) recurrence
`y_t = φ * y_{t-1} + σ * g(seed, b, c, t)` over exact `ℝ`. -/
theorem ar1_chunk_invariant {Seed : Type*} (φ σ : ℝ)
    (g : Seed → ℕ → ℕ → ℕ → ℝ) (seed : Seed) (b c : ℕ)
    (y0 : ℝ) (chunks₁ chunks₂ : List ℕ) (hsum : chunks₁.sum = chunks₂.sum) :
    let arStep (y eps : ℝ) : ℝ × ℝ := let y' := φ * y + σ * eps; (y', y')
    runChunks arStep g seed b c 0 y0 chunks₁ =
      runChunks arStep g seed b c 0 y0 chunks₂ :=
  stateless_chunk_invariant _ g seed b c y0 chunks₁ chunks₂ hsum

end Aiono.Causal
