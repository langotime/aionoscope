module

public import Aiono.Causal.Contract
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Data.List.Sort
public import Mathlib.Logic.Relation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Causal DAG role planner transitive reachability, arbitrary-depth lagged SCM
prefix parity, covariate lead gating, and area-normalized `rebound` conservation.

Mirrors:
- `aiono/processes/covariates.py::PostCouplingRolePlanner`
- `aiono/processes/coupling.py::CausalLaggedSCMNode`
- `aiono/processes/covariates.py::CovariateEffectsNode` -/

open Finset

@[expose] public section

namespace Aiono.Causal

/-! ### 1. `PostCouplingRolePlanner` transitive reachability & role firewall -/

/-- Reflexive boolean identity matrix on `Fin C`. -/
def boolId {C : ℕ} (i j : Fin C) : Bool :=
  decide (i = j)

/-- One step of boolean reachability closure: `R ∨ (R ∘ adj)`. -/
def boolReachStep {C : ℕ} (adj R : Fin C → Fin C → Bool) (i j : Fin C) : Bool :=
  R i j || decide (∃ k : Fin C, R i k = true ∧ adj k j = true)

/-- Iterate `boolReachStep` `m` times starting from `boolId`, mirroring the loop
in `PostCouplingRolePlanner.forward`. -/
def boolReachIter {C : ℕ} (adj : Fin C → Fin C → Bool) : ℕ → Fin C → Fin C → Bool
  | 0 => boolId
  | m + 1 => boolReachStep adj (boolReachIter adj m)

/-- Inductive witness for a directed path of length `≤ m` in `adj`. -/
private theorem boolReachIter_sound {C : ℕ} (adj : Fin C → Fin C → Bool) (m : ℕ)
    {i j : Fin C} (h : boolReachIter adj m i j = true) :
    Relation.ReflTransGen (fun a b => adj a b = true) i j := by
  induction m generalizing j with
  | zero =>
    simp only [boolReachIter, boolId, decide_eq_true_eq] at h
    subst h
    exact Relation.ReflTransGen.refl
  | succ m ih =>
    simp only [boolReachIter, boolReachStep, Bool.or_eq_true, decide_eq_true_eq] at h
    rcases h with hprev | ⟨k, hk, hadj⟩
    · exact ih hprev
    · exact Relation.ReflTransGen.tail (ih hk) hadj

/-- Every `ReflTransGen` walk between vertices of `Fin C` admits a path of length `≤ C - 1`
(finite pigeonhole on vertices). -/
private theorem boolReachIter_of_list_path {C : ℕ} (adj : Fin C → Fin C → Bool)
    (l : List (Fin C)) (i j : Fin C)
    (hchain : ∀ p : ℕ, (hp : p + 1 < l.length) → adj (l[p]'(by omega)) (l[p + 1]'hp) = true)
    (hfirst : l.head? = some i) (hlast : l.getLast? = some j)
    (hlen : l.length ≤ m + 1) :
    boolReachIter adj m i j = true := by
  induction m generalizing l j with
  | zero =>
    cases l with
    | nil => simp at hfirst
    | cons a rest =>
      cases rest with
      | nil =>
        simp at hfirst hlast
        subst hfirst; subst hlast
        simp [boolReachIter, boolId]
      | cons b rest' =>
        simp at hlen
  | succ m ih =>
    by_cases hshort : l.length ≤ m + 1
    · have hprev := ih l j hchain hfirst hlast hshort
      simp [boolReachIter, boolReachStep, hprev]
    · have hlen_eq : l.length = m + 2 := by omega
      let lInit := l.dropLast
      have hinit_len : lInit.length = m + 1 := by
        simp [lInit, List.length_dropLast, hlen_eq]
      have hinit_ne : lInit ≠ [] := by
        intro he
        have := congrArg List.length he
        simp [hinit_len] at this
      let k := lInit.getLast hinit_ne
      have hk_last : lInit.getLast? = some k := List.getLast?_eq_some_getLast hinit_ne
      have hinit_first : lInit.head? = some i := by
        cases l with
        | nil => simp at hlen_eq
        | cons a rest =>
          cases rest with
          | nil => simp at hlen_eq
          | cons b rest' =>
            simp [lInit, List.dropLast_cons_of_ne_nil (by simp : b :: rest' ≠ [])] at hfirst ⊢
            exact hfirst
      have hinit_chain : ∀ p : ℕ, (hp : p + 1 < lInit.length) →
          adj (lInit[p]'(by omega)) (lInit[p + 1]'hp) = true := by
        intro p hp
        have hp' : p + 1 < l.length := by omega
        have hp_dl : p < l.dropLast.length := by change p < lInit.length; omega
        have hp1_dl : p + 1 < l.dropLast.length := hp
        have heq1 : lInit[p]'(by omega) = l[p]'(by omega) := List.getElem_dropLast hp_dl
        have heq2 : lInit[p + 1]'hp = l[p + 1]'hp' := List.getElem_dropLast hp1_dl
        rw [heq1, heq2]
        exact hchain p hp'
      have hprev : boolReachIter adj m i k = true :=
        ih lInit k hinit_chain hinit_first hk_last (by omega)
      have hk_eq : k = l[m]'(by omega) := by
        have hk_get : k = lInit[lInit.length - 1]'(by omega) := List.getLast_eq_getElem hinit_ne
        have hidx_dl : lInit.length - 1 < l.dropLast.length := by change lInit.length - 1 < lInit.length; omega
        have hget_dl : lInit[lInit.length - 1]'(by omega) = l[lInit.length - 1]'(by omega) :=
          List.getElem_dropLast hidx_dl
        rw [hk_get, hget_dl]
        congr 1
        omega
      have hj_eq : j = l[m + 1]'(by omega) := by
        have hl_ne : l ≠ [] := by intro he; simp [he] at hlen_eq
        have hj' : j = l.getLast hl_ne := by
          rw [List.getLast?_eq_some_getLast hl_ne] at hlast
          exact (Option.some.inj hlast).symm
        rw [hj', List.getLast_eq_getElem hl_ne]
        congr 1
        omega
      have hadj : adj k j = true := by
        rw [hk_eq, hj_eq]
        exact hchain m (by omega)
      simp only [boolReachIter, boolReachStep, Bool.or_eq_true, decide_eq_true_eq]
      right
      exact ⟨k, hprev, hadj⟩

/-- Shorten a directed walk to a duplicate-free (`Nodup`) walk with the same endpoints. -/
private theorem nodup_path_of_reflTransGen {C : ℕ} (adj : Fin C → Fin C → Bool)
    {i j : Fin C} (h : Relation.ReflTransGen (fun a b => adj a b = true) i j) :
    ∃ l : List (Fin C), l.Nodup ∧ l.head? = some i ∧ l.getLast? = some j ∧
      ∀ p : ℕ, (hp : p + 1 < l.length) → adj (l[p]'(by omega)) (l[p + 1]'hp) = true := by
  induction h with
  | refl =>
    exact ⟨[i], List.nodup_singleton i, rfl, rfl, fun p hp => by simp at hp⟩
  | @tail b c _ hbc ih =>
    obtain ⟨l, hnd, hfirst, hlast, hchain⟩ := ih
    by_cases hmem : c ∈ l
    · -- Truncate the walk at the first occurrence of `c` (removes the cycle `c → ... → b → c`).
      let idx := l.idxOf c
      have hidx_lt : idx < l.length := List.idxOf_lt_length_of_mem hmem
      let lCut := l.take (idx + 1)
      refine ⟨lCut, hnd.take, ?_, ?_, ?_⟩
      · cases l with
        | nil => simp at hfirst
        | cons a rest =>
          simp only [List.head?_cons, Option.some.injEq] at hfirst
          simp [lCut, hfirst]
      · have hne : lCut ≠ [] := by
          intro he
          have := congrArg List.length he
          simp [lCut, List.length_take, Nat.min_eq_left (by omega : idx + 1 ≤ l.length)] at this
        rw [List.getLast?_eq_some_getLast hne, List.getLast_eq_getElem hne]
        congr 1
        have hlen_cut : lCut.length = idx + 1 := by
          simp [lCut, List.length_take, Nat.min_eq_left (by omega : idx + 1 ≤ l.length)]
        have : lCut[lCut.length - 1]'(by omega) = l[idx]'hidx_lt := by
          rw [List.getElem_take]
          congr 1
          omega
        rw [this]
        exact List.getElem_idxOf hidx_lt
      · intro p hp
        have hlen_cut : lCut.length = idx + 1 := by
          simp [lCut, List.length_take, Nat.min_eq_left (by omega : idx + 1 ≤ l.length)]
        have hp' : p + 1 < l.length := by omega
        rw [List.getElem_take, List.getElem_take]
        exact hchain p hp'
    · -- Extend the nodup walk by appending `c`.
      let lExt := l ++ [c]
      have hnd_ext : lExt.Nodup := List.nodup_append.mpr ⟨hnd, List.nodup_singleton c, by
        intro x hx y hy
        simp only [List.mem_singleton] at hy
        subst hy
        intro heq; subst heq; exact hmem hx⟩
      refine ⟨lExt, hnd_ext, ?_, ?_, ?_⟩
      · cases l with
        | nil => simp at hfirst
        | cons a rest => simpa [lExt] using hfirst
      · simp [lExt]
      · intro p hp
        have hlen_ext : lExt.length = l.length + 1 := by simp [lExt]
        by_cases hp_in : p + 1 < l.length
        · have heq1 : lExt[p]'(by omega) = l[p]'(by omega) := List.getElem_append_left (by omega)
          have heq2 : lExt[p + 1]'hp = l[p + 1]'hp_in := List.getElem_append_left hp_in
          rw [heq1, heq2]
          exact hchain p hp_in
        · have hp_eq : p + 1 = l.length := by omega
          have hl_ne : l ≠ [] := by intro he; simp [he] at hlast
          have hb_eq : l[p]'(by omega) = b := by
            rw [List.getLast?_eq_some_getLast hl_ne] at hlast
            have hb' : l.getLast hl_ne = b := Option.some.inj hlast
            rw [← hb', List.getLast_eq_getElem hl_ne]
            congr 1; omega
          have heq1 : lExt[p]'(by omega) = b := by
            rw [List.getElem_append_left (by omega), hb_eq]
          have heq2 : lExt[p + 1]'hp = c := by
            simp [lExt, hp_eq]
          rw [heq1, heq2]
          exact hbc

/-- **Exact transitive closure theorem:** `C - 1` (equivalently `C`) iterations of boolean matrix
multiplication starting from the identity compute the exact reflexive-transitive closure
`Relation.ReflTransGen` on `Fin C`. -/
theorem boolReachIter_eq_reflTransGen {C : ℕ} (adj : Fin C → Fin C → Bool) (i j : Fin C) :
    boolReachIter adj (C - 1) i j = true ↔
      Relation.ReflTransGen (fun a b => adj a b = true) i j := by
  constructor
  · exact boolReachIter_sound adj (C - 1)
  · intro hreach
    obtain ⟨l, hnd, hfirst, hlast, hchain⟩ := nodup_path_of_reflTransGen adj hreach
    have hcard : l.length ≤ C := by
      have := hnd.length_le_card
      simpa [Fintype.card_fin] using this
    have hCpos : 0 < C := Fin.pos i
    exact boolReachIter_of_list_path adj l i j hchain hfirst hlast (by omega)

/-- Fixed-point early stop soundness (mirroring `if torch.equal(nxt, reach): break`). -/
theorem boolReachIter_earlyStop {C : ℕ} (adj : Fin C → Fin C → Bool) {m k : ℕ}
    (hfp : boolReachStep adj (boolReachIter adj m) = boolReachIter adj m) :
    boolReachIter adj (m + k) = boolReachIter adj m := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change boolReachStep adj (boolReachIter adj (m + k)) = boolReachIter adj m
    rw [ih, hfp]

/-- Augmented adjacency including gating parents on `gate` children, matching
`PostCouplingRolePlanner.forward`.
**Structural-completeness assumption:** Proofs below establish exclusion relative to the supplied
`(adj, gateEdge, isGateChild)`. In Python, `PostCouplingRolePlanner.forward` reconstructs `adj`
from `weights != 0.0`, while `CausalLaggedSCMNode.forward` (when `distinct_gating_parent=False`)
computes `gate_drive` from structural `edge_mask` — so an active edge with exact weight `0.0`
would omit a gating parent from `adj` unless structural adjacency is supplied. -/
def plannerAdjBool {C : ℕ} (adj gateEdge : Fin C → Fin C → Bool) (isGateChild : Fin C → Bool)
    (child parent : Fin C) : Bool :=
  adj child parent || (gateEdge child parent && isGateChild child)

/-- Structural `kf_eligible` predicate computed by `PostCouplingRolePlanner.forward` for the
`causal_dag` path (conditional on structural completeness of `adj` / `gateEdge` / `latAdj`).
Excludes the `fluid_queue_coupled` path, SHA-256 signal digests, staleness, and metadata checks. -/
def plannerKfEligible {C U : ℕ} (adj gateEdge : Fin C → Fin C → Bool) (isGateChild : Fin C → Bool)
    (latAdj : Fin C → Fin U → Bool) (covActive targetMask : Fin C → Bool) (c : Fin C) : Bool :=
  let reach := boolReachIter (plannerAdjBool adj gateEdge isGateChild) (C - 1)
  let descendant := decide (∃ t : Fin C, reach c t = true ∧ targetMask t = true)
  let latReach : Fin C → Fin U → Bool := fun x u =>
    decide (∃ a : Fin C, reach x a = true ∧ latAdj a u = true)
  let sharedLatent := decide (∃ u : Fin U, latReach c u = true ∧
    ∃ t : Fin C, latReach t u = true ∧ targetMask t = true)
  covActive c && !descendant && !sharedLatent

/-- `kf_eligible` excludes every transitive descendant of any selected target (including
descendants mediated by gating parents). -/
theorem kfEligible_excludes_target_descendant {C U : ℕ}
    (adj gateEdge : Fin C → Fin C → Bool) (isGateChild : Fin C → Bool)
    (latAdj : Fin C → Fin U → Bool) (covActive targetMask : Fin C → Bool)
    {c t : Fin C} (ht : targetMask t = true)
    (hreach : Relation.ReflTransGen
      (fun a b => plannerAdjBool adj gateEdge isGateChild a b = true) c t) :
    plannerKfEligible adj gateEdge isGateChild latAdj covActive targetMask c = false := by
  have hr : boolReachIter (plannerAdjBool adj gateEdge isGateChild) (C - 1) c t = true :=
    (boolReachIter_eq_reflTransGen _ c t).mpr hreach
  unfold plannerKfEligible
  simp only [Bool.and_eq_false_iff, Bool.not_eq_false', decide_eq_true_eq]
  left; right
  exact ⟨t, hr, ht⟩

/-- `kf_eligible` specifically excludes children whose gating parent is a target (or target
descendant). -/
theorem kfEligible_excludes_gating_child {C U : ℕ}
    (adj gateEdge : Fin C → Fin C → Bool) (isGateChild : Fin C → Bool)
    (latAdj : Fin C → Fin U → Bool) (covActive targetMask : Fin C → Bool)
    {c p t : Fin C} (hgc : isGateChild c = true) (hgate : gateEdge c p = true)
    (ht : targetMask t = true)
    (hpt : Relation.ReflTransGen
      (fun a b => plannerAdjBool adj gateEdge isGateChild a b = true) p t) :
    plannerKfEligible adj gateEdge isGateChild latAdj covActive targetMask c = false := by
  have hstep : plannerAdjBool adj gateEdge isGateChild c p = true := by
    simp [plannerAdjBool, hgate, hgc]
  exact kfEligible_excludes_target_descendant adj gateEdge isGateChild latAdj covActive targetMask
    ht (Relation.ReflTransGen.head hstep hpt)

/-- `kf_eligible` excludes every latent-confounded peer: if some unobserved latent root `u`
reaches both `c` and a target `t` (directly or transitively), `c` is disqualified. -/
theorem kfEligible_excludes_latent_confounded {C U : ℕ}
    (adj gateEdge : Fin C → Fin C → Bool) (isGateChild : Fin C → Bool)
    (latAdj : Fin C → Fin U → Bool) (covActive targetMask : Fin C → Bool)
    {c t a₁ a₂ : Fin C} {u : Fin U} (ht : targetMask t = true)
    (hl₁ : latAdj a₁ u = true) (hl₂ : latAdj a₂ u = true)
    (hr₁ : Relation.ReflTransGen
      (fun a b => plannerAdjBool adj gateEdge isGateChild a b = true) c a₁)
    (hr₂ : Relation.ReflTransGen
      (fun a b => plannerAdjBool adj gateEdge isGateChild a b = true) t a₂) :
    plannerKfEligible adj gateEdge isGateChild latAdj covActive targetMask c = false := by
  have hrc := (boolReachIter_eq_reflTransGen (plannerAdjBool adj gateEdge isGateChild) c a₁).mpr hr₁
  have hrt := (boolReachIter_eq_reflTransGen (plannerAdjBool adj gateEdge isGateChild) t a₂).mpr hr₂
  unfold plannerKfEligible
  simp only [Bool.and_eq_false_iff, Bool.not_eq_false', decide_eq_true_eq]
  right
  exact ⟨u, ⟨a₁, hrc, hl₁⟩, t, ⟨a₂, hrt, hl₂⟩, ht⟩

/-- Mirror of `PostCouplingRolePlanner`'s `future_cutoff` update rule. -/
def plannerFutureCutoff {C L : ℕ} (ct : ChannelContract C L)
    (newOrigin : ℕ) (newKF : Fin C → Bool) (c : Fin C) : ℕ :=
  let kfCutoff :=
    if ct.futureCutoff c < newOrigin then ct.futureCutoff c
    else if ct.knownFutureMask c then ct.futureCutoff c
    else L
  if ct.channelMask c then
    if newKF c then kfCutoff else min (ct.futureCutoff c) newOrigin
  else 0

/-- `PostCouplingRolePlanner` never widens an upstream `< origin` `future_cutoff`. -/
theorem plannerFutureCutoff_never_widens_lt_origin {C L : ℕ} (ct : ChannelContract C L)
    (newOrigin : ℕ) (newKF : Fin C → Bool) (c : Fin C)
    (hact : ct.channelMask c = true) (hlt : ct.futureCutoff c < newOrigin) :
    plannerFutureCutoff ct newOrigin newKF c = ct.futureCutoff c := by
  unfold plannerFutureCutoff
  simp only [hact, ↓reduceIte, hlt]
  split_ifs
  · rfl
  · omega

/-- Every non-`known_future` channel assigned by `PostCouplingRolePlanner` has
`future_cutoff ≤ min(upstream_cutoff, newOrigin)`. -/
theorem plannerFutureCutoff_past_le {C L : ℕ} (ct : ChannelContract C L)
    (newOrigin : ℕ) (newKF : Fin C → Bool) (c : Fin C)
    (hnotkf : newKF c = false) :
    plannerFutureCutoff ct newOrigin newKF c ≤ min (ct.futureCutoff c) newOrigin := by
  unfold plannerFutureCutoff
  split_ifs <;> simp_all

/-! ### 2. Multi-layer `CausalLaggedSCMNode` depth induction -/

/-- Specification of an arbitrary `D`-layer strictly causal lagged SCM with general pointwise
edge activations, positive integer lags `≥ 1`, gating drives, prefix-`H` gating threshold
functionals (e.g. `prefixMedian`), and prefix-`H` variance stabilization functionals taking both
the raw input prefix and the unstabilized child prefix.
Scope: abstract exact-`ℝ` recurrence; omits validity/availability mask propagation, `p_in_cnt`/
`c_cnt >= 2` guards, `1e-4` std thresholds, `[0.25, 4.0]` scale clamping, non-finite zeroing,
`fp16`/`bf16` clamping/casts, output contracts, and `per_edge_activations` quadratic stats. -/
structure LaggedSCMSpec (C T H D : ℕ) where
  depth : Fin C → ℕ
  depth_le : ∀ c, depth c ≤ D
  edge : Fin C → Fin C → Bool
  gateEdge : Fin C → Fin C → Bool
  edge_lt : ∀ c p, edge c p = true → depth p < depth c
  gateEdge_lt : ∀ c p, gateEdge c p = true → depth p < depth c
  lag : Fin C → Fin C → ℕ
  gateLag : Fin C → Fin C → ℕ
  lag_pos : ∀ c p, edge c p = true → 1 ≤ lag c p
  gateLag_pos : ∀ c p, gateEdge c p = true → 1 ≤ gateLag c p
  weight : Fin C → Fin C → ℝ
  edgeAct : Fin C → Fin C → (Fin H → ℝ) → ℝ → ℝ
  gateThresh : Fin C → (Fin H → ℝ) → ℝ
  childMech : Fin C → ℝ → ℝ → ℝ → ℝ → ℝ
  childScale : Fin C → (Fin H → ℝ) → (Fin H → ℝ) → ℝ
  selfWeight : ℝ
  parentBeta : ℝ
  hH_le_T : H ≤ T

/-- Mirrors `has_parent = edge_mask.any(dim=-1, keepdim=True)` in `CausalLaggedSCMNode.forward`. -/
def scmHasParent {C T H D : ℕ} (spec : LaggedSCMSpec C T H D) (c : Fin C) : Bool :=
  decide (∃ p : Fin C, spec.edge c p = true)

/-- Causal zero-padded lag gather (`0` when `t < lag`). -/
def causalLagRead {T : ℕ} (sig : Fin T → ℝ) (lag t : ℕ) : ℝ :=
  if _h : lag ≤ t then
    if ht : t - lag < T then sig ⟨t - lag, ht⟩ else 0
  else 0

theorem causalLagRead_congr {T : ℕ} {s₁ s₂ : Fin T → ℝ} {lag t t₀ : ℕ}
    (ht : t < t₀) (hagree : ∀ u : Fin T, u.val < t₀ → s₁ u = s₂ u) :
    causalLagRead s₁ lag t = causalLagRead s₂ lag t := by
  unfold causalLagRead
  split_ifs with h1 h2
  · exact hagree ⟨t - lag, h2⟩ (show t - lag < t₀ by omega)
  · rfl
  · rfl

/-- Evaluate one topological depth layer `d` of `LaggedSCMSpec`, updating only channels with
`spec.depth c = d ∧ scmHasParent spec c = true` (matching `update_mask = in_depth & has_parent`
in `CausalLaggedSCMNode.forward`). -/
def scmStep {C T H D : ℕ} (spec : LaggedSCMSpec C T H D)
    (safeSignal latentDrive : Fin C → Fin T → ℝ)
    (prev : Fin C → Fin T → ℝ) (d : ℕ) (c : Fin C) (t : Fin T) : ℝ :=
  if spec.depth c ≠ d ∨ scmHasParent spec c = false then prev c t
  else
    let weightedSum : Fin T → ℝ := fun u =>
      ∑ p : Fin C,
        if spec.edge c p then
          let pPref : Fin H → ℝ := fun s =>
            causalLagRead (prev p) (spec.lag c p) s.val
          spec.weight c p * spec.edgeAct c p pPref (causalLagRead (prev p) (spec.lag c p) u.val)
        else 0
    let gateDrive : Fin T → ℝ := fun u =>
      ∑ p : Fin C,
        if spec.gateEdge c p then causalLagRead (prev p) (spec.gateLag c p) u.val else 0
    let gThresh : ℝ := spec.gateThresh c (fun s => gateDrive ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩)
    let rawChild : Fin T → ℝ := fun u =>
      spec.selfWeight * safeSignal c u +
        spec.parentBeta * spec.childMech c (safeSignal c u) (weightedSum u) (gateDrive u) gThresh +
        latentDrive c u
    let inPref : Fin H → ℝ := fun s => safeSignal c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩
    let cScale : ℝ := spec.childScale c inPref
      (fun s => rawChild ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩)
    rawChild t * cScale

/-- Execute `d` layers of `LaggedSCMSpec` starting from `safeSignal + latentDrive` (`d = 0`). -/
def scmRun {C T H D : ℕ} (spec : LaggedSCMSpec C T H D)
    (safeSignal latentDrive : Fin C → Fin T → ℝ) : ℕ → Fin C → Fin T → ℝ
  | 0 => fun c t => safeSignal c t + latentDrive c t
  | d + 1 => scmStep spec safeSignal latentDrive (scmRun spec safeSignal latentDrive d) (d + 1)

/-- **Multi-layer `CausalLaggedSCMNode` depth induction:** For arbitrary depth `D : ℕ`,
arbitrary pointwise/per-edge nonlinearities, positive causal lags `≥ 1`, gating drives, and
prefix-`H` threshold/scale functionals (including `nanmedian`), any perturbation restricted to
`[t₀, T)` with `t₀ ≥ H` leaves `[0, t₀)` strictly identical across **all** layers `d ≤ D`. -/
theorem causalLaggedSCM_depth_prefix_parity {C T H D : ℕ} (spec : LaggedSCMSpec C T H D)
    {sig₁ sig₂ lat₁ lat₂ : Fin C → Fin T → ℝ} {t₀ : ℕ} (ht₀ : H ≤ t₀)
    (hsig : ∀ c t, t.val < t₀ → sig₁ c t = sig₂ c t)
    (hlat : ∀ c t, t.val < t₀ → lat₁ c t = lat₂ c t)
    (d : ℕ) :
    ∀ c (t : Fin T), t.val < t₀ →
      scmRun spec sig₁ lat₁ d c t = scmRun spec sig₂ lat₂ d c t := by
  induction d with
  | zero =>
    intro c t ht
    simp [scmRun, hsig c t ht, hlat c t ht]
  | succ d ih =>
    intro c t ht
    unfold scmRun scmStep
    split_ifs with hne
    · exact ih c t ht
    · have hws : ∀ u : Fin T, u.val < t₀ →
          (∑ p : Fin C,
            if spec.edge c p then
              spec.weight c p *
                spec.edgeAct c p
                  (fun s => causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) s.val)
                  (causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) u.val)
            else 0) =
          (∑ p : Fin C,
            if spec.edge c p then
              spec.weight c p *
                spec.edgeAct c p
                  (fun s => causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) s.val)
                  (causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) u.val)
            else 0) := by
        intro u hu
        refine Finset.sum_congr rfl fun p _ => ?_
        split_ifs
        · congr 1
          have hpref :
              (fun s : Fin H => causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) s.val) =
              (fun s : Fin H => causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) s.val) := by
            funext s
            exact causalLagRead_congr (lt_of_lt_of_le s.isLt ht₀) (ih p)
          have hval := causalLagRead_congr (lag := spec.lag c p) hu (ih p)
          rw [hpref, hval]
        · rfl
      have hgd : ∀ u : Fin T, u.val < t₀ →
          (∑ p : Fin C,
            if spec.gateEdge c p then
              causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.gateLag c p) u.val
            else 0) =
          (∑ p : Fin C,
            if spec.gateEdge c p then
              causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.gateLag c p) u.val
            else 0) := by
        intro u hu
        refine Finset.sum_congr rfl fun p _ => ?_
        split_ifs
        · exact causalLagRead_congr hu (ih p)
        · rfl
      have hgp :
          (fun s : Fin H =>
            ∑ p : Fin C,
              if spec.gateEdge c p then
                causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.gateLag c p) s.val
              else 0) =
          (fun s : Fin H =>
            ∑ p : Fin C,
              if spec.gateEdge c p then
                causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.gateLag c p) s.val
              else 0) := by
        funext s
        exact hgd ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩ (lt_of_lt_of_le s.isLt ht₀)
      have hraw : ∀ u : Fin T, u.val < t₀ →
          spec.selfWeight * sig₁ c u +
            spec.parentBeta * spec.childMech c (sig₁ c u)
              (∑ p : Fin C, if spec.edge c p then
                spec.weight c p * spec.edgeAct c p
                  (fun s => causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) s.val)
                  (causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) u.val)
                else 0)
              (∑ p : Fin C, if spec.gateEdge c p then
                causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.gateLag c p) u.val else 0)
              (spec.gateThresh c (fun s =>
                ∑ p : Fin C, if spec.gateEdge c p then
                  causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.gateLag c p) s.val else 0)) +
            lat₁ c u =
          spec.selfWeight * sig₂ c u +
            spec.parentBeta * spec.childMech c (sig₂ c u)
              (∑ p : Fin C, if spec.edge c p then
                spec.weight c p * spec.edgeAct c p
                  (fun s => causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) s.val)
                  (causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) u.val)
                else 0)
              (∑ p : Fin C, if spec.gateEdge c p then
                causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.gateLag c p) u.val else 0)
              (spec.gateThresh c (fun s =>
                ∑ p : Fin C, if spec.gateEdge c p then
                  causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.gateLag c p) s.val else 0)) +
            lat₂ c u := by
        intro u hu
        rw [hsig c u hu, hlat c u hu, hws u hu, hgd u hu, hgp]
      have hraw_pref :
          (fun s : Fin H =>
            spec.selfWeight * sig₁ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩ +
              spec.parentBeta * spec.childMech c (sig₁ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩)
                (∑ p : Fin C, if spec.edge c p then
                  spec.weight c p * spec.edgeAct c p
                    (fun r => causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) r.val)
                    (causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.lag c p) s.val)
                  else 0)
                (∑ p : Fin C, if spec.gateEdge c p then
                  causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.gateLag c p) s.val else 0)
                (spec.gateThresh c (fun r =>
                  ∑ p : Fin C, if spec.gateEdge c p then
                    causalLagRead (scmRun spec sig₁ lat₁ d p) (spec.gateLag c p) r.val else 0)) +
              lat₁ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩) =
          (fun s : Fin H =>
            spec.selfWeight * sig₂ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩ +
              spec.parentBeta * spec.childMech c (sig₂ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩)
                (∑ p : Fin C, if spec.edge c p then
                  spec.weight c p * spec.edgeAct c p
                    (fun r => causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) r.val)
                    (causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.lag c p) s.val)
                  else 0)
                (∑ p : Fin C, if spec.gateEdge c p then
                  causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.gateLag c p) s.val else 0)
                (spec.gateThresh c (fun r =>
                  ∑ p : Fin C, if spec.gateEdge c p then
                    causalLagRead (scmRun spec sig₂ lat₂ d p) (spec.gateLag c p) r.val else 0)) +
              lat₂ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩) := by
        funext s
        exact hraw ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩ (lt_of_lt_of_le s.isLt ht₀)
      have hin_pref :
          (fun s : Fin H => sig₁ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩) =
          (fun s : Fin H => sig₂ c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩) := by
        funext s
        exact hsig c ⟨s.val, lt_of_lt_of_le s.isLt spec.hH_le_T⟩ (lt_of_lt_of_le s.isLt ht₀)
      dsimp only
      rw [hraw t ht, hin_pref, hraw_pref]

/-- Filtered lower-median estimator over mature valid entries in `[matureStart, H)`, returning
`0` when no valid entries remain — matching `torch.nanmedian` (which returns `s[(n - 1) / 2]` on
even lengths) and the non-finite `0.0` fallback in `CausalLaggedSCMNode.forward`.
Note: IEEE-754 `NaN`/non-finite bit filtering is abstracted as the boolean mask `valid`. -/
noncomputable def prefixMedian {H : ℕ} (matureStart : ℕ) (valid : Fin H → Bool) (v : Fin H → ℝ) : ℝ :=
  let idxs := (List.finRange H).filter fun i => decide (matureStart ≤ i.val) && valid i
  let s := (idxs.map v).mergeSort (fun a b => decide (a ≤ b))
  if h : s.length = 0 then 0
  else s[(s.length - 1) / 2]'(by omega)

/-- Filtered lower prefix median depends strictly on validity and values in `[matureStart, H)`. -/
theorem prefixMedian_congr {T H : ℕ} (hHT : H ≤ T) (matureStart : ℕ)
    {valid₁ valid₂ : Fin H → Bool} {x₁ x₂ : Fin T → ℝ}
    (hvalid : ∀ i : Fin H, matureStart ≤ i.val → valid₁ i = valid₂ i)
    (hagree : ∀ t : Fin T, matureStart ≤ t.val → t.val < H → x₁ t = x₂ t) :
    prefixMedian matureStart valid₁ (fun s : Fin H => x₁ ⟨s.val, lt_of_lt_of_le s.isLt hHT⟩) =
      prefixMedian matureStart valid₂ (fun s : Fin H => x₂ ⟨s.val, lt_of_lt_of_le s.isLt hHT⟩) := by
  have hidxs :
      (List.finRange H).filter (fun i => decide (matureStart ≤ i.val) && valid₁ i) =
      (List.finRange H).filter (fun i => decide (matureStart ≤ i.val) && valid₂ i) := by
    refine List.filter_congr fun i _ => ?_
    by_cases hm : matureStart ≤ i.val
    · simp [hm, hvalid i hm]
    · simp [hm]
  have hvals :
      ((List.finRange H).filter (fun i => decide (matureStart ≤ i.val) && valid₁ i)).map
        (fun s : Fin H => x₁ ⟨s.val, lt_of_lt_of_le s.isLt hHT⟩) =
      ((List.finRange H).filter (fun i => decide (matureStart ≤ i.val) && valid₂ i)).map
        (fun s : Fin H => x₂ ⟨s.val, lt_of_lt_of_le s.isLt hHT⟩) := by
    rw [hidxs]
    refine List.map_congr_left fun i hi => ?_
    have hm : matureStart ≤ i.val := by
      have := (List.mem_filter.mp hi).2
      simp only [Bool.and_eq_true, decide_eq_true_eq] at this
      exact this.1
    exact hagree ⟨i.val, lt_of_lt_of_le i.isLt hHT⟩ hm i.isLt
  unfold prefixMedian
  exact congrArg (fun l : List ℝ =>
    let s := l.mergeSort (fun a b => decide (a ≤ b))
    if h : s.length = 0 then (0 : ℝ) else s[(s.length - 1) / 2]'(by omega)) hvals

/-! ### 3. Covariate lead gating & `rebound` zero-area conservation -/

/-- Lead availability guard mirroring `CovariateEffectsNode` (`lead_valid`). -/
def covariateLeadValid (useLead kf : Bool) (futureCutoff totalLen t lead : ℕ) : Bool :=
  useLead && kf && decide (t + lead < futureCutoff) && decide (t + lead < totalLen)

/-- Masked covariate anticipation value (mechanism-neutral `0` outside the permitted horizon;
isolates the lead branch — when `useLead = false`, Python falls back to the lagged driver value). -/
def covariateLeadVal {L : ℕ} (useLead kf : Bool) (futureCutoff : ℕ)
    (drv : Fin L → ℝ) (t lead : ℕ) : ℝ :=
  if h : covariateLeadValid useLead kf futureCutoff L t lead = true then
    drv ⟨t + lead, by
      simp only [covariateLeadValid, Bool.and_eq_true, decide_eq_true_eq] at h
      exact h.2⟩
  else 0

theorem covariateLeadValid_lt_cutoff {useLead kf : Bool} {futureCutoff totalLen t lead : ℕ}
    (h : covariateLeadValid useLead kf futureCutoff totalLen t lead = true) :
    kf = true ∧ t + lead < futureCutoff ∧ t + lead < totalLen := by
  simp only [covariateLeadValid, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.2, h.1.2, h.2⟩

/-- Lead gating has no effective dependence on entries at `≥ futureCutoff` (or any entry when
`kf = false`; note Python performs a clamped gather before masking out invalid leads). -/
theorem covariateLeadVal_noninterference {L : ℕ} (useLead kf : Bool) (futureCutoff : ℕ)
    {drv₁ drv₂ : Fin L → ℝ} (t lead : ℕ)
    (hagree : ∀ s : Fin L, kf = true → s.val < futureCutoff → drv₁ s = drv₂ s) :
    covariateLeadVal useLead kf futureCutoff drv₁ t lead =
      covariateLeadVal useLead kf futureCutoff drv₂ t lead := by
  unfold covariateLeadVal
  split_ifs with h
  · obtain ⟨hkf, hfc, _⟩ := covariateLeadValid_lt_cutoff h
    exact hagree _ hkf hfc
  · rfl

/-- Shifted AR(1) accumulator matching `rec_prev` of `blelloch_affine_scan(rho, pulse)`
in `aiono/processes/covariates.py::CovariateEffectsNode`: `rec 0 = 0`,
`rec (t + 1) = ρ * rec t + pulse t`. -/
def reboundRec (ρ : ℝ) (pulse : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => ρ * reboundRec ρ pulse t + pulse t

/-- Per-step `rebound` effect (normalized by edge weight & target std):
`pulse t - rf * (1 - ρ) * reboundRec ρ pulse t`. -/
def reboundTerm (ρ rf : ℝ) (pulse : ℕ → ℝ) (t : ℕ) : ℝ :=
  pulse t - rf * (1 - ρ) * reboundRec ρ pulse t

/-- Finite-horizon telescoping conservation identity (valid for all `ρ, rf : ℝ`, all `N : ℕ`). -/
theorem reboundRec_finite_telescope (ρ : ℝ) (pulse : ℕ → ℝ) (N : ℕ) :
    (1 - ρ) * ∑ t ∈ Finset.range N, reboundRec ρ pulse t =
      (∑ t ∈ Finset.range N, pulse t) - reboundRec ρ pulse N := by
  induction N with
  | zero => simp [reboundRec]
  | succ N ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, mul_add]
    have hrec : reboundRec ρ pulse (N + 1) = ρ * reboundRec ρ pulse N + pulse N := rfl
    linarith

/-- After finite support `[0, M)`, `reboundRec` decays geometrically as `ρ ^ k * reboundRec M`. -/
theorem reboundRec_tail (ρ : ℝ) (pulse : ℕ → ℝ) {M : ℕ}
    (hsupp : ∀ t, M ≤ t → pulse t = 0) (k : ℕ) :
    reboundRec ρ pulse (M + k) = ρ ^ k * reboundRec ρ pulse M := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hadd : M + (k + 1) = (M + k) + 1 := by omega
    rw [hadd]
    change ρ * reboundRec ρ pulse (M + k) + pulse (M + k) = ρ ^ (k + 1) * reboundRec ρ pulse M
    rw [ih, hsupp (M + k) (by omega), add_zero, pow_succ]
    ring

/-- Convergence and exact total sum of `reboundRec` for finite-support `pulse` and `0 ≤ ρ < 1`. -/
theorem hasSum_reboundRec {ρ : ℝ} {pulse : ℕ → ℝ} {M : ℕ}
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hsupp : ∀ t, M ≤ t → pulse t = 0) :
    HasSum (reboundRec ρ pulse) ((1 - ρ)⁻¹ * ∑ t ∈ Finset.range M, pulse t) := by
  have h1ρ : 1 - ρ ≠ 0 := by linarith
  have hgeom : HasSum (fun k : ℕ => reboundRec ρ pulse (k + M))
      (reboundRec ρ pulse M * (1 - ρ)⁻¹) := by
    have hfun : (fun k : ℕ => reboundRec ρ pulse (k + M)) =
        (fun k : ℕ => ρ ^ k * reboundRec ρ pulse M) := by
      funext k
      rw [Nat.add_comm]
      exact reboundRec_tail ρ pulse hsupp k
    rw [hfun]
    have hg := (hasSum_geometric_of_lt_one hρ0 hρ1).mul_right (reboundRec ρ pulse M)
    convert hg using 1
    ring
  have hfull : HasSum (reboundRec ρ pulse)
      (reboundRec ρ pulse M * (1 - ρ)⁻¹ + ∑ t ∈ Finset.range M, reboundRec ρ pulse t) := by
    rw [← hasSum_nat_add_iff' M]
    convert hgeom using 1
    ring
  have htel := reboundRec_finite_telescope ρ pulse M
  have hval :
      reboundRec ρ pulse M * (1 - ρ)⁻¹ + ∑ t ∈ Finset.range M, reboundRec ρ pulse t =
        (1 - ρ)⁻¹ * ∑ t ∈ Finset.range M, pulse t := by
    field_simp [h1ρ]
    linarith
  rw [← hval]
  exact hfull

/-- Exact `HasSum` theorem for `CovariateEffectsNode` `rebound`:
`∑' t, (pulse t - rf * (1 - ρ) * rec t) = (1 - rf) * ∑ t ∈ range M, pulse t`. -/
theorem hasSum_reboundTerm {ρ : ℝ} (rf : ℝ) {pulse : ℕ → ℝ} {M : ℕ}
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hsupp : ∀ t, M ≤ t → pulse t = 0) :
    HasSum (reboundTerm ρ rf pulse) ((1 - rf) * ∑ t ∈ Finset.range M, pulse t) := by
  have h1ρ : 1 - ρ ≠ 0 := by linarith
  have hpulse : HasSum pulse (∑ t ∈ Finset.range M, pulse t) :=
    hasSum_sum_of_ne_finset_zero fun t ht => hsupp t (by simpa [Finset.mem_range] using ht)
  have hrec := (hasSum_reboundRec hρ0 hρ1 hsupp).mul_left (rf * (1 - ρ))
  have hsub := hpulse.sub hrec
  have hsum_eq :
      (∑ t ∈ Finset.range M, pulse t) -
        rf * (1 - ρ) * ((1 - ρ)⁻¹ * ∑ t ∈ Finset.range M, pulse t) =
      (1 - rf) * ∑ t ∈ Finset.range M, pulse t := by
    field_simp [h1ρ]
  rw [hsum_eq] at hsub
  exact hsub

/-- Closed-form `tsum` of the `rebound` effect over `ℕ`. -/
theorem tsum_reboundTerm_eq {ρ : ℝ} (rf : ℝ) {pulse : ℕ → ℝ} {M : ℕ}
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hsupp : ∀ t, M ≤ t → pulse t = 0) :
    (∑' t, reboundTerm ρ rf pulse t) = (1 - rf) * ∑ t ∈ Finset.range M, pulse t :=
  (hasSum_reboundTerm rf hρ0 hρ1 hsupp).tsum_eq

/-- **Exact zero net area at `rf = 1` over `ℕ`:** for the isolated additive `rebound` term with
`0 ≤ ρ < 1` and finite-support `pulse`, the infinite series converges to `0` at `rf = 1`
(for general `rf`, net area is `(1 - rf) * ∑ pulse`; Python defaults to
`rebound_frac_range = (0.35, 0.85)`, runs on a finite window leaving a residual tail, and applies
downstream closure/capacity clipping). -/
theorem reboundTerm_zero_area {ρ : ℝ} {pulse : ℕ → ℝ} {M : ℕ}
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hsupp : ∀ t, M ≤ t → pulse t = 0) :
    Summable (reboundTerm ρ 1 pulse) ∧ (∑' t, reboundTerm ρ 1 pulse t) = 0 := by
  have hs := hasSum_reboundTerm (1 : ℝ) hρ0 hρ1 hsupp
  exact ⟨hs.summable, by simpa using hs.tsum_eq⟩

end Aiono.Causal
