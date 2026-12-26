module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.InnerProductSpace.ProdL2
public import Mathlib.Data.List.GetD
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Multi-step VARX conditional-mean oracle recursion, crop-shift invariance, and
algebraic `L²` Pythagorean MMSE optimality mirroring
`aiono/offline/adapters.py::evaluate_varx_oracle_forecast`.

Following an algebraic inner-product-space projection style, conditional expectation given
`𝒢 = σ(history, params, shared & future covariates through horizon)` is modeled as an
idempotent self-adjoint linear projection on a real inner product space (avoiding heavy
`MeasureTheory.condExp` filtration boilerplate). Model parameters are held fixed in `ℝ`
(representing a realization conditioned on `𝒢`); conditional means of lagged past covariates
(`h_past`) and innovations (`h_noise`) are taken as hypotheses. -/

open Finset Matrix
open scoped BigOperators RealInnerProductSpace

@[expose] public section

namespace Aiono.Causal

/-! ## VARX Parameters, Data, and Exact Forecast Recursion -/

/-- VARX process parameters matching `_parse_varx_process_tensors`
(`lag_matrices : [p, N, N]`, `intercept : [N]`, `shared_effects : [N, S]`,
`future_effects : [F, N, N]`, `past_effects : [H, N, N]`, `exog_persistence : ρ`).
Note: Lean permits `p = 0`, `N = 0`, `horizon = 0`, and arbitrary real `ρ` as algebraic
generalizations; Python additionally enforces `p ≥ 1`, `N ≥ 1`, `horizon ≥ 1`, and
`0 ≤ ρ < 1` (`adapters.py::_parse_varx_process_tensors`, `evaluate_varx_oracle_forecast`). -/
structure VARXParams (p N S F H : ℕ) where
  lagMatrices : Fin p → Matrix (Fin N) (Fin N) ℝ
  intercept : Fin N → ℝ
  sharedEffects : Matrix (Fin N) (Fin S) ℝ
  futureEffects : Fin F → Matrix (Fin N) (Fin N) ℝ
  pastEffects : Fin H → Matrix (Fin N) (Fin N) ℝ
  persistence : ℝ

/-- Unpacked VARX time-series channels matching `y_mat`, `shared_mat`, `future_mat`, `past_mat`
in `evaluate_varx_oracle_forecast`. Note `future t j s` corresponds to `future_mat[t, s, j]`
and `past t j s` corresponds to `past_mat[t, s, j]`. -/
structure VARXData (N S F H : ℕ) where
  y : ℕ → Fin N → ℝ
  shared : ℕ → Fin S → ℝ
  future : ℕ → Fin F → Fin N → ℝ
  past : ℕ → Fin H → Fin N → ℝ

/-- Single-step forecast computation matching `adapters.py::evaluate_varx_oracle_forecast`:
`intercept + B_shared *ᵥ shared[t] + ∑_{l < p} A_l *ᵥ state[-1 - l] +
 ∑_{j < F} B_fut[j] *ᵥ future[t, j] + ∑_{j < H} B_past[j] *ᵥ pastHat[j]`. -/
def varxStep {p N S F H : ℕ} (params : VARXParams p N S F H)
    (shared_t : Fin S → ℝ) (future_t : Fin F → Fin N → ℝ)
    (state : List (Fin N → ℝ)) (pastHat : Fin H → Fin N → ℝ) : Fin N → ℝ :=
  fun i =>
    params.intercept i
      + (params.sharedEffects *ᵥ shared_t) i
      + ∑ l : Fin p, (params.lagMatrices l *ᵥ state.getD (state.length - 1 - l.val) 0) i
      + ∑ j : Fin F, (params.futureEffects j *ᵥ future_t j) i
      + ∑ j : Fin H, (params.pastEffects j *ᵥ pastHat j) i

/-- Initial history window `[y[origin - p], ..., y[origin - 1]]` matching
`history_state = [y_mat[t] for t in range(origin - lag_order, origin)]`. -/
def varxInitState {N : ℕ} (y : ℕ → Fin N → ℝ) (origin p : ℕ) : List (Fin N → ℝ) :=
  (List.range p).map fun i => y (origin - p + i)

theorem varxInitState_length {N : ℕ} (y : ℕ → Fin N → ℝ) (origin p : ℕ) :
    (varxInitState y origin p).length = p := by
  simp [varxInitState]

/-- Exact multi-step forecast loop matching `adapters.py::evaluate_varx_oracle_forecast`, decaying `pastHat` by
`params.persistence` *after* each forecast step so step `k` uses `ρ^k * past[origin - 1]`. -/
def varxLoop {p N S F H : ℕ} (params : VARXParams p N S F H)
    (data : VARXData N S F H) (origin : ℕ) :
    ℕ → List (Fin N → ℝ) → (Fin H → Fin N → ℝ) → List (Fin N → ℝ)
  | 0, _, _ => []
  | k + 1, state, pastHat =>
      let val := varxStep params (data.shared origin) (data.future origin) state pastHat
      let pastNext := fun j => params.persistence • pastHat j
      val :: varxLoop params data (origin + 1) k (state ++ [val]) pastNext

/-- Full multi-step VARX oracle forecast `[horizon, N]` matching `evaluate_varx_oracle_forecast`. -/
def evaluateVarxOracle {p N S F H : ℕ} (params : VARXParams p N S F H)
    (data : VARXData N S F H) (origin horizon : ℕ) : List (Fin N → ℝ) :=
  varxLoop params data origin horizon (varxInitState data.y origin p) (data.past (origin - 1))

/-- Direct indexed recursion for step `k` of the VARX oracle forecast (equivalent to `varxLoop`). -/
def varxForecastAt {p N S F H : ℕ} (params : VARXParams p N S F H)
    (data : VARXData N S F H) (origin : ℕ) (k : ℕ) : Fin N → ℝ :=
  fun i =>
    params.intercept i
      + (params.sharedEffects *ᵥ data.shared (origin + k)) i
      + ∑ l : Fin p,
          (params.lagMatrices l *ᵥ
            (if h : l.val < k then
              varxForecastAt params data origin (k - 1 - l.val)
            else
              data.y (origin + k - 1 - l.val))) i
      + ∑ j : Fin F, (params.futureEffects j *ᵥ data.future (origin + k) j) i
      + ∑ j : Fin H,
          (params.pastEffects j *ᵥ ((params.persistence ^ k) • data.past (origin - 1) j)) i
termination_by k
decreasing_by omega

/-- Helper: indexing `state ++ vals` at `len + k - 1 - l` reproduces the exact lag lookup used in
`evaluate_varx_oracle_forecast`. -/
private theorem getD_append_forecasts {p N S F H : ℕ} (params : VARXParams p N S F H)
    (data : VARXData N S F H) (origin s : ℕ) (ho : max 1 p ≤ origin)
    (state : List (Fin N → ℝ))
    (hlen : state.length = p + s)
    (hstate_init : ∀ i, i < p → state.getD i 0 = data.y (origin - p + i))
    (hstate_fore : ∀ m, m < s → state.getD (p + m) 0 = varxForecastAt params data origin m)
    (l : Fin p) :
    state.getD (state.length - 1 - l.val) 0 =
      if l.val < s then varxForecastAt params data origin (s - 1 - l.val)
      else data.y (origin + s - 1 - l.val) := by
  have hl : l.val < p := l.isLt
  have hp_le : p ≤ origin := le_trans (le_max_right 1 p) ho
  by_cases hlt : l.val < s
  · rw [ite_eq_left hlt]
    have hidx : state.length - 1 - l.val = p + (s - 1 - l.val) := by omega
    rw [hidx]
    exact hstate_fore (s - 1 - l.val) (by omega)
  · rw [ite_eq_right hlt]
    have hidx : state.length - 1 - l.val = p + s - 1 - l.val := by omega
    have hbound : p + s - 1 - l.val < p := by omega
    rw [hidx, hstate_init _ hbound]
    congr 1
    omega

private theorem varxLoop_getD_eq_forecastAt {p N S F H : ℕ} (params : VARXParams p N S F H)
    (data : VARXData N S F H) (origin : ℕ) (ho : max 1 p ≤ origin) :
    ∀ (rem s : ℕ) (state : List (Fin N → ℝ)) (pastHat : Fin H → Fin N → ℝ),
      state.length = p + s →
      (∀ i, i < p → state.getD i 0 = data.y (origin - p + i)) →
      (∀ m, m < s → state.getD (p + m) 0 = varxForecastAt params data origin m) →
      (∀ j, pastHat j = (params.persistence ^ s) • data.past (origin - 1) j) →
      (varxLoop params data (origin + s) rem state pastHat).length = rem ∧
      ∀ k, k < rem →
        (varxLoop params data (origin + s) rem state pastHat).getD k 0 =
          varxForecastAt params data origin (s + k) := by
  intro rem
  induction rem with
  | zero =>
      intro s state pastHat _ _ _ _
      exact ⟨rfl, fun _ hk => (Nat.not_lt_zero _ hk).elim⟩
  | succ rem ih =>
      intro s state pastHat hlen hinit hfore hpast
      have hval :
          varxStep params (data.shared (origin + s)) (data.future (origin + s)) state pastHat =
            varxForecastAt params data origin s := by
        funext i
        rw [varxForecastAt]
        unfold varxStep
        have hlag_eq :
            ∑ l : Fin p, (params.lagMatrices l *ᵥ state.getD (state.length - 1 - l.val) 0) i =
            ∑ l : Fin p, (params.lagMatrices l *ᵥ
              (if h : l.val < s then varxForecastAt params data origin (s - 1 - l.val)
               else data.y (origin + s - 1 - l.val))) i := by
          refine Finset.sum_congr rfl fun l _ => ?_
          rw [getD_append_forecasts params data origin s ho state hlen hinit hfore l]
          by_cases hlt : l.val < s <;> simp [hlt]
        have hpast_eq :
            ∑ j : Fin H, (params.pastEffects j *ᵥ pastHat j) i =
            ∑ j : Fin H,
              (params.pastEffects j *ᵥ ((params.persistence ^ s) • data.past (origin - 1) j)) i :=
          Finset.sum_congr rfl fun j _ => by rw [hpast j]
        rw [hlag_eq, hpast_eq]
      have hlen' : (state ++ [varxForecastAt params data origin s]).length = p + (s + 1) := by
        simp [hlen]; omega
      have hinit' : ∀ i, i < p →
          (state ++ [varxForecastAt params data origin s]).getD i 0 = data.y (origin - p + i) := by
        intro i hi
        have hlt_len : i < state.length := by omega
        have hlt_app : i < (state ++ [varxForecastAt params data origin s]).length := by
          simp [List.length_append]; omega
        rw [List.getD_eq_getElem _ _ hlt_app, List.getElem_append_left hlt_len]
        have := hinit i hi
        rwa [List.getD_eq_getElem _ _ hlt_len] at this
      have hfore' : ∀ m, m < s + 1 →
          (state ++ [varxForecastAt params data origin s]).getD (p + m) 0 =
            varxForecastAt params data origin m := by
        intro m hm
        by_cases hms : m < s
        · have hlt_len : p + m < state.length := by omega
          have hlt_app : p + m < (state ++ [varxForecastAt params data origin s]).length := by
            simp [List.length_append]; omega
          rw [List.getD_eq_getElem _ _ hlt_app, List.getElem_append_left hlt_len]
          have := hfore m hms
          rwa [List.getD_eq_getElem _ _ hlt_len] at this
        · have hm_eq : m = s := by omega
          subst hm_eq
          have hidx : p + m = state.length := by omega
          have hlt_app : p + m < (state ++ [varxForecastAt params data origin m]).length := by
            simp [List.length_append, hidx]
          rw [List.getD_eq_getElem _ _ hlt_app, List.getElem_append_right (by omega)]
          simp [hidx]
      have hpast' : ∀ j, params.persistence • pastHat j =
          (params.persistence ^ (s + 1)) • data.past (origin - 1) j := by
        intro j
        rw [hpast j, smul_smul, pow_succ']
      have hrec := ih (s + 1) (state ++ [varxForecastAt params data origin s])
        (fun j => params.persistence • pastHat j) hlen' hinit' hfore' hpast'
      have hadd : origin + (s + 1) = origin + s + 1 := by omega
      rw [hadd] at hrec
      dsimp only [varxLoop]
      rw [hval]
      refine ⟨by simp [hrec.1], ?_⟩
      intro k hk
      cases k with
      | zero => simp
      | succ k' =>
          have hk' : k' < rem := by omega
          have := hrec.2 k' hk'
          have hsk : s + 1 + k' = s + (k' + 1) := by omega
          simpa [hsk] using this

/-- The exact Python-mirroring `varxLoop` produces the same forecast length and entries as the
direct closed-index recurrence `varxForecastAt` for every valid `origin ≥ max 1 p`. -/
theorem evaluateVarxOracle_spec {p N S F H : ℕ} (params : VARXParams p N S F H)
    (data : VARXData N S F H) {origin horizon : ℕ} (ho : max 1 p ≤ origin) :
    (evaluateVarxOracle params data origin horizon).length = horizon ∧
    ∀ k, k < horizon →
      (evaluateVarxOracle params data origin horizon).getD k 0 =
        varxForecastAt params data origin k := by
  unfold evaluateVarxOracle
  have hinit : ∀ i, i < p → (varxInitState data.y origin p).getD i 0 = data.y (origin - p + i) := by
    intro i hi
    unfold varxInitState
    have hlt : i < ((List.range p).map fun t => data.y (origin - p + t)).length := by simp [hi]
    rw [List.getD_eq_getElem _ _ hlt]
    simp
  have h := varxLoop_getD_eq_forecastAt params data origin ho horizon 0
    (varxInitState data.y origin p) (data.past (origin - 1))
    (by simp [varxInitState]) hinit (fun _ hm => (Nat.not_lt_zero _ hm).elim)
    (fun j => by simp)
  simpa using h

/-! ## Raw Channel Layout & Crop-Shift Invariance -/

/-- Channel index mapping mirroring `recipe["channels"]` in `_validate_varx_layout`
(`adapters.py::_validate_varx_layout`). Note: Lean intentionally omits uniqueness/completeness checks;
`evaluateVarxOracle_crop_shift_invariant` holds even for non-injective layouts. -/
structure VARXLayout (C N S F H : ℕ) where
  targetCh : Fin N → Fin C
  sharedCh : Fin S → Fin C
  futureCh : Fin F → Fin N → Fin C
  pastCh : Fin H → Fin N → Fin C

/-- Unpack a raw `[C, T]` series into `VARXData` via `layout`. -/
def unpackVarxSeries {C N S F H : ℕ} (layout : VARXLayout C N S F H)
    (series : Fin C → ℕ → ℝ) : VARXData N S F H where
  y t s := series (layout.targetCh s) t
  shared t j := series (layout.sharedCh j) t
  future t j s := series (layout.futureCh j s) t
  past t j s := series (layout.pastCh j s) t

/-- Finite slice `series[:, c : c + L']` (with zero padding outside `[0, L')`, mirroring the
valid slice passed to `evaluate_varx_oracle_forecast`). -/
def cropRawSeries {C : ℕ} (series : Fin C → ℕ → ℝ) (c L' : ℕ) : Fin C → ℕ → ℝ :=
  fun ch t => if t < L' then series ch (c + t) else 0

/-- Direct indexed recursion only reads initial history `y` in `[origin - p, origin)`,
`shared`/`future` in `[origin, origin + k]`, and `past` at `origin - 1`. -/
theorem varxForecastAt_congr {p N S F H : ℕ} (params : VARXParams p N S F H)
    (d₁ d₂ : VARXData N S F H) {o₁ o₂ : ℕ} (ho₁ : max 1 p ≤ o₁) (ho₂ : max 1 p ≤ o₂)
    (k : ℕ)
    (hy : ∀ t, t < p → d₁.y (o₁ - p + t) = d₂.y (o₂ - p + t))
    (hsh : ∀ s, s ≤ k → d₁.shared (o₁ + s) = d₂.shared (o₂ + s))
    (hfut : ∀ s, s ≤ k → d₁.future (o₁ + s) = d₂.future (o₂ + s))
    (hpast : d₁.past (o₁ - 1) = d₂.past (o₂ - 1)) :
    varxForecastAt params d₁ o₁ k = varxForecastAt params d₂ o₂ k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    funext i
    conv_lhs => rw [varxForecastAt]
    conv_rhs => rw [varxForecastAt]
    rw [hsh k le_rfl, hfut k le_rfl, hpast]
    have hlag :
        ∑ l : Fin p,
          (params.lagMatrices l *ᵥ
            (if h : l.val < k then varxForecastAt params d₁ o₁ (k - 1 - l.val)
             else d₁.y (o₁ + k - 1 - l.val))) i =
        ∑ l : Fin p,
          (params.lagMatrices l *ᵥ
            (if h : l.val < k then varxForecastAt params d₂ o₂ (k - 1 - l.val)
             else d₂.y (o₂ + k - 1 - l.val))) i := by
      refine Finset.sum_congr rfl fun l _ => ?_
      by_cases hlt : l.val < k
      · rw [dite_eq_left hlt, dite_eq_left hlt]
        have hprev := ih (k - 1 - l.val) (by omega)
          (fun s hs => hsh s (by omega))
          (fun s hs => hfut s (by omega))
        rw [hprev]
      · rw [dite_eq_right hlt, dite_eq_right hlt]
        have hl : l.val < p := l.isLt
        have hidx1 : o₁ + k - 1 - l.val = o₁ - p + (p + k - 1 - l.val) := by omega
        have hidx2 : o₂ + k - 1 - l.val = o₂ - p + (p + k - 1 - l.val) := by omega
        rw [hidx1, hidx2, hy (p + k - 1 - l.val) (by omega)]
    rw [hlag]

/-- **Crop-Shift Invariance (Raw Finite Slice):** evaluating `evaluateVarxOracle` on the
cropped window `series[:, c : c + L']` at crop-relative `originRel` matches full-trajectory
evaluation at `originRel + c` identically whenever `max 1 p ≤ originRel` and
`originRel + horizon ≤ L'`. -/
theorem evaluateVarxOracle_crop_shift_invariant {C p N S F H : ℕ}
    (params : VARXParams p N S F H) (layout : VARXLayout C N S F H)
    (series : Fin C → ℕ → ℝ) (c L' originRel horizon : ℕ)
    (ho : max 1 p ≤ originRel) (hlen : originRel + horizon ≤ L') :
    evaluateVarxOracle params (unpackVarxSeries layout (cropRawSeries series c L'))
        originRel horizon =
      evaluateVarxOracle params (unpackVarxSeries layout series) (originRel + c) horizon := by
  have ho_full : max 1 p ≤ originRel + c := le_trans ho (Nat.le_add_right _ _)
  have h1 := evaluateVarxOracle_spec params
    (unpackVarxSeries layout (cropRawSeries series c L')) (horizon := horizon) ho
  have h2 := evaluateVarxOracle_spec params
    (unpackVarxSeries layout series) (horizon := horizon) ho_full
  apply List.ext_getElem (by rw [h1.1, h2.1])
  intro k hk1 hk2
  have hk : k < horizon := by omega
  have hg1 := h1.2 k hk
  have hg2 := h2.2 k hk
  rw [List.getD_eq_getElem _ _ hk1] at hg1
  rw [List.getD_eq_getElem _ _ hk2] at hg2
  rw [hg1, hg2]
  refine varxForecastAt_congr params _ _ ho ho_full k ?_ ?_ ?_ ?_
  · intro t ht
    funext s
    have hlt : originRel - p + t < L' := by omega
    have hadd : c + (originRel - p + t) = originRel + c - p + t := by omega
    simp [unpackVarxSeries, cropRawSeries, hlt, hadd]
  · intro s hs
    funext j
    have hlt : originRel + s < L' := by omega
    have hadd : c + (originRel + s) = originRel + c + s := by omega
    simp [unpackVarxSeries, cropRawSeries, hlt, hadd]
  · intro s hs
    funext j s'
    have hlt : originRel + s < L' := by omega
    have hadd : c + (originRel + s) = originRel + c + s := by omega
    simp [unpackVarxSeries, cropRawSeries, hlt, hadd]
  · funext j s'
    have hlt : originRel - 1 < L' := by omega
    have hadd : c + (originRel - 1) = originRel + c - 1 := by omega
    simp [unpackVarxSeries, cropRawSeries, hlt, hadd]

/-- Finite-tensor slice variant (`series : Fin C → Fin T → ℝ`, strictly bounded slice
`c + L' ≤ T`): evaluating on `fun ch t => series ch ⟨c + t.val, ...⟩` matches full evaluation
at `originRel + c`. -/
def extendZero {C T : ℕ} (series : Fin C → Fin T → ℝ) : Fin C → ℕ → ℝ :=
  fun ch t => if h : t < T then series ch ⟨t, h⟩ else 0

theorem evaluateVarxOracle_fin_crop_shift_invariant {C T p N S F H : ℕ}
    (params : VARXParams p N S F H) (layout : VARXLayout C N S F H)
    (series : Fin C → Fin T → ℝ) (c L' originRel horizon : ℕ)
    (hslice : c + L' ≤ T) (ho : max 1 p ≤ originRel) (hlen : originRel + horizon ≤ L') :
    let cropped : Fin C → Fin L' → ℝ :=
      fun ch t => series ch ⟨c + t.val, by omega⟩
    evaluateVarxOracle params (unpackVarxSeries layout (extendZero cropped))
        originRel horizon =
      evaluateVarxOracle params (unpackVarxSeries layout (extendZero series))
        (originRel + c) horizon := by
  intro cropped
  have heq : cropRawSeries (extendZero series) c L' = extendZero cropped := by
    funext ch t
    by_cases ht : t < L'
    · have hc : c + t < T := by omega
      simp [cropRawSeries, extendZero, cropped, ht, hc]
    · simp [cropRawSeries, extendZero, ht]
  rw [← heq]
  exact evaluateVarxOracle_crop_shift_invariant params layout (extendZero series)
    c L' originRel horizon ho hlen

/-! ## Algebraic `L²` Conditional Expectation & Pythagorean MMSE Optimality -/

/-- Algebraic `L²` conditional expectation operator `E_G : E →ₗ[ℝ] E` modeled as a
self-adjoint idempotent linear projection on a real inner product space `E`.
A random variable `X : E` is `𝒢`-measurable iff `E_G X = X`. -/
structure CondExpOp (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  proj : E →ₗ[ℝ] E
  idem : ∀ x, proj (proj x) = proj x
  selfAdj : ∀ x y, ⟪proj x, y⟫ = ⟪x, proj y⟫

namespace CondExpOp

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Orthogonality of the residual `Y - E_G Y` to every `𝒢`-measurable `Z` (`E_G Z = Z`). -/
theorem residual_orth_measurable (op : CondExpOp E) (Y Z : E) (hZ : op.proj Z = Z) :
    ⟪Y - op.proj Y, Z⟫ = 0 := by
  rw [inner_sub_left, op.selfAdj Y Z, hZ, sub_self]

/-- Scalar **Pythagorean MSE Decomposition**: for every `𝒢`-measurable predictor `Ŷ`,
`‖Y - Ŷ‖² = ‖Y - E_G Y‖² + ‖E_G Y - Ŷ‖²`. -/
theorem pythagorean_mse (op : CondExpOp E) (Y Yhat : E) (hmeas : op.proj Yhat = Yhat) :
    ‖Y - Yhat‖ ^ 2 = ‖Y - op.proj Y‖ ^ 2 + ‖op.proj Y - Yhat‖ ^ 2 := by
  have hdiff : Y - Yhat = (Y - op.proj Y) + (op.proj Y - Yhat) := by abel
  have horth : ⟪Y - op.proj Y, op.proj Y - Yhat⟫ = 0 := by
    apply op.residual_orth_measurable
    rw [map_sub, op.idem, hmeas]
  rw [hdiff, norm_add_sq_real, horth]
  ring

/-- `E_G Y` uniquely minimizes squared `L²` prediction error among all `𝒢`-measurable predictors,
with equality iff `‖E_G Y - Ŷ‖ = 0`. -/
theorem mmse_optimal (op : CondExpOp E) (Y Yhat : E) (hmeas : op.proj Yhat = Yhat) :
    ‖Y - op.proj Y‖ ^ 2 ≤ ‖Y - Yhat‖ ^ 2 ∧
      (‖Y - Yhat‖ ^ 2 = ‖Y - op.proj Y‖ ^ 2 ↔ ‖op.proj Y - Yhat‖ = 0) := by
  have hpyth := op.pythagorean_mse Y Yhat hmeas
  refine ⟨by linarith [sq_nonneg ‖op.proj Y - Yhat‖], ?_⟩
  constructor
  · intro heq
    have hsq : ‖op.proj Y - Yhat‖ ^ 2 = 0 := by linarith
    exact sq_eq_zero_iff.mp hsq
  · intro hz
    rw [hpyth, hz]
    ring

/-- Multi-target Pythagorean MSE decomposition over `Fin N`. -/
theorem multi_pythagorean_mse {N : ℕ} (op : CondExpOp E) (Y Yhat : Fin N → E)
    (hmeas : ∀ i, op.proj (Yhat i) = Yhat i) :
    ∑ i : Fin N, ‖Y i - Yhat i‖ ^ 2 =
      (∑ i : Fin N, ‖Y i - op.proj (Y i)‖ ^ 2) +
      (∑ i : Fin N, ‖op.proj (Y i) - Yhat i‖ ^ 2) := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => op.pythagorean_mse (Y i) (Yhat i) (hmeas i)

/-- Multi-target MMSE optimality over `Fin N` with equality iff every coordinate matches `E_G`. -/
theorem multi_mmse_optimal {N : ℕ} (op : CondExpOp E) (Y Yhat : Fin N → E)
    (hmeas : ∀ i, op.proj (Yhat i) = Yhat i) :
    ∑ i : Fin N, ‖Y i - op.proj (Y i)‖ ^ 2 ≤ ∑ i : Fin N, ‖Y i - Yhat i‖ ^ 2 ∧
      (∑ i : Fin N, ‖Y i - Yhat i‖ ^ 2 = ∑ i : Fin N, ‖Y i - op.proj (Y i)‖ ^ 2 ↔
        ∀ i, ‖op.proj (Y i) - Yhat i‖ = 0) := by
  have hpyth := op.multi_pythagorean_mse Y Yhat hmeas
  have hnn : 0 ≤ ∑ i : Fin N, ‖op.proj (Y i) - Yhat i‖ ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg _
  refine ⟨by linarith, ?_⟩
  constructor
  · intro heq i
    have hsum0 : ∑ j : Fin N, ‖op.proj (Y j) - Yhat j‖ ^ 2 = 0 := by linarith
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _).mp hsum0
    exact sq_eq_zero_iff.mp (hall i (Finset.mem_univ i))
  · intro hz
    have hsum0 : ∑ i : Fin N, ‖op.proj (Y i) - Yhat i‖ ^ 2 = 0 :=
      Finset.sum_eq_zero fun i _ => by rw [hz i]; ring
    linarith

end CondExpOp

/-! ## Conditional-Mean Recursion Theorem for the Lagged-Past VARX DGP -/

/-- Lift a real matrix–vector product `M *ᵥ v` to an `E`-valued vector `v : Fin m → E`. -/
def matVecE {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n m : ℕ}
    (M : Matrix (Fin n) (Fin m) ℝ) (v : Fin m → E) : Fin n → E :=
  fun i => ∑ j : Fin m, M i j • v j

theorem proj_matVecE {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n m : ℕ}
    (op : CondExpOp E) (M : Matrix (Fin n) (Fin m) ℝ) (v : Fin m → E) :
    (fun i => op.proj (matVecE M v i)) = matVecE M (fun j => op.proj (v j)) := by
  funext i
  simp [matVecE, map_sum, map_smul]

/-- `E`-valued VARX data-generating process with lagged past exogenous term `B_past p_{t-1}`
and additive innovation `ε_t`. -/
structure VARXDGP (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (p N S F H : ℕ) where
  params : VARXParams p N S F H
  origin : ℕ
  horizon : ℕ
  origin_ge : max 1 p ≤ origin
  interceptE : Fin N → E
  yE : ℕ → Fin N → E
  sharedE : ℕ → Fin S → E
  futureE : ℕ → Fin F → Fin N → E
  pastE : ℕ → Fin H → Fin N → E
  noiseE : ℕ → Fin N → E
  dgp_eq : ∀ k, k < horizon → ∀ i : Fin N,
    yE (origin + k) i =
      interceptE i
        + matVecE params.sharedEffects (sharedE (origin + k)) i
        + ∑ l : Fin p, matVecE (params.lagMatrices l) (yE (origin + k - 1 - l.val)) i
        + ∑ j : Fin F, matVecE (params.futureEffects j) (futureE (origin + k) j) i
        + ∑ j : Fin H, matVecE (params.pastEffects j) (pastE (origin - 1 + k) j) i
        + noiseE (origin + k) i

/-- `E`-valued deterministic VARX conditional-mean recursion (generalizes `varxForecastAt` from
`ℝ` to any real inner product space `E`). -/
def varxForecastAtE {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {p N S F H : ℕ}
    (params : VARXParams p N S F H) (interceptE : Fin N → E)
    (yE : ℕ → Fin N → E) (sharedE : ℕ → Fin S → E)
    (futureE : ℕ → Fin F → Fin N → E) (pastE : ℕ → Fin H → Fin N → E)
    (origin k : ℕ) : Fin N → E :=
  fun i =>
    interceptE i
      + matVecE params.sharedEffects (sharedE (origin + k)) i
      + ∑ l : Fin p,
          matVecE (params.lagMatrices l)
            (if h : l.val < k then
              varxForecastAtE params interceptE yE sharedE futureE pastE origin (k - 1 - l.val)
            else
              yE (origin + k - 1 - l.val)) i
      + ∑ j : Fin F, matVecE (params.futureEffects j) (futureE (origin + k) j) i
      + ∑ j : Fin H,
          matVecE (params.pastEffects j) ((params.persistence ^ k) • pastE (origin - 1) j) i
termination_by k
decreasing_by omega

/-- For scalar embedding `r ↦ r • e₀`, the `E`-valued recursion agrees identically with
`varxForecastAt` on real data. -/
theorem varxForecastAtE_const {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {p N S F H : ℕ} (params : VARXParams p N S F H) (data : VARXData N S F H)
    (e₀ : E) (origin k : ℕ) (i : Fin N) :
    varxForecastAtE params
      (fun s => params.intercept s • e₀)
      (fun t s => data.y t s • e₀)
      (fun t s => data.shared t s • e₀)
      (fun t j s => data.future t j s • e₀)
      (fun t j s => data.past t j s • e₀)
      origin k i = varxForecastAt params data origin k i • e₀ := by
  conv_lhs => unfold varxForecastAtE
  conv_rhs => unfold varxForecastAt
  have hmv : ∀ {m : ℕ} (M : Matrix (Fin N) (Fin m) ℝ) (v : Fin m → ℝ) (s : Fin N),
      matVecE M (fun j => v j • e₀) s = (M *ᵥ v) s • e₀ := by
    intro m M v s
    simp [matVecE, Matrix.mulVec, dotProduct, smul_smul, Finset.sum_smul]
  rw [hmv params.sharedEffects (data.shared (origin + k)) i]
  have hlag :
      ∑ l : Fin p,
        matVecE (params.lagMatrices l)
          (if h : l.val < k then
            varxForecastAtE params
              (fun s => params.intercept s • e₀)
              (fun t s => data.y t s • e₀)
              (fun t s => data.shared t s • e₀)
              (fun t j s => data.future t j s • e₀)
              (fun t j s => data.past t j s • e₀)
              origin (k - 1 - l.val)
          else fun s => data.y (origin + k - 1 - l.val) s • e₀) i =
      (∑ l : Fin p,
        (params.lagMatrices l *ᵥ
          (if h : l.val < k then varxForecastAt params data origin (k - 1 - l.val)
           else data.y (origin + k - 1 - l.val))) i) • e₀ := by
    rw [Finset.sum_smul]
    refine Finset.sum_congr rfl fun l _ => ?_
    by_cases hlt : l.val < k
    · rw [dite_eq_left hlt, dite_eq_left hlt]
      have hih :
          varxForecastAtE params
            (fun s => params.intercept s • e₀)
            (fun t s => data.y t s • e₀)
            (fun t s => data.shared t s • e₀)
            (fun t j s => data.future t j s • e₀)
            (fun t j s => data.past t j s • e₀)
            origin (k - 1 - l.val) =
          fun s => varxForecastAt params data origin (k - 1 - l.val) s • e₀ := by
        funext s
        exact varxForecastAtE_const params data e₀ origin (k - 1 - l.val) s
      rw [hih, hmv]
    · rw [dite_eq_right hlt, dite_eq_right hlt, hmv]
  have hfut :
      ∑ j : Fin F, matVecE (params.futureEffects j)
        (fun s => data.future (origin + k) j s • e₀) i =
      (∑ j : Fin F, (params.futureEffects j *ᵥ data.future (origin + k) j) i) • e₀ := by
    rw [Finset.sum_smul]
    exact Finset.sum_congr rfl fun j _ => hmv _ _ i
  have hpast :
      ∑ j : Fin H, matVecE (params.pastEffects j)
        ((params.persistence ^ k) • (fun s => data.past (origin - 1) j s • e₀)) i =
      (∑ j : Fin H,
        (params.pastEffects j *ᵥ ((params.persistence ^ k) • data.past (origin - 1) j)) i) • e₀ := by
    rw [Finset.sum_smul]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hsm : (params.persistence ^ k) • (fun s => data.past (origin - 1) j s • e₀) =
        fun s => ((params.persistence ^ k) * data.past (origin - 1) j s) • e₀ := by
      funext s; simp [smul_smul]
    rw [hsm, hmv]
    rfl
  rw [hlag, hfut, hpast]
  simp [add_smul]
termination_by k
decreasing_by omega

/-- **Conditional-Mean Recursion Theorem:** under `𝒢 = σ(history, params, shared & future
covariates through horizon)` with `E_G[p_{o-1+k}] = ρ^k p_{o-1}` and `E_G[ε_{o+k}] = 0`, the
deterministic VARX recursion equals `E_G[Y_{o+k}]` for every `k < horizon` and target `i`. -/
theorem varx_condExp_eq_forecastAt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {p N S F H : ℕ} (op : CondExpOp E) (dgp : VARXDGP E p N S F H)
    (h_int : ∀ i, op.proj (dgp.interceptE i) = dgp.interceptE i)
    (h_hist : ∀ t, dgp.origin - p ≤ t → t < dgp.origin → ∀ i, op.proj (dgp.yE t i) = dgp.yE t i)
    (h_sh : ∀ k, k < dgp.horizon → ∀ s,
      op.proj (dgp.sharedE (dgp.origin + k) s) = dgp.sharedE (dgp.origin + k) s)
    (h_fut : ∀ k, k < dgp.horizon → ∀ j i,
      op.proj (dgp.futureE (dgp.origin + k) j i) = dgp.futureE (dgp.origin + k) j i)
    (h_past : ∀ k, k < dgp.horizon → ∀ j i,
      op.proj (dgp.pastE (dgp.origin - 1 + k) j i) =
        (dgp.params.persistence ^ k) • dgp.pastE (dgp.origin - 1) j i)
    (h_noise : ∀ k, k < dgp.horizon → ∀ i, op.proj (dgp.noiseE (dgp.origin + k) i) = 0)
    (k : ℕ) (hk : k < dgp.horizon) (i : Fin N) :
    op.proj (dgp.yE (dgp.origin + k) i) =
      varxForecastAtE dgp.params dgp.interceptE dgp.yE dgp.sharedE dgp.futureE dgp.pastE
        dgp.origin k i := by
  have h1 := dgp.dgp_eq k hk i
  rw [h1]
  conv_rhs => unfold varxForecastAtE
  simp only [map_add, map_sum, h_int i, h_noise k hk i, add_zero]
  have hsh_eq :
      op.proj (matVecE dgp.params.sharedEffects (dgp.sharedE (dgp.origin + k)) i) =
        matVecE dgp.params.sharedEffects (dgp.sharedE (dgp.origin + k)) i := by
    have := congrFun (proj_matVecE op dgp.params.sharedEffects (dgp.sharedE (dgp.origin + k))) i
    simpa [h_sh k hk] using this
  have hfut_eq : ∀ j : Fin F,
      op.proj (matVecE (dgp.params.futureEffects j) (dgp.futureE (dgp.origin + k) j) i) =
        matVecE (dgp.params.futureEffects j) (dgp.futureE (dgp.origin + k) j) i := by
    intro j
    have := congrFun (proj_matVecE op (dgp.params.futureEffects j) (dgp.futureE (dgp.origin + k) j)) i
    simpa [h_fut k hk j] using this
  have hpast_eq : ∀ j : Fin H,
      op.proj (matVecE (dgp.params.pastEffects j) (dgp.pastE (dgp.origin - 1 + k) j) i) =
        matVecE (dgp.params.pastEffects j)
          ((dgp.params.persistence ^ k) • dgp.pastE (dgp.origin - 1) j) i := by
    intro j
    have := congrFun (proj_matVecE op (dgp.params.pastEffects j) (dgp.pastE (dgp.origin - 1 + k) j)) i
    rw [this]; congr 1; funext s; exact h_past k hk j s
  have hlag_eq : ∀ l : Fin p,
      op.proj (matVecE (dgp.params.lagMatrices l) (dgp.yE (dgp.origin + k - 1 - l.val)) i) =
        matVecE (dgp.params.lagMatrices l)
          (if h : l.val < k then
            varxForecastAtE dgp.params dgp.interceptE dgp.yE dgp.sharedE dgp.futureE dgp.pastE
              dgp.origin (k - 1 - l.val)
          else dgp.yE (dgp.origin + k - 1 - l.val)) i := by
    intro l
    have hproj := congrFun
      (proj_matVecE op (dgp.params.lagMatrices l) (dgp.yE (dgp.origin + k - 1 - l.val))) i
    rw [hproj]
    by_cases hlt : l.val < k
    · rw [dite_eq_left hlt]
      have hsub : dgp.origin + k - 1 - l.val = dgp.origin + (k - 1 - l.val) := by omega
      congr 1; funext s
      rw [hsub]
      exact varx_condExp_eq_forecastAt op dgp h_int h_hist h_sh h_fut h_past h_noise
        (k - 1 - l.val) (by omega) s
    · rw [dite_eq_right hlt]
      have hl : l.val < p := l.isLt
      have ho : max 1 p ≤ dgp.origin := dgp.origin_ge
      congr 1; funext s
      exact h_hist (dgp.origin + k - 1 - l.val) (by omega) (by omega) s
  rw [hsh_eq]
  simp_rw [hlag_eq, hfut_eq, hpast_eq]
termination_by k
decreasing_by omega

/-- Applying any linear evaluation functional `ev : E →ₗ[ℝ] ℝ` (e.g. pointwise evaluation at
a sample outcome `ω`) commutes identically with `varxForecastAtE`, linking the `E`-valued
conditional-mean recursion directly to the real scalar recursion `varxForecastAt` (and hence
`evaluateVarxOracle` via `evaluateVarxOracle_spec`) whenever `ev (interceptE i) = params.intercept i`.
Post-origin realizations of `yE` and `pastE` are not read. -/
theorem map_varxForecastAtE {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {p N S F H : ℕ} (ev : E →ₗ[ℝ] ℝ)
    (params : VARXParams p N S F H) (interceptE : Fin N → E)
    (yE : ℕ → Fin N → E) (sharedE : ℕ → Fin S → E)
    (futureE : ℕ → Fin F → Fin N → E) (pastE : ℕ → Fin H → Fin N → E)
    (h_int : ∀ i, ev (interceptE i) = params.intercept i)
    (origin k : ℕ) (i : Fin N) :
    let data : VARXData N S F H :=
      { y := fun t s => ev (yE t s)
        shared := fun t s => ev (sharedE t s)
        future := fun t j s => ev (futureE t j s)
        past := fun t j s => ev (pastE t j s) }
    ev (varxForecastAtE params interceptE yE sharedE futureE pastE origin k i) =
      varxForecastAt params data origin k i := by
  intro data
  induction k using Nat.strong_induction_on generalizing i with
  | _ k ih =>
    conv_lhs => rw [varxForecastAtE]
    conv_rhs => rw [varxForecastAt]
    have hmv : ∀ {m : ℕ} (M : Matrix (Fin N) (Fin m) ℝ) (v : Fin m → E) (s : Fin N),
        ev (matVecE M v s) = (M *ᵥ fun j => ev (v j)) s := by
      intro m M v s
      simp [matVecE, Matrix.mulVec, dotProduct, map_sum, map_smul, smul_eq_mul]
    simp only [map_add, map_sum, h_int i, hmv]
    have hlag :
        ∑ l : Fin p,
          (params.lagMatrices l *ᵥ fun j =>
            ev ((if h : l.val < k then
              varxForecastAtE params interceptE yE sharedE futureE pastE origin (k - 1 - l.val)
            else yE (origin + k - 1 - l.val)) j)) i =
        ∑ l : Fin p,
          (params.lagMatrices l *ᵥ
            (if h : l.val < k then varxForecastAt params data origin (k - 1 - l.val)
             else data.y (origin + k - 1 - l.val))) i := by
      refine Finset.sum_congr rfl fun l _ => ?_
      by_cases hlt : l.val < k
      · rw [dite_eq_left hlt, dite_eq_left hlt]
        congr 2; funext j
        exact ih (k - 1 - l.val) (by omega) j
      · rw [dite_eq_right hlt, dite_eq_right hlt]
    have hpast :
        ∑ j : Fin H,
          (params.pastEffects j *ᵥ fun s =>
            ev ((params.persistence ^ k • pastE (origin - 1) j) s)) i =
        ∑ j : Fin H,
          (params.pastEffects j *ᵥ (params.persistence ^ k • data.past (origin - 1) j)) i := by
      refine Finset.sum_congr rfl fun j _ => ?_
      congr 2; funext s
      simp [data, map_smul, smul_eq_mul]
    rw [hlag, hpast]

/-- **Multi-Step VARX Oracle MMSE Optimality (Algebraic `L²`):** combining the conditional-mean
recursion with the algebraic `L²` Pythagorean theorem, `varxForecastAtE` achieves the exact
global minimum squared error over all `𝒢`-measurable predictors `Ŷ`, with equality iff
`‖Ŷ_oracle - Ŷ‖ = 0` at every step and target. Under `map_varxForecastAtE` and
`evaluateVarxOracle_spec`, any linear evaluation map preserving `intercept` reproduces
`evaluateVarxOracle` on the evaluated data. -/
theorem varx_oracle_mmse_optimal {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {p N S F H : ℕ} (op : CondExpOp E) (dgp : VARXDGP E p N S F H)
    (h_int : ∀ i, op.proj (dgp.interceptE i) = dgp.interceptE i)
    (h_hist : ∀ t, dgp.origin - p ≤ t → t < dgp.origin → ∀ i, op.proj (dgp.yE t i) = dgp.yE t i)
    (h_sh : ∀ k, k < dgp.horizon → ∀ s,
      op.proj (dgp.sharedE (dgp.origin + k) s) = dgp.sharedE (dgp.origin + k) s)
    (h_fut : ∀ k, k < dgp.horizon → ∀ j i,
      op.proj (dgp.futureE (dgp.origin + k) j i) = dgp.futureE (dgp.origin + k) j i)
    (h_past : ∀ k, k < dgp.horizon → ∀ j i,
      op.proj (dgp.pastE (dgp.origin - 1 + k) j i) =
        (dgp.params.persistence ^ k) • dgp.pastE (dgp.origin - 1) j i)
    (h_noise : ∀ k, k < dgp.horizon → ∀ i, op.proj (dgp.noiseE (dgp.origin + k) i) = 0)
    (Yhat : Fin dgp.horizon → Fin N → E)
    (hmeas : ∀ k i, op.proj (Yhat k i) = Yhat k i) :
    let Yoracle : Fin dgp.horizon → Fin N → E := fun k =>
      varxForecastAtE dgp.params dgp.interceptE dgp.yE dgp.sharedE dgp.futureE dgp.pastE
        dgp.origin k.val
    (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yhat k i‖ ^ 2 =
      (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yoracle k i‖ ^ 2) +
      (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖Yoracle k i - Yhat k i‖ ^ 2)) ∧
    (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yoracle k i‖ ^ 2 ≤
      ∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yhat k i‖ ^ 2) ∧
    (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yhat k i‖ ^ 2 =
      ∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yoracle k i‖ ^ 2 ↔
      ∀ k i, ‖Yoracle k i - Yhat k i‖ = 0) := by
  intro Yoracle
  have horac : ∀ (k : Fin dgp.horizon) (i : Fin N),
      op.proj (dgp.yE (dgp.origin + k.val) i) = Yoracle k i :=
    fun k i => varx_condExp_eq_forecastAt op dgp h_int h_hist h_sh h_fut h_past h_noise
      k.val k.isLt i
  have hpyth :
      ∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yhat k i‖ ^ 2 =
      (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖dgp.yE (dgp.origin + k.val) i - Yoracle k i‖ ^ 2) +
      (∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖Yoracle k i - Yhat k i‖ ^ 2) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hk := op.multi_pythagorean_mse
      (fun i => dgp.yE (dgp.origin + k.val) i) (Yhat k) (hmeas k)
    simpa [horac k] using hk
  have hnn : 0 ≤ ∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖Yoracle k i - Yhat k i‖ ^ 2 :=
    Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun i _ => sq_nonneg _
  refine ⟨hpyth, by linarith, ?_⟩
  constructor
  · intro heq k i
    have hsum0 : ∑ k' : Fin dgp.horizon, ∑ i' : Fin N, ‖Yoracle k' i' - Yhat k' i'‖ ^ 2 = 0 := by
      linarith
    have hallk := (Finset.sum_eq_zero_iff_of_nonneg fun k' _ =>
      Finset.sum_nonneg fun i' _ => sq_nonneg _).mp hsum0 k (Finset.mem_univ k)
    have halli := (Finset.sum_eq_zero_iff_of_nonneg fun i' _ => sq_nonneg _).mp
      hallk i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp halli
  · intro hz
    have hsum0 : ∑ k : Fin dgp.horizon, ∑ i : Fin N, ‖Yoracle k i - Yhat k i‖ ^ 2 = 0 :=
      Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun i _ => by rw [hz k i]; ring
    linarith

/-! ## Concrete Nontrivial Witness (Sanity Check) -/

/-- Projection onto coordinate 0 of `ℝ²` (concrete nontrivial `CondExpOp` instance). -/
def fstCondExp : CondExpOp (WithLp 2 (ℝ × ℝ)) where
  proj :=
    { toFun := fun x => WithLp.toLp 2 (x.fst, 0)
      map_add' := fun x y => by apply WithLp.ofLp_injective; simp
      map_smul' := fun r x => by apply WithLp.ofLp_injective; simp }
  idem := fun x => by apply WithLp.ofLp_injective; simp
  selfAdj := fun x y => by
    change ⟪WithLp.toLp 2 (x.fst, (0 : ℝ)), y⟫ = ⟪x, WithLp.toLp 2 (y.fst, (0 : ℝ))⟫
    rw [WithLp.prod_inner_apply, WithLp.prod_inner_apply]
    simp

theorem fstCondExp_nontrivial :
    fstCondExp.proj (WithLp.toLp 2 (1, 1)) = WithLp.toLp 2 (1, 0) ∧
    fstCondExp.proj (WithLp.toLp 2 (1, 1)) ≠ WithLp.toLp 2 (1, 1) := by
  constructor
  · apply WithLp.ofLp_injective; simp [fstCondExp]
  · intro h
    have := congrArg (fun z : WithLp 2 (ℝ × ℝ) => z.snd) h
    simp [fstCondExp] at this

end Aiono.Causal
