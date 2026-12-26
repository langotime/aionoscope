module

public import Mathlib.Analysis.SpecialFunctions.Log.Base
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Spectral and RF invariants for Phase S1 (`aiono/processes/spectral.py`, `aiono/views/channel.py`):
noise-floor-first prefix parity under `do(emitter)` and full-burst empirical SNR leakage counterexample,
silence-dilution bias (`+10 log₁₀(1/α)` dB), CFO power invariance and equal-gain I/Q scaling commutativity
(plus per-channel `NormalizeView` distortion counterexample), mod-`2π` phase-wrap invariance and continuous
phase step bound in cycles/sample, and cascaded causal FIR history sufficiency `H ≥ Σ(L_i - 1)`. -/

open scoped BigOperators

@[expose] public section

namespace Aiono.Spectral

/-! ## R1 / R7: Noise-Floor-First Prefix Parity & Empirical SNR Leakage Counterexample -/

/-- Superposition of `K` emitters plus noise calibrated strictly from an independent noise floor `σ`. -/
def noiseFloorFirstSignal {K : ℕ} (emitters : Fin K → ℕ → ℝ) (σ : ℝ) (unitNoise : ℕ → ℝ) (t : ℕ) : ℝ :=
  (∑ k : Fin K, emitters k t) + σ * unitNoise t

/-- Apply a causal `do(emitter_j)` intervention strictly on `[t_start, t_end)` (leaving `t < t_start` unchanged). -/
def interveneEmitter {K : ℕ} (emitters : Fin K → ℕ → ℝ) (target : Fin K)
    (t_start t_end : ℕ) (replacement : ℕ → ℝ) (k : Fin K) (t : ℕ) : ℝ :=
  if k = target ∧ t_start ≤ t ∧ t < t_end then replacement t else emitters k t

/-- **Noise-Floor-First Prefix Parity (R1, R7):**
because `σ` is drawn independently of all emitter waveforms, intervening on `target`
over `[t_start, t_end)` leaves the observed mixture identical over `ℝ` for every `t < t_start`. -/
theorem noise_floor_first_prefix_parity {K : ℕ} (emitters : Fin K → ℕ → ℝ)
    (target : Fin K) (t_start t_end : ℕ) (replacement : ℕ → ℝ)
    (σ : ℝ) (unitNoise : ℕ → ℝ) {t : ℕ} (ht : t < t_start) :
    noiseFloorFirstSignal (interveneEmitter emitters target t_start t_end replacement) σ unitNoise t =
      noiseFloorFirstSignal emitters σ unitNoise t := by
  unfold noiseFloorFirstSignal
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  unfold interveneEmitter
  have hnot : ¬ (k = target ∧ t_start ≤ t ∧ t < t_end) := by
    intro h; omega
  simp [hnot]

/-- Buggy whole-window empirical-SNR calibration over length `L = 2`:
`σ_emp = √((s(0)² + s(1)²) / 2)` (target SNR = 0 dB). -/
noncomputable def empiricalBurstObs (s unitNoise : ℕ → ℝ) (t : ℕ) : ℝ :=
  s t + Real.sqrt ((s 0 ^ 2 + s 1 ^ 2) / 2) * unitNoise t

/-- **Full-Burst Empirical SNR Leakage Counterexample (R1):**
with `L = 2`, `t_start = 1`, `unitNoise = [1, 0]`, factual signal `s_f = [1, 1]`,
and counterfactual `s_cf = [1, 3]` (differing strictly at `t = 1 ≥ t_start`),
empirical whole-window noise calibration leaks the future burst into `t = 0`:
`y_f(0) = 2 ≠ 1 + √5 = y_cf(0)`. -/
theorem full_burst_empirical_snr_leakage_counterexample :
    let sf : ℕ → ℝ := fun t => if t = 0 then 1 else 1
    let scf : ℕ → ℝ := fun t => if t = 0 then 1 else 3
    let unitNoise : ℕ → ℝ := fun t => if t = 0 then 1 else 0
    sf 0 = scf 0 ∧
      empiricalBurstObs sf unitNoise 0 = 2 ∧
      empiricalBurstObs scf unitNoise 0 = 1 + Real.sqrt 5 ∧
      empiricalBurstObs sf unitNoise 0 ≠ empiricalBurstObs scf unitNoise 0 := by
  dsimp only
  refine ⟨rfl, ?_, ?_, ?_⟩
  · unfold empiricalBurstObs; norm_num
  · unfold empiricalBurstObs; norm_num
  · unfold empiricalBurstObs
    norm_num
    intro h
    have hsqrt : Real.sqrt 5 = 1 := by linarith
    have hsq : Real.sqrt 5 ^ 2 = 1 ^ 2 := by rw [hsqrt]
    rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 5)] at hsq
    norm_num at hsq

/-- **Silence-Dilution Bias Theorem:**
if a burst is active on fraction `α ∈ (0, 1]` of the window and its whole-window
average power `α * P_act` is matched to `σ² * 10^(SNR_target / 10)`, then the
active-burst SNR equals `SNR_target + 10 * log₁₀(1 / α)` (strictly greater than
`SNR_target` whenever `α < 1`). -/
theorem silence_dilution_bias_db {α σ_sq P_act snr_target : ℝ}
    (hα_pos : 0 < α) (hσ_pos : 0 < σ_sq)
    (hmatch : α * P_act = σ_sq * (10 : ℝ) ^ (snr_target / 10)) :
    10 * Real.logb 10 (P_act / σ_sq) = snr_target + 10 * Real.logb 10 (1 / α) := by
  have h10_pos : (0 : ℝ) < 10 := by norm_num
  have h10_ne1 : (10 : ℝ) ≠ 1 := by norm_num
  have hpow_pos : 0 < (10 : ℝ) ^ (snr_target / 10) := Real.rpow_pos_of_pos h10_pos _
  have hratio : P_act / σ_sq = (10 : ℝ) ^ (snr_target / 10) * (1 / α) := by
    have hα_ne : α ≠ 0 := ne_of_gt hα_pos
    have hσ_ne : σ_sq ≠ 0 := ne_of_gt hσ_pos
    field_simp [hα_ne, hσ_ne]
    linarith
  rw [hratio, Real.logb_mul (ne_of_gt hpow_pos) (by positivity)]
  rw [Real.logb_rpow h10_pos h10_ne1]
  ring

theorem silence_dilution_bias_strict_pos {α : ℝ} (hα_pos : 0 < α) (hα_lt : α < 1) :
    0 < 10 * Real.logb 10 (1 / α) := by
  have hone_lt : 1 < 1 / α := (one_lt_div hα_pos).2 hα_lt
  have hlog_pos : 0 < Real.logb 10 (1 / α) := Real.logb_pos (by norm_num) hone_lt
  linarith

/-! ## R6: CFO Power Invariance, Equal-Gain Commutativity & Per-Channel Normalization Counterexample -/

/-- Complex carrier frequency offset (phase) rotation on `(I, Q)`. -/
noncomputable def cfoRotate (θ : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (z.1 * Real.cos θ - z.2 * Real.sin θ, z.1 * Real.sin θ + z.2 * Real.cos θ)

/-- Diagonal per-channel real gain scaling `(I, Q) ↦ (g_I * I, g_Q * Q)`. -/
def iqDiagScale (gI gQ : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (gI * z.1, gQ * z.2)

/-- **CFO Power Invariance:** phase rotation preserves instantaneous power `I² + Q²`. -/
theorem cfo_power_invariance (θ : ℝ) (z : ℝ × ℝ) :
    (cfoRotate θ z).1 ^ 2 + (cfoRotate θ z).2 ^ 2 = z.1 ^ 2 + z.2 ^ 2 := by
  unfold cfoRotate
  have htrig : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  nlinarith [htrig]

/-- **Joint I/Q Scaling Commutes with CFO iff Equal Gains:**
for any rotation angle `θ` with `sin θ ≠ 0`, `diag(g_I, g_Q)` commutes with
`cfoRotate θ` for all `(I, Q)` if and only if `g_I = g_Q`. -/
theorem iq_scaling_commutes_with_cfo_iff (gI gQ θ : ℝ) (hsin : Real.sin θ ≠ 0) :
    (∀ z : ℝ × ℝ, iqDiagScale gI gQ (cfoRotate θ z) = cfoRotate θ (iqDiagScale gI gQ z)) ↔
      gI = gQ := by
  constructor
  · intro hcomm
    have h0 := congrArg Prod.fst (hcomm (0, 1))
    simp only [iqDiagScale, cfoRotate] at h0
    have hmul : (gQ - gI) * Real.sin θ = 0 := by linarith
    have hdiff : gQ - gI = 0 := (mul_eq_zero.mp hmul).resolve_right hsin
    linarith
  · intro heq z
    subst heq
    ext <;> simp [iqDiagScale, cfoRotate] <;> ring

/-- **Per-Channel `NormalizeView` Distortion Counterexample:**
when `I` has RMS `2` and `Q` has RMS `1` (e.g. `z = (2, 1)` vs `(-2, -1)`), per-channel
scaling uses unequal gains `g_I = 1/2 ≠ 1 = g_Q`, breaking commutativity with a `π/2`
carrier phase rotation and distorting the complex signal geometry. -/
theorem per_channel_normalize_distortion_counterexample :
    iqDiagScale (1 / 2) 1 (cfoRotate (Real.pi / 2) (2, 1)) ≠
      cfoRotate (Real.pi / 2) (iqDiagScale (1 / 2) 1 (2, 1)) := by
  intro heq
  have h1 := congrArg Prod.fst heq
  simp only [iqDiagScale, cfoRotate, Real.cos_pi_div_two, Real.sin_pi_div_two] at h1
  norm_num at h1

/-! ## Mod-`2π` Phase-Wrap Invariance & Continuous Phase Step Bound -/

/-- Exact real `remainder(_, 2π)` mapping `φ ∈ ℝ` into `[0, 2π)`. -/
noncomputable def wrapTwoPi (φ : ℝ) : ℝ :=
  φ - (2 * Real.pi) * (Int.floor (φ / (2 * Real.pi)) : ℝ)

theorem cos_wrapTwoPi (φ : ℝ) : Real.cos (wrapTwoPi φ) = Real.cos φ := by
  unfold wrapTwoPi
  have hsub : φ - (2 * Real.pi) * (Int.floor (φ / (2 * Real.pi)) : ℝ) =
      φ + (-(Int.floor (φ / (2 * Real.pi))) : ℤ) * (2 * Real.pi) := by
    push_cast; ring
  rw [hsub, Real.cos_add_int_mul_two_pi]

theorem sin_wrapTwoPi (φ : ℝ) : Real.sin (wrapTwoPi φ) = Real.sin φ := by
  unfold wrapTwoPi
  have hsub : φ - (2 * Real.pi) * (Int.floor (φ / (2 * Real.pi)) : ℝ) =
      φ + (-(Int.floor (φ / (2 * Real.pi))) : ℤ) * (2 * Real.pi) := by
    push_cast; ring
  rw [hsub, Real.sin_add_int_mul_two_pi]

/-- Cumulative discrete phase integrator in cycles/sample (`PhaseModulatorOp`). -/
noncomputable def phaseAccum (φ0 : ℝ) (instFreq : ℕ → ℝ) : ℕ → ℝ
  | 0 => φ0 + (2 * Real.pi) * instFreq 0
  | t + 1 => phaseAccum φ0 instFreq t + (2 * Real.pi) * instFreq (t + 1)

/-- **Continuous Phase Step Bound (GFSK / MSK / FHSS / CSS):**
when instantaneous frequency satisfies `|f_t| ≤ f_max` cycles/sample, every phase
increment satisfies `|φ_{t+1} - φ_t| ≤ 2π f_max`. -/
theorem phase_step_continuity_bound (φ0 : ℝ) (instFreq : ℕ → ℝ) {f_max : ℝ}
    (hfreq : ∀ t, |instFreq t| ≤ f_max) (t : ℕ) :
    |phaseAccum φ0 instFreq (t + 1) - phaseAccum φ0 instFreq t| ≤ 2 * Real.pi * f_max := by
  have hdiff :
      phaseAccum φ0 instFreq (t + 1) - phaseAccum φ0 instFreq t =
        (2 * Real.pi) * instFreq (t + 1) := by
    simp [phaseAccum]
  rw [hdiff, abs_mul, abs_of_pos (by positivity : 0 < 2 * Real.pi)]
  exact mul_le_mul_of_nonneg_left (hfreq (t + 1)) (by positivity)

/-! ## R3: Cascaded Causal FIR History Sufficiency `H ≥ Σ(L_i - 1)` -/

/-- Strictly causal left-zero-padded FIR filter of length `L`. -/
noncomputable def causalFIR (h x : ℕ → ℝ) (L t : ℕ) : ℝ :=
  ∑ k ∈ Finset.range L, h k * (if k ≤ t then x (t - k) else 0)

/-- A single causal FIR output at `t` depends strictly on input values at indices `s`
with `t - (L - 1) ≤ s ≤ t`; in particular, whenever `x₁` and `x₂` agree on `[a, b]`
and `a + (L - 1) ≤ t ≤ b`, their outputs at `t` are identical. -/
theorem causalFIR_agrees_on_interior (h x₁ x₂ : ℕ → ℝ) (L a b t : ℕ)
    (hag : ∀ s, a ≤ s → s ≤ b → x₁ s = x₂ s)
    (ht_lo : a + (L - 1) ≤ t) (ht_hi : t ≤ b) :
    causalFIR h x₁ L t = causalFIR h x₂ L t := by
  unfold causalFIR
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk_lt : k < L := Finset.mem_range.mp hk
  have hk_le_t : k ≤ t := by omega
  simp only [hk_le_t, ↓reduceIte]
  rw [hag (t - k) (by omega) (by omega)]

/-- Fold a cascade of causal FIR stages `(h_i, L_i)` over an input signal `x`. -/
noncomputable def cascadeCausalFIR (stages : List ((ℕ → ℝ) × ℕ)) (x : ℕ → ℝ) : ℕ → ℝ :=
  match stages with
  | [] => x
  | (h, L) :: rest => cascadeCausalFIR rest (causalFIR h x L)

/-- Summed history requirement `Σ(L_i - 1)` across cascaded causal FIR stages. -/
def sumHistoryReq (stages : List ((ℕ → ℝ) × ℕ)) : ℕ :=
  match stages with
  | [] => 0
  | (_, L) :: rest => (L - 1) + sumHistoryReq rest

/-- **Cascaded Causal FIR History Sufficiency (R3):**
if two input signals agree on `[a, b]` (e.g., arbitrary left-pad values on `[0, a)`),
then after cascading any finite sequence of causal FIR stages with lengths `L_i`,
their outputs agree identically at every `t ∈ [a + Σ(L_i - 1), b]`.
In particular, with `a = 0` and pre-crop history `H ≥ Σ(L_i - 1)`, every post-crop
sample `t ≥ H` is completely unaffected by left-padding transients. -/
theorem cascadeCausalFIR_history_sufficient (stages : List ((ℕ → ℝ) × ℕ))
    (x₁ x₂ : ℕ → ℝ) (a b : ℕ)
    (hag : ∀ s, a ≤ s → s ≤ b → x₁ s = x₂ s) :
    ∀ t, a + sumHistoryReq stages ≤ t → t ≤ b →
      cascadeCausalFIR stages x₁ t = cascadeCausalFIR stages x₂ t := by
  induction stages generalizing x₁ x₂ a with
  | nil =>
    intro t ht_lo ht_hi
    simp only [sumHistoryReq, Nat.add_zero] at ht_lo
    exact hag t ht_lo ht_hi
  | cons hd rest ih =>
    rcases hd with ⟨h, L⟩
    intro t ht_lo ht_hi
    simp only [cascadeCausalFIR, sumHistoryReq] at ht_lo ⊢
    refine ih (causalFIR h x₁ L) (causalFIR h x₂ L) (a + (L - 1)) ?_ t (by omega) ht_hi
    intro s hs_lo hs_hi
    exact causalFIR_agrees_on_interior h x₁ x₂ L a b s hag hs_lo hs_hi

/-- Non-vacuous post-crop boundary corollary: if `x₁` and `x₂` may differ arbitrarily
on the pre-window prefix `[0, pad_start)` and agree on `[pad_start, total_len)`,
then after cascading causal FIR stages with `sumHistoryReq stages ≤ H`, every
sample `t ∈ [pad_start + H, total_len)` is identical (zero transient leakage). -/
theorem cascadeCausalFIR_post_crop_invariant (stages : List ((ℕ → ℝ) × ℕ))
    (x₁ x₂ : ℕ → ℝ) (pad_start H total_len : ℕ)
    (hH : sumHistoryReq stages ≤ H)
    (hag : ∀ s, pad_start ≤ s → s < total_len → x₁ s = x₂ s)
    {t : ℕ} (ht_lo : pad_start + H ≤ t) (ht_hi : t < total_len) :
    cascadeCausalFIR stages x₁ t = cascadeCausalFIR stages x₂ t :=
  cascadeCausalFIR_history_sufficient stages x₁ x₂ pad_start (total_len - 1)
    (fun s hs_lo hs_hi => hag s hs_lo (by omega))
    t (by omega) (by omega)

end Aiono.Spectral
