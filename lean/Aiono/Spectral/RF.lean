module

public import Aiono.GP.Circulant
public import Mathlib.Analysis.SpecialFunctions.Log.Base
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Spectral, RF, acoustic, STFT, Signal-SCM, and PFN invariants for Phases S1–S3
(`aiono/processes/spectral.py`, `aiono/processes/signal_scm.py`,
`aiono/datasets/pfn.py`, `aiono/views/channel.py`, `aiono/benchmarks/probe_suite.py`):
- Phase S1: noise-floor-first prefix parity under `do(emitter)` and full-burst
  empirical SNR leakage counterexample, silence-dilution bias (`+10 log₁₀(1/α)` dB),
  CFO power invariance and equal-gain I/Q scaling commutativity (plus per-channel
  `NormalizeView` distortion counterexample), mod-`2π` phase-wrap invariance and
  continuous phase step bound in cycles/sample, and cascaded causal FIR history
  sufficiency `H ≥ Σ(L_i - 1)`.
- Phase S2: causal frame-start overlap-add non-interference (plus `center=True`
  future-leak counterexample) and no-left-edge-truncation bound for `H ≥ n_fft`,
  tight short-kernel FFT zero-pad bound `m ≥ T + K - 1` (reusing `Aiono.GP.Circulant`
  with zero DFT duplication), post-crop steady-state exactness vs bi-infinite history
  for `H ≥ K - 1` (plus startup-transient counterexample), and the pole-angle
  denominator trigonometric identity used by `imag_allpole` conditioning.
- Phase S3: multi-parent strictly causal (`lag ≥ 1`) DAG 1-step-ahead prefix
  invariance (plus `lag = 0` counterexample), inductive depth-`d` sequential
  prefix invariance (`signalDAG_depth_strict_prefix_invariance`, skip edges
  stay at `t ≤ t_bound`), ARMA(1,1) unit-variance scaling algebra
  (`arma11_norm_pos`, `arma11_unit_var_exact`), additive context-statistic
  permutation invariance for shuffled episodes, and analytic noise-floor-first
  SNR monotonicity/exactness. -/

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

/-! ## Phase S2: Frame-Start Overlap-Add Causality (R4) -/

/-- Causal frame-start overlap-add synthesis (`SpectrogramPatchNode`):
frame `f` is supported strictly on `[f * hop, f * hop + n_fft)`. -/
noncomputable def frameStartOLA (n_fft hop : ℕ) (frames : ℕ → ℕ → ℝ) (numFrames t : ℕ) : ℝ :=
  ∑ f ∈ Finset.range numFrames,
    if f * hop ≤ t ∧ t < f * hop + n_fft then frames f (t - f * hop) else 0

/-- **Frame-Start Overlap-Add Causality (R4):**
if two frame arrays agree on every frame starting strictly before `origin`
(`f * hop < origin`), then their synthesized outputs match identically at every
sample `t < origin`; frames with `f * hop ≥ origin` cannot affect `t < origin`. -/
theorem frameStartOLA_causal (n_fft hop : ℕ) (frames₁ frames₂ : ℕ → ℕ → ℝ)
    (numFrames origin : ℕ)
    (hag : ∀ f, f * hop < origin → ∀ n, n < n_fft → frames₁ f n = frames₂ f n)
    {t : ℕ} (ht : t < origin) :
    frameStartOLA n_fft hop frames₁ numFrames t =
      frameStartOLA n_fft hop frames₂ numFrames t := by
  unfold frameStartOLA
  refine Finset.sum_congr rfl fun f _ => ?_
  split_ifs with hsupp
  · exact hag f (by omega) (t - f * hop) (by omega)
  · rfl

/-- **Frame-Index & No-Left-Edge-Truncation Bound (`H ≥ n_fft`):**
for any sample `t ∈ [H, F * hop)` with `H ≥ n_fft`, every frame with `f * hop ≤ t`
satisfies `f < F` and `n_fft ≤ t` (no left-edge truncation before `t`; periodic Hann
COLA is checked numerically in Python). -/
theorem frameStartOLA_full_support_of_ge_nfft {n_fft hop H F t : ℕ}
    (hH : n_fft ≤ H) (ht_lo : H ≤ t) (ht_hi : t < F * hop) :
    ∀ f : ℕ, f * hop ≤ t → f < F ∧ n_fft ≤ t := by
  intro f hfl
  refine ⟨?_, by omega⟩
  by_contra hge
  have hmul : F * hop ≤ f * hop := Nat.mul_le_mul_right hop (Nat.le_of_not_lt hge)
  omega

/-- Non-causal centered overlap-add (`torch.istft(..., center=True)`):
frame `f` is placed starting at `f * hop - n_fft / 2`. -/
noncomputable def centeredOLA (n_fft hop : ℕ) (frames : ℕ → ℕ → ℝ) (numFrames t : ℕ) : ℝ :=
  ∑ f ∈ Finset.range numFrames,
    if f * hop ≤ t + n_fft / 2 ∧ t + n_fft / 2 < f * hop + n_fft then
      frames f (t + n_fft / 2 - f * hop)
    else 0

/-- **Centered OLA Future-Leak Counterexample (R4):**
with `n_fft = 4`, `hop = 2`, `numFrames = 2`, and `origin = 2`, modifying only
frame `f = 1` (which starts at `f * hop = 2 ≥ origin`) changes the centered output
at `t = 1 < origin`, while `frameStartOLA` remains invariant. -/
theorem centeredOLA_leaks_future_counterexample :
    let frames₁ : ℕ → ℕ → ℝ := fun _ _ => 0
    let frames₂ : ℕ → ℕ → ℝ := fun f n => if f = 1 ∧ n = 1 then 1 else 0
    (∀ f, f * 2 < 2 → ∀ n, n < 4 → frames₁ f n = frames₂ f n) ∧
      frameStartOLA 4 2 frames₁ 2 1 = frameStartOLA 4 2 frames₂ 2 1 ∧
      centeredOLA 4 2 frames₁ 2 1 ≠ centeredOLA 4 2 frames₂ 2 1 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro f hf n _
    have hf0 : f = 0 := by omega
    simp [hf0]
  · exact frameStartOLA_causal 4 2 _ _ 2 2
      (fun f hf n _ => by
        have hf0 : f = 0 := by omega
        simp [hf0])
      (by omega)
  · unfold centeredOLA
    simp [Finset.sum_range_succ]

/-! ## Phase S2: Tight Short-Kernel FFT Zero-Pad Bound (`m ≥ T + K - 1`) -/

/-- **Tight Short-Kernel Cyclic = Causal Linear Convolution (`CausalLinearMemoryOp`):**
if kernel `h` is supported on `[0, K)` (`h k = 0` for `k ≥ K`), then zero-padded
length-`m` cyclic convolution agrees with exact causal linear convolution on `[0, T)`
whenever `m ≥ T + K - 1` (strictly tighter than `2 * T - 1` whenever `K < T`).
Reuses `Aiono.GP.cyclicConv`, `Aiono.GP.zeroPad`, and `Aiono.GP.causalLinearConv`. -/
theorem cyclicConv_shortKernel_eq_causalLinearConv {T K m : ℕ}
    (hK : 0 < K) (hm : T + K - 1 ≤ m)
    (h x : ℕ → ℝ) (hsupp : ∀ k, K ≤ k → h k = 0) {t : ℕ} (ht : t < T) :
    Aiono.GP.cyclicConv m (Aiono.GP.zeroPad K h) (Aiono.GP.zeroPad T x) t =
      Aiono.GP.causalLinearConv h x t := by
  unfold Aiono.GP.cyclicConv Aiono.GP.causalLinearConv
  have hsub : t + 1 ≤ m := by omega
  have hzero_outside :
      ∑ k ∈ Finset.range m,
        Aiono.GP.zeroPad K h k * Aiono.GP.zeroPad T x ((t + m - k) % m) =
      ∑ k ∈ Finset.range (t + 1),
        Aiono.GP.zeroPad K h k * Aiono.GP.zeroPad T x ((t + m - k) % m) := by
    symm
    refine Finset.sum_subset (Finset.range_mono hsub) fun k hk hknot => ?_
    simp only [Finset.mem_range] at hk hknot
    by_cases hkK : k < K
    · have hidx_eq : (t + m - k) % m = t + m - k := Nat.mod_eq_of_lt (by omega)
      have hidx_ge : T ≤ t + m - k := by omega
      simp [Aiono.GP.zeroPad, hidx_eq, not_lt.mpr hidx_ge]
    · simp [Aiono.GP.zeroPad, hkK]
  rw [hzero_outside]
  refine Finset.sum_congr rfl fun k hk => ?_
  simp only [Finset.mem_range] at hk
  have hidx_eq : (t + m - k) % m = t - k := by
    have hrew : t + m - k = (t - k) + m := by omega
    rw [hrew, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  have hxt : Aiono.GP.zeroPad T x ((t + m - k) % m) = x (t - k) := by
    rw [hidx_eq]
    simp [Aiono.GP.zeroPad, show t - k < T by omega]
  rw [hxt]
  by_cases hkK : k < K
  · simp [Aiono.GP.zeroPad, hkK]
  · simp [Aiono.GP.zeroPad, hkK, hsupp k (Nat.le_of_not_lt hkK)]

/-- Full end-to-end FFT convolution identity under the tight short-kernel bound
`m ≥ T + K - 1`, reusing `Aiono.GP.dft_cyclicConv_eq_mul` and `Aiono.GP.idft_dft_eq`
with zero duplication of DFT proofs. -/
theorem idft_dft_shortKernel_eq_causalLinearConv {T K m : ℕ}
    (hK : 0 < K) (hm : T + K - 1 ≤ m)
    (h x : ℕ → ℝ) (hsupp : ∀ k, K ≤ k → h k = 0) {t : ℕ} (ht : t < T) :
    (1 / (m : ℂ)) *
      ∑ freq ∈ Finset.range m,
        ((∑ k ∈ Finset.range m,
            (Aiono.GP.zeroPad K h k : ℂ) *
              Complex.exp (-2 * Real.pi * Complex.I * ((freq * k : ℝ) / m : ℝ))) *
         (∑ j ∈ Finset.range m,
            (Aiono.GP.zeroPad T x j : ℂ) *
              Complex.exp (-2 * Real.pi * Complex.I * ((freq * j : ℝ) / m : ℝ)))) *
        Complex.exp (2 * Real.pi * Complex.I * ((freq * t : ℝ) / m : ℝ)) =
      (Aiono.GP.causalLinearConv h x t : ℂ) := by
  have hm_pos : 0 < m := by omega
  have ht_m : t < m := by omega
  have hconv (freq : ℕ) :=
    Aiono.GP.dft_cyclicConv_eq_mul hm_pos (Aiono.GP.zeroPad K h) (Aiono.GP.zeroPad T x) freq
  simp_rw [← hconv]
  rw [Aiono.GP.idft_dft_eq hm_pos
    (fun s => (Aiono.GP.cyclicConv m (Aiono.GP.zeroPad K h) (Aiono.GP.zeroPad T x) s : ℂ)) ht_m]
  exact_mod_cast cyclicConv_shortKernel_eq_causalLinearConv hK hm h x hsupp ht

/-- Whenever `K < T`, the short-kernel bound `T + K - 1` is strictly tighter than `2 * T - 1`. -/
theorem shortKernel_bound_tighter_than_2T {T K : ℕ} (hK : K < T) :
    T + K - 1 < 2 * T - 1 := by
  omega

/-- Wrap-around counterexample showing `m = T + K - 2` is insufficient for `T = 2, K = 3`
(`m = 3 < 4`): with `h = [0, 0, 1]` and `x = [0, 1]`, cyclic convolution wraps into `t = 0`. -/
theorem shortKernel_wraparound_counterexample :
    let h : ℕ → ℝ := fun k => if k = 2 then 1 else 0
    let x : ℕ → ℝ := fun j => if j = 1 then 1 else 0
    (∀ k, 3 ≤ k → h k = 0) ∧
      Aiono.GP.cyclicConv 3 (Aiono.GP.zeroPad 3 h) (Aiono.GP.zeroPad 2 x) 0 = 1 ∧
      Aiono.GP.causalLinearConv h x 0 = 0 ∧
      Aiono.GP.cyclicConv 3 (Aiono.GP.zeroPad 3 h) (Aiono.GP.zeroPad 2 x) 0 ≠
        Aiono.GP.causalLinearConv h x 0 := by
  dsimp only
  refine ⟨fun k hk => by simp [show k ≠ 2 by omega], ?_, ?_, ?_⟩
  · unfold Aiono.GP.cyclicConv Aiono.GP.zeroPad
    simp [Finset.sum_range_succ]
  · unfold Aiono.GP.causalLinearConv
    simp
  · unfold Aiono.GP.cyclicConv Aiono.GP.causalLinearConv Aiono.GP.zeroPad
    simp [Finset.sum_range_succ]

/-! ## Phase S2: Post-Crop Steady-State Exactness (`H ≥ K - 1`) & Resonator Peak Norm -/

/-- Causal `K`-tap FIR acting on a bi-infinite signal `x_hist : ℤ → ℝ`. -/
noncomputable def biInfiniteCausalFIR (h : ℕ → ℝ) (x_hist : ℤ → ℝ) (K : ℕ) (t : ℤ) : ℝ :=
  ∑ k ∈ Finset.range K, h k * x_hist (t - (k : ℤ))

/-- **Post-Crop Steady-State Exactness:**
applying a causal `K`-tap FIR with left zero-padding to `x(s) = x_hist(s)` on `[0, H + L)`
and cropping the leading `H` samples matches the exact bi-infinite steady-state output
at every visible index `t ∈ [0, L)` whenever `H ≥ K - 1` (zero startup transient). -/
theorem causalFIR_post_crop_eq_biInfinite (h : ℕ → ℝ) (x_hist : ℤ → ℝ)
    (K H L : ℕ) (hH : K - 1 ≤ H) {t : ℕ} (_ht : t < L) :
    causalFIR h (fun s => x_hist (s : ℤ)) K (H + t) =
      biInfiniteCausalFIR h x_hist K ((H + t : ℕ) : ℤ) := by
  unfold causalFIR biInfiniteCausalFIR
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk_lt : k < K := Finset.mem_range.mp hk
  have hk_le : k ≤ H + t := by omega
  simp only [hk_le, ↓reduceIte]
  congr 2
  omega

/-- Startup-transient counterexample when `H < K - 1`: with `K = 3, H = 1, L = 1`,
`h = [0, 0, 1]`, and `x_hist ≡ 1`, left-zero-padded output at visible `t = 0` (`H + 0 = 1`)
is `0 ≠ 1`. -/
theorem causalFIR_insufficient_history_counterexample :
    let h : ℕ → ℝ := fun k => if k = 2 then 1 else 0
    let x_hist : ℤ → ℝ := fun _ => 1
    causalFIR h (fun s => x_hist (s : ℤ)) 3 1 = 0 ∧
      biInfiniteCausalFIR h x_hist 3 1 = 1 ∧
      causalFIR h (fun s => x_hist (s : ℤ)) 3 1 ≠ biInfiniteCausalFIR h x_hist 3 1 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · unfold causalFIR; simp [Finset.sum_range_succ]
  · unfold biInfiniteCausalFIR; simp
  · unfold causalFIR biInfiniteCausalFIR; simp [Finset.sum_range_succ]

/-- Trigonometric denominator identity at the pole angle used for `imag_allpole`
conditioning (`HarmonicAcousticNode`): `(1 - r)² + 4 r sin²(ω) = 1 - 2 r cos(2ω) + r²`.
(This proves the denominator identity at `ω` only — not global maximization over `θ`;
composite nominal power normalization is computed directly over `H_total(e^{jθ})` in Python.) -/
theorem resonator_peak_norm_sq_eq (r ω : ℝ) :
    (1 - r) ^ 2 + 4 * r * Real.sin ω ^ 2 = 1 - 2 * r * Real.cos (2 * ω) + r ^ 2 := by
  rw [Real.cos_two_mul]
  have hcos : Real.cos ω ^ 2 = 1 - Real.sin ω ^ 2 := by
    linarith [Real.cos_sq_add_sin_sq ω]
  rw [hcos]
  ring

/-! ## Phase S3: Multi-Parent Strict-Lag DAG Causality, Additive Permutation Invariance & Analytic SNR -/

/-- Left-zero-padded strictly causal shift (`_causal_lag_shift` in `signal_scm.py`). -/
def lagShift (lag : ℕ) (src : ℕ → ℝ) (t : ℕ) : ℝ :=
  if lag ≤ t then src (t - lag) else 0

/-- Explicit causality predicate for multi-input signal operators
(`CausalLinearMemoryOp`, `PhaseModulatorOp`, `resonator_pole_scan`, pointwise ops). -/
def IsCausalMultiOp {k : ℕ} (op : (Fin k → ℕ → ℝ) → ℕ → ℝ) : Prop :=
  ∀ xs ys : Fin k → ℕ → ℝ, ∀ τ : ℕ,
    (∀ i : Fin k, ∀ s : ℕ, s ≤ τ → xs i s = ys i s) →
    op xs τ = op ys τ

/-- Multi-parent causal DAG node evaluation applying per-edge `lagShift` directly
into an arbitrary causal operator (zero artificial output clamping before `lag`). -/
def evalMultiParentNode {k : ℕ} (op : (Fin k → ℕ → ℝ) → ℕ → ℝ)
    (lags : Fin k → ℕ) (parents : Fin k → ℕ → ℝ) (t : ℕ) : ℝ :=
  op (fun i => lagShift (lags i) (parents i)) t

/-- **Strict 1-Step-Ahead Multi-Parent Prefix Invariance (`SignalSCMNode`):**
when every edge satisfies `1 ≤ lags i` and `op` is causal (`IsCausalMultiOp`),
agreement of all parent signals strictly before `t_bound` (`s < t_bound`) implies
agreement of the node output at every `t ≤ t_bound` (including `t = t_bound`,
genuinely using `1 ≤ lags i`). -/
theorem signalDAG_multiParent_strict_prefix_invariance {k : ℕ}
    (op : (Fin k → ℕ → ℝ) → ℕ → ℝ) (hop : IsCausalMultiOp op)
    (lags : Fin k → ℕ) (hlags : ∀ i : Fin k, 1 ≤ lags i)
    (xs ys : Fin k → ℕ → ℝ) (t_bound t : ℕ)
    (hag : ∀ i : Fin k, ∀ s : ℕ, s < t_bound → xs i s = ys i s)
    (ht : t ≤ t_bound) :
    evalMultiParentNode op lags xs t = evalMultiParentNode op lags ys t := by
  unfold evalMultiParentNode
  refine hop _ _ t fun i s hs => ?_
  unfold lagShift
  by_cases hle : lags i ≤ s
  · simp only [hle, ↓reduceIte]
    have hli : 1 ≤ lags i := hlags i
    exact hag i (s - lags i) (by omega)
  · simp [hle]

/-- One multi-parent causal layer updating `k` channels simultaneously from the
previous layer's `k` channels via strictly causal per-edge lags and causal ops. -/
structure MultiParentLayer (k : ℕ) where
  ops : Fin k → (Fin k → ℕ → ℝ) → ℕ → ℝ
  hops : ∀ j : Fin k, IsCausalMultiOp (ops j)
  lags : Fin k → Fin k → ℕ
  hlags : ∀ j i : Fin k, 1 ≤ lags j i

/-- Evaluate a finite list of multi-parent causal DAG layers sequentially. -/
def evalCausalDAG {k : ℕ} (layers : List (MultiParentLayer k))
    (roots : Fin k → ℕ → ℝ) : Fin k → ℕ → ℝ :=
  match layers with
  | [] => roots
  | layer :: rest =>
      evalCausalDAG rest (fun j => evalMultiParentNode (layer.ops j) (layer.lags j) roots)

/-- **Depth-`d` Sequential Multi-Parent Strict Prefix Invariance:**
for sequential layer-to-layer DAGs where each layer reads strictly from the
immediately preceding layer with `1 ≤ lag`, agreement of all root signals strictly
before `t_bound` (`s < t_bound`) implies agreement of every output channel for all
`t < t_bound + layers.length` (advancing causality by 1 step per layer).
Note: skip-edge DAGs (such as `SignalSCMNode`, which allows edges from any earlier
layer) guarantee advancement by `min_root_to_output_hops` — in particular `t ≤ t_bound`
for every non-root readout (not `t < t_bound + depth`). -/
theorem signalDAG_depth_strict_prefix_invariance {k : ℕ}
    (layers : List (MultiParentLayer k))
    (xs ys : Fin k → ℕ → ℝ) (t_bound : ℕ)
    (hag : ∀ i : Fin k, ∀ s : ℕ, s < t_bound → xs i s = ys i s) :
    ∀ j : Fin k, ∀ t : ℕ, t < t_bound + layers.length →
      evalCausalDAG layers xs j t = evalCausalDAG layers ys j t := by
  induction layers generalizing xs ys t_bound with
  | nil =>
    intro j t ht
    simp only [List.length_nil, Nat.add_zero] at ht
    exact hag j t ht
  | cons layer rest ih =>
    simp only [evalCausalDAG, List.length_cons]
    have hnext : ∀ j : Fin k, ∀ s : ℕ, s < t_bound + 1 →
        evalMultiParentNode (layer.ops j) (layer.lags j) xs s =
          evalMultiParentNode (layer.ops j) (layer.lags j) ys s := by
      intro j s hs
      exact signalDAG_multiParent_strict_prefix_invariance
        (layer.ops j) (layer.hops j) (layer.lags j) (layer.hlags j) xs ys t_bound s hag (by omega)
    intro j t ht
    exact ih
      (fun j' => evalMultiParentNode (layer.ops j') (layer.lags j') xs)
      (fun j' => evalMultiParentNode (layer.ops j') (layer.lags j') ys)
      (t_bound + 1)
      hnext
      j
      t
      (by omega)

/-- **ARMA(1,1) Normalization Positivity & Exact Algebraic Unit Scaling (`arma_sde`):**
for any MA coefficient `θ ∈ ℝ` and strictly stationary AR coefficient `|φ| < 1`,
`D = 1 + θ² + 2 θ φ > 0`, and scaling a variable of variance `D` by `1 / √D` gives
exact unit variance `D / (√D)² = 1` (assuming `Var(y_t) = Var(y_{t-1}) = 1` and
`Cov(y_t, y_{t-1}) = φ` from the AR(1) scan). -/
theorem arma11_norm_pos {θ φ : ℝ} (hφ : |φ| < 1) :
    0 < 1 + θ ^ 2 + 2 * θ * φ := by
  have hsq : 0 ≤ (θ + φ) ^ 2 := sq_nonneg _
  have hphi_sq : φ ^ 2 < 1 := by
    have h1 := (abs_lt.mp hφ).1
    have h2 := (abs_lt.mp hφ).2
    nlinarith
  nlinarith

theorem arma11_unit_var_exact {θ φ : ℝ} (hφ : |φ| < 1) :
    (1 + θ ^ 2 + 2 * θ * φ) / (Real.sqrt (1 + θ ^ 2 + 2 * θ * φ)) ^ 2 = 1 := by
  have hpos : 0 < 1 + θ ^ 2 + 2 * θ * φ := arma11_norm_pos hφ
  rw [Real.sq_sqrt (le_of_lt hpos)]
  exact div_self (ne_of_gt hpos)

/-- Counterexample showing `lag = 0` breaks strict 1-step-ahead invariance at `t = t_bound`:
with `op = fun xs τ => xs 0 τ`, `x = [0, 0]`, `y = [0, 1]`, agreement on `s < 1` does not
prevent `evalMultiParentNode` at `t = 1` from diverging. -/
theorem signalDAG_lag0_breaks_strict_advance :
    let op : (Fin 1 → ℕ → ℝ) → ℕ → ℝ := fun xs τ => xs 0 τ
    let x : ℕ → ℝ := fun _ => 0
    let y : ℕ → ℝ := fun s => if s = 1 then 1 else 0
    IsCausalMultiOp op ∧
      (∀ s : ℕ, s < 1 → x s = y s) ∧
      evalMultiParentNode op (fun _ => 0) (fun _ => x) 1 ≠
        evalMultiParentNode op (fun _ => 0) (fun _ => y) 1 := by
  dsimp only
  refine ⟨fun xs ys τ h => h 0 τ le_rfl, fun s hs => by simp [show s ≠ 1 by omega], ?_⟩
  simp [evalMultiParentNode, lagShift]

/-- **Additive Context-Statistic Permutation Invariance (`PFNEpisodeSampler`):**
reordering episode context pairs `(x_i, y_i)` by any bijection `π : Equiv.Perm (Fin N)`
leaves any additive summary `∑ i, f(x_i, y_i)` unchanged. (This proves invariance of
additive summaries only — absence of class-conditional view shortcuts is enforced in
Python by shuffling before running each split's `view_chain` once.) -/
theorem pfn_episode_sum_perm_invariance {N : ℕ} {α β γ : Type*} [AddCommMonoid γ]
    (π : Equiv.Perm (Fin N)) (x : Fin N → α) (y : Fin N → β) (f : α → β → γ) :
    ∑ i : Fin N, f (x (π i)) (y (π i)) = ∑ i : Fin N, f (x i) (y i) := by
  exact Equiv.sum_comp π (fun i => f (x i) (y i))

/-- Noise-floor-first standard deviation `σ(d) = 10^(-d / 20)` used by
`analytic_snr_degradation`. -/
noncomputable def analyticNoiseFloor (snr_db : ℝ) : ℝ :=
  (10 : ℝ) ^ (-snr_db / 20)

/-- **Analytic SNR Noise-Floor Monotonicity:**
higher nominal SNR strictly lowers the independent noise floor `σ(d) = 10^(-d/20)`. -/
theorem analytic_snr_floor_monotone {d₁ d₂ : ℝ} (h : d₂ < d₁) :
    analyticNoiseFloor d₁ < analyticNoiseFloor d₂ := by
  unfold analyticNoiseFloor
  exact Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 10) (by linarith)

/-- For fixed signal power `P > 0`, the ideal SNR `10 * log₁₀(P / σ(d)²)` equals
`10 * log₁₀(P) + d` and is strictly increasing in `d`. -/
theorem analytic_snr_db_exact {P d : ℝ} (hP : 0 < P) :
    10 * Real.logb 10 (P / analyticNoiseFloor d ^ 2) = 10 * Real.logb 10 P + d := by
  unfold analyticNoiseFloor
  have h10_pos : (0 : ℝ) < 10 := by norm_num
  have h10_ne1 : (10 : ℝ) ≠ 1 := by norm_num
  have hsq : ((10 : ℝ) ^ (-d / 20)) ^ 2 = (10 : ℝ) ^ (-d / 10) := by
    rw [← Real.rpow_natCast ((10 : ℝ) ^ (-d / 20)) 2, ← Real.rpow_mul (le_of_lt h10_pos)]
    congr 1
    ring
  rw [hsq, Real.logb_div (ne_of_gt hP) (ne_of_gt (Real.rpow_pos_of_pos h10_pos _)),
      Real.logb_rpow h10_pos h10_ne1]
  ring

end Aiono.Spectral
