module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Fintype.Quotient
public import Mathlib.Data.Int.GCD
public import Mathlib.Data.List.Sort
public import Mathlib.Data.Nat.GCD.Basic
public import Mathlib.Data.String.Basic
public import Mathlib.Logic.Equiv.Defs
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Sampling apportionment, DDP batch collision-freeness, fixed-point-free cyclic
derangements, and symbolic AST canonicalization soundness proofs.

Mirrors:
- `aiono/processes/graph.py::_systematic_quota_counts`
- `aiono/datasets/hybrid.py::HybridBatchPlanner`
- `aiono/core/controls.py::_derangement_perm_cpu`
- `aiono/offline/adapters.py::canonicalize_expression`, `_normalize_ast_node`,
  `_fold_mult_factors` -/

open Finset MeasureTheory

@[expose] public section

namespace Aiono.Sampling

/-! ### 1. Unbiased systematic quota apportionment (`_systematic_quota_counts`) -/

/-- Exact cumulative probability `c_j = ∑_{i < j} p_i` over `Fin K`. -/
def quotaCum {K : ℕ} (p : Fin K → ℝ) (j : ℕ) : ℝ :=
  ∑ i ∈ univ.filter (fun i : Fin K => i.val < j), p i

theorem quotaCum_zero {K : ℕ} (p : Fin K → ℝ) : quotaCum p 0 = 0 := by
  simp [quotaCum]

theorem quotaCum_full {K : ℕ} {p : Fin K → ℝ} (hsum : ∑ i : Fin K, p i = 1) :
    quotaCum p K = 1 := by
  unfold quotaCum
  have hfilt : (univ.filter fun i : Fin K => i.val < K) = univ := by
    ext i; simp
  rw [hfilt, hsum]

theorem quotaCum_succ_sub {K : ℕ} (p : Fin K → ℝ) (k : Fin K) :
    quotaCum p (k.val + 1) - quotaCum p k.val = p k := by
  unfold quotaCum
  have hset :
      (univ.filter fun i : Fin K => i.val < k.val + 1) =
        insert k (univ.filter fun i : Fin K => i.val < k.val) := by
    ext i
    simp only [mem_filter, mem_univ, true_and, mem_insert]
    constructor
    · intro hi
      by_cases heq : i.val = k.val
      · left; exact Fin.ext heq
      · right; omega
    · rintro (rfl | hi) <;> omega
  have hnotmem : k ∉ univ.filter (fun i : Fin K => i.val < k.val) := by simp
  rw [hset, Finset.sum_insert hnotmem]
  ring

theorem quotaCum_mono {K : ℕ} {p : Fin K → ℝ} (hp : ∀ k, 0 ≤ p k) {a b : ℕ} (hab : a ≤ b) :
    quotaCum p a ≤ quotaCum p b := by
  unfold quotaCum
  refine Finset.sum_le_sum_of_subset_of_nonneg (fun i hi => ?_) (fun i _ _ => hp i)
  simp only [mem_filter, mem_univ, true_and] at hi ⊢
  omega

/-- Floor checkpoint `⌊B * c_j + u⌋` with exact endpoint `B` at `j = K`
(matching `if pos == last_pos: cur_floor = batch_size` in `_systematic_quota_counts`). -/
noncomputable def quotaFloorPt {K : ℕ} (p : Fin K → ℝ) (B : ℕ) (u : ℝ) (j : ℕ) : ℤ :=
  if j = K then (B : ℤ) else ⌊(B : ℝ) * quotaCum p j + u⌋

/-- For `u ∈ [0, 1)`, the forced endpoint `B` agrees identically with `⌊B * c_j + u⌋`. -/
theorem quotaFloorPt_eq_floor {K : ℕ} {p : Fin K → ℝ} (hsum : ∑ i : Fin K, p i = 1)
    (B : ℕ) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) {j : ℕ} (hj : j ≤ K) :
    quotaFloorPt p B u j = ⌊(B : ℝ) * quotaCum p j + u⌋ := by
  unfold quotaFloorPt
  split_ifs with heq
  · subst heq
    rw [quotaCum_full hsum, mul_one]
    exact ((Int.floor_eq_iff).mpr ⟨by push_cast; linarith, by push_cast; linarith⟩).symm
  · rfl

/-- Exact split-fractional equivalence matching Python's `whole + (1 if frac >= 1.0 - offset_u else 0)`. -/
theorem floor_add_eq_split_frac (x : ℝ) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) :
    ⌊x + u⌋ = ⌊x⌋ + (if x - (⌊x⌋ : ℝ) ≥ 1 - u then (1 : ℤ) else 0) := by
  have hlo : (⌊x⌋ : ℝ) ≤ x := Int.floor_le x
  have hhi : x < (⌊x⌋ : ℝ) + 1 := Int.lt_floor_add_one x
  split_ifs with hfrac
  · rw [add_comm]
    refine (Int.floor_eq_iff).mpr ⟨?_, ?_⟩
    · push_cast; linarith
    · push_cast; linarith
  · push Not at hfrac
    rw [add_zero]
    refine (Int.floor_eq_iff).mpr ⟨by linarith, by linarith⟩

/-- Systematic quota count assigned to category `k : Fin K`. -/
noncomputable def quotaCount {K : ℕ} (p : Fin K → ℝ) (B : ℕ) (u : ℝ) (k : Fin K) : ℤ :=
  quotaFloorPt p B u (k.val + 1) - quotaFloorPt p B u k.val

/-- Nonnegativity of every quota count. -/
theorem quotaCount_nonneg {K : ℕ} {p : Fin K → ℝ}
    (hp : ∀ k, 0 ≤ p k) (hsum : ∑ i : Fin K, p i = 1)
    (B : ℕ) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) (k : Fin K) :
    0 ≤ quotaCount p B u k := by
  unfold quotaCount
  rw [quotaFloorPt_eq_floor hsum B hu0 hu1 k.isLt,
      quotaFloorPt_eq_floor hsum B hu0 hu1 (le_of_lt k.isLt)]
  have hmono : quotaCum p k.val ≤ quotaCum p (k.val + 1) := quotaCum_mono hp (Nat.le_succ _)
  have hle : (B : ℝ) * quotaCum p k.val + u ≤ (B : ℝ) * quotaCum p (k.val + 1) + u := by
    have := mul_le_mul_of_nonneg_left hmono (Nat.cast_nonneg B)
    linarith
  exact sub_nonneg.mpr (Int.floor_mono hle)

/-- Exact total sum: `∑_k quotaCount p B u k = B` (telescoping sum). -/
theorem quotaCount_sum {K : ℕ} {p : Fin K → ℝ} (hsum : ∑ i : Fin K, p i = 1)
    (B : ℕ) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) :
    ∑ k : Fin K, quotaCount p B u k = (B : ℤ) := by
  have htel : ∀ m : ℕ,
      ∑ i : Fin m, (quotaFloorPt p B u (i.val + 1) - quotaFloorPt p B u i.val) =
        quotaFloorPt p B u m - quotaFloorPt p B u 0 := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last]
      rw [ih]
      ring
  have h := htel K
  change ∑ k : Fin K, (quotaFloorPt p B u (k.val + 1) - quotaFloorPt p B u k.val) = (B : ℤ)
  rw [h, quotaFloorPt_eq_floor hsum B hu0 hu1 (Nat.zero_le K), quotaCum_zero, mul_zero, zero_add]
  have hf0 : ⌊u⌋ = 0 := (Int.floor_eq_iff).mpr ⟨by push_cast; exact hu0, by push_cast; linarith⟩
  rw [hf0, sub_zero]
  simp [quotaFloorPt]

/-- Quota-apportionment error `< 1`: `⌊B * p_k⌋ ≤ count_k(u) ≤ ⌈B * p_k⌉` and
`|(count_k(u) : ℝ) - B * p_k| < 1`. -/
theorem quotaCount_bounds {K : ℕ} {p : Fin K → ℝ} (hsum : ∑ i : Fin K, p i = 1)
    (B : ℕ) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1) (k : Fin K) :
    ⌊(B : ℝ) * p k⌋ ≤ quotaCount p B u k ∧
    quotaCount p B u k ≤ ⌈(B : ℝ) * p k⌉ ∧
    |(quotaCount p B u k : ℝ) - (B : ℝ) * p k| < 1 := by
  unfold quotaCount
  rw [quotaFloorPt_eq_floor hsum B hu0 hu1 k.isLt,
      quotaFloorPt_eq_floor hsum B hu0 hu1 (le_of_lt k.isLt)]
  set a := (B : ℝ) * quotaCum p k.val + u
  set b := (B : ℝ) * quotaCum p (k.val + 1) + u
  have hdiff : b - a = (B : ℝ) * p k := by
    have := quotaCum_succ_sub p k
    simp only [a, b]
    calc (B : ℝ) * quotaCum p (k.val + 1) + u - ((B : ℝ) * quotaCum p k.val + u)
        = (B : ℝ) * (quotaCum p (k.val + 1) - quotaCum p k.val) := by ring
      _ = (B : ℝ) * p k := by rw [this]
  have ha_lo : (⌊a⌋ : ℝ) ≤ a := Int.floor_le a
  have ha_hi : a < (⌊a⌋ : ℝ) + 1 := Int.lt_floor_add_one a
  have hb_lo : (⌊b⌋ : ℝ) ≤ b := Int.floor_le b
  have hb_hi : b < (⌊b⌋ : ℝ) + 1 := Int.lt_floor_add_one b
  have hfl_ge : ⌊(B : ℝ) * p k⌋ ≤ ⌊b⌋ - ⌊a⌋ := by
    have h1 : (⌊a⌋ + ⌊(B : ℝ) * p k⌋ : ℤ) ≤ ⌊b⌋ :=
      Int.le_floor.mpr (by push_cast; linarith [Int.floor_le ((B : ℝ) * p k)])
    omega
  have hcl_le : ⌊b⌋ - ⌊a⌋ ≤ ⌈(B : ℝ) * p k⌉ := by
    have h1 : (⌊b⌋ : ℝ) < (⌊a⌋ : ℝ) + (⌈(B : ℝ) * p k⌉ : ℝ) + 1 := by
      linarith [Int.le_ceil ((B : ℝ) * p k)]
    have h2 : ⌊b⌋ < ⌊a⌋ + ⌈(B : ℝ) * p k⌉ + 1 := by
      exact_mod_cast h1
    omega
  have habs : |((⌊b⌋ - ⌊a⌋ : ℤ) : ℝ) - (B : ℝ) * p k| < 1 := by
    rw [abs_lt]
    push_cast
    constructor <;> linarith
  exact ⟨hfl_ge, hcl_le, habs⟩

/-- Zero-weight exclusion: `p_k = 0 → quotaCount p B u k = 0`. -/
theorem quotaCount_zero_of_prob_zero {K : ℕ} {p : Fin K → ℝ}
    (hsum : ∑ i : Fin K, p i = 1) (B : ℕ) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1)
    {k : Fin K} (hzero : p k = 0) :
    quotaCount p B u k = 0 := by
  unfold quotaCount
  rw [quotaFloorPt_eq_floor hsum B hu0 hu1 k.isLt,
      quotaFloorPt_eq_floor hsum B hu0 hu1 (le_of_lt k.isLt)]
  have heq : quotaCum p (k.val + 1) = quotaCum p k.val := by
    linarith [quotaCum_succ_sub p k]
  rw [heq, sub_self]

/-- Helper: `∫ u in (0:ℝ)..1, (⌊x + u⌋ : ℝ) = x` for every `x : ℝ`. -/
private theorem intervalIntegral_floor_add (x : ℝ) :
    (∫ u in (0 : ℝ)..1, (⌊x + u⌋ : ℝ)) = x := by
  set w : ℤ := ⌊x⌋
  set f : ℝ := x - (w : ℝ)
  have hf0 : 0 ≤ f := by linarith [Int.floor_le x]
  have hf1 : f < 1 := by linarith [Int.lt_floor_add_one x]
  set c : ℝ := 1 - f
  have hc0 : 0 < c := by linarith
  have hc1 : c ≤ 1 := by linarith
  have hae_ne : ∀ r : ℝ, ∀ᵐ u : ℝ ∂volume, u ≠ r := by
    intro r
    exact ae_iff.mpr (by simp)
  have hleft_ae : (fun u : ℝ => (⌊x + u⌋ : ℝ)) =ᵐ[volume.restrict (Set.uIoc 0 c)]
      (fun _ => (w : ℝ)) := by
    rw [Filter.EventuallyEq, MeasureTheory.ae_restrict_iff' measurableSet_uIoc]
    filter_upwards [hae_ne c] with u hne hu
    rw [Set.uIoc_of_le (le_of_lt hc0)] at hu
    have hfl : ⌊x + u⌋ = w := (Int.floor_eq_iff).mpr ⟨by linarith [hu.1], by linarith [lt_of_le_of_ne hu.2 hne]⟩
    change (⌊x + u⌋ : ℝ) = (w : ℝ)
    exact_mod_cast hfl
  have hright_ae : (fun u : ℝ => (⌊x + u⌋ : ℝ)) =ᵐ[volume.restrict (Set.uIoc c 1)]
      (fun _ => (w : ℝ) + 1) := by
    rw [Filter.EventuallyEq, MeasureTheory.ae_restrict_iff' measurableSet_uIoc]
    filter_upwards [hae_ne 1] with u hne hu
    rw [Set.uIoc_of_le hc1] at hu
    have hfl : ⌊x + u⌋ = w + 1 := (Int.floor_eq_iff).mpr
      ⟨by push_cast; linarith [hu.1], by push_cast; linarith [lt_of_le_of_ne hu.2 hne]⟩
    change (⌊x + u⌋ : ℝ) = (w : ℝ) + 1
    exact_mod_cast hfl
  have hI1 : IntervalIntegrable (fun u : ℝ => (⌊x + u⌋ : ℝ)) volume 0 c :=
    (intervalIntegrable_const (c := (w : ℝ))).congr_ae hleft_ae.symm
  have hI2 : IntervalIntegrable (fun u : ℝ => (⌊x + u⌋ : ℝ)) volume c 1 :=
    (intervalIntegrable_const (c := (w : ℝ) + 1)).congr_ae hright_ae.symm
  have hv1 : (∫ u in (0 : ℝ)..c, (⌊x + u⌋ : ℝ)) = c * (w : ℝ) := by
    rw [intervalIntegral.integral_congr_ae_restrict hleft_ae, intervalIntegral.integral_const,
      smul_eq_mul, sub_zero]
  have hv2 : (∫ u in c..1, (⌊x + u⌋ : ℝ)) = (1 - c) * ((w : ℝ) + 1) := by
    rw [intervalIntegral.integral_congr_ae_restrict hright_ae, intervalIntegral.integral_const,
      smul_eq_mul]
  rw [← intervalIntegral.integral_add_adjacent_intervals hI1 hI2, hv1, hv2]
  simp only [c, f]
  ring

private theorem intervalIntegrable_floor_add (x : ℝ) :
    IntervalIntegrable (fun u : ℝ => (⌊x + u⌋ : ℝ)) volume 0 1 := by
  set w : ℤ := ⌊x⌋
  set f : ℝ := x - (w : ℝ)
  have hf0 : 0 ≤ f := by linarith [Int.floor_le x]
  have hf1 : f < 1 := by linarith [Int.lt_floor_add_one x]
  set c : ℝ := 1 - f
  have hc0 : 0 < c := by linarith
  have hc1 : c ≤ 1 := by linarith
  have hae_ne : ∀ r : ℝ, ∀ᵐ u : ℝ ∂volume, u ≠ r := fun r =>
    ae_iff.mpr (by simp)
  have hleft_ae : (fun _ : ℝ => (w : ℝ)) =ᵐ[volume.restrict (Set.uIoc 0 c)]
      (fun u : ℝ => (⌊x + u⌋ : ℝ)) := by
    rw [Filter.EventuallyEq, MeasureTheory.ae_restrict_iff' measurableSet_uIoc]
    filter_upwards [hae_ne c] with u hne hu
    rw [Set.uIoc_of_le (le_of_lt hc0)] at hu
    have hfl : ⌊x + u⌋ = w := (Int.floor_eq_iff).mpr ⟨by linarith [hu.1], by linarith [lt_of_le_of_ne hu.2 hne]⟩
    change (w : ℝ) = (⌊x + u⌋ : ℝ)
    exact_mod_cast hfl.symm
  have hright_ae : (fun _ : ℝ => (w : ℝ) + 1) =ᵐ[volume.restrict (Set.uIoc c 1)]
      (fun u : ℝ => (⌊x + u⌋ : ℝ)) := by
    rw [Filter.EventuallyEq, MeasureTheory.ae_restrict_iff' measurableSet_uIoc]
    filter_upwards [hae_ne 1] with u hne hu
    rw [Set.uIoc_of_le hc1] at hu
    have hfl : ⌊x + u⌋ = w + 1 := (Int.floor_eq_iff).mpr
      ⟨by push_cast; linarith [hu.1], by push_cast; linarith [lt_of_le_of_ne hu.2 hne]⟩
    change (w : ℝ) + 1 = (⌊x + u⌋ : ℝ)
    exact_mod_cast hfl.symm
  exact ((intervalIntegrable_const (c := (w : ℝ))).congr_ae hleft_ae).trans
    ((intervalIntegrable_const (c := (w : ℝ) + 1)).congr_ae hright_ae)

/-- **Exact unbiasedness (continuous idealization):** `∫ u in (0:ℝ)..1, (quotaCount p B u k : ℝ) = B * p_k`.
Note: holds over continuous uniform `u ∈ [0, 1)`, exact `ℝ`, and a fixed category ordering.
Python shuffles active families, accumulates in `float64`, draws discrete `float64` `torch.rand`,
and applies monotonicity/range clamps. -/
theorem quotaCount_integral_eq {K : ℕ} {p : Fin K → ℝ} (hsum : ∑ i : Fin K, p i = 1)
    (B : ℕ) (k : Fin K) :
    (∫ u in (0 : ℝ)..1, (quotaCount p B u k : ℝ)) = (B : ℝ) * p k := by
  set a := (B : ℝ) * quotaCum p k.val
  set b := (B : ℝ) * quotaCum p (k.val + 1)
  have hcongr :
      (∫ u in (0 : ℝ)..1, (quotaCount p B u k : ℝ)) =
        ∫ u in (0 : ℝ)..1, ((⌊b + u⌋ : ℝ) - (⌊a + u⌋ : ℝ)) := by
    refine intervalIntegral.integral_congr_ae ?_
    have hmem : ∀ᵐ u : ℝ ∂volume, u ≠ 1 :=
      ae_iff.mpr (by simp)
    filter_upwards [hmem] with u hne hu
    rw [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at hu
    have hu0 : 0 ≤ u := le_of_lt hu.1
    have hu1 : u < 1 := lt_of_le_of_ne hu.2 hne
    unfold quotaCount
    rw [quotaFloorPt_eq_floor hsum B hu0 hu1 k.isLt,
        quotaFloorPt_eq_floor hsum B hu0 hu1 (le_of_lt k.isLt)]
    push_cast
    rfl
  rw [hcongr,
      intervalIntegral.integral_sub (intervalIntegrable_floor_add b) (intervalIntegrable_floor_add a),
      intervalIntegral_floor_add b, intervalIntegral_floor_add a]
  simp only [a, b]
  calc (B : ℝ) * quotaCum p (k.val + 1) - (B : ℝ) * quotaCum p k.val
      = (B : ℝ) * (quotaCum p (k.val + 1) - quotaCum p k.val) := by ring
    _ = (B : ℝ) * p k := by rw [quotaCum_succ_sub p k]

/-! ### 2. DDP `HybridBatchPlanner` collision-freeness & reuse accounting -/

/-- Row index drawn at `(epoch, localBatchIdx, rank, i)` in `HybridBatchPlanner`. -/
def hybridRowId {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (cyclePerm : ℕ → Equiv.Perm (Fin N)) (localBatchIdx rank : ℕ)
    (_hr : rank < W) (i : Fin B) : Fin N :=
  let G := N / (B * W)
  have hGpos : 0 < G := Nat.div_pos hcap (Nat.mul_pos hB hW)
  let gbid := localBatchIdx * W + rank
  let cycle := gbid / (G * W)
  let slot := gbid % (G * W)
  let idx := slot * B + i.val
  have hidx_lt : idx < N := by
    have hslot_lt : slot < G * W := Nat.mod_lt _ (Nat.mul_pos hGpos hW)
    have h1 : idx < G * W * B := by
      have : slot * B + i.val < slot * B + B := Nat.add_lt_add_left i.isLt _
      have : slot * B + B = (slot + 1) * B := by ring
      have : (slot + 1) * B ≤ G * W * B := Nat.mul_le_mul_right B hslot_lt
      omega
    have h2 : G * W * B = G * (B * W) := by ring
    have h3 : G * (B * W) ≤ N := Nat.div_mul_le_self N (B * W)
    omega
  cyclePerm cycle ⟨idx, hidx_lt⟩

/-- (a) Zero within-batch duplicates: distinct batch slots yield distinct trajectories. -/
theorem hybridRowId_within_batch_injective {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (cyclePerm : ℕ → Equiv.Perm (Fin N)) (localBatchIdx rank : ℕ) (hr : rank < W) :
    Function.Injective (hybridRowId hB hW hcap cyclePerm localBatchIdx rank hr) := by
  intro i₁ i₂ heq
  unfold hybridRowId at heq
  have hfin := (cyclePerm _).injective heq
  have hval : ((localBatchIdx * W + rank) % (N / (B * W) * W)) * B + i₁.val =
      ((localBatchIdx * W + rank) % (N / (B * W) * W)) * B + i₂.val := congrArg Fin.val hfin
  exact Fin.ext (by omega)

/-- (b) Zero cross-rank collisions across all `r₁ ≠ r₂ < W` at any `(epoch, localBatchIdx)`. -/
theorem hybridRowId_cross_rank_disjoint {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (cyclePerm : ℕ → Equiv.Perm (Fin N)) (localBatchIdx : ℕ)
    {r₁ r₂ : ℕ} (hr₁ : r₁ < W) (hr₂ : r₂ < W) (hne : r₁ ≠ r₂) (i₁ i₂ : Fin B) :
    hybridRowId hB hW hcap cyclePerm localBatchIdx r₁ hr₁ i₁ ≠
      hybridRowId hB hW hcap cyclePerm localBatchIdx r₂ hr₂ i₂ := by
  intro heq
  set G := N / (B * W)
  have hGpos : 0 < G := Nat.div_pos hcap (Nat.mul_pos hB hW)
  have hcyc : ∀ r < W, (localBatchIdx * W + r) / (G * W) = localBatchIdx / G := by
    intro r hr
    have hrewrite : localBatchIdx * W + r = (localBatchIdx / G) * (G * W) + ((localBatchIdx % G) * W + r) := by
      have hd := Nat.div_add_mod localBatchIdx G
      nlinarith
    have hrem_lt : (localBatchIdx % G) * W + r < G * W := by
      have hm : localBatchIdx % G < G := Nat.mod_lt _ hGpos
      have : (localBatchIdx % G + 1) * W ≤ G * W := Nat.mul_le_mul_right W hm
      nlinarith
    rw [hrewrite, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.mul_pos hGpos hW),
      Nat.div_eq_of_lt hrem_lt, zero_add]
  have hmod : ∀ r < W, (localBatchIdx * W + r) % (G * W) = (localBatchIdx % G) * W + r := by
    intro r hr
    have hrewrite : localBatchIdx * W + r = (localBatchIdx / G) * (G * W) + ((localBatchIdx % G) * W + r) := by
      have hd := Nat.div_add_mod localBatchIdx G
      nlinarith
    have hrem_lt : (localBatchIdx % G) * W + r < G * W := by
      have hm : localBatchIdx % G < G := Nat.mod_lt _ hGpos
      have : (localBatchIdx % G + 1) * W ≤ G * W := Nat.mul_le_mul_right W hm
      nlinarith
    rw [hrewrite, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrem_lt]
  unfold hybridRowId at heq
  dsimp only at heq
  rw [hcyc r₁ hr₁, hcyc r₂ hr₂] at heq
  have hfin := (cyclePerm (localBatchIdx / G)).injective heq
  have hval : ((localBatchIdx * W + r₁) % (G * W)) * B + i₁.val =
      ((localBatchIdx * W + r₂) % (G * W)) * B + i₂.val := congrArg Fin.val hfin
  rw [hmod r₁ hr₁, hmod r₂ hr₂] at hval
  have hslot_eq : (localBatchIdx % G) * W + r₁ = (localBatchIdx % G) * W + r₂ := by
    have hi₁ := i₁.isLt
    have hi₂ := i₂.isLt
    nlinarith
  exact hne (by omega)

/-- Prefix offsets `offsets[0] = 0, offsets[s + 1] = offsets[s] + sizes[s]`. -/
def shardOffsets {S : ℕ} (sizes : Fin S → ℕ) (k : ℕ) : ℕ :=
  ∑ s ∈ univ.filter (fun s : Fin S => s.val < k), sizes s

/-- Mirror of `torch.searchsorted(offsets, row, right=True) - 1`. -/
def searchsortedShard {S : ℕ} (offsets : Fin (S + 1) → ℕ) (row : ℕ) : ℕ :=
  (univ.filter fun i : Fin (S + 1) => offsets i ≤ row).card - 1

/-- (c) Exact shard and local-row recovery for strictly monotone prefix offsets starting at `0`. -/
theorem searchsortedShard_spec {S : ℕ} (offsets : Fin (S + 1) → ℕ)
    (h0 : offsets ⟨0, Nat.zero_lt_succ S⟩ = 0)
    (hmono : StrictMono offsets)
    {row : ℕ} (hrow : row < offsets ⟨S, Nat.lt_succ_self S⟩) :
    let s := searchsortedShard offsets row
    ∃ hs : s < S,
      offsets ⟨s, Nat.lt_trans hs (Nat.lt_succ_self S)⟩ ≤ row ∧
      row < offsets ⟨s + 1, Nat.succ_lt_succ hs⟩ ∧
      offsets ⟨s, Nat.lt_trans hs (Nat.lt_succ_self S)⟩ +
        (row - offsets ⟨s, Nat.lt_trans hs (Nat.lt_succ_self S)⟩) = row ∧
      (∀ s' : Fin S,
        offsets ⟨s'.val, Nat.lt_trans s'.isLt (Nat.lt_succ_self S)⟩ ≤ row →
        row < offsets ⟨s'.val + 1, Nat.succ_lt_succ s'.isLt⟩ → s'.val = s) := by
  intro s
  have hSpos : 0 < S := by
    by_contra h
    have hSz : S = 0 := by omega
    subst hSz
    rw [h0] at hrow
    exact Nat.not_lt_zero row hrow
  let filt := univ.filter fun i : Fin (S + 1) => offsets i ≤ row
  have hne : filt.Nonempty := ⟨⟨0, Nat.zero_lt_succ S⟩,
    mem_filter.mpr ⟨mem_univ _, by rw [h0]; exact Nat.zero_le row⟩⟩
  have hdown : ∀ i j : Fin (S + 1), i ≤ j → j ∈ filt → i ∈ filt := by
    intro i j hij hj
    simp only [filt, mem_filter, mem_univ, true_and] at hj ⊢
    exact le_trans (hmono.monotone hij) hj
  let m := filt.max' hne
  have hm_mem : m ∈ filt := Finset.max'_mem filt hne
  have hm_le_row : offsets m ≤ row := (mem_filter.mp hm_mem).2
  have hm_lt_S : m.val < S := by
    by_contra hge
    have hmlt : m.val < S + 1 := m.isLt
    have heq : m = ⟨S, Nat.lt_succ_self S⟩ := Fin.ext (show m.val = S by omega)
    rw [heq] at hm_le_row
    omega
  have hfilt_eq : filt = univ.filter (fun i : Fin (S + 1) => i.val ≤ m.val) := by
    ext i
    constructor
    · intro hi
      exact mem_filter.mpr ⟨mem_univ i, Finset.le_max' filt i hi⟩
    · intro hi
      exact hdown i m (Fin.mk_le_mk.mpr (mem_filter.mp hi).2) hm_mem
  have hcard : filt.card = m.val + 1 := by
    rw [hfilt_eq]
    have heq_bij : (univ.filter fun i : Fin (S + 1) => i.val ≤ m.val).card =
        (Finset.range (m.val + 1)).card := by
      refine Finset.card_bij (fun i _ => i.val) ?_ ?_ ?_
      · intro i hi
        simp only [mem_filter, mem_univ, true_and] at hi
        exact Finset.mem_range.mpr (by omega)
      · intro i₁ _ i₂ _ h; exact Fin.ext h
      · intro k hk
        have hkl : k < m.val + 1 := Finset.mem_range.mp hk
        exact ⟨⟨k, by omega⟩, mem_filter.mpr ⟨mem_univ _, show k ≤ m.val by omega⟩, rfl⟩
    rw [heq_bij, Finset.card_range]
  have hs_eq : s = m.val := by
    change filt.card - 1 = m.val
    rw [hcard]; omega
  refine ⟨by rw [hs_eq]; exact hm_lt_S, ?_, ?_, ?_, ?_⟩
  · have hEq : (⟨s, Nat.lt_trans (by rw [hs_eq]; exact hm_lt_S) (Nat.lt_succ_self S)⟩ : Fin (S + 1)) = m :=
      Fin.ext hs_eq
    rw [hEq]; exact hm_le_row
  · by_contra hge
    push Not at hge
    have hsucc_mem : (⟨m.val + 1, Nat.succ_lt_succ hm_lt_S⟩ : Fin (S + 1)) ∈ filt := by
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      convert hge using 2
      exact Fin.ext (show m.val + 1 = s + 1 by rw [hs_eq])
    have hle : m.val + 1 ≤ m.val := Finset.le_max' filt _ hsucc_mem
    omega
  · have hEq : (⟨s, Nat.lt_trans (by rw [hs_eq]; exact hm_lt_S) (Nat.lt_succ_self S)⟩ : Fin (S + 1)) = m :=
      Fin.ext hs_eq
    rw [hEq]; exact Nat.add_sub_cancel' hm_le_row
  · intro s' hlo hhi
    by_contra hneq
    rcases lt_or_gt_of_ne (show s'.val ≠ m.val by rw [← hs_eq]; exact hneq) with hlt | hgt
    · have hle := hmono.monotone (show (⟨s'.val + 1, Nat.succ_lt_succ s'.isLt⟩ : Fin (S + 1)) ≤ m
        from Fin.mk_le_mk.mpr (show s'.val + 1 ≤ m.val by omega))
      omega
    · have hs'_mem : (⟨s'.val, Nat.lt_trans s'.isLt (Nat.lt_succ_self S)⟩ : Fin (S + 1)) ∈ filt :=
        mem_filter.mpr ⟨mem_univ _, hlo⟩
      have hle : s'.val ≤ m.val := Finset.le_max' filt _ hs'_mem
      omega

/-- Instantiation of `searchsortedShard_spec` directly on `shardOffsets sizes` for positive shard
row counts (`aiono/offline/manifest.py::ShardFileEntry` enforces `num_rows ≥ 1`). -/
theorem searchsortedShard_shardOffsets_spec {S : ℕ} (sizes : Fin S → ℕ)
    (hpos : ∀ i : Fin S, 0 < sizes i)
    {row : ℕ} (hrow : row < shardOffsets sizes S) :
    let offsets : Fin (S + 1) → ℕ := fun k => shardOffsets sizes k.val
    let s := searchsortedShard offsets row
    ∃ hs : s < S,
      offsets ⟨s, Nat.lt_trans hs (Nat.lt_succ_self S)⟩ ≤ row ∧
      row < offsets ⟨s + 1, Nat.succ_lt_succ hs⟩ ∧
      offsets ⟨s, Nat.lt_trans hs (Nat.lt_succ_self S)⟩ +
        (row - offsets ⟨s, Nat.lt_trans hs (Nat.lt_succ_self S)⟩) = row ∧
      (∀ s' : Fin S,
        offsets ⟨s'.val, Nat.lt_trans s'.isLt (Nat.lt_succ_self S)⟩ ≤ row →
        row < offsets ⟨s'.val + 1, Nat.succ_lt_succ s'.isLt⟩ → s'.val = s) := by
  let offsets : Fin (S + 1) → ℕ := fun k => shardOffsets sizes k.val
  have h0 : offsets ⟨0, Nat.zero_lt_succ S⟩ = 0 := by
    simp [offsets, shardOffsets]
  have hmono : StrictMono offsets := by
    intro a b hab
    have hlt_nat : a.val < b.val := hab
    have hstep : ∀ k (hk : k < S), shardOffsets sizes k < shardOffsets sizes (k + 1) := by
      intro k hk
      unfold shardOffsets
      have hset :
          (univ.filter fun i : Fin S => i.val < k + 1) =
            insert ⟨k, hk⟩ (univ.filter fun i : Fin S => i.val < k) := by
        ext i
        simp only [mem_filter, mem_univ, true_and, mem_insert]
        constructor
        · intro hi
          by_cases heq : i.val = k
          · left; exact Fin.ext heq
          · right; exact Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hi) heq
        · rintro (rfl | hi)
          · exact Nat.lt_succ_self k
          · exact Nat.lt_succ_of_lt hi
      have hnotmem : (⟨k, hk⟩ : Fin S) ∉ univ.filter (fun i : Fin S => i.val < k) := by simp
      rw [hset, Finset.sum_insert hnotmem]
      have hp := hpos ⟨k, hk⟩
      omega
    have hind : ∀ d, a.val + d + 1 < S + 1 →
        shardOffsets sizes a.val < shardOffsets sizes (a.val + d + 1) := by
      intro d hd
      induction d with
      | zero => exact hstep a.val (by omega)
      | succ d ih =>
        exact lt_trans (ih (by omega)) (hstep (a.val + d + 1) (by omega))
    have hb_eq : b.val = a.val + (b.val - a.val - 1) + 1 := by omega
    change shardOffsets sizes a.val < shardOffsets sizes b.val
    rw [hb_eq]
    exact hind (b.val - a.val - 1) (by have := b.isLt; omega)
  exact searchsortedShard_spec offsets h0 hmono hrow

/-- Set of unique trajectory rows drawn across global steps `0..step`. -/
def hybridDrawnSet {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (cyclePerm : ℕ → Equiv.Perm (Fin N)) (step : ℕ) : Finset (Fin N) :=
  (Finset.range (step + 1)).biUnion fun s =>
    (univ : Finset (Fin W × Fin B)).image fun ⟨r, i⟩ =>
      hybridRowId hB hW hcap cyclePerm s r.val r.isLt i

/-- (d) Exact reuse accounting: `unique_seen + reuse_count = (step + 1) * B * W`, and
in cycle 0 (`step < G`), `unique_seen = (step + 1) * B * W` with `reuse_count = 0`. -/
theorem hybrid_reuse_accounting {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (cyclePerm : ℕ → Equiv.Perm (Fin N)) (step : ℕ) :
    let uniqueSeen := (hybridDrawnSet hB hW hcap cyclePerm step).card
    let totalDrawn := (step + 1) * B * W
    let reuseCount := totalDrawn - uniqueSeen
    uniqueSeen ≤ totalDrawn ∧
    uniqueSeen + reuseCount = totalDrawn ∧
    (step < N / (B * W) → uniqueSeen = totalDrawn ∧ reuseCount = 0) := by
  intro uniqueSeen totalDrawn reuseCount
  have hle : uniqueSeen ≤ totalDrawn := by
    have h1 : (hybridDrawnSet hB hW hcap cyclePerm step).card ≤
        ∑ s ∈ Finset.range (step + 1),
          ((univ : Finset (Fin W × Fin B)).image fun p =>
            hybridRowId hB hW hcap cyclePerm s p.1.val p.1.isLt p.2).card := by
      unfold hybridDrawnSet
      exact Finset.card_biUnion_le
    calc uniqueSeen
        ≤ ∑ s ∈ Finset.range (step + 1),
            ((univ : Finset (Fin W × Fin B)).image fun p =>
              hybridRowId hB hW hcap cyclePerm s p.1.val p.1.isLt p.2).card := h1
      _ ≤ ∑ _s ∈ Finset.range (step + 1), (univ : Finset (Fin W × Fin B)).card :=
          Finset.sum_le_sum fun _ _ => Finset.card_image_le
      _ = totalDrawn := by
          simp [totalDrawn, Fintype.card_prod, Fintype.card_fin]
          ring
  refine ⟨hle, Nat.add_sub_cancel' hle, fun hcyc0 => ?_⟩
  set G := N / (B * W)
  have hGpos : 0 < G := Nat.div_pos hcap (Nat.mul_pos hB hW)
  have heq_card : uniqueSeen = totalDrawn := by
    have hinj : ∀ s₁ ∈ Finset.range (step + 1), ∀ s₂ ∈ Finset.range (step + 1),
        ∀ p₁ p₂ : Fin W × Fin B,
        hybridRowId hB hW hcap cyclePerm s₁ p₁.1.val p₁.1.isLt p₁.2 =
          hybridRowId hB hW hcap cyclePerm s₂ p₂.1.val p₂.1.isLt p₂.2 →
        (s₁, p₁) = (s₂, p₂) := by
      intro s₁ hs₁ s₂ hs₂ ⟨r₁, i₁⟩ ⟨r₂, i₂⟩ heq
      have hs₁_lt : s₁ < G := lt_of_lt_of_le (Finset.mem_range.mp hs₁) (by omega)
      have hs₂_lt : s₂ < G := lt_of_lt_of_le (Finset.mem_range.mp hs₂) (by omega)
      have hdiv0 : ∀ s < G, ∀ r < W, (s * W + r) / (G * W) = 0 := by
        intro s hs r hr
        refine Nat.div_eq_of_lt ?_
        have : (s + 1) * W ≤ G * W := Nat.mul_le_mul_right W hs
        nlinarith
      have hmod0 : ∀ s < G, ∀ r < W, (s * W + r) % (G * W) = s * W + r := by
        intro s hs r hr
        refine Nat.mod_eq_of_lt ?_
        have : (s + 1) * W ≤ G * W := Nat.mul_le_mul_right W hs
        nlinarith
      have hbound : ∀ s < G, ∀ r < W, ∀ i : Fin B, (s * W + r) * B + i.val < N := by
        intro s hs r hr i
        have hslot : s * W + r < G * W := by
          have : (s + 1) * W ≤ G * W := Nat.mul_le_mul_right W hs
          nlinarith
        have h1 : (s * W + r) * B + i.val < G * W * B := by
          have := Nat.add_lt_add_left i.isLt ((s * W + r) * B)
          have := Nat.mul_le_mul_right B hslot
          nlinarith
        have h2 : G * W * B = G * (B * W) := by ring
        have h3 : G * (B * W) ≤ N := Nat.div_mul_le_self N (B * W)
        omega
      have hperm_eq : cyclePerm 0 ⟨(s₁ * W + r₁.val) * B + i₁.val, hbound s₁ hs₁_lt r₁.val r₁.isLt i₁⟩ =
          cyclePerm 0 ⟨(s₂ * W + r₂.val) * B + i₂.val, hbound s₂ hs₂_lt r₂.val r₂.isLt i₂⟩ := by
        have h1 : ∀ s (hs : s < G) r (hr : r < W) (i : Fin B),
            hybridRowId hB hW hcap cyclePerm s r hr i =
            cyclePerm 0 ⟨(s * W + r) * B + i.val, hbound s hs r hr i⟩ := by
          intro s hs r hr i
          unfold hybridRowId; dsimp only
          have hd : (s * W + r) / (G * W) = 0 := hdiv0 s hs r hr
          have hm : (s * W + r) % (G * W) = s * W + r := hmod0 s hs r hr
          have hf : ∀ (c1 c2 : ℕ) (hce : c1 = c2) (x1 x2 : Fin N), x1.val = x2.val →
              cyclePerm c1 x1 = cyclePerm c2 x2 := by
            intro c1 c2 hce x1 x2 hxe
            subst hce; exact congrArg (cyclePerm c1) (Fin.ext hxe)
          exact hf _ 0 hd _ _ (by
            change ((s * W + r) % (G * W)) * B + i.val = (s * W + r) * B + i.val
            rw [hm])
        rw [← h1 s₁ hs₁_lt r₁.val r₁.isLt i₁, ← h1 s₂ hs₂_lt r₂.val r₂.isLt i₂]
        exact heq
      have hval : (s₁ * W + r₁.val) * B + i₁.val = (s₂ * W + r₂.val) * B + i₂.val :=
        congrArg Fin.val ((cyclePerm 0).injective hperm_eq)
      have hi₁ := i₁.isLt; have hi₂ := i₂.isLt
      have hr₁ := r₁.isLt; have hr₂ := r₂.isLt
      have hslot : s₁ * W + r₁.val = s₂ * W + r₂.val := by nlinarith
      have hs_eq : s₁ = s₂ := by nlinarith
      have hr_eq : r₁ = r₂ := Fin.ext (by nlinarith)
      have hi_eq : i₁ = i₂ := Fin.ext (by nlinarith)
      exact Prod.ext hs_eq (Prod.ext hr_eq hi_eq)
    have hbij : ((Finset.range (step + 1)) ×ˢ (univ : Finset (Fin W × Fin B))).card = uniqueSeen := by
      refine Finset.card_bij
        (fun x _ => hybridRowId hB hW hcap cyclePerm x.1 x.2.1.val x.2.1.isLt x.2.2)
        ?_ ?_ ?_
      · intro ⟨s, r, i⟩ hx
        simp only [Finset.mem_product, Finset.mem_range, Finset.mem_univ, and_true] at hx
        unfold hybridDrawnSet
        exact Finset.mem_biUnion.mpr ⟨s, Finset.mem_range.mpr hx,
          Finset.mem_image.mpr ⟨(r, i), Finset.mem_univ _, rfl⟩⟩
      · intro ⟨s₁, p₁⟩ hx₁ ⟨s₂, p₂⟩ hx₂ heq
        simp only [Finset.mem_product, Finset.mem_univ, and_true] at hx₁ hx₂
        exact hinj s₁ hx₁ s₂ hx₂ p₁ p₂ heq
      · intro y hy
        unfold hybridDrawnSet at hy
        obtain ⟨s, hs, hy'⟩ := Finset.mem_biUnion.mp hy
        obtain ⟨⟨r, i⟩, _, rfl⟩ := Finset.mem_image.mp hy'
        exact ⟨(s, r, i), Finset.mem_product.mpr ⟨hs, Finset.mem_univ _⟩, rfl⟩
    calc uniqueSeen
        = ((Finset.range (step + 1)) ×ˢ (univ : Finset (Fin W × Fin B))).card := hbij.symm
      _ = totalDrawn := by
          simp [totalDrawn, Fintype.card_prod, Fintype.card_fin]
          ring
  exact ⟨heq_card, by omega⟩

/-- Image of the first `m` indices `[0, min m N)` under cycle permutation `cyclePerm c`. -/
def hybridCyclePrefix {N : ℕ} (cyclePerm : ℕ → Equiv.Perm (Fin N)) (c m : ℕ) : Finset (Fin N) :=
  (univ.filter fun k : Fin N => k.val < m).image (cyclePerm c)

/-- Exact equivalence between `hybridDrawnSet` and the union of completed-cycle prefixes
(`c_perm[:effective_cycle_capacity]`) plus the current-cycle prefix
(`c_perm[:(c_step + 1) * global_batch_size]`), matching `HybridBatchPlanner.plan_batch`. -/
theorem hybridDrawnSet_eq_prefix_union {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (cyclePerm : ℕ → Equiv.Perm (Fin N)) (step : ℕ) :
    let G := N / (B * W)
    let curCycle := step / G
    let curEnd := ((step % G) + 1) * (B * W)
    hybridDrawnSet hB hW hcap cyclePerm step =
      ((Finset.range curCycle).biUnion fun c => hybridCyclePrefix cyclePerm c (G * (B * W))) ∪
        hybridCyclePrefix cyclePerm curCycle curEnd := by
  intro G curCycle curEnd
  have hGpos : 0 < G := Nat.div_pos hcap (Nat.mul_pos hB hW)
  have hdiv_s : ∀ s r, r < W → (s * W + r) / (G * W) = s / G := by
    intro s r hr
    have hrew : s * W + r = (s / G) * (G * W) + ((s % G) * W + r) := by
      have := Nat.div_add_mod s G; nlinarith
    have hrem : (s % G) * W + r < G * W := by
      have hm : s % G < G := Nat.mod_lt _ hGpos
      have : (s % G + 1) * W ≤ G * W := Nat.mul_le_mul_right W hm
      nlinarith
    rw [hrew, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.mul_pos hGpos hW),
      Nat.div_eq_of_lt hrem, zero_add]
  have hmod_s : ∀ s r, r < W → (s * W + r) % (G * W) = (s % G) * W + r := by
    intro s r hr
    have hrew : s * W + r = (s / G) * (G * W) + ((s % G) * W + r) := by
      have := Nat.div_add_mod s G; nlinarith
    have hrem : (s % G) * W + r < G * W := by
      have hm : s % G < G := Nat.mod_lt _ hGpos
      have : (s % G + 1) * W ≤ G * W := Nat.mul_le_mul_right W hm
      nlinarith
    rw [hrew, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrem]
  ext y
  constructor
  · intro hy
    unfold hybridDrawnSet at hy
    obtain ⟨s, hs, hy'⟩ := Finset.mem_biUnion.mp hy
    obtain ⟨⟨r, i⟩, _, rfl⟩ := Finset.mem_image.mp hy'
    have hs_le : s ≤ step := Nat.lt_succ_iff.mp (Finset.mem_range.mp hs)
    have hc_le : s / G ≤ curCycle := Nat.div_le_div_right hs_le
    unfold hybridRowId
    dsimp only
    have hcd := hdiv_s s r.val r.isLt
    have hmd := hmod_s s r.val r.isLt
    have hslot_lt : (s % G) * W + r.val < G * W := by
      have hm : s % G < G := Nat.mod_lt _ hGpos
      have hr : r.val < W := r.isLt
      have : (s % G + 1) * W ≤ G * W := Nat.mul_le_mul_right W hm
      nlinarith
    have hidx_lt_N : ((s * W + r.val) % (G * W)) * B + i.val < N := by
      rw [hmd]
      have hi := i.isLt
      have : ((s % G) * W + r.val + 1) * B ≤ G * W * B := Nat.mul_le_mul_right B hslot_lt
      have hcap' : G * W * B ≤ N := by
        have : G * W * B = G * (B * W) := by ring
        rw [this]; exact Nat.div_mul_le_self N (B * W)
      nlinarith
    apply Finset.mem_union.mpr
    rcases lt_or_eq_of_le hc_le with hlt | heq
    · left
      refine Finset.mem_biUnion.mpr ⟨s / G, Finset.mem_range.mpr hlt, ?_⟩
      refine Finset.mem_image.mpr ⟨⟨((s * W + r.val) % (G * W)) * B + i.val, hidx_lt_N⟩, ?_, ?_⟩
      · refine mem_filter.mpr ⟨mem_univ _, ?_⟩
        change ((s * W + r.val) % (G * W)) * B + i.val < G * (B * W)
        rw [hmd]
        have hi := i.isLt
        have : ((s % G) * W + r.val + 1) * B ≤ G * W * B := Nat.mul_le_mul_right B hslot_lt
        nlinarith
      · rw [hcd]
    · right
      refine Finset.mem_image.mpr ⟨⟨((s * W + r.val) % (G * W)) * B + i.val, hidx_lt_N⟩, ?_, ?_⟩
      · refine mem_filter.mpr ⟨mem_univ _, ?_⟩
        change ((s * W + r.val) % (G * W)) * B + i.val < curEnd
        rw [hmd]
        have hs_rem_le : s % G ≤ step % G := by
          have hd1 := Nat.div_add_mod s G
          have hd2 := Nat.div_add_mod step G
          have heq' : s / G = step / G := heq
          nlinarith
        have hslot_cur : (s % G) * W + r.val < (step % G + 1) * W := by
          have hr := r.isLt
          nlinarith
        have hi := i.isLt
        have : ((s % G) * W + r.val + 1) * B ≤ ((step % G + 1) * W) * B :=
          Nat.mul_le_mul_right B hslot_cur
        dsimp only [curEnd]
        nlinarith
      · rw [hcd, heq]
  · intro hy
    have hmem_of : ∀ (c : ℕ) (k : Fin N), k.val < G * (B * W) →
        c * G + (k.val / B) / W ≤ step →
        cyclePerm c k ∈ hybridDrawnSet hB hW hcap cyclePerm step := by
      intro c k hk_cap hs_le
      set slot := k.val / B
      set i : Fin B := ⟨k.val % B, Nat.mod_lt _ hB⟩
      set s_rem := slot / W
      set r : Fin W := ⟨slot % W, Nat.mod_lt _ hW⟩
      set s := c * G + s_rem
      have hslot_lt : slot < G * W := by
        have h1 : slot * B ≤ k.val := Nat.div_mul_le_self k.val B
        by_contra hge
        have : G * W * B ≤ slot * B := Nat.mul_le_mul_right B (by omega)
        nlinarith
      have hs_rem_lt : s_rem < G := by
        have h1 : s_rem * W ≤ slot := Nat.div_mul_le_self slot W
        by_contra hge
        have : G * W ≤ s_rem * W := Nat.mul_le_mul_right W (by omega)
        omega
      have hs_div : s / G = c := by
        rw [show s = s_rem + c * G by ring, Nat.add_mul_div_right _ _ hGpos,
          Nat.div_eq_of_lt hs_rem_lt, zero_add]
      have hs_mod : s % G = s_rem := by
        rw [show s = s_rem + c * G by ring, Nat.add_mul_mod_self_right,
          Nat.mod_eq_of_lt hs_rem_lt]
      have hslot_eq : (s % G) * W + r.val = slot := by
        rw [hs_mod]
        have := Nat.div_add_mod slot W
        change W * s_rem + r.val = slot at this
        nlinarith
      have hk_eq : ((s * W + r.val) % (G * W)) * B + i.val = k.val := by
        rw [hmod_s s r.val r.isLt, hslot_eq]
        have := Nat.div_add_mod k.val B
        change B * slot + i.val = k.val at this
        nlinarith
      unfold hybridDrawnSet
      refine Finset.mem_biUnion.mpr ⟨s, Finset.mem_range.mpr (by omega), ?_⟩
      refine Finset.mem_image.mpr ⟨(r, i), Finset.mem_univ _, ?_⟩
      unfold hybridRowId
      dsimp only
      have hcd : (s * W + r.val) / (G * W) = c := by rw [hdiv_s s r.val r.isLt, hs_div]
      have hf : ∀ (c1 c2 : ℕ) (hce : c1 = c2) (x1 x2 : Fin N), x1.val = x2.val →
          cyclePerm c1 x1 = cyclePerm c2 x2 := by
        intro c1 c2 hce x1 x2 hxe
        subst hce; exact congrArg (cyclePerm c1) (Fin.ext hxe)
      exact hf _ c hcd _ k hk_eq
    rcases Finset.mem_union.mp hy with hcomp | hcur
    · obtain ⟨c, hc, hy'⟩ := Finset.mem_biUnion.mp hcomp
      obtain ⟨k, hk, rfl⟩ := Finset.mem_image.mp hy'
      have hc_lt : c < curCycle := Finset.mem_range.mp hc
      have hk_cap : k.val < G * (B * W) := (mem_filter.mp hk).2
      have hslot_lt : k.val / B < G * W := by
        have h1 : (k.val / B) * B ≤ k.val := Nat.div_mul_le_self k.val B
        by_contra hge
        have : G * W * B ≤ (k.val / B) * B := Nat.mul_le_mul_right B (by omega)
        nlinarith
      have hs_rem_lt : (k.val / B) / W < G := by
        have h1 : ((k.val / B) / W) * W ≤ k.val / B := Nat.div_mul_le_self _ W
        by_contra hge
        have : G * W ≤ ((k.val / B) / W) * W := Nat.mul_le_mul_right W (by omega)
        omega
      have hs_le : c * G + (k.val / B) / W ≤ step := by
        have hd := Nat.div_add_mod step G
        change G * curCycle + step % G = step at hd
        have hmul : (c + 1) * G ≤ curCycle * G := Nat.mul_le_mul_right G hc_lt
        have h1 : c * G + (k.val / B) / W < (c + 1) * G := by
          rw [Nat.add_one_mul]; omega
        have h2 : curCycle * G = G * curCycle := Nat.mul_comm curCycle G
        omega
      exact hmem_of c k hk_cap hs_le
    · obtain ⟨k, hk, rfl⟩ := Finset.mem_image.mp hcur
      have hk_end : k.val < curEnd := (mem_filter.mp hk).2
      have hrem_lt : step % G < G := Nat.mod_lt _ hGpos
      have hk_cap : k.val < G * (B * W) := by
        have : (step % G + 1) * (B * W) ≤ G * (B * W) :=
          Nat.mul_le_mul_right (B * W) hrem_lt
        exact lt_of_lt_of_le hk_end this
      have hslot_lt : k.val / B < (step % G + 1) * W := by
        have h1 : (k.val / B) * B ≤ k.val := Nat.div_mul_le_self k.val B
        by_contra hge
        have : ((step % G + 1) * W) * B ≤ (k.val / B) * B := Nat.mul_le_mul_right B (by omega)
        dsimp only [curEnd] at hk_end
        nlinarith
      have hs_rem_le : (k.val / B) / W ≤ step % G := by
        have h1 : ((k.val / B) / W) * W ≤ k.val / B := Nat.div_mul_le_self _ W
        by_contra hge
        have : (step % G + 1) * W ≤ ((k.val / B) / W) * W := Nat.mul_le_mul_right W (by omega)
        omega
      have hs_le : curCycle * G + (k.val / B) / W ≤ step := by
        have hd := Nat.div_add_mod step G
        change G * curCycle + step % G = step at hd
        nlinarith
      exact hmem_of curCycle k hk_cap hs_le

/-- Exact divisible-capacity branch (`B * W ∣ N`): `uniqueSeen = min N totalDrawn` and
`reuseCount = totalDrawn - min N totalDrawn` across ALL cycles, matching
`HybridBatchPlanner.plan_batch`'s `num_trajectories % global_batch_size == 0` fast path. -/
theorem hybrid_reuse_divisible {N B W : ℕ} (hB : 0 < B) (hW : 0 < W) (hcap : B * W ≤ N)
    (hdiv : B * W ∣ N) (cyclePerm : ℕ → Equiv.Perm (Fin N)) (step : ℕ) :
    let uniqueSeen := (hybridDrawnSet hB hW hcap cyclePerm step).card
    let totalDrawn := (step + 1) * B * W
    let reuseCount := totalDrawn - uniqueSeen
    uniqueSeen = min N totalDrawn ∧ reuseCount = totalDrawn - min N totalDrawn := by
  intro uniqueSeen totalDrawn reuseCount
  set G := N / (B * W)
  have hGmul : G * (B * W) = N := Nat.div_mul_cancel hdiv
  by_cases hcyc0 : step < G
  · have h0 := (hybrid_reuse_accounting hB hW hcap cyclePerm step).2.2 hcyc0
    have hle : totalDrawn ≤ N := by
      have : (step + 1) * (B * W) ≤ G * (B * W) := Nat.mul_le_mul_right (B * W) hcyc0
      dsimp only [totalDrawn]; nlinarith
    have hmin : min N totalDrawn = totalDrawn := min_eq_right hle
    exact ⟨h0.1.trans hmin.symm, by omega⟩
  · have hGpos : 0 < G := Nat.div_pos hcap (Nat.mul_pos hB hW)
    have hcur_pos : 0 < step / G := Nat.div_pos (by omega) hGpos
    have huniv : hybridDrawnSet hB hW hcap cyclePerm step = univ := by
      rw [hybridDrawnSet_eq_prefix_union hB hW hcap cyclePerm step]
      apply Finset.eq_univ_iff_forall.mpr
      intro y
      apply Finset.mem_union_left
      refine Finset.mem_biUnion.mpr ⟨0, Finset.mem_range.mpr hcur_pos, ?_⟩
      refine Finset.mem_image.mpr ⟨(cyclePerm 0).symm y, ?_, (cyclePerm 0).apply_symm_apply y⟩
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      rw [hGmul]
      exact ((cyclePerm 0).symm y).isLt
    have hcard : uniqueSeen = N := by
      simp [uniqueSeen, huniv, Fintype.card_fin]
    have hle : N ≤ totalDrawn := by
      have : G * (B * W) ≤ (step + 1) * (B * W) := Nat.mul_le_mul_right (B * W) (by omega)
      dsimp only [totalDrawn]; nlinarith
    have hmin : min N totalDrawn = N := min_eq_left hle
    exact ⟨hcard.trans hmin.symm, by omega⟩

/-! ### 3. `_derangement_perm_cpu` bijection, fixed-point-freeness & cycle count -/

/-- Cyclic shift bijection `j ↦ (j + shift) % n` on `Fin n`. -/
def cyclicShiftEquiv (n shift : ℕ) (hn : 0 < n) : Equiv.Perm (Fin n) where
  toFun j := ⟨(j.val + shift) % n, Nat.mod_lt _ hn⟩
  invFun j := ⟨(j.val + (n - shift % n)) % n, Nat.mod_lt _ hn⟩
  left_inv j := by
    apply Fin.ext
    change ((j.val + shift) % n + (n - shift % n)) % n = j.val
    have hm : shift % n < n := Nat.mod_lt _ hn
    calc ((j.val + shift) % n + (n - shift % n)) % n
        = (j.val + shift + (n - shift % n)) % n := by rw [Nat.mod_add_mod]
      _ = (j.val + (shift % n + (n - shift % n)) + (shift / n) * n) % n := by
          congr 1; have := Nat.div_add_mod shift n; nlinarith
      _ = (j.val + n + (shift / n) * n) % n := by
          rw [Nat.add_sub_cancel' (le_of_lt hm)]
      _ = j.val % n := by
          rw [show j.val + n + (shift / n) * n = j.val + (shift / n + 1) * n by ring,
              Nat.add_mul_mod_self_right]
      _ = j.val := Nat.mod_eq_of_lt j.isLt
  right_inv j := by
    apply Fin.ext
    change ((j.val + (n - shift % n)) % n + shift) % n = j.val
    have hm : shift % n < n := Nat.mod_lt _ hn
    calc ((j.val + (n - shift % n)) % n + shift) % n
        = (j.val + (n - shift % n) + shift) % n := by rw [Nat.mod_add_mod]
      _ = (j.val + (n - shift % n + shift % n) + (shift / n) * n) % n := by
          congr 1; have := Nat.div_add_mod shift n; nlinarith
      _ = (j.val + n + (shift / n) * n) % n := by
          rw [Nat.sub_add_cancel (le_of_lt hm)]
      _ = j.val % n := by
          rw [show j.val + n + (shift / n) * n = j.val + (shift / n + 1) * n by ring,
              Nat.add_mul_mod_self_right]
      _ = j.val := Nat.mod_eq_of_lt j.isLt

/-- Mirror of `aiono/core/controls.py::_derangement_perm_cpu`:
`f i = perm ((perm.symm i + shift) % n)`. -/
def derangementPerm {n : ℕ} (perm : Equiv.Perm (Fin n)) (shift : ℕ) (hn : 0 < n) :
    Equiv.Perm (Fin n) :=
  perm.symm.trans ((cyclicShiftEquiv n shift hn).trans perm)

/-- Shift-bounds lemma for `aiono/core/controls.py::_derangement_perm_cpu`:
for `size ≥ 2` and `0 ≤ shiftU < 1`, `shift = 1 + min (size - 2) ⌊shiftU * (size - 1)⌋₊`
satisfies `1 ≤ shift < size` (exact `ℝ` floor; Python computes the floor in `float64`). -/
theorem derangement_shift_bounds {size : ℕ} (hsize : 2 ≤ size) {shiftU : ℝ}
    (_hu0 : 0 ≤ shiftU) (_hu1 : shiftU < 1) :
    let shift := 1 + min (size - 2) ⌊shiftU * ((size - 1 : ℕ) : ℝ)⌋₊
    1 ≤ shift ∧ shift < size := by
  intro shift
  have hle : min (size - 2) ⌊shiftU * ((size - 1 : ℕ) : ℝ)⌋₊ ≤ size - 2 := min_le_left _ _
  exact ⟨by omega, by omega⟩

/-- Zero fixed points for `1 ≤ shift < n`. -/
theorem derangementPerm_ne_self {n : ℕ} (perm : Equiv.Perm (Fin n)) {shift : ℕ}
    (h1 : 1 ≤ shift) (h2 : shift < n) (i : Fin n) :
    derangementPerm perm shift (by omega) i ≠ i := by
  intro heq
  unfold derangementPerm at heq
  have hfix : cyclicShiftEquiv n shift (by omega) (perm.symm i) = perm.symm i := by
    have := congrArg perm.symm heq
    simpa using this
  have hval := congrArg Fin.val hfix
  change ((perm.symm i).val + shift) % n = (perm.symm i).val at hval
  have hlt := (perm.symm i).isLt
  by_cases hsum : (perm.symm i).val + shift < n
  · rw [Nat.mod_eq_of_lt hsum] at hval; omega
  · have hsub : (perm.symm i).val + shift = ((perm.symm i).val + shift - n) + n := by omega
    rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)] at hval
    omega

/-- Explicit formula for `m`-fold iteration of `derangementPerm`. -/
theorem derangementPerm_iter {n : ℕ} (perm : Equiv.Perm (Fin n)) (shift : ℕ) (hn : 0 < n)
    (m : ℕ) (i : Fin n) :
    (derangementPerm perm shift hn)^[m] i =
      perm ⟨((perm.symm i).val + m * shift) % n, Nat.mod_lt _ hn⟩ := by
  induction m with
  | zero =>
    simp only [Function.iterate_zero, id_eq, zero_mul, add_zero]
    rw [show (⟨(perm.symm i).val % n, Nat.mod_lt _ hn⟩ : Fin n) = perm.symm i from
      Fin.ext (Nat.mod_eq_of_lt (perm.symm i).isLt)]
    exact (Equiv.apply_symm_apply perm i).symm
  | succ m ih =>
    rw [Function.iterate_succ_apply', ih]
    unfold derangementPerm cyclicShiftEquiv
    simp only [Equiv.trans_apply, Equiv.symm_apply_apply, Equiv.coe_fn_mk]
    apply congrArg perm
    apply Fin.ext
    change (((perm.symm i).val + m * shift) % n + shift) % n =
      ((perm.symm i).val + (m + 1) * shift) % n
    rw [Nat.mod_add_mod]
    congr 1
    ring

/-- **Exact orbit period:** every element has minimal period `n / Nat.gcd n shift`. -/
theorem derangementPerm_minimal_period {n : ℕ} (perm : Equiv.Perm (Fin n)) {shift : ℕ}
    (h1 : 1 ≤ shift) (h2 : shift < n) (i : Fin n) :
    let p := n / Nat.gcd n shift
    0 < p ∧
    (derangementPerm perm shift (by omega))^[p] i = i ∧
    ∀ m : ℕ, 0 < m → m < p → (derangementPerm perm shift (by omega))^[m] i ≠ i := by
  have hn : 0 < n := by omega
  set g := Nat.gcd n shift
  have hg_pos : 0 < g := Nat.gcd_pos_of_pos_left shift hn
  set p := n / g
  have hng : p * g = n := Nat.div_mul_cancel (Nat.gcd_dvd_left n shift)
  have hsg : (shift / g) * g = shift := Nat.div_mul_cancel (Nat.gcd_dvd_right n shift)
  have hp_pos : 0 < p :=
    Nat.pos_of_ne_zero fun h0 => by rw [h0, zero_mul] at hng; omega
  have hcop : Nat.Coprime p (shift / g) := by
    have := Nat.coprime_div_gcd_div_gcd hg_pos
    simpa [p, g] using this
  refine ⟨hp_pos, ?_, ?_⟩
  · rw [derangementPerm_iter]
    have hmul : p * shift = (shift / g) * n := by
      calc p * shift = p * ((shift / g) * g) := by rw [hsg]
        _ = (shift / g) * (p * g) := by ring
        _ = (shift / g) * n := by rw [hng]
    have heq : ((perm.symm i).val + p * shift) % n = (perm.symm i).val := by
      rw [hmul, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (perm.symm i).isLt]
    simp [heq]
  · intro m hm0 hmp heq
    rw [derangementPerm_iter] at heq
    have hfin := congrArg Fin.val (by
      have := congrArg perm.symm heq
      simpa using this : (⟨((perm.symm i).val + m * shift) % n, Nat.mod_lt _ hn⟩ : Fin n) = perm.symm i)
    have hval : ((perm.symm i).val + m * shift) % n = (perm.symm i).val := hfin
    have hdvd_n : n ∣ m * shift := by
      have hm_eq := Nat.div_add_mod ((perm.symm i).val + m * shift) n
      rw [hval] at hm_eq
      refine ⟨((perm.symm i).val + m * shift) / n, ?_⟩
      omega
    have hdvd_p : p ∣ m * (shift / g) := by
      obtain ⟨q, hq⟩ := hdvd_n
      refine ⟨q, ?_⟩
      have : (m * (shift / g)) * g = (p * q) * g := by
        calc (m * (shift / g)) * g = m * ((shift / g) * g) := by ring
          _ = m * shift := by rw [hsg]
          _ = n * q := hq
          _ = (p * g) * q := by rw [hng]
          _ = (p * q) * g := by ring
      exact Nat.eq_of_mul_eq_mul_right hg_pos this
    have hp_dvd_m : p ∣ m := hcop.dvd_of_dvd_mul_right hdvd_p
    have := Nat.le_of_dvd hm0 hp_dvd_m
    omega

/-- Orbit equivalence relation for `derangementPerm`. -/
def derangementOrbitSetoid {n : ℕ} (perm : Equiv.Perm (Fin n)) (shift : ℕ) (_hn : 0 < n) :
    Setoid (Fin n) where
  r i j := (perm.symm i).val % Nat.gcd n shift = (perm.symm j).val % Nat.gcd n shift
  iseqv := ⟨fun _ => rfl, fun h => h.symm, fun h1 h2 => h1.trans h2⟩

instance derangementOrbitSetoid_decidableRel {n : ℕ} (perm : Equiv.Perm (Fin n))
    (shift : ℕ) (hn : 0 < n) : DecidableRel (derangementOrbitSetoid perm shift hn).r :=
  fun i j => inferInstanceAs (Decidable ((perm.symm i).val % Nat.gcd n shift =
    (perm.symm j).val % Nat.gcd n shift))

/-- **Exact orbit characterization & cycle count:** two elements lie in the same orbit iff
their local positions are congruent modulo `gcd(n, shift)`, yielding exact cycle count
`Nat.gcd n shift`. -/
theorem derangementPerm_sameOrbit_iff {n : ℕ} (perm : Equiv.Perm (Fin n)) {shift : ℕ}
    (h1 : 1 ≤ shift) (h2 : shift < n) (i j : Fin n) :
    (∃ m : ℕ, (derangementPerm perm shift (by omega))^[m] i = j) ↔
      (perm.symm i).val % Nat.gcd n shift = (perm.symm j).val % Nat.gcd n shift := by
  have hn : 0 < n := by omega
  set g := Nat.gcd n shift
  have hg_pos : 0 < g := Nat.gcd_pos_of_pos_left shift hn
  have hgd_n : g ∣ n := Nat.gcd_dvd_left n shift
  have hgd_s : g ∣ shift := Nat.gcd_dvd_right n shift
  constructor
  · rintro ⟨m, hm⟩
    rw [derangementPerm_iter] at hm
    have hval := congrArg Fin.val (by
      have := congrArg perm.symm hm
      simpa using this : (⟨((perm.symm i).val + m * shift) % n, Nat.mod_lt _ hn⟩ : Fin n) = perm.symm j)
    have hval' : ((perm.symm i).val + m * shift) % n = (perm.symm j).val := hval
    rw [← hval', Nat.mod_mod_of_dvd _ hgd_n]
    obtain ⟨s', hs'⟩ := hgd_s
    rw [hs', show m * (g * s') = (m * s') * g by ring, Nat.add_mul_mod_self_right]
  · intro hmod
    set p := n / g
    set s' := shift / g
    have hpg : p * g = n := Nat.div_mul_cancel hgd_n
    have hsg : s' * g = shift := Nat.div_mul_cancel hgd_s
    have hcop : Nat.Coprime s' p := by
      have := Nat.coprime_div_gcd_div_gcd hg_pos
      exact (this.symm : Nat.Coprime s' p)
    have hpos_p : 0 < p :=
      Nat.pos_of_ne_zero fun h0 => by rw [h0, zero_mul] at hpg; omega
    -- Choose modular inverse of `s'` mod `p` (via `Nat.gcdA` Bézout coefficient).
    let a : ℕ := ((perm.symm i).val) / g
    let b : ℕ := ((perm.symm j).val) / g
    have hbi : (perm.symm i).val = a * g + (perm.symm i).val % g := by
      have := Nat.div_add_mod (perm.symm i).val g
      change g * a + (perm.symm i).val % g = (perm.symm i).val at this
      nlinarith
    have hbj : (perm.symm j).val = b * g + (perm.symm j).val % g := by
      have := Nat.div_add_mod (perm.symm j).val g
      change g * b + (perm.symm j).val % g = (perm.symm j).val at this
      nlinarith
    have hinv : ∃ m : ℕ, (a + m * s') % p = b % p := by
      let u : ℤ := Nat.gcdA s' p
      let v : ℤ := Nat.gcdB s' p
      have hbez : (s' : ℤ) * u + (p : ℤ) * v = 1 := by
        have hgd : (Nat.gcd s' p : ℤ) = (s' : ℤ) * u + (p : ℤ) * v := Nat.gcd_eq_gcd_ab s' p
        rw [hcop.gcd_eq_one] at hgd
        push_cast at hgd
        linarith
      let mInt : ℤ := (((b : ℤ) - (a : ℤ)) * u) % (p : ℤ)
      have hm_nonneg : 0 ≤ mInt := Int.emod_nonneg _ (by exact_mod_cast (ne_of_gt hpos_p))
      refine ⟨mInt.toNat, ?_⟩
      have hm_eq : (mInt.toNat : ℤ) = mInt := Int.toNat_of_nonneg hm_nonneg
      have hcong : ((a + mInt.toNat * s' : ℕ) : ℤ) % (p : ℤ) = (b : ℤ) % (p : ℤ) := by
        push_cast
        rw [hm_eq]
        have : ((b : ℤ) - (a : ℤ)) * u * (s' : ℤ) = ((b : ℤ) - (a : ℤ)) * (1 - (p : ℤ) * v) := by
          nlinarith
        calc ((a : ℤ) + (((b : ℤ) - (a : ℤ)) * u % (p : ℤ)) * (s' : ℤ)) % (p : ℤ)
            = ((a : ℤ) + ((b : ℤ) - (a : ℤ)) * u * (s' : ℤ)) % (p : ℤ) := by
                rw [Int.add_emod, Int.mul_emod, Int.emod_emod, ← Int.mul_emod, ← Int.add_emod]
          _ = ((b : ℤ) + (p : ℤ) * (-(((b : ℤ) - (a : ℤ)) * v))) % (p : ℤ) := by
                congr 1; linarith
          _ = (b : ℤ) % (p : ℤ) := Int.add_mul_emod_self_left _ _ _
      exact_mod_cast hcong
    obtain ⟨m, hm⟩ := hinv
    refine ⟨m, ?_⟩
    rw [derangementPerm_iter]
    suffices harg : (⟨((perm.symm i).val + m * shift) % n, Nat.mod_lt _ hn⟩ : Fin n) = perm.symm j by
      rw [harg, Equiv.apply_symm_apply]
    apply Fin.ext
    change ((perm.symm i).val + m * shift) % n = (perm.symm j).val
    have hrew : (perm.symm i).val + m * shift = (a + m * s') * g + (perm.symm j).val % g := by
      calc (perm.symm i).val + m * shift
          = (a * g + (perm.symm i).val % g) + m * (s' * g) := by rw [← hbi, hsg]
        _ = (a + m * s') * g + (perm.symm j).val % g := by rw [hmod]; ring
    have hrem_lt : (perm.symm j).val % g < g := Nat.mod_lt _ hg_pos
    have hbp : b < p := by
      have hlt := (perm.symm j).isLt
      have : b * g < p * g := by omega
      exact Nat.lt_of_mul_lt_mul_right this
    have hb_eq : (a + m * s') % p = b := by rw [hm, Nat.mod_eq_of_lt hbp]
    have hdiv : (a + m * s') * g = ((a + m * s') / p) * n + b * g := by
      have hd := Nat.div_add_mod (a + m * s') p
      rw [hb_eq] at hd
      calc (a + m * s') * g = (p * ((a + m * s') / p) + b) * g := by rw [hd]
        _ = ((a + m * s') / p) * (p * g) + b * g := by ring
        _ = ((a + m * s') / p) * n + b * g := by rw [hpg]
    rw [hrew, hdiv, add_assoc, show ((a + m * s') / p) * n + (b * g + (perm.symm j).val % g) =
        (b * g + (perm.symm j).val % g) + ((a + m * s') / p) * n by ring,
        Nat.add_mul_mod_self_right, ← hbj, Nat.mod_eq_of_lt (perm.symm j).isLt]

/-- The number of disjoint cycles of `derangementPerm perm shift` equals `Nat.gcd n shift`. -/
theorem derangementPerm_cycle_count {n : ℕ} (perm : Equiv.Perm (Fin n)) {shift : ℕ}
    (h1 : 1 ≤ shift) (h2 : shift < n) :
    Fintype.card (Quotient (derangementOrbitSetoid perm shift (by omega))) = Nat.gcd n shift := by
  have hg_pos : 0 < Nat.gcd n shift := Nat.gcd_pos_of_pos_left shift (by omega)
  have hgb : Nat.gcd n shift ≤ n := Nat.le_of_dvd (by omega) (Nat.gcd_dvd_left n shift)
  let e : Quotient (derangementOrbitSetoid perm shift (by omega)) ≃ Fin (Nat.gcd n shift) :=
    {
      toFun := Quotient.lift (fun i => ⟨(perm.symm i).val % Nat.gcd n shift, Nat.mod_lt _ hg_pos⟩)
        (fun i j h => Fin.ext h)
      invFun := fun r => Quotient.mk _ (perm ⟨r.val, lt_of_lt_of_le r.isLt hgb⟩)
      left_inv := fun q => by
        refine Quotient.inductionOn q fun i => ?_
        apply Quotient.sound
        change (perm.symm (perm ⟨(perm.symm i).val % Nat.gcd n shift, _⟩)).val % Nat.gcd n shift =
          (perm.symm i).val % Nat.gcd n shift
        simp
      right_inv := fun r => by
        apply Fin.ext
        change (perm.symm (perm ⟨r.val, _⟩)).val % Nat.gcd n shift = r.val
        simp [Nat.mod_eq_of_lt r.isLt]
    }
  rw [Fintype.card_congr e, Fintype.card_fin]

/-- Explicit witness `n = 4, shift = 2`: minimal period `2` and `2` disjoint 2-cycles
`{perm 0, perm 2}` and `{perm 1, perm 3}`. -/
theorem derangement_witness_4_2 (perm : Equiv.Perm (Fin 4)) :
    let f := derangementPerm perm 2 (by omega)
    f (perm 0) = perm 2 ∧ f (perm 2) = perm 0 ∧
    f (perm 1) = perm 3 ∧ f (perm 3) = perm 1 ∧
    Fintype.card (Quotient (derangementOrbitSetoid perm 2 (by omega))) = 2 := by
  intro f
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [f, derangementPerm, cyclicShiftEquiv]
  · simp [f, derangementPerm, cyclicShiftEquiv]
  · simp [f, derangementPerm, cyclicShiftEquiv]
  · simp [f, derangementPerm, cyclicShiftEquiv]
  · have := derangementPerm_cycle_count perm (shift := 2) (by omega) (by omega)
    simpa using this

/-! ### 4. `canonicalize_expression` AST soundness & H3 certificate

Scope & limitations relative to `aiono/offline/adapters.py::canonicalize_expression`:
- Covers the exact algebraic fragment `{var, const, add, mul, powNat, neg}` with exact `ℝ`
  constants, positive integer exponents (`n ≥ 1`), and intermediate exponent sums/products below
  `_MAX_FOLDED_EXPONENT = 2^53`.
- Python's `_as_positive_int_exponent` retains `x**0` whereas `canonPow` here reduces `x^0` to `1`.
- Pre-existing runtime counterexamples at `2^53` (reproduced in review):
  `(x**9007199254740992 * x) * x` vs `x**9007199254740992 * (x * x)` produce different keys
  (breaking associativity at the cap), and `x**9007199254740993` vs `x**9007199254740992` produce
  identical keys (IEEE-754 `float()` rounding collapses distinct exponents).
- `AlgExpr.lt` orders constructors by tag (variables before constants), whereas Python sorts by
  lexicographic `ast.dump` strings (so results agree up to deterministic ordering, not identical
  serialized trees).
- Subtraction, division, unary plus, function calls, and negative/fractional powers are unmodeled. -/

/-- Algebraic expression AST for the exact `{var, const, add, mul, powNat, neg}` core of
`aiono/offline/adapters.py::canonicalize_expression` (exact `ℝ` constants, unbounded `ℕ` exponents;
excludes subtraction, division, unary plus, calls, negative/fractional powers, IEEE-754 `float()`
rounding, and Python's `_MAX_FOLDED_EXPONENT = 2^53` cap). -/
inductive AlgExpr where
  | var : String → AlgExpr
  | const : ℝ → AlgExpr
  | add : AlgExpr → AlgExpr → AlgExpr
  | mul : AlgExpr → AlgExpr → AlgExpr
  | powNat : AlgExpr → ℕ → AlgExpr
  | neg : AlgExpr → AlgExpr

/-- Real-valued semantics of `AlgExpr`. -/
def AlgExpr.eval (env : String → ℝ) : AlgExpr → ℝ
  | .var s => env s
  | .const c => c
  | .add a b => a.eval env + b.eval env
  | .mul a b => a.eval env * b.eval env
  | .powNat a n => (a.eval env) ^ n
  | .neg a => -(a.eval env)

/-- Constructor tag used for the structural total order on `AlgExpr` (variables before
constants; differs from Python's lexicographic `ast.dump` string ordering). -/
def AlgExpr.tag : AlgExpr → ℕ
  | .var _ => 0
  | .const _ => 1
  | .add _ _ => 2
  | .mul _ _ => 3
  | .powNat _ _ => 4
  | .neg _ => 5

/-- Strict structural total order on `AlgExpr`. -/
def AlgExpr.lt : AlgExpr → AlgExpr → Prop
  | .var s₁, .var s₂ => s₁.toList < s₂.toList
  | .const c₁, .const c₂ => c₁ < c₂
  | .add a₁ b₁, .add a₂ b₂ => AlgExpr.lt a₁ a₂ ∨ (a₁ = a₂ ∧ AlgExpr.lt b₁ b₂)
  | .mul a₁ b₁, .mul a₂ b₂ => AlgExpr.lt a₁ a₂ ∨ (a₁ = a₂ ∧ AlgExpr.lt b₁ b₂)
  | .powNat a₁ n₁, .powNat a₂ n₂ => AlgExpr.lt a₁ a₂ ∨ (a₁ = a₂ ∧ n₁ < n₂)
  | .neg a₁, .neg a₂ => AlgExpr.lt a₁ a₂
  | e₁, e₂ => e₁.tag < e₂.tag

private theorem AlgExpr.lt_irrefl (e : AlgExpr) : ¬ AlgExpr.lt e e := by
  induction e with
  | var s => exact List.lt_irrefl s.toList
  | const c => exact _root_.lt_irrefl c
  | add a b iha ihb =>
    rintro (h | ⟨_, h⟩)
    · exact iha h
    · exact ihb h
  | mul a b iha ihb =>
    rintro (h | ⟨_, h⟩)
    · exact iha h
    · exact ihb h
  | powNat a n iha =>
    rintro (h | ⟨_, h⟩)
    · exact iha h
    · exact Nat.lt_irrefl n h
  | neg a iha => exact iha

private theorem AlgExpr.lt_trans {a b c : AlgExpr} (h1 : AlgExpr.lt a b) (h2 : AlgExpr.lt b c) :
    AlgExpr.lt a c := by
  induction a generalizing b c with
  | var s₁ =>
    cases b <;> cases c <;> simp only [AlgExpr.lt, AlgExpr.tag] at h1 h2 ⊢
    · exact List.lt_trans h1 h2
    all_goals omega
  | const c₁ =>
    cases b with
    | const c₂ =>
      cases c with
      | const c₃ => exact _root_.lt_trans h1 h2
      | _ => simp only [AlgExpr.lt, AlgExpr.tag] at h2 ⊢; omega
    | _ =>
      cases c <;> simp only [AlgExpr.lt, AlgExpr.tag] at h1 h2 ⊢ <;> omega
  | add a₁ b₁ iha ihb =>
    cases b with
    | add a₂ b₂ =>
      cases c with
      | add a₃ b₃ =>
        rcases h1 with h1 | ⟨rfl, h1⟩ <;> rcases h2 with h2 | ⟨rfl, h2⟩
        · exact Or.inl (iha h1 h2)
        · exact Or.inl h1
        · exact Or.inl h2
        · exact Or.inr ⟨rfl, ihb h1 h2⟩
      | _ => simp only [AlgExpr.lt, AlgExpr.tag] at h2 ⊢; omega
    | _ =>
      cases c <;> simp only [AlgExpr.lt, AlgExpr.tag] at h1 h2 ⊢ <;> omega
  | mul a₁ b₁ iha ihb =>
    cases b with
    | mul a₂ b₂ =>
      cases c with
      | mul a₃ b₃ =>
        rcases h1 with h1 | ⟨rfl, h1⟩ <;> rcases h2 with h2 | ⟨rfl, h2⟩
        · exact Or.inl (iha h1 h2)
        · exact Or.inl h1
        · exact Or.inl h2
        · exact Or.inr ⟨rfl, ihb h1 h2⟩
      | _ => simp only [AlgExpr.lt, AlgExpr.tag] at h2 ⊢; omega
    | _ =>
      cases c <;> simp only [AlgExpr.lt, AlgExpr.tag] at h1 h2 ⊢ <;> omega
  | powNat a₁ n₁ iha =>
    cases b with
    | powNat a₂ n₂ =>
      cases c with
      | powNat a₃ n₃ =>
        rcases h1 with h1 | ⟨rfl, h1⟩ <;> rcases h2 with h2 | ⟨rfl, h2⟩
        · exact Or.inl (iha h1 h2)
        · exact Or.inl h1
        · exact Or.inl h2
        · exact Or.inr ⟨rfl, Nat.lt_trans h1 h2⟩
      | _ => simp only [AlgExpr.lt, AlgExpr.tag] at h2 ⊢; omega
    | _ =>
      cases c <;> simp only [AlgExpr.lt, AlgExpr.tag] at h1 h2 ⊢ <;> omega
  | neg a₁ iha =>
    cases b with
    | neg a₂ =>
      cases c with
      | neg a₃ => exact iha h1 h2
      | _ => simp only [AlgExpr.lt, AlgExpr.tag] at h2 ⊢; omega
    | _ =>
      cases c <;> simp only [AlgExpr.lt, AlgExpr.tag] at h1 h2 ⊢ <;> omega

private theorem AlgExpr.lt_trichotomous (a b : AlgExpr) :
    AlgExpr.lt a b ∨ a = b ∨ AlgExpr.lt b a := by
  induction a generalizing b with
  | var s₁ =>
    cases b with
    | var s₂ =>
      rcases lt_trichotomy s₁.toList s₂.toList with h | h | h
      · exact Or.inl h
      · exact Or.inr (Or.inl (congrArg AlgExpr.var (String.toList_injective h)))
      · exact Or.inr (Or.inr h)
    | _ => simp [AlgExpr.lt, AlgExpr.tag]
  | const c₁ =>
    cases b with
    | const c₂ =>
      rcases lt_trichotomy c₁ c₂ with h | rfl | h
      · exact Or.inl h
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr h)
    | _ => simp [AlgExpr.lt, AlgExpr.tag]
  | add a₁ b₁ iha ihb =>
    cases b with
    | add a₂ b₂ =>
      rcases iha a₂ with ha | rfl | ha
      · exact Or.inl (Or.inl ha)
      · rcases ihb b₂ with hb | rfl | hb
        · exact Or.inl (Or.inr ⟨rfl, hb⟩)
        · exact Or.inr (Or.inl rfl)
        · exact Or.inr (Or.inr (Or.inr ⟨rfl, hb⟩))
      · exact Or.inr (Or.inr (Or.inl ha))
    | _ => simp [AlgExpr.lt, AlgExpr.tag]
  | mul a₁ b₁ iha ihb =>
    cases b with
    | mul a₂ b₂ =>
      rcases iha a₂ with ha | rfl | ha
      · exact Or.inl (Or.inl ha)
      · rcases ihb b₂ with hb | rfl | hb
        · exact Or.inl (Or.inr ⟨rfl, hb⟩)
        · exact Or.inr (Or.inl rfl)
        · exact Or.inr (Or.inr (Or.inr ⟨rfl, hb⟩))
      · exact Or.inr (Or.inr (Or.inl ha))
    | _ => simp [AlgExpr.lt, AlgExpr.tag]
  | powNat a₁ n₁ iha =>
    cases b with
    | powNat a₂ n₂ =>
      rcases iha a₂ with ha | rfl | ha
      · exact Or.inl (Or.inl ha)
      · rcases Nat.lt_trichotomy n₁ n₂ with hn | rfl | hn
        · exact Or.inl (Or.inr ⟨rfl, hn⟩)
        · exact Or.inr (Or.inl rfl)
        · exact Or.inr (Or.inr (Or.inr ⟨rfl, hn⟩))
      · exact Or.inr (Or.inr (Or.inl ha))
    | _ => simp [AlgExpr.lt, AlgExpr.tag]
  | neg a₁ iha =>
    cases b with
    | neg a₂ =>
      rcases iha a₂ with ha | rfl | ha
      · exact Or.inl ha
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr ha)
    | _ => simp [AlgExpr.lt, AlgExpr.tag]

noncomputable instance : LinearOrder AlgExpr := by
  classical
  let instLE : LE AlgExpr := ⟨fun a b => AlgExpr.lt a b ∨ a = b⟩
  let instLT : LT AlgExpr := ⟨AlgExpr.lt⟩
  letI := instLE
  letI := instLT
  exact {
    le := instLE.le
    lt := instLT.lt
    le_refl := fun _ => Or.inr rfl
    le_trans := fun _ _ _ hab hbc => by
      rcases hab with h1 | rfl <;> rcases hbc with h2 | rfl
      · exact Or.inl (AlgExpr.lt_trans h1 h2)
      · exact Or.inl h1
      · exact Or.inl h2
      · exact Or.inr rfl
    le_antisymm := fun a _ hab hba => by
      rcases hab with h1 | rfl
      · rcases hba with h2 | rfl
        · exact absurd (AlgExpr.lt_trans h1 h2) (AlgExpr.lt_irrefl a)
        · rfl
      · rfl
    le_total := fun a b => by
      rcases AlgExpr.lt_trichotomous a b with h | rfl | h
      · exact Or.inl (Or.inl h)
      · exact Or.inl (Or.inr rfl)
      · exact Or.inr (Or.inl h)
    toDecidableLE := Classical.decRel _
    toDecidableEq := Classical.decEq _
    toDecidableLT := Classical.decRel _
    lt_iff_le_not_ge := fun a b => by
      constructor
      · intro h
        refine ⟨Or.inl h, ?_⟩
        rintro (hba | heq)
        · exact AlgExpr.lt_irrefl a (AlgExpr.lt_trans h hba)
        · rw [heq] at h; exact AlgExpr.lt_irrefl _ h
      · rintro ⟨hab | rfl, hnot⟩
        · exact hab
        · exact absurd (Or.inr rfl) hnot
  }

/-- Deterministic sorting of `AlgExpr` lists using the structural `LinearOrder`. -/
noncomputable def sortExprs (xs : List AlgExpr) : List AlgExpr :=
  xs.insertionSort (· ≤ ·)

private theorem sortExprs_perm (xs : List AlgExpr) : (sortExprs xs).Perm xs :=
  List.perm_insertionSort (· ≤ ·) xs

private theorem sortExprs_pairwise (xs : List AlgExpr) :
    (sortExprs xs).Pairwise (· ≤ ·) :=
  List.pairwise_insertionSort (· ≤ ·) xs

/-- Permutations sort to the exact same canonical list. -/
theorem sortExprs_eq_of_perm {l₁ l₂ : List AlgExpr} (hperm : l₁.Perm l₂) :
    sortExprs l₁ = sortExprs l₂ := by
  have hp : (sortExprs l₁).Perm (sortExprs l₂) :=
    (sortExprs_perm l₁).trans (hperm.trans (sortExprs_perm l₂).symm)
  exact hp.eq_of_pairwise (fun _ _ _ _ hab hba => le_antisymm hab hba)
    (sortExprs_pairwise l₁) (sortExprs_pairwise l₂)

/-- Flatten associative `+` nodes (mirroring `_flatten_assoc(node, ast.Add)`). -/
def flattenAdd : AlgExpr → List AlgExpr
  | .add a b => flattenAdd a ++ flattenAdd b
  | e => [e]

/-- Flatten associative `*` nodes (mirroring `_flatten_assoc(node, ast.Mult)`). -/
def flattenMul : AlgExpr → List AlgExpr
  | .mul a b => flattenMul a ++ flattenMul b
  | e => [e]

/-- Rebuild left-associative binary tree from a nonempty list. -/
def rebuildAssoc (op : AlgExpr → AlgExpr → AlgExpr) (default : AlgExpr) : List AlgExpr → AlgExpr
  | [] => default
  | x :: xs => xs.foldl op x

/-- Build `base ^ exponent` omitting redundant exponent `1` (mirroring `_build_power`). -/
def buildPower (base : AlgExpr) (exp : ℕ) : AlgExpr :=
  if exp = 0 then .const 1 else if exp = 1 then base else .powNat base exp

/-- Unwrap `powNat base exp` when `exp ≥ 1`, else `(factor, 1)`. -/
def unwrapPow : AlgExpr → AlgExpr × ℕ
  | .powNat b n => if n ≥ 1 then (b, n) else (.powNat b n, 1)
  | e => (e, 1)

/-- Insert `(base, exp)` into a sorted association list, summing exponents for equal bases. -/
noncomputable def insertGroup (base : AlgExpr) (exp : ℕ) :
    List (AlgExpr × ℕ) → List (AlgExpr × ℕ)
  | [] => [(base, exp)]
  | (b, e) :: rest =>
    if base = b then (b, e + exp) :: rest
    else if base < b then (base, exp) :: (b, e) :: rest
    else (b, e) :: insertGroup base exp rest

/-- One multiplicative folding step: drop `1.0`, flip sign parity on `-1.0`, group repeated bases. -/
noncomputable def multFoldStep (st : Bool × List (AlgExpr × ℕ)) (f : AlgExpr) :
    Bool × List (AlgExpr × ℕ) :=
  if f = .const 1 then st
  else if f = .const (-1) then (!st.1, st.2)
  else (st.1, insertGroup (unwrapPow f).1 (unwrapPow f).2 st.2)

/-- Accumulate multiplicative factors into `(negOdd, sortedBaseExpGroups)`
(matching `_fold_mult_factors`). -/
noncomputable def foldMultState (factors : List AlgExpr) : Bool × List (AlgExpr × ℕ) :=
  factors.foldl multFoldStep (false, [])

/-- Convert folded state back to canonical sorted factor list. -/
noncomputable def multStateToList (st : Bool × List (AlgExpr × ℕ)) : List AlgExpr :=
  let core := st.2.map fun p => buildPower p.1 p.2
  match core with
  | [] => [if st.1 then .const (-1) else .const 1]
  | _ => if st.1 then sortExprs (.const (-1) :: core) else sortExprs core

/-- Mirror of `_fold_mult_factors` (sorted deterministically for exact A/C invariance). -/
noncomputable def foldMultFactors (factors : List AlgExpr) : List AlgExpr :=
  multStateToList (foldMultState factors)

/-- Structurally recursive flattening for distributing positive-integer powers over products. -/
noncomputable def canonPowFlat (n : ℕ) : AlgExpr → List AlgExpr
  | .mul l r => canonPowFlat n l ++ canonPowFlat n r
  | .const c => if c = -1 then [.const (if n % 2 = 0 then 1 else -1)] else [buildPower (.const c) n]
  | .powNat base m => [buildPower base (m * n)]
  | base => [buildPower base n]

/-- Mirror of `aiono/offline/adapters.py::_normalize_ast_node` `ast.Pow` branch. -/
noncomputable def canonPow (n : ℕ) (e : AlgExpr) : AlgExpr :=
  if n = 0 then .const 1
  else if n = 1 then e
  else
    match e with
    | .mul _ _ => rebuildAssoc .mul (.const 1) (foldMultFactors (canonPowFlat n e))
    | _ => rebuildAssoc .mul (.const 1) (canonPowFlat n e)

/-- Mirror of `aiono/offline/adapters.py::_normalize_ast_node`. -/
noncomputable def canon : AlgExpr → AlgExpr
  | .var s => .var s
  | .const c => .const c
  | .neg e =>
    match canon e with
    | .const c => .const (-c)
    | e' => rebuildAssoc .mul (.const 1) (foldMultFactors (.const (-1) :: flattenMul e'))
  | .add a b =>
    rebuildAssoc .add (.const 0) (sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b)))
  | .mul a b =>
    rebuildAssoc .mul (.const 1) (foldMultFactors (flattenMul (canon a) ++ flattenMul (canon b)))
  | .powNat a n => canonPow n (canon a)

/-! #### Semantics helpers & soundness theorem -/

private theorem eval_rebuildAssoc_add (env : String → ℝ) (xs : List AlgExpr) :
    (rebuildAssoc .add (.const 0) xs).eval env = (xs.map (AlgExpr.eval env)).sum := by
  have hfold : ∀ (acc : AlgExpr) (ys : List AlgExpr),
      (ys.foldl .add acc).eval env = acc.eval env + (ys.map (AlgExpr.eval env)).sum := by
    intro acc ys
    induction ys generalizing acc with
    | nil => simp
    | cons y ys ih => simp [ih, AlgExpr.eval, add_assoc]
  cases xs with
  | nil => simp [rebuildAssoc, AlgExpr.eval]
  | cons x xs => simp [rebuildAssoc, hfold]

private theorem eval_rebuildAssoc_mul (env : String → ℝ) (xs : List AlgExpr) :
    (rebuildAssoc .mul (.const 1) xs).eval env = (xs.map (AlgExpr.eval env)).prod := by
  have hfold : ∀ (acc : AlgExpr) (ys : List AlgExpr),
      (ys.foldl .mul acc).eval env = acc.eval env * (ys.map (AlgExpr.eval env)).prod := by
    intro acc ys
    induction ys generalizing acc with
    | nil => simp
    | cons y ys ih => simp [ih, AlgExpr.eval, mul_assoc]
  cases xs with
  | nil => simp [rebuildAssoc, AlgExpr.eval]
  | cons x xs => simp [rebuildAssoc, hfold]

private theorem eval_flattenAdd (env : String → ℝ) (e : AlgExpr) :
    ((flattenAdd e).map (AlgExpr.eval env)).sum = e.eval env := by
  induction e with
  | add a b iha ihb => simp [flattenAdd, AlgExpr.eval, iha, ihb]
  | _ => simp [flattenAdd]

private theorem eval_flattenMul (env : String → ℝ) (e : AlgExpr) :
    ((flattenMul e).map (AlgExpr.eval env)).prod = e.eval env := by
  induction e with
  | mul a b iha ihb => simp [flattenMul, AlgExpr.eval, iha, ihb]
  | _ => simp [flattenMul]

private theorem eval_buildPower (env : String → ℝ) (b : AlgExpr) (e : ℕ) :
    (buildPower b e).eval env = (b.eval env) ^ e := by
  unfold buildPower
  split_ifs with h0 h1
  · subst h0; simp [AlgExpr.eval]
  · subst h1; simp
  · rfl

private theorem eval_insertGroup (env : String → ℝ) (b : AlgExpr) (e : ℕ)
    (groups : List (AlgExpr × ℕ)) :
    ((insertGroup b e groups).map fun p => (p.1.eval env) ^ p.2).prod =
      (b.eval env) ^ e * (groups.map fun p => (p.1.eval env) ^ p.2).prod := by
  induction groups with
  | nil => simp [insertGroup]
  | cons p rest ih =>
    rcases p with ⟨b', e'⟩
    unfold insertGroup
    split_ifs with heq hlt
    · subst heq
      simp only [List.map_cons, List.prod_cons, pow_add]
      ring
    · simp only [List.map_cons, List.prod_cons]
    · simp only [List.map_cons, List.prod_cons, ih]
      ring

private theorem eval_unwrapPow (env : String → ℝ) (f : AlgExpr) :
    ((unwrapPow f).1.eval env) ^ (unwrapPow f).2 = f.eval env := by
  cases f with
  | powNat b n =>
    by_cases hn : n ≥ 1
    · change ((if n ≥ 1 then (b, n) else (AlgExpr.powNat b n, 1)).1.eval env) ^
        (if n ≥ 1 then (b, n) else (AlgExpr.powNat b n, 1)).2 = (b.eval env) ^ n
      rw [ite_eq_left hn]
    · change ((if n ≥ 1 then (b, n) else (AlgExpr.powNat b n, 1)).1.eval env) ^
        (if n ≥ 1 then (b, n) else (AlgExpr.powNat b n, 1)).2 = (b.eval env) ^ n
      rw [ite_eq_right hn]; simp [AlgExpr.eval]
  | _ => simp [unwrapPow]

private theorem eval_multFoldStep (env : String → ℝ) (st : Bool × List (AlgExpr × ℕ))
    (f : AlgExpr) :
    (if (multFoldStep st f).1 then (-1 : ℝ) else 1) *
      ((multFoldStep st f).2.map fun p => (p.1.eval env) ^ p.2).prod =
    (if st.1 then (-1 : ℝ) else 1) *
      (st.2.map fun p => (p.1.eval env) ^ p.2).prod * f.eval env := by
  unfold multFoldStep
  by_cases h1 : f = .const 1
  · rw [ite_eq_left h1, h1]; simp [AlgExpr.eval]
  · rw [ite_eq_right h1]
    by_cases hneg : f = .const (-1)
    · rw [ite_eq_left hneg, hneg]
      rcases st with ⟨neg, gs⟩
      cases neg <;> simp [AlgExpr.eval]
    · rw [ite_eq_right hneg]
      dsimp only
      rw [eval_insertGroup, eval_unwrapPow]
      ring

private theorem eval_foldMultFactors (env : String → ℝ) (factors : List AlgExpr) :
    ((foldMultFactors factors).map (AlgExpr.eval env)).prod =
      (factors.map (AlgExpr.eval env)).prod := by
  have hstep : ∀ (st : Bool × List (AlgExpr × ℕ)) (fs : List AlgExpr),
      (if (fs.foldl multFoldStep st).1 then (-1 : ℝ) else 1) *
        ((fs.foldl multFoldStep st).2.map fun p => (p.1.eval env) ^ p.2).prod =
      (if st.1 then (-1 : ℝ) else 1) *
        (st.2.map fun p => (p.1.eval env) ^ p.2).prod * (fs.map (AlgExpr.eval env)).prod := by
    intro st fs
    induction fs generalizing st with
    | nil =>
      change (if st.1 = true then (-1 : ℝ) else 1) * (st.2.map fun p => (p.1.eval env) ^ p.2).prod =
        (if st.1 = true then (-1 : ℝ) else 1) * (st.2.map fun p => (p.1.eval env) ^ p.2).prod * 1
      ring
    | cons f fs ih =>
      rw [List.foldl_cons, List.map_cons, List.prod_cons]
      have hih := ih (multFoldStep st f)
      rw [hih, eval_multFoldStep env st f]
      ring
  have hst :
      (if (foldMultState factors).1 then (-1 : ℝ) else 1) *
        ((foldMultState factors).2.map fun p => (p.1.eval env) ^ p.2).prod =
      (factors.map (AlgExpr.eval env)).prod := by
    have h := hstep (false, []) factors
    simp only [Bool.false_eq_true, ↓reduceIte, List.map_nil, List.prod_nil, mul_one, one_mul] at h
    exact h
  unfold foldMultFactors multStateToList
  set st := foldMultState factors
  have hcore : ((st.2.map fun p => buildPower p.1 p.2).map (AlgExpr.eval env)).prod =
      (st.2.map fun p => (p.1.eval env) ^ p.2).prod := by
    rw [List.map_map]
    congr 1
    refine List.map_congr_left fun p _ => eval_buildPower env p.1 p.2
  dsimp only
  cases h : (st.2.map fun p => buildPower p.1 p.2) with
  | nil =>
    have hempty : (st.2.map fun p => (p.1.eval env) ^ p.2).prod = 1 := by
      rw [← hcore, h]; simp
    rw [hempty, mul_one] at hst
    cases hneg : st.1 <;> simp [hneg, AlgExpr.eval] at hst ⊢ <;> exact hst
  | cons x xs =>
    rw [h] at hcore
    cases hneg : st.1
    · have hp := ((sortExprs_perm (x :: xs)).map (AlgExpr.eval env)).prod_eq
      simp only [hneg, Bool.false_eq_true, ↓reduceIte, one_mul] at hst ⊢
      rw [hp, hcore, hst]
    · have hp := ((sortExprs_perm (.const (-1) :: x :: xs)).map (AlgExpr.eval env)).prod_eq
      simp only [hneg, ↓reduceIte] at hst ⊢
      rw [hp, List.map_cons, List.prod_cons, AlgExpr.eval, hcore, hst]

private theorem eval_canonPowFlat (env : String → ℝ) (n : ℕ) (e : AlgExpr) :
    ((canonPowFlat n e).map (AlgExpr.eval env)).prod = (e.eval env) ^ n := by
  induction e with
  | mul l r ihl ihr =>
    simp only [canonPowFlat, List.map_append, List.prod_append, ihl, ihr, AlgExpr.eval, mul_pow]
  | const c =>
    by_cases hc : c = -1
    · subst hc
      have hdef : canonPowFlat n (.const (-1)) = [AlgExpr.const (if n % 2 = 0 then (1 : ℝ) else -1)] := by
        unfold canonPowFlat; exact ite_eq_left rfl
      rw [hdef]
      simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one, AlgExpr.eval]
      rcases Nat.even_or_odd n with ⟨k, rfl⟩ | ⟨k, rfl⟩
      · rw [ite_eq_left (by omega : (k + k) % 2 = 0), ← two_mul, pow_mul]
        norm_num
      · rw [ite_eq_right (by omega : ¬ (2 * k + 1) % 2 = 0), pow_succ, pow_mul]
        norm_num
    · have hdef : canonPowFlat n (.const c) = [buildPower (.const c) n] := by
        unfold canonPowFlat; exact ite_eq_right hc
      rw [hdef]
      simp [eval_buildPower, AlgExpr.eval]
  | powNat base m _ =>
    simp [canonPowFlat, eval_buildPower, AlgExpr.eval, pow_mul]
  | _ =>
    simp [canonPowFlat, eval_buildPower, AlgExpr.eval]

/-- **(a) Semantic soundness (exact fragment):** `canon` preserves real semantics identically
for every environment `env : String → ℝ` and every AST `e : AlgExpr` in the exact
`{var, const, add, mul, powNat, neg}` fragment (exact `ℝ` constants and unbounded `ℕ` exponents).
Does **not** claim soundness for Python's `float()` literal rounding (e.g., `x**(2^53 + 1)` vs
`x**2^53`) or unmodeled syntax. -/
theorem canon_eval (env : String → ℝ) (e : AlgExpr) :
    (canon e).eval env = e.eval env := by
  induction e with
  | var _ => rfl
  | const _ => rfl
  | neg e ih =>
    unfold canon
    cases hc : canon e with
    | const c =>
      rw [hc] at ih
      simp [AlgExpr.eval, ← ih]
    | _ =>
      rw [eval_rebuildAssoc_mul, eval_foldMultFactors]
      simp only [List.map_cons, List.prod_cons, AlgExpr.eval, eval_flattenMul, ← hc, ih]
      ring
  | add a b iha ihb =>
    unfold canon
    rw [eval_rebuildAssoc_add,
        ((sortExprs_perm _).map (AlgExpr.eval env)).sum_eq,
        List.map_append, List.sum_append, eval_flattenAdd, eval_flattenAdd, iha, ihb]
    rfl
  | mul a b iha ihb =>
    unfold canon
    rw [eval_rebuildAssoc_mul, eval_foldMultFactors,
        List.map_append, List.prod_append, eval_flattenMul, eval_flattenMul, iha, ihb]
    rfl
  | powNat a n ih =>
    unfold canon canonPow
    split_ifs with h0 h1
    · subst h0; simp [AlgExpr.eval]
    · subst h1; simpa [AlgExpr.eval] using ih
    · cases hc : canon a with
      | mul l r =>
        rw [hc] at ih
        rw [eval_rebuildAssoc_mul, eval_foldMultFactors, eval_canonPowFlat, ih]
        rfl
      | _ =>
        rw [eval_rebuildAssoc_mul, eval_canonPowFlat, ← hc, ih]
        rfl

/-! #### Associativity, commutativity & H3 equivalence certificate -/

private theorem insertGroup_comm (b₁ b₂ : AlgExpr) (e₁ e₂ : ℕ)
    (groups : List (AlgExpr × ℕ)) :
    insertGroup b₁ e₁ (insertGroup b₂ e₂ groups) =
      insertGroup b₂ e₂ (insertGroup b₁ e₁ groups) := by
  induction groups with
  | nil =>
    change insertGroup b₁ e₁ [(b₂, e₂)] = insertGroup b₂ e₂ [(b₁, e₁)]
    unfold insertGroup
    by_cases heq : b₁ = b₂
    · subst heq
      rw [ite_eq_left rfl, ite_eq_left rfl, add_comm]
    · rcases lt_or_gt_of_ne heq with hlt | hgt
      · rw [ite_eq_right heq, ite_eq_left hlt, ite_eq_right (Ne.symm heq), ite_eq_right (not_lt_of_gt hlt)]; rfl
      · rw [ite_eq_right heq, ite_eq_right (not_lt_of_gt hgt), ite_eq_right (Ne.symm heq), ite_eq_left hgt]; rfl
  | cons p rest ih =>
    rcases p with ⟨b, e⟩
    by_cases h1 : b₁ = b <;> by_cases h2 : b₂ = b
    · subst h1; subst h2
      simp only [insertGroup, ↓reduceIte, List.cons.injEq, Prod.mk.injEq, true_and, and_true]
      omega
    · subst h1
      by_cases hl2 : b₂ < b₁
      · simp only [insertGroup, ↓reduceIte, h2, hl2, not_lt_of_gt hl2, Ne.symm h2]
      · have _hgt2 : b₁ < b₂ := lt_of_le_of_ne (le_of_not_gt hl2) (Ne.symm h2)
        simp only [insertGroup, ↓reduceIte, h2, hl2]
    · subst h2
      by_cases hl1 : b₁ < b₂
      · simp only [insertGroup, ↓reduceIte, h1, hl1, not_lt_of_gt hl1, Ne.symm h1]
      · have _hgt1 : b₂ < b₁ := lt_of_le_of_ne (le_of_not_gt hl1) (Ne.symm h1)
        simp only [insertGroup, ↓reduceIte, h1, hl1]
    · by_cases hl1 : b₁ < b <;> by_cases hl2 : b₂ < b
      · by_cases h12 : b₁ = b₂
        · subst h12; simp only [insertGroup, h1, hl1, ↓reduceIte, add_comm]
        · rcases lt_or_gt_of_ne h12 with hlt | hgt
          · simp only [insertGroup, h1, h2, hl1, hl2, h12, Ne.symm h12, hlt, not_lt_of_gt hlt, ↓reduceIte]
          · simp only [insertGroup, h1, h2, hl1, hl2, h12, Ne.symm h12, hgt, not_lt_of_gt hgt, ↓reduceIte]
      · have hlt12 : b₁ < b₂ := lt_of_lt_of_le hl1 (le_of_not_gt hl2)
        simp only [insertGroup, h1, h2, hl1, hl2, ne_of_gt hlt12, not_lt_of_gt hlt12, ↓reduceIte]
      · have hlt21 : b₂ < b₁ := lt_of_lt_of_le hl2 (le_of_not_gt hl1)
        simp only [insertGroup, h1, h2, hl1, hl2, ne_of_gt hlt21, not_lt_of_gt hlt21, ↓reduceIte]
      · simp only [insertGroup, h1, h2, hl1, hl2, ↓reduceIte, ih]

private theorem multFoldStep_comm (st : Bool × List (AlgExpr × ℕ)) (x y : AlgExpr) :
    multFoldStep (multFoldStep st x) y = multFoldStep (multFoldStep st y) x := by
  rcases st with ⟨neg, groups⟩
  unfold multFoldStep
  by_cases hx1 : x = .const 1 <;> by_cases hy1 : y = .const 1
  · simp [hx1, hy1]
  · simp [hx1, hy1]
  · simp [hx1, hy1]
  · by_cases hxn : x = .const (-1) <;> by_cases hyn : y = .const (-1)
    · simp [hxn, hyn]
    · have hne : (AlgExpr.const (-1) : AlgExpr) ≠ .const 1 := by intro h; injection h with h'; norm_num at h'
      simp only [hxn, hy1, hyn, hne, ↓reduceIte]
    · have hne : (AlgExpr.const (-1) : AlgExpr) ≠ .const 1 := by intro h; injection h with h'; norm_num at h'
      simp only [hx1, hyn, hxn, hne, ↓reduceIte]
    · simp only [hx1, hy1, hxn, hyn, ↓reduceIte]
      exact Prod.ext rfl (insertGroup_comm _ _ _ _ _)

private theorem foldMultState_perm {l₁ l₂ : List AlgExpr} (hperm : l₁.Perm l₂) :
    foldMultState l₁ = foldMultState l₂ := by
  have hgen : ∀ (st : Bool × List (AlgExpr × ℕ)) {a b : List AlgExpr}, a.Perm b →
      a.foldl multFoldStep st = b.foldl multFoldStep st := by
    intro st a b hp
    induction hp generalizing st with
    | nil => rfl
    | cons x _ ih => exact ih (multFoldStep st x)
    | swap x y _ =>
      simp only [List.foldl_cons]
      rw [multFoldStep_comm st y x]
    | trans _ _ ih1 ih2 => exact (ih1 st).trans (ih2 st)
  exact hgen (false, []) hperm

theorem foldMultFactors_perm {l₁ l₂ : List AlgExpr} (hperm : l₁.Perm l₂) :
    foldMultFactors l₁ = foldMultFactors l₂ := by
  unfold foldMultFactors
  rw [foldMultState_perm hperm]

private theorem flattenAdd_rebuildAssoc (xs : List AlgExpr) (hne : xs ≠ [])
    (hno : ∀ x ∈ xs, ∀ a b, x ≠ .add a b) :
    flattenAdd (rebuildAssoc .add (.const 0) xs) = xs := by
  have hfold : ∀ (acc : AlgExpr) (ys : List AlgExpr),
      (∀ y ∈ ys, ∀ a b, y ≠ .add a b) →
      flattenAdd (ys.foldl .add acc) = flattenAdd acc ++ ys := by
    intro acc ys hy
    induction ys generalizing acc with
    | nil => simp
    | cons y ys ih =>
      rw [List.foldl_cons, ih (.add acc y) (fun z hz => hy z (List.mem_cons_of_mem y hz))]
      have hflat : flattenAdd y = [y] := by
        cases y with
        | add a b => exact absurd rfl (hy (.add a b) List.mem_cons_self a b)
        | _ => rfl
      simp [flattenAdd, hflat, List.append_assoc]
  cases xs with
  | nil => exact absurd rfl hne
  | cons x xs =>
    rw [rebuildAssoc, hfold x xs (fun y hy => hno y (List.mem_cons_of_mem x hy))]
    have hflat : flattenAdd x = [x] := by
      cases x with
      | add a b => exact absurd rfl (hno (.add a b) List.mem_cons_self a b)
      | _ => rfl
    simp [hflat]

private theorem flattenMul_rebuildAssoc (xs : List AlgExpr) (hne : xs ≠ [])
    (hno : ∀ x ∈ xs, ∀ a b, x ≠ .mul a b) :
    flattenMul (rebuildAssoc .mul (.const 1) xs) = xs := by
  have hfold : ∀ (acc : AlgExpr) (ys : List AlgExpr),
      (∀ y ∈ ys, ∀ a b, y ≠ .mul a b) →
      flattenMul (ys.foldl .mul acc) = flattenMul acc ++ ys := by
    intro acc ys hy
    induction ys generalizing acc with
    | nil => simp
    | cons y ys ih =>
      rw [List.foldl_cons, ih (.mul acc y) (fun z hz => hy z (List.mem_cons_of_mem y hz))]
      have hflat : flattenMul y = [y] := by
        cases y with
        | mul a b => exact absurd rfl (hy (.mul a b) List.mem_cons_self a b)
        | _ => rfl
      simp [flattenMul, hflat, List.append_assoc]
  cases xs with
  | nil => exact absurd rfl hne
  | cons x xs =>
    rw [rebuildAssoc, hfold x xs (fun y hy => hno y (List.mem_cons_of_mem x hy))]
    have hflat : flattenMul x = [x] := by
      cases x with
      | mul a b => exact absurd rfl (hno (.mul a b) List.mem_cons_self a b)
      | _ => rfl
    simp [hflat]

/-- **(c) Commutativity of `+`.** -/
theorem canon_add_comm (a b : AlgExpr) :
    canon (.add a b) = canon (.add b a) := by
  unfold canon
  congr 1
  exact sortExprs_eq_of_perm List.perm_append_comm

/-- **(c) Commutativity of `*`.** -/
theorem canon_mul_comm (a b : AlgExpr) :
    canon (.mul a b) = canon (.mul b a) := by
  unfold canon
  congr 1
  exact foldMultFactors_perm List.perm_append_comm

private theorem noAdd_in_flattenAdd (e : AlgExpr) :
    ∀ x ∈ flattenAdd e, ∀ l r, x ≠ .add l r := by
  induction e with
  | add a b iha ihb =>
    intro x hx
    simp only [flattenAdd, List.mem_append] at hx
    rcases hx with h | h
    · exact iha x h
    · exact ihb x h
  | _ =>
    intro x hx _ _
    simp only [flattenAdd, List.mem_singleton] at hx
    subst hx
    simp

private theorem flattenAdd_nonempty (e : AlgExpr) : flattenAdd e ≠ [] := by
  induction e with
  | add a _ iha _ => simp [flattenAdd, iha]
  | _ => simp [flattenAdd]

private theorem flattenMul_nonempty (e : AlgExpr) : flattenMul e ≠ [] := by
  induction e with
  | mul a _ iha _ => simp [flattenMul, iha]
  | _ => simp [flattenMul]

private theorem foldMultFactors_nonempty (xs : List AlgExpr) : foldMultFactors xs ≠ [] := by
  unfold foldMultFactors multStateToList
  dsimp only
  cases h : (foldMultState xs).2.map fun p => buildPower p.1 p.2 with
  | nil => simp
  | cons x xs' =>
    cases hneg : (foldMultState xs).1
    · intro he
      have hlen := (sortExprs_perm (x :: xs')).length_eq
      change sortExprs (x :: xs') = [] at he
      rw [he] at hlen; simp at hlen
    · intro he
      have hlen := (sortExprs_perm (.const (-1) :: x :: xs')).length_eq
      change sortExprs (.const (-1) :: x :: xs') = [] at he
      rw [he] at hlen; simp at hlen

private theorem canonPowFlat_nonempty (n : ℕ) (e : AlgExpr) : canonPowFlat n e ≠ [] := by
  induction e with
  | mul l _ ihl _ => simp [canonPowFlat, ihl]
  | const c => unfold canonPowFlat; split_ifs <;> simp
  | _ => simp [canonPowFlat]

private theorem flattenAdd_canon_add (a b : AlgExpr) :
    flattenAdd (canon (.add a b)) =
      sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b)) := by
  have hne : sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b)) ≠ [] := by
    intro he
    have hlen := (sortExprs_perm (flattenAdd (canon a) ++ flattenAdd (canon b))).length_eq
    rw [he] at hlen
    simp only [List.length_nil, List.length_append] at hlen
    have ha := List.length_pos_of_ne_nil (flattenAdd_nonempty (canon a))
    omega
  have hno : ∀ x ∈ sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b)),
      ∀ l r, x ≠ .add l r := by
    intro x hx
    have hm := (sortExprs_perm _).subset hx
    simp only [List.mem_append] at hm
    rcases hm with h | h
    · exact noAdd_in_flattenAdd (canon a) x h
    · exact noAdd_in_flattenAdd (canon b) x h
  change flattenAdd (rebuildAssoc .add (.const 0)
    (sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b)))) =
    sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b))
  exact flattenAdd_rebuildAssoc _ hne hno

/-- **(c) Associativity of `+`.** -/
theorem canon_add_assoc (a b c : AlgExpr) :
    canon (.add (.add a b) c) = canon (.add a (.add b c)) := by
  have hperm :
      (flattenAdd (canon (.add a b)) ++ flattenAdd (canon c)).Perm
      (flattenAdd (canon a) ++ flattenAdd (canon (.add b c))) := by
    rw [flattenAdd_canon_add a b, flattenAdd_canon_add b c]
    have hpL := (sortExprs_perm (flattenAdd (canon a) ++ flattenAdd (canon b))).append_right
      (flattenAdd (canon c))
    have hpR := (sortExprs_perm (flattenAdd (canon b) ++ flattenAdd (canon c))).append_left
      (flattenAdd (canon a))
    exact hpL.trans (by rw [List.append_assoc]; exact hpR.symm)
  change rebuildAssoc .add (.const 0) (sortExprs (flattenAdd (canon (.add a b)) ++ flattenAdd (canon c))) =
    rebuildAssoc .add (.const 0) (sortExprs (flattenAdd (canon a) ++ flattenAdd (canon (.add b c))))
  rw [sortExprs_eq_of_perm hperm]

private def isValidBase (b : AlgExpr) : Prop :=
  (∀ l r, b ≠ .mul l r) ∧ (∀ x k, b ≠ .powNat x k)

private def isValidFactor (e : AlgExpr) : Prop :=
  match e with
  | .mul _ _ => False
  | .powNat b n => 2 ≤ n ∧ isValidBase b
  | _ => True

private def isValidGroup (p : AlgExpr × ℕ) : Prop :=
  1 ≤ p.2 ∧ isValidBase p.1 ∧ (p.2 = 1 → p.1 ≠ .const 1 ∧ p.1 ≠ .const (-1))

private theorem isValidFactor_buildPower {b : AlgExpr} {e : ℕ} (hb : isValidBase b) :
    isValidFactor (buildPower b e) := by
  unfold buildPower
  split_ifs with h0 h1
  · trivial
  · cases b with
    | mul l r => exact absurd rfl (hb.1 l r)
    | powNat x k => exact absurd rfl (hb.2 x k)
    | _ => trivial
  · exact ⟨by omega, hb⟩

private theorem buildPower_ne_one_negOne {p : AlgExpr × ℕ} (hp : isValidGroup p) :
    buildPower p.1 p.2 ≠ .const 1 ∧ buildPower p.1 p.2 ≠ .const (-1) := by
  rcases p with ⟨b, e⟩
  have ⟨he, _, hne⟩ := hp
  unfold buildPower
  split_ifs with h0 h1
  · omega
  · exact hne h1
  · exact ⟨by simp, by simp⟩

private theorem unwrapPow_buildPower {p : AlgExpr × ℕ} (hp : isValidGroup p) :
    unwrapPow (buildPower p.1 p.2) = p := by
  rcases p with ⟨b, e⟩
  have ⟨he, hb, _⟩ := hp
  unfold buildPower
  split_ifs with h0 h1
  · omega
  · subst h1
    cases b with
    | powNat x k => exact absurd rfl (hb.2 x k)
    | _ => rfl
  · simp [unwrapPow, show e ≥ 1 by omega]

private theorem isValidFactor_of_unwrapPow {f : AlgExpr} (hf : isValidFactor f)
    (h1 : f ≠ .const 1) (hneg : f ≠ .const (-1)) :
    isValidGroup (unwrapPow f) := by
  cases f with
  | mul _ _ => exact False.elim hf
  | powNat b n =>
    have ⟨hn2, hb⟩ := hf
    change isValidGroup (if n ≥ 1 then (b, n) else (AlgExpr.powNat b n, 1))
    rw [ite_eq_left (by omega : n ≥ 1)]
    exact ⟨by omega, hb, fun heq => by omega⟩
  | const c =>
    change isValidGroup (AlgExpr.const c, 1)
    exact ⟨le_rfl, ⟨by simp, by simp⟩, fun _ => ⟨h1, hneg⟩⟩
  | var s =>
    change isValidGroup (AlgExpr.var s, 1)
    exact ⟨le_rfl, ⟨by simp, by simp⟩, fun _ => ⟨by simp, by simp⟩⟩
  | add a b =>
    change isValidGroup (AlgExpr.add a b, 1)
    exact ⟨le_rfl, ⟨by simp, by simp⟩, fun _ => ⟨by simp, by simp⟩⟩
  | neg a =>
    change isValidGroup (AlgExpr.neg a, 1)
    exact ⟨le_rfl, ⟨by simp, by simp⟩, fun _ => ⟨by simp, by simp⟩⟩

private theorem insertGroup_mem_key {b : AlgExpr} {e : ℕ} {groups : List (AlgExpr × ℕ)}
    {q : AlgExpr × ℕ} (hq : q ∈ insertGroup b e groups) :
    q.1 = b ∨ q.1 ∈ groups.map Prod.fst := by
  induction groups with
  | nil =>
    simp only [insertGroup, List.mem_singleton] at hq
    left; rw [hq]
  | cons p rest ih =>
    rcases p with ⟨b', e'⟩
    simp only [insertGroup] at hq
    split_ifs at hq with heq hlt
    · simp only [List.mem_cons] at hq
      rcases hq with rfl | hm
      · left; exact heq.symm
      · right; exact List.mem_cons_of_mem _ (List.mem_map_of_mem hm)
    · simp only [List.mem_cons] at hq
      rcases hq with rfl | hm
      · left; rfl
      · rcases hm with rfl | hm'
        · right; exact List.mem_cons_self
        · right; exact List.mem_cons_of_mem _ (List.mem_map_of_mem hm')
    · simp only [List.mem_cons] at hq
      rcases hq with rfl | hm
      · right; exact List.mem_cons_self
      · rcases ih hm with hl | hr
        · left; exact hl
        · right; exact List.mem_cons_of_mem _ hr

private theorem insertGroup_valid {b : AlgExpr} {e : ℕ} {groups : List (AlgExpr × ℕ)}
    (hp : isValidGroup (b, e)) (hg : ∀ q ∈ groups, isValidGroup q) :
    ∀ q ∈ insertGroup b e groups, isValidGroup q := by
  induction groups with
  | nil =>
    intro q hq; simp only [insertGroup, List.mem_singleton] at hq; rwa [hq]
  | cons p rest ih =>
    rcases p with ⟨b', e'⟩
    have hp' : isValidGroup (b', e') := hg (b', e') List.mem_cons_self
    have hrest : ∀ q ∈ rest, isValidGroup q := fun q hq => hg q (List.mem_cons_of_mem _ hq)
    intro q hq
    simp only [insertGroup] at hq
    split_ifs at hq with heq hlt
    · simp only [List.mem_cons] at hq
      rcases hq with rfl | hmem
      · exact ⟨by have := hp'.1; omega, hp'.2.1, fun h1 => by have := hp.1; have := hp'.1; omega⟩
      · exact hrest q hmem
    · simp only [List.mem_cons] at hq
      rcases hq with rfl | hmem
      · exact hp
      · rcases hmem with rfl | hmem'
        · exact hp'
        · exact hrest q hmem'
    · simp only [List.mem_cons] at hq
      rcases hq with rfl | hmem
      · exact hp'
      · exact ih hrest q hmem

private theorem insertGroup_pairwise {b : AlgExpr} {e : ℕ} {groups : List (AlgExpr × ℕ)}
    (hpw : groups.Pairwise (fun p q => p.1 < q.1)) :
    (insertGroup b e groups).Pairwise (fun p q => p.1 < q.1) := by
  induction groups with
  | nil => simp [insertGroup]
  | cons p rest ih =>
    rcases p with ⟨b', e'⟩
    obtain ⟨hhead, htail⟩ := List.pairwise_cons.mp hpw
    simp only [insertGroup]
    split_ifs with heq hlt
    · exact List.pairwise_cons.mpr ⟨hhead, htail⟩
    · refine List.pairwise_cons.mpr ⟨?_, List.pairwise_cons.mpr ⟨hhead, htail⟩⟩
      intro q hq
      simp only [List.mem_cons] at hq
      rcases hq with rfl | hm
      · exact hlt
      · exact lt_trans hlt (hhead q hm)
    · have hgt : b' < b := lt_of_le_of_ne (le_of_not_gt hlt) (Ne.symm heq)
      refine List.pairwise_cons.mpr ⟨?_, ih htail⟩
      intro q hq
      rcases insertGroup_mem_key hq with hqb | hm
      · rw [hqb]; exact hgt
      · obtain ⟨r, hr, hreq⟩ := List.mem_map.mp hm
        change b' < q.1
        rw [← hreq]
        exact hhead r hr

private theorem foldMultState_step_valid (st : Bool × List (AlgExpr × ℕ)) (factors : List AlgExpr)
    (hvalid : ∀ f ∈ factors, isValidFactor f)
    (hst_v : ∀ q ∈ st.2, isValidGroup q)
    (hst_pw : st.2.Pairwise (fun p q => p.1 < q.1)) :
    (∀ q ∈ (factors.foldl multFoldStep st).2, isValidGroup q) ∧
      (factors.foldl multFoldStep st).2.Pairwise (fun p q => p.1 < q.1) := by
  induction factors generalizing st with
  | nil => exact ⟨hst_v, hst_pw⟩
  | cons f fs ih =>
    have hf : isValidFactor f := hvalid f List.mem_cons_self
    have hfs : ∀ g ∈ fs, isValidFactor g := fun g hg => hvalid g (List.mem_cons_of_mem f hg)
    rw [List.foldl_cons]
    unfold multFoldStep
    split_ifs with h1 hneg
    · exact ih st hfs hst_v hst_pw
    · exact ih (!st.1, st.2) hfs hst_v hst_pw
    · exact ih (st.1, insertGroup (unwrapPow f).1 (unwrapPow f).2 st.2) hfs
        (insertGroup_valid (isValidFactor_of_unwrapPow hf h1 hneg) hst_v)
        (insertGroup_pairwise hst_pw)

private theorem insertGroup_append_gt {b : AlgExpr} {e : ℕ} {acc : List (AlgExpr × ℕ)}
    (hgt : ∀ a ∈ acc, a.1 < b) :
    insertGroup b e acc = acc ++ [(b, e)] := by
  induction acc with
  | nil => rfl
  | cons a as iha =>
    rcases a with ⟨ab, ae⟩
    have hab : ab < b := hgt (ab, ae) List.mem_cons_self
    simp only [insertGroup, ne_of_gt hab, not_lt_of_gt hab, ↓reduceIte, List.cons_append]
    exact congrArg _ (iha fun x hx => hgt x (List.mem_cons_of_mem _ hx))

private theorem foldMultState_roundtrip (neg : Bool) (groups : List (AlgExpr × ℕ))
    (hvalid : ∀ q ∈ groups, isValidGroup q)
    (hpw : groups.Pairwise (fun p q => p.1 < q.1)) :
    (groups.map fun p => buildPower p.1 p.2).foldl multFoldStep (neg, []) = (neg, groups) := by
  have hrev : ∀ (acc rem : List (AlgExpr × ℕ)),
      (∀ q ∈ rem, isValidGroup q) →
      rem.Pairwise (fun p q => p.1 < q.1) →
      (∀ a ∈ acc, ∀ r ∈ rem, a.1 < r.1) →
      (rem.map fun p => buildPower p.1 p.2).foldl multFoldStep (neg, acc) =
        (neg, acc ++ rem) := by
    intro acc rem hvr hpr hlt
    induction rem generalizing acc with
    | nil => simp
    | cons r rs ih =>
      rcases r with ⟨b, e⟩
      have hr_v : isValidGroup (b, e) := hvr (b, e) List.mem_cons_self
      have hrs_v : ∀ q ∈ rs, isValidGroup q := fun q hq => hvr q (List.mem_cons_of_mem _ hq)
      obtain ⟨hr_head, hrs_pw⟩ := List.pairwise_cons.mp hpr
      have ⟨hne1, hneNeg⟩ := buildPower_ne_one_negOne hr_v
      have hunw : unwrapPow (buildPower b e) = (b, e) := unwrapPow_buildPower hr_v
      have hins : insertGroup b e acc = acc ++ [(b, e)] :=
        insertGroup_append_gt (fun a ha => hlt a ha (b, e) List.mem_cons_self)
      have hstep_eq : multFoldStep (neg, acc) (buildPower b e) = (neg, acc ++ [(b, e)]) := by
        unfold multFoldStep
        rw [ite_eq_right hne1, ite_eq_right hneNeg, hunw, hins]
      simp only [List.map_cons, List.foldl_cons, hstep_eq]
      have hlt' : ∀ a ∈ acc ++ [(b, e)], ∀ x ∈ rs, a.1 < x.1 := by
        intro a ha x hx
        simp only [List.mem_append, List.mem_singleton] at ha
        rcases ha with ha | rfl
        · exact hlt a ha x (List.mem_cons_of_mem _ hx)
        · exact hr_head x hx
      rw [ih (acc ++ [(b, e)]) hrs_v hrs_pw hlt']
      simp [List.append_assoc]
  simpa using hrev [] groups hvalid hpw (by simp)

private theorem multStateToList_nil (neg : Bool) :
    multStateToList (neg, []) = [if neg then .const (-1) else .const 1] := rfl

private theorem multStateToList_cons (neg : Bool) (p : AlgExpr × ℕ) (ps : List (AlgExpr × ℕ)) :
    multStateToList (neg, p :: ps) =
      if neg then sortExprs (.const (-1) :: ((p :: ps).map fun q => buildPower q.1 q.2))
      else sortExprs ((p :: ps).map fun q => buildPower q.1 q.2) := rfl

private theorem foldMultState_idemp {xs : List AlgExpr}
    (hvalid : ∀ f ∈ xs, isValidFactor f) :
    foldMultState (foldMultFactors xs) = foldMultState xs := by
  have ⟨hsv, hspw⟩ := foldMultState_step_valid (false, []) xs hvalid (by simp) (by simp)
  have hneNeg1 : (AlgExpr.const (-1) : AlgExpr) ≠ .const 1 := by intro h; injection h with h'; norm_num at h'
  have hstepNeg : multFoldStep (false, []) (.const (-1)) = (true, []) := by
    unfold multFoldStep; simp [hneNeg1]
  have hgen : ∀ (st : Bool × List (AlgExpr × ℕ)),
      (∀ q ∈ st.2, isValidGroup q) → st.2.Pairwise (fun p q => p.1 < q.1) →
      foldMultState (multStateToList st) = st := by
    intro ⟨neg, gs⟩ hg hp
    cases gs with
    | nil =>
      rw [multStateToList_nil]
      cases neg
      · change multFoldStep (false, []) (.const 1) = (false, [])
        simp [multFoldStep]
      · change multFoldStep (false, []) (.const (-1)) = (true, [])
        exact hstepNeg
    | cons p ps =>
      rw [multStateToList_cons]
      cases neg
      · rw [ite_eq_right (by simp), foldMultState_perm (sortExprs_perm _)]
        exact foldMultState_roundtrip false (p :: ps) hg hp
      · rw [ite_eq_left rfl, foldMultState_perm (sortExprs_perm _)]
        unfold foldMultState
        rw [List.foldl_cons, hstepNeg]
        exact foldMultState_roundtrip true (p :: ps) hg hp
  unfold foldMultFactors
  exact hgen (foldMultState xs) hsv hspw

private theorem foldMultState_append_left {xs ys : List AlgExpr}
    (hvalid : ∀ f ∈ xs, isValidFactor f) :
    foldMultState (foldMultFactors xs ++ ys) = foldMultState (xs ++ ys) := by
  unfold foldMultState
  rw [List.foldl_append, List.foldl_append]
  change ys.foldl multFoldStep (foldMultState (foldMultFactors xs)) =
    ys.foldl multFoldStep (foldMultState xs)
  rw [foldMultState_idemp hvalid]

private theorem foldMultFactors_valid {xs : List AlgExpr}
    (hvalid : ∀ f ∈ xs, isValidFactor f) :
    ∀ f ∈ foldMultFactors xs, isValidFactor f := by
  have ⟨hsv, _⟩ := foldMultState_step_valid (false, []) xs hvalid (by simp) (by simp)
  unfold foldMultFactors
  set st := foldMultState xs
  have hcore_v : ∀ f ∈ st.2.map fun p => buildPower p.1 p.2, isValidFactor f := by
    intro f hf
    obtain ⟨⟨b, e⟩, hmem, rfl⟩ := List.mem_map.mp hf
    exact isValidFactor_buildPower (hsv (b, e) hmem).2.1
  rcases hst : st with ⟨neg, gs⟩
  rw [hst] at hcore_v
  cases gs with
  | nil =>
    rw [multStateToList_nil]
    intro f hf; simp only [List.mem_singleton] at hf; rw [hf]; cases neg <;> trivial
  | cons p ps =>
    rw [multStateToList_cons]
    intro f hf
    cases neg
    · rw [ite_eq_right (by simp)] at hf
      exact hcore_v f ((sortExprs_perm _).subset hf)
    · rw [ite_eq_left rfl] at hf
      have hm := (sortExprs_perm _).subset hf
      simp only [List.mem_cons] at hm
      rcases hm with rfl | hm'
      · trivial
      · exact hcore_v f hm'

private theorem canonPowFlat_valid {n : ℕ} {e : AlgExpr}
    (hvalid : ∀ f ∈ flattenMul e, isValidFactor f) :
    ∀ f ∈ canonPowFlat n e, isValidFactor f := by
  induction e with
  | mul l r ihl ihr =>
    intro f hf
    simp only [canonPowFlat, List.mem_append] at hf
    rcases hf with h | h
    · exact ihl (fun g hg => hvalid g (by simp [flattenMul, hg])) f h
    · exact ihr (fun g hg => hvalid g (by simp [flattenMul, hg])) f h
  | const c =>
    intro f hf
    by_cases hc : c = -1
    · subst hc
      have hdef : canonPowFlat n (.const (-1)) = [AlgExpr.const (if n % 2 = 0 then (1 : ℝ) else -1)] := by
        unfold canonPowFlat; exact ite_eq_left rfl
      rw [hdef] at hf
      simp only [List.mem_singleton] at hf; rw [hf]; trivial
    · have hdef : canonPowFlat n (.const c) = [buildPower (.const c) n] := by
        unfold canonPowFlat; exact ite_eq_right hc
      rw [hdef] at hf
      simp only [List.mem_singleton] at hf; rw [hf]
      exact isValidFactor_buildPower ⟨by simp, by simp⟩
  | powNat b m _ =>
    intro f hf
    simp only [canonPowFlat, List.mem_singleton] at hf
    rw [hf]
    exact isValidFactor_buildPower (hvalid (.powNat b m) (by simp [flattenMul])).2
  | var _ =>
    intro f hf; simp only [canonPowFlat, List.mem_singleton] at hf
    rw [hf]; exact isValidFactor_buildPower ⟨by simp, by simp⟩
  | add _ _ _ _ =>
    intro f hf; simp only [canonPowFlat, List.mem_singleton] at hf
    rw [hf]; exact isValidFactor_buildPower ⟨by simp, by simp⟩
  | neg _ _ =>
    intro f hf; simp only [canonPowFlat, List.mem_singleton] at hf
    rw [hf]; exact isValidFactor_buildPower ⟨by simp, by simp⟩

private theorem canon_mulValid (e : AlgExpr) :
    ∀ f ∈ flattenMul (canon e), isValidFactor f := by
  induction e with
  | var _ => intro f hf; simp only [canon, flattenMul, List.mem_singleton] at hf; rw [hf]; trivial
  | const _ => intro f hf; simp only [canon, flattenMul, List.mem_singleton] at hf; rw [hf]; trivial
  | neg e ih =>
    unfold canon
    cases hc : canon e with
    | const _ => intro f hf; simp only [flattenMul, List.mem_singleton] at hf; rw [hf]; trivial
    | _ =>
      have hin : ∀ f ∈ AlgExpr.const (-1) :: flattenMul (canon e), isValidFactor f := by
        intro f hf
        simp only [List.mem_cons] at hf
        rcases hf with rfl | hf'
        · trivial
        · exact ih f hf'
      rw [hc] at hin
      have hfm := foldMultFactors_valid hin
      have hno : ∀ x ∈ foldMultFactors (AlgExpr.const (-1) :: flattenMul _),
          ∀ l r, x ≠ .mul l r := fun x hx l r heq => by
        have hv := hfm x hx; rw [heq] at hv; exact hv
      rw [flattenMul_rebuildAssoc _ (foldMultFactors_nonempty _) hno]
      exact hfm
  | add a b _ _ =>
    intro f hf
    have hge2 : 2 ≤ (sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b))).length := by
      have hlen_fa : ∀ x : AlgExpr, 1 ≤ (flattenAdd x).length := by
        intro x; induction x with
        | add _ _ hp hq => simp [flattenAdd]; omega
        | _ => simp [flattenAdd]
      rw [(sortExprs_perm _).length_eq, List.length_append]
      have := hlen_fa (canon a); have := hlen_fa (canon b); omega
    have hadd_form : ∀ (xs : List AlgExpr), 2 ≤ xs.length →
        ∃ l r, rebuildAssoc .add (.const 0) xs = .add l r := by
      intro xs hxs
      cases xs with
      | nil => simp at hxs
      | cons x rest =>
        cases rest with
        | nil => simp at hxs
        | cons y ys =>
          have hfold : ∀ (acc : AlgExpr) (zs : List AlgExpr),
              (∃ l r, acc = .add l r) → ∃ l r, zs.foldl .add acc = .add l r := by
            intro acc zs hacc
            induction zs generalizing acc with
            | nil => exact hacc
            | cons z zs ihz => exact ihz (.add acc z) ⟨acc, z, rfl⟩
          exact hfold (.add x y) ys ⟨x, y, rfl⟩
    obtain ⟨l, r, hlr⟩ := hadd_form _ hge2
    change f ∈ flattenMul (rebuildAssoc .add (.const 0)
      (sortExprs (flattenAdd (canon a) ++ flattenAdd (canon b)))) at hf
    rw [hlr] at hf
    simp only [flattenMul, List.mem_singleton] at hf
    rw [hf]; trivial
  | mul a b iha ihb =>
    unfold canon
    have hin : ∀ f ∈ flattenMul (canon a) ++ flattenMul (canon b), isValidFactor f := by
      intro f hf
      simp only [List.mem_append] at hf
      rcases hf with h | h
      · exact iha f h
      · exact ihb f h
    have hfm := foldMultFactors_valid hin
    have hno : ∀ x ∈ foldMultFactors (flattenMul (canon a) ++ flattenMul (canon b)),
        ∀ l r, x ≠ .mul l r := fun x hx l r heq => by
      have hv := hfm x hx; rw [heq] at hv; exact hv
    rw [flattenMul_rebuildAssoc _ (foldMultFactors_nonempty _) hno]
    exact hfm
  | powNat a n ih =>
    unfold canon canonPow
    split_ifs with h0 h1
    · intro f hf; simp only [flattenMul, List.mem_singleton] at hf; rw [hf]; trivial
    · exact ih
    · have hflat_v : ∀ f ∈ canonPowFlat n (canon a), isValidFactor f := canonPowFlat_valid ih
      have hno_flat : ∀ x ∈ canonPowFlat n (canon a), ∀ l r, x ≠ .mul l r := fun x hx l r heq => by
        have hv := hflat_v x hx; rw [heq] at hv; exact hv
      cases hc : canon a with
      | mul l r =>
        rw [hc] at hflat_v
        have hfm := foldMultFactors_valid hflat_v
        have hno : ∀ x ∈ foldMultFactors (canonPowFlat n (.mul l r)), ∀ p q, x ≠ .mul p q :=
          fun x hx p q heq => by have hv := hfm x hx; rw [heq] at hv; exact hv
        rw [flattenMul_rebuildAssoc _ (foldMultFactors_nonempty _) hno]
        exact hfm
      | _ =>
        rw [hc] at hflat_v hno_flat
        rw [flattenMul_rebuildAssoc _ (canonPowFlat_nonempty n _) hno_flat]
        exact hflat_v

private theorem flattenMul_canon_mul (x y : AlgExpr) :
    flattenMul (canon (.mul x y)) =
      foldMultFactors (flattenMul (canon x) ++ flattenMul (canon y)) := by
  have hin : ∀ f ∈ flattenMul (canon x) ++ flattenMul (canon y), isValidFactor f := by
    intro f hf
    simp only [List.mem_append] at hf
    rcases hf with h | h
    · exact canon_mulValid x f h
    · exact canon_mulValid y f h
  have hfm := foldMultFactors_valid hin
  have hno : ∀ z ∈ foldMultFactors (flattenMul (canon x) ++ flattenMul (canon y)),
      ∀ l r, z ≠ .mul l r := fun z hz l r heq => by
    have hv := hfm z hz; rw [heq] at hv; exact hv
  change flattenMul (rebuildAssoc .mul (.const 1)
      (foldMultFactors (flattenMul (canon x) ++ flattenMul (canon y)))) =
    foldMultFactors (flattenMul (canon x) ++ flattenMul (canon y))
  exact flattenMul_rebuildAssoc _ (foldMultFactors_nonempty _) hno

/-- **(c) Associativity of `*` (exact fragment, unbounded exponents).**
Note: Python's `_MAX_FOLDED_EXPONENT = 2^53` breaks associativity at the cap
(e.g., `(x**9007199254740992 * x) * x` vs `x**9007199254740992 * (x * x)`). -/
theorem canon_mul_assoc (a b c : AlgExpr) :
    canon (.mul (.mul a b) c) = canon (.mul a (.mul b c)) := by
  have hvalid_ab : ∀ f ∈ flattenMul (canon a) ++ flattenMul (canon b), isValidFactor f := by
    intro f hf
    simp only [List.mem_append] at hf
    rcases hf with h | h
    · exact canon_mulValid a f h
    · exact canon_mulValid b f h
  have hvalid_bc : ∀ f ∈ flattenMul (canon b) ++ flattenMul (canon c), isValidFactor f := by
    intro f hf
    simp only [List.mem_append] at hf
    rcases hf with h | h
    · exact canon_mulValid b f h
    · exact canon_mulValid c f h
  change rebuildAssoc .mul (.const 1)
      (foldMultFactors (flattenMul (canon (.mul a b)) ++ flattenMul (canon c))) =
    rebuildAssoc .mul (.const 1)
      (foldMultFactors (flattenMul (canon a) ++ flattenMul (canon (.mul b c))))
  congr 1
  unfold foldMultFactors
  congr 1
  have hperm_all :
      (flattenMul (canon a) ++ flattenMul (canon b) ++ flattenMul (canon c)).Perm
      (flattenMul (canon b) ++ flattenMul (canon c) ++ flattenMul (canon a)) := by
    rw [List.append_assoc]
    exact List.perm_append_comm
  rw [flattenMul_canon_mul a b, flattenMul_canon_mul b c,
      foldMultState_append_left hvalid_ab,
      foldMultState_perm (List.perm_append_comm (l₁ := flattenMul (canon a))
        (l₂ := foldMultFactors (flattenMul (canon b) ++ flattenMul (canon c)))),
      foldMultState_append_left hvalid_bc,
      foldMultState_perm hperm_all]

/-- **(b) H3 equivalence certificate:**
`canon ((x * x) * y) = canon (x * (x * y)) = canon ((x * y) * x) = canon (x^2 * y)`
for ALL variable names `x y : String` (covering both `x ≠ y` and `x = y`; all exponents are `≤ 2`,
strictly inside Python's `_MAX_FOLDED_EXPONENT = 2^53` cap). -/
theorem canon_h3_equiv (x y : String) :
    canon (.mul (.mul (.var x) (.var x)) (.var y)) =
      canon (.mul (.var x) (.mul (.var x) (.var y))) ∧
    canon (.mul (.var x) (.mul (.var x) (.var y))) =
      canon (.mul (.mul (.var x) (.var y)) (.var x)) ∧
    canon (.mul (.mul (.var x) (.var y)) (.var x)) =
      canon (.mul (.powNat (.var x) 2) (.var y)) := by
  have hxx : flattenMul (canon (.mul (.var x) (.var x))) = [.powNat (.var x) 2] := by
    rw [flattenMul_canon_mul]
    simp [canon, flattenMul, foldMultFactors, foldMultState, multFoldStep,
      insertGroup, unwrapPow, multStateToList, buildPower, sortExprs]
  have hxy : (flattenMul (canon (.mul (.var x) (.var y)))).Perm [.var x, .var y] ∨
      (x = y ∧ flattenMul (canon (.mul (.var x) (.var y))) = [.powNat (.var x) 2]) := by
    rw [flattenMul_canon_mul]
    by_cases heq : x = y
    · right
      subst heq
      refine ⟨rfl, ?_⟩
      simp [canon, flattenMul, foldMultFactors, foldMultState, multFoldStep,
        insertGroup, unwrapPow, multStateToList, buildPower, sortExprs]
    · left
      have hne : AlgExpr.var x ≠ AlgExpr.var y := fun h => heq (by cases h; rfl)
      have hne_yx : AlgExpr.var y ≠ AlgExpr.var x := Ne.symm hne
      have hst : foldMultState [AlgExpr.var x, AlgExpr.var y] =
          (false, insertGroup (.var y) 1 [(.var x, 1)]) := by
        unfold foldMultState
        rw [List.foldl_cons, List.foldl_cons, List.foldl_nil]
        have h1 : multFoldStep (false, []) (.var x) = (false, [(.var x, 1)]) := by
          unfold multFoldStep; simp [unwrapPow, insertGroup]
        rw [h1]
        unfold multFoldStep; simp [unwrapPow]
      simp only [canon, flattenMul, List.cons_append, List.nil_append, foldMultFactors, hst]
      unfold insertGroup multStateToList
      rw [ite_eq_right hne_yx]
      by_cases hlt : AlgExpr.var y < AlgExpr.var x
      · rw [ite_eq_left hlt]
        simp only [List.map_cons, buildPower, show (1 : ℕ) ≠ 0 by omega, Bool.false_eq_true, ↓reduceIte]
        exact (sortExprs_perm _).trans (List.Perm.swap _ _ [])
      · rw [ite_eq_right hlt]
        simp only [List.map_cons, buildPower, show (1 : ℕ) ≠ 0 by omega, Bool.false_eq_true, ↓reduceIte]
        exact sortExprs_perm _
  have hE1 : foldMultState (flattenMul (canon (.mul (.var x) (.var x))) ++ [.var y]) =
      foldMultState [.var x, .var x, .var y] := by
    rw [hxx]
    simp [foldMultState, multFoldStep, insertGroup, unwrapPow]
  have hE2 : foldMultState ([.var x] ++ flattenMul (canon (.mul (.var x) (.var y)))) =
      foldMultState [.var x, .var x, .var y] := by
    rcases hxy with hperm | ⟨heq, hsq⟩
    · exact foldMultState_perm (List.Perm.cons (AlgExpr.var x) hperm)
    · subst heq; rw [hsq]
      simp [foldMultState, multFoldStep, insertGroup, unwrapPow]
  have hE3 : foldMultState (flattenMul (canon (.mul (.var x) (.var y))) ++ [.var x]) =
      foldMultState [.var x, .var x, .var y] := by
    rcases hxy with hperm | ⟨heq, hsq⟩
    · refine foldMultState_perm ((hperm.append_right [AlgExpr.var x]).trans ?_)
      change [AlgExpr.var x, AlgExpr.var y, AlgExpr.var x].Perm
        [AlgExpr.var x, AlgExpr.var x, AlgExpr.var y]
      exact List.Perm.cons (AlgExpr.var x) (List.Perm.swap (AlgExpr.var x) (AlgExpr.var y) [])
    · subst heq; rw [hsq]
      simp [foldMultState, multFoldStep, insertGroup, unwrapPow]
  have hE4 : foldMultState ([.powNat (.var x) 2] ++ [.var y]) =
      foldMultState [.var x, .var x, .var y] := by
    simp [foldMultState, multFoldStep, insertGroup, unwrapPow]
  have hpow2 : flattenMul (canon (.powNat (.var x) 2)) = [.powNat (.var x) 2] := by
    simp [canon, canonPow, canonPowFlat, buildPower, rebuildAssoc, flattenMul]
  refine ⟨?_, ?_, ?_⟩
  · change rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.mul (.var x) (.var x))) ++ flattenMul (canon (.var y))))) =
      rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.var x)) ++ flattenMul (canon (.mul (.var x) (.var y))))))
    simp only [canon, flattenMul] at hE1 hE2 ⊢
    rw [hE1, hE2]
  · change rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.var x)) ++ flattenMul (canon (.mul (.var x) (.var y)))))) =
      rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.mul (.var x) (.var y))) ++ flattenMul (canon (.var x)))))
    simp only [canon, flattenMul] at hE2 hE3 ⊢
    rw [hE2, hE3]
  · change rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.mul (.var x) (.var y))) ++ flattenMul (canon (.var x))))) =
      rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.powNat (.var x) 2)) ++ flattenMul (canon (.var y)))))
    rw [hpow2]
    change rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        (flattenMul (canon (.mul (.var x) (.var y))) ++ [.var x]))) =
      rebuildAssoc .mul (.const 1) (multStateToList (foldMultState
        ([.powNat (.var x) 2] ++ [.var y])))
    rw [hE3, hE4]

end Aiono.Sampling
