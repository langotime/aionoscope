module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.Order.Group.Abs
public import Mathlib.Algebra.Order.Ring.Int
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Int.Interval
public import Mathlib.Data.List.Nodup
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact Gregorian civil-date bijection, weekday/holiday invariants, and `int64` nanosecond overflow bounds mirroring `aiono/processes/calendar.py` (using Lean Euclidean `Int.ediv`/`Int.emod`, zero `native_decide`). -/

open Finset
open scoped BigOperators

@[expose] public section

namespace Aiono.Calendar

/-! ## Floor Division Agreement -/

/-- For every positive divisor `d > 0`, PyTorch `torch.div(a, d, rounding_mode="floor")` (`Int.fdiv`)
agrees identically with Lean Euclidean division `a / d` (`Int.ediv`). -/
theorem fdiv_eq_ediv_of_pos (a : ℤ) {d : ℤ} (hd : 0 < d) :
    Int.fdiv a d = a / d :=
  Int.fdiv_eq_ediv_of_nonneg a (le_of_lt hd)

/-- For every positive divisor `d > 0`, `torch.remainder(a, d)` (`Int.fmod`)
agrees identically with Lean Euclidean remainder `a % d` (`Int.emod`). -/
theorem fmod_eq_emod_of_pos (a : ℤ) {d : ℤ} (hd : 0 < d) :
    Int.fmod a d = a % d :=
  Int.fmod_eq_emod_of_nonneg a (le_of_lt hd)

/-! ## Core Gregorian Definitions (`aiono/processes/calendar.py`) -/

/-- Howard Hinnant `days_from_civil`: Gregorian `(y, m[1..12], d[1..31])` to days since 1970-01-01. -/
def daysFromCivil (y m d : ℤ) : ℤ :=
  let yAdj := y - if m ≤ 2 then 1 else 0
  let era := yAdj / 400
  let yoe := yAdj - era * 400
  let mAdj := m + if 2 < m then -3 else 9
  let doy := (153 * mAdj + 2) / 5 + d - 1
  let doe := yoe * 365 + yoe / 4 - yoe / 100 + doy
  era * 146_097 + doe - 719_468

/-- Howard Hinnant `civil_from_days`: days since 1970-01-01 to Gregorian `(year, month, day)`. -/
def civilFromDays (daysSinceEpoch : ℤ) : ℤ × ℤ × ℤ :=
  let z := daysSinceEpoch + 719_468
  let era := z / 146_097
  let doe := z - era * 146_097
  let yoe := (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365
  let yearBase := yoe + era * 400
  let doy := doe - (365 * yoe + yoe / 4 - yoe / 100)
  let mp := (5 * doy + 2) / 153
  let day := doy - (153 * mp + 2) / 5 + 1
  let month := mp + if mp < 10 then 3 else -9
  let year := yearBase + if month ≤ 2 then 1 else 0
  (year, month, day)

/-- Gregorian leap-year predicate matching `_is_leap_year`. -/
def isLeapYear (y : ℤ) : Bool :=
  (decide (y % 4 = 0) && decide (y % 100 ≠ 0)) || decide (y % 400 = 0)

/-- Number of days in Gregorian `(y, m)` for `1 ≤ m ≤ 12` (matching `_days_in_month`). -/
def daysInMonth (y m : ℤ) : ℤ :=
  match m with
  | 1 => 31
  | 2 => if isLeapYear y then 29 else 28
  | 3 => 31
  | 4 => 30
  | 5 => 31
  | 6 => 30
  | 7 => 31
  | 8 => 31
  | 9 => 30
  | 10 => 31
  | 11 => 30
  | 12 => 31
  | _ => 0

/-- Valid Gregorian civil date predicate. -/
def isValidCivilDate (y m d : ℤ) : Prop :=
  1 ≤ m ∧ m ≤ 12 ∧ 1 ≤ d ∧ d ≤ daysInMonth y m

/-- Weekday with Monday = 0, ..., Sunday = 6 (1970-01-01 was Thursday = 3). -/
def dayOfWeekMonday0 (daysSinceEpoch : ℤ) : ℤ :=
  (daysSinceEpoch + 3) % 7

/-- US Thanksgiving: 4th Thursday of November (matching `us_thanksgiving_days`). -/
def usThanksgivingDays (y : ℤ) : ℤ :=
  let nov1 := daysFromCivil y 11 1
  let nov1Dow := dayOfWeekMonday0 nov1
  let firstThuOffset := (3 - nov1Dow) % 7
  nov1 + firstThuOffset + 21

/-- Anonymous Gregorian Easter Computus (matching `easter_sunday_days`). -/
def easterSundayDays (y : ℤ) : ℤ :=
  let a := y % 19
  let b := y / 100
  let c := y % 100
  let d := b / 4
  let e := b % 4
  let f := (b + 8) / 25
  let g := (b - f + 1) / 3
  let h := (19 * a + b - d - g + 15) % 30
  let i := c / 4
  let k := c % 4
  let l := (32 + 2 * e + 2 * i - h - k) % 7
  let m := (a + 11 * h + 22 * l) / 451
  let month := (h + l - 7 * m + 114) / 31
  let day := (h + l - 7 * m + 114) % 31 + 1
  daysFromCivil y month day

/-- Days + seconds-of-day to Unix nanoseconds (matching `days_seconds_to_timestamps_ns`). -/
def daysSecondsToNs (days sec : ℤ) : ℤ :=
  (days * 86_400 + sec) * 1_000_000_000

theorem daysSecondsToNs_eq_sum (days sec : ℤ) :
    daysSecondsToNs days sec = days * 86_400_000_000_000 + sec * 1_000_000_000 := by
  unfold daysSecondsToNs
  ring

/-! ## March-Based Era, Year-of-Era, and Month Bijection Lemmas -/

private def yearStart (yoe : ℤ) : ℤ :=
  365 * yoe + yoe / 4 - yoe / 100

private def doeToYoe (doe : ℤ) : ℤ :=
  (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365

private def marchYearLen (yoe : ℤ) : ℤ :=
  if ((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399 then 366 else 365

private theorem doeToYoe_yearStart_add {yoe doy : ℤ}
    (hy0 : 0 ≤ yoe) (hy1 : yoe < 400)
    (hd0 : 0 ≤ doy) (hd1 : doy < marchYearLen yoe) :
    doeToYoe (yearStart yoe + doy) = yoe := by
  unfold doeToYoe yearStart marchYearLen at *
  set c := yoe / 100
  set rem := yoe % 100
  set q := rem / 4
  set r := rem % 4
  have hyoe_eq : yoe = 100 * c + 4 * q + r := by omega
  have hdiv4 : yoe / 4 = 25 * c + q := by omega
  have hdiv100 : yoe / 100 = c := rfl
  have hc_range : 0 ≤ c ∧ c ≤ 3 := by omega
  have hq_range : 0 ≤ q ∧ q ≤ 24 := by omega
  have hr_range : 0 ≤ r ∧ r ≤ 3 := by omega
  set doe := 365 * yoe + yoe / 4 - yoe / 100 + doy
  have hdoe_eq : doe = 36524 * c + 1461 * q + 365 * r + doy := by omega
  by_cases hlast : doe = 146_096
  · rw [hlast]; omega
  · have hdoe_lt : doe < 146_096 := by
      have hdoy_le : doy ≤ 365 := by split_ifs at hd1 <;> omega
      omega
    have hdiv146096 : doe / 146_096 = 0 := by omega
    have hdiv36524 : doe / 36524 = c := by
      have hdoy_ub : doy ≤ 364 ∨ (r = 3 ∧ q < 24 ∧ doy = 365) ∨ (c = 3 ∧ q = 24 ∧ r = 3 ∧ doy = 365) := by
        split_ifs at hd1 <;> omega
      rcases hdoy_ub with h | ⟨hr3, hq24, hd365⟩ | ⟨hc3, hq24, hr3, hd365⟩ <;> omega
    have hrem1460 : doe = 1460 * (25 * c + q) + (24 * c + q + 365 * r + doy) := by omega
    by_cases hcarry : 24 * c + q + 365 * r + doy < 1460
    · have hdiv1460 : doe / 1460 = 25 * c + q := by omega
      have hdoy_lt365 : doy < 365 := by
        by_contra hge
        have hd365 : doy = 365 := by split_ifs at hd1 <;> omega
        have hr3 : r = 3 := by split_ifs at hd1 <;> omega
        omega
      omega
    · have hdiv1460 : doe / 1460 = 25 * c + q + 1 := by
        have hdoy_le : doy ≤ 365 := by split_ifs at hd1 <;> omega
        omega
      have hdoy_ge1 : 1 ≤ doy := by omega
      have hdoy_le : doy ≤ 365 := by split_ifs at hd1 <;> omega
      omega

private theorem doeToYoe_bounds_and_doy {doe : ℤ} (h0 : 0 ≤ doe) (h1 : doe < 146_097) :
    let yoe := doeToYoe doe
    0 ≤ yoe ∧ yoe < 400 ∧
      yearStart yoe ≤ doe ∧
      doe - yearStart yoe < marchYearLen yoe := by
  dsimp only
  unfold doeToYoe yearStart marchYearLen
  by_cases hlast : doe = 146_096
  · subst hlast; omega
  · have hlt : doe < 146_096 := by omega
    have hdiv146096 : doe / 146_096 = 0 := by omega
    set c := doe / 36_524
    have hc_range : 0 ≤ c ∧ c ≤ 3 := by omega
    set rem := doe - 36_524 * c
    have hrem_range : 0 ≤ rem ∧ rem < 36_524 := by omega
    set q := rem / 1461
    have hq_range : 0 ≤ q ∧ q ≤ 24 := by omega
    set rem2 := rem - 1461 * q
    have hrem2_range : 0 ≤ rem2 ∧ rem2 < 1461 := by omega
    have hdoe_eq : doe = 1460 * (25 * c + q) + (24 * c + q + rem2) := by omega
    have hr_case :
        rem2 < 365 ∨ (365 ≤ rem2 ∧ rem2 < 730) ∨
          (730 ≤ rem2 ∧ rem2 < 1095) ∨ (1095 ≤ rem2 ∧ rem2 < 1461) := by omega
    have hcarry : 24 * c + q + rem2 < 1460 ∨ (1460 ≤ 24 * c + q + rem2 ∧ 24 * c + q + rem2 < 2920) := by
      omega
    rcases hcarry with hcl | hch
    · have hdiv1460 : doe / 1460 = 25 * c + q := by omega
      have hdiv36524 : doe / 36_524 = c := by omega
      rcases hr_case with hr | hr | hr | hr <;>
        (have hyoe_eq : (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365 =
            100 * c + 4 * q + (rem2 / 365) := by
            rw [hdiv1460, hdiv36524, hdiv146096]; omega
         have hd4 : (100 * c + 4 * q + rem2 / 365) / 4 = 25 * c + q := by omega
         have hd100 : (100 * c + 4 * q + rem2 / 365) / 100 = c := by omega
         rw [hyoe_eq, hd4, hd100]
         refine ⟨by omega, by omega, by omega, ?_⟩
         split_ifs <;> omega)
    · have hdiv1460 : doe / 1460 = 25 * c + q + 1 := by omega
      have hdiv36524 : doe / 36_524 = c := by omega
      rcases hr_case with hr | hr | hr | hr
      · omega
      · omega
      · omega
      · by_cases h1460 : rem2 = 1460
        · have hyoe_eq : (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365 =
              100 * c + 4 * q + 3 := by
            rw [hdiv1460, hdiv36524, hdiv146096]; omega
          have hd4 : (100 * c + 4 * q + 3) / 4 = 25 * c + q := by omega
          have hd100 : (100 * c + 4 * q + 3) / 100 = c := by omega
          rw [hyoe_eq, hd4, hd100]
          refine ⟨by omega, by omega, by omega, ?_⟩
          split_ifs <;> omega
        · have hyoe_eq : (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365 =
              100 * c + 4 * q + (rem2 / 365) := by
            rw [hdiv1460, hdiv36524, hdiv146096]; omega
          have hd4 : (100 * c + 4 * q + rem2 / 365) / 4 = 25 * c + q := by omega
          have hd100 : (100 * c + 4 * q + rem2 / 365) / 100 = c := by omega
          rw [hyoe_eq, hd4, hd100]
          refine ⟨by omega, by omega, by omega, ?_⟩
          split_ifs <;> omega

private theorem mpFromDoy_roundtrip {mp doyOffset yoe : ℤ}
    (hmp0 : 0 ≤ mp) (hmp1 : mp ≤ 11)
    (hd0 : 0 ≤ doyOffset)
    (hd1 :
      doyOffset <
        if mp = 11 then (if ((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399 then 29 else 28)
        else (153 * (mp + 1) + 2) / 5 - (153 * mp + 2) / 5) :
    let doy := (153 * mp + 2) / 5 + doyOffset
    (5 * doy + 2) / 153 = mp ∧
      doy - (153 * mp + 2) / 5 = doyOffset := by
  dsimp only
  have hcases :
      mp = 0 ∨ mp = 1 ∨ mp = 2 ∨ mp = 3 ∨ mp = 4 ∨ mp = 5 ∨
      mp = 6 ∨ mp = 7 ∨ mp = 8 ∨ mp = 9 ∨ mp = 10 ∨ mp = 11 := by omega
  rcases hcases with h | h | h | h | h | h | h | h | h | h | h | h <;> subst h <;> omega

private theorem doy_to_mp_day_valid {doy yoe : ℤ}
    (hd0 : 0 ≤ doy) (hd1 : doy < marchYearLen yoe) :
    let mp := (5 * doy + 2) / 153
    let day := doy - (153 * mp + 2) / 5 + 1
    0 ≤ mp ∧ mp ≤ 11 ∧
      1 ≤ day ∧
      day ≤ (if mp = 11
             then (if ((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399 then 29 else 28)
             else (153 * (mp + 1) + 2) / 5 - (153 * mp + 2) / 5) := by
  dsimp only
  unfold marchYearLen at hd1
  have hmp : (5 * doy + 2) / 153 = 0 ∨ (5 * doy + 2) / 153 = 1 ∨ (5 * doy + 2) / 153 = 2 ∨
      (5 * doy + 2) / 153 = 3 ∨ (5 * doy + 2) / 153 = 4 ∨ (5 * doy + 2) / 153 = 5 ∨
      (5 * doy + 2) / 153 = 6 ∨ (5 * doy + 2) / 153 = 7 ∨ (5 * doy + 2) / 153 = 8 ∨
      (5 * doy + 2) / 153 = 9 ∨ (5 * doy + 2) / 153 = 10 ∨ (5 * doy + 2) / 153 = 11 := by
    omega
  rcases hmp with h | h | h | h | h | h | h | h | h | h | h | h <;> omega

private theorem marchLeap_iff_isLeapYear (era : ℤ) {yoe : ℤ} (hy0 : 0 ≤ yoe) (hy1 : yoe < 400) :
    (((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399) ↔
      isLeapYear (era * 400 + yoe + 1) = true := by
  unfold isLeapYear
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  omega

/-! ## Exact Gregorian Bijection (All `z : ℤ` and All Valid Civil Dates) -/

/-- Exact left inverse: `daysFromCivil (civilFromDays z) = z` for ALL `z : ℤ` (incl. negative pre-1970).
Note: proved over unbounded `ℤ`; `sample_calendar_timeline` and `CalendarProfileNode.__init__`
validate `start_year_range` in arbitrary-precision Python ints against `[1677, 2262]`, while
direct `days_from_civil`/`civil_from_days` callers use unchecked `int64` tensors (exact without
wrap for `|year| ≤ 1e15` and `|days| ≤ 2^62`). -/
theorem daysFromCivil_civilFromDays (daysSinceEpoch : ℤ) :
    let (y, m, d) := civilFromDays daysSinceEpoch
    daysFromCivil y m d = daysSinceEpoch := by
  unfold civilFromDays daysFromCivil
  set z := daysSinceEpoch + 719_468
  set era := z / 146_097
  set doe := z - era * 146_097
  have hdoe0 : 0 ≤ doe := by omega
  have hdoe1 : doe < 146_097 := by omega
  have hyoe_props := doeToYoe_bounds_and_doy hdoe0 hdoe1
  change 0 ≤ doeToYoe doe ∧ doeToYoe doe < 400 ∧
    yearStart (doeToYoe doe) ≤ doe ∧ doe - yearStart (doeToYoe doe) < marchYearLen (doeToYoe doe)
    at hyoe_props
  set yoe := doeToYoe doe
  set doy := doe - yearStart yoe
  have hdoy0 : 0 ≤ doy := by omega
  have hdoy1 : doy < marchYearLen yoe := by omega
  have hmp_props := doy_to_mp_day_valid hdoy0 hdoy1
  set mp := (5 * doy + 2) / 153
  set day := doy - (153 * mp + 2) / 5 + 1
  have hmp0 : 0 ≤ mp := hmp_props.1
  have hmp1 : mp ≤ 11 := hmp_props.2.1
  change (let y := (yoe + era * 400) + if (mp + if mp < 10 then 3 else -9) ≤ 2 then 1 else 0;
    let m := mp + if mp < 10 then 3 else -9;
    let yAdj := y - if m ≤ 2 then 1 else 0;
    let era' := yAdj / 400;
    let yoe' := yAdj - era' * 400;
    let mAdj := m + if 2 < m then -3 else 9;
    let doy' := (153 * mAdj + 2) / 5 + day - 1;
    let doe' := yoe' * 365 + yoe' / 4 - yoe' / 100 + doy';
    era' * 146_097 + doe' - 719_468) = daysSinceEpoch
  have hy_sub :
      ((yoe + era * 400) + if (mp + if mp < 10 then 3 else -9) ≤ 2 then 1 else 0) -
        (if (mp + if mp < 10 then 3 else -9) ≤ 2 then 1 else 0) = yoe + era * 400 := by
    omega
  have hm_inv :
      (mp + if mp < 10 then 3 else -9) + (if 2 < mp + if mp < 10 then 3 else -9 then -3 else 9) = mp := by
    omega
  have hera_inv : (yoe + era * 400) / 400 = era := by omega
  have hyoe_inv : (yoe + era * 400) - era * 400 = yoe := by omega
  have hdoy_inv : (153 * mp + 2) / 5 + day - 1 = doy := by omega
  have hys : yearStart yoe = yoe * 365 + yoe / 4 - yoe / 100 := by unfold yearStart; ring
  have hdoy_def : doy = doe - (yoe * 365 + yoe / 4 - yoe / 100) := by omega
  dsimp only
  rw [hy_sub, hm_inv, hera_inv, hyoe_inv, hdoy_inv]
  omega

/-- Exact right inverse: `civilFromDays (daysFromCivil y m d) = (y, m, d)` for ALL valid Gregorian dates. -/
theorem civilFromDays_daysFromCivil {y m d : ℤ} (hvalid : isValidCivilDate y m d) :
    civilFromDays (daysFromCivil y m d) = (y, m, d) := by
  rcases hvalid with ⟨hm1, hm12, hd1, hd_dim⟩
  unfold daysFromCivil civilFromDays
  set yAdj := y - if m ≤ 2 then 1 else 0
  set era := yAdj / 400
  set yoe := yAdj - era * 400
  set mAdj := m + if 2 < m then -3 else 9
  set doyOffset := d - 1
  set doy := (153 * mAdj + 2) / 5 + doyOffset
  set doe := yoe * 365 + yoe / 4 - yoe / 100 + doy
  have hyoe0 : 0 ≤ yoe := by omega
  have hyoe1 : yoe < 400 := by omega
  have hmAdj0 : 0 ≤ mAdj := by omega
  have hmAdj1 : mAdj ≤ 11 := by omega
  have hd_march :
      doyOffset <
        if mAdj = 11 then (if ((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399 then 29 else 28)
        else (153 * (mAdj + 1) + 2) / 5 - (153 * mAdj + 2) / 5 := by
    have hm_cases :
        m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨
        m = 7 ∨ m = 8 ∨ m = 9 ∨ m = 10 ∨ m = 11 ∨ m = 12 := by omega
    rcases hm_cases with h | h | h | h | h | h | h | h | h | h | h | h <;> subst h
    · change d ≤ 31 at hd_dim; omega
    · change d ≤ (if isLeapYear y then 29 else 28) at hd_dim
      have hleap_iff := marchLeap_iff_isLeapYear era hyoe0 hyoe1
      have hy_eq : era * 400 + yoe + 1 = y := by omega
      rw [hy_eq] at hleap_iff
      by_cases hl : isLeapYear y = true
      · simp only [hl, ↓reduceIte] at hd_dim
        have hml : ((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399 := hleap_iff.mpr hl
        have hmAdj_eq : mAdj = 11 := by omega
        simp only [hmAdj_eq, ↓reduceIte, hml]
        omega
      · have hlf : isLeapYear y = false := Bool.eq_false_iff.mpr hl
        simp only [hlf, Bool.false_eq_true, ↓reduceIte] at hd_dim
        have hml : ¬(((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399) :=
          fun hc => hl (hleap_iff.mp hc)
        have hmAdj_eq : mAdj = 11 := by omega
        simp only [hmAdj_eq, ↓reduceIte, hml]
        omega
    · change d ≤ 31 at hd_dim; omega
    · change d ≤ 30 at hd_dim; omega
    · change d ≤ 31 at hd_dim; omega
    · change d ≤ 30 at hd_dim; omega
    · change d ≤ 31 at hd_dim; omega
    · change d ≤ 31 at hd_dim; omega
    · change d ≤ 30 at hd_dim; omega
    · change d ≤ 31 at hd_dim; omega
    · change d ≤ 30 at hd_dim; omega
    · change d ≤ 31 at hd_dim; omega
  have hmp_rt := mpFromDoy_roundtrip hmAdj0 hmAdj1 (by omega) hd_march
  have hdoy0 : 0 ≤ doy := by omega
  have hdoy1 : doy < marchYearLen yoe := by
    unfold marchYearLen
    have hm_cases :
        mAdj = 0 ∨ mAdj = 1 ∨ mAdj = 2 ∨ mAdj = 3 ∨ mAdj = 4 ∨ mAdj = 5 ∨
        mAdj = 6 ∨ mAdj = 7 ∨ mAdj = 8 ∨ mAdj = 9 ∨ mAdj = 10 ∨ mAdj = 11 := by omega
    rcases hm_cases with h | h | h | h | h | h | h | h | h | h | h | h
    · simp only [h, show (0 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (1 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (2 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (3 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (4 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (5 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (6 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (7 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (8 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (9 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, show (10 : ℤ) ≠ 11 by omega, ↓reduceIte] at hd_march; omega
    · simp only [h, ↓reduceIte] at hd_march
      split_ifs at hd_march ⊢ <;> omega
  have hdoe0 : 0 ≤ doe := by
    have : doe = yearStart yoe + doy := by unfold yearStart; ring
    have : 0 ≤ yearStart yoe := by unfold yearStart; omega
    omega
  have hdoe1 : doe < 146_097 := by
    unfold marchYearLen at hdoy1
    omega
  have hera_rt : (era * 146_097 + doe) / 146_097 = era := by omega
  have hdoe_rt : (era * 146_097 + doe) - era * 146_097 = doe := by ring
  have hyoe_rt : doeToYoe doe = yoe := by
    have hdoe_eq : doe = yearStart yoe + doy := by unfold yearStart; ring
    rw [hdoe_eq]
    exact doeToYoe_yearStart_add hyoe0 hyoe1 hdoy0 hdoy1
  have hdoy_eq_sub : doe - (365 * yoe + yoe / 4 - yoe / 100) = doy := by ring
  have hmp_eq : (5 * doy + 2) / 153 = mAdj := hmp_rt.1
  have hday_eq : doy - (153 * mAdj + 2) / 5 + 1 = d := by omega
  have hmonth_eq : mAdj + (if mAdj < 10 then 3 else -9) = m := by omega
  have hyear_eq : (yoe + era * 400) + (if m ≤ 2 then 1 else 0) = y := by omega
  have hdoy_raw : (153 * mAdj + 2) / 5 + d - 1 = doy := by omega
  have hdoe_raw : yoe * 365 + yoe / 4 - yoe / 100 + doy = doe := rfl
  have hz_full : era * 146_097 + doe - 719_468 + 719_468 = era * 146_097 + doe := by ring
  dsimp only
  simp only [show yAdj / 400 = era from rfl,
    show yAdj - era * 400 = yoe from rfl,
    hdoy_raw, hdoe_raw, hz_full, hera_rt, hdoe_rt]
  change (let yoe' := doeToYoe doe;
    let doy' := doe - (365 * yoe' + yoe' / 4 - yoe' / 100);
    let mp' := (5 * doy' + 2) / 153;
    let day' := doy' - (153 * mp' + 2) / 5 + 1;
    let month' := mp' + if mp' < 10 then 3 else -9;
    (yoe' + era * 400 + if month' ≤ 2 then 1 else 0, month', day')) = (y, m, d)
  simp only [hyoe_rt, hdoy_eq_sub, hmp_eq, hday_eq, hmonth_eq, hyear_eq]

/-- `civilFromDays` always produces a valid Gregorian civil date for every `z : ℤ`. -/
theorem civilFromDays_isValid (daysSinceEpoch : ℤ) :
    let (y, m, d) := civilFromDays daysSinceEpoch
    isValidCivilDate y m d := by
  unfold civilFromDays isValidCivilDate
  set z := daysSinceEpoch + 719_468
  set era := z / 146_097
  set doe := z - era * 146_097
  have hdoe_props := doeToYoe_bounds_and_doy (doe := doe) (by omega) (by omega)
  change 0 ≤ doeToYoe doe ∧ doeToYoe doe < 400 ∧
    yearStart (doeToYoe doe) ≤ doe ∧ doe - yearStart (doeToYoe doe) < marchYearLen (doeToYoe doe)
    at hdoe_props
  set yoe := doeToYoe doe
  set doy := doe - yearStart yoe
  have hmp_props := doy_to_mp_day_valid (doy := doy) (yoe := yoe) (by omega) (by omega)
  set mp := (5 * doy + 2) / 153
  set day := doy - (153 * mp + 2) / 5 + 1
  set month := mp + if mp < 10 then 3 else -9
  set year := yoe + era * 400 + if month ≤ 2 then 1 else 0
  have hmp0 : 0 ≤ mp := hmp_props.1
  have hmp1 : mp ≤ 11 := hmp_props.2.1
  have hday1 : 1 ≤ day := hmp_props.2.2.1
  have hday_ub := hmp_props.2.2.2
  have hm1 : 1 ≤ month := by omega
  have hm12 : month ≤ 12 := by omega
  refine ⟨hm1, hm12, hday1, ?_⟩
  change day ≤ daysInMonth year month
  have hmp_cases :
      mp = 0 ∨ mp = 1 ∨ mp = 2 ∨ mp = 3 ∨ mp = 4 ∨ mp = 5 ∨
      mp = 6 ∨ mp = 7 ∨ mp = 8 ∨ mp = 9 ∨ mp = 10 ∨ mp = 11 := by omega
  rcases hmp_cases with h | h | h | h | h | h | h | h | h | h | h | h
  · have hmo : month = 3 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 4 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 30; omega
  · have hmo : month = 5 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 6 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 30; omega
  · have hmo : month = 7 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 8 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 9 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 30; omega
  · have hmo : month = 10 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 11 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 30; omega
  · have hmo : month = 12 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 1 := by omega
    rw [hmo]; simp only [h] at hday_ub; change day ≤ 31; omega
  · have hmo : month = 2 := by omega
    rw [hmo]; simp only [daysInMonth]
    have hleap_iff := marchLeap_iff_isLeapYear era hdoe_props.1 hdoe_props.2.1
    have hy_eq : era * 400 + yoe + 1 = year := by omega
    rw [hy_eq] at hleap_iff
    simp only [h, ↓reduceIte] at hday_ub
    by_cases hl : isLeapYear year = true
    · simp only [hl, ↓reduceIte]
      have hml := hleap_iff.mpr hl
      simp only [hml, ↓reduceIte] at hday_ub
      change doy - (153 * mp + 2) / 5 + 1 ≤ 29
      rw [h]; exact hday_ub
    · have hlf : isLeapYear year = false := Bool.eq_false_iff.mpr hl
      simp only [hlf, Bool.false_eq_true, ↓reduceIte]
      have hml : ¬(((yoe + 1) % 4 = 0 ∧ (yoe + 1) % 100 ≠ 0) ∨ yoe = 399) :=
        fun hc => hl (hleap_iff.mp hc)
      simp only [hml, ↓reduceIte] at hday_ub
      change doy - (153 * mp + 2) / 5 + 1 ≤ 28
      rw [h]; exact hday_ub

/-! ## Holiday Invariants (All `y : ℤ`, Zero `native_decide`) -/

/-- US Thanksgiving is always a Thursday (`dow = 3`) in November on day `22..28`. -/
theorem usThanksgivingDays_spec (y : ℤ) :
    dayOfWeekMonday0 (usThanksgivingDays y) = 3 ∧
      (civilFromDays (usThanksgivingDays y)).1 = y ∧
      (civilFromDays (usThanksgivingDays y)).2.1 = 11 ∧
      22 ≤ (civilFromDays (usThanksgivingDays y)).2.2 ∧
      (civilFromDays (usThanksgivingDays y)).2.2 ≤ 28 := by
  unfold usThanksgivingDays
  set nov1 := daysFromCivil y 11 1
  set nov1Dow := dayOfWeekMonday0 nov1
  set off := (3 - nov1Dow) % 7
  have hdow : dayOfWeekMonday0 (nov1 + off + 21) = 3 := by
    have h1 : nov1Dow = (nov1 + 3) % 7 := rfl
    have h2 : off = (3 - nov1Dow) % 7 := rfl
    unfold dayOfWeekMonday0
    omega
  have hoff_range : 0 ≤ off ∧ off ≤ 6 := by omega
  have hday_eq : nov1 + off + 21 = daysFromCivil y 11 (22 + off) := by
    unfold nov1 daysFromCivil
    simp only [show ¬(11 ≤ (2 : ℤ)) by omega, ↓reduceIte, show (2 : ℤ) < 11 by omega]
    ring
  have hvalid : isValidCivilDate y 11 (22 + off) := by
    refine ⟨by omega, by omega, by omega, ?_⟩
    change 22 + off ≤ 30
    omega
  have hcivil : civilFromDays (nov1 + off + 21) = (y, 11, 22 + off) := by
    rw [hday_eq]
    exact civilFromDays_daysFromCivil hvalid
  rw [hcivil]
  refine ⟨hdow, rfl, rfl, ?_, ?_⟩ <;> dsimp only <;> omega

private theorem easter_computus_bounds (y : ℤ) :
    let a := y % 19
    let b := y / 100
    let c := y % 100
    let d := b / 4
    let e := b % 4
    let f := (b + 8) / 25
    let g := (b - f + 1) / 3
    let h := (19 * a + b - d - g + 15) % 30
    let i := c / 4
    let k := c % 4
    let l := (32 + 2 * e + 2 * i - h - k) % 7
    let m := (a + 11 * h + 22 * l) / 451
    let p := h + l - 7 * m + 114
    114 ≤ p ∧ p ≤ 148 := by
  dsimp only
  omega

/-- Anonymous Gregorian Easter Sunday is always a Sunday (`dow = 6`) in year `y`
within `[Mar 22, Apr 25]` for ALL `y : ℤ`. -/
theorem easterSundayDays_spec (y : ℤ) :
    dayOfWeekMonday0 (easterSundayDays y) = 6 ∧
      (civilFromDays (easterSundayDays y)).1 = y ∧
      (((civilFromDays (easterSundayDays y)).2.1 = 3 ∧
          22 ≤ (civilFromDays (easterSundayDays y)).2.2 ∧
          (civilFromDays (easterSundayDays y)).2.2 ≤ 31) ∨
       ((civilFromDays (easterSundayDays y)).2.1 = 4 ∧
          1 ≤ (civilFromDays (easterSundayDays y)).2.2 ∧
          (civilFromDays (easterSundayDays y)).2.2 ≤ 25)) := by
  have hp := easter_computus_bounds y
  unfold easterSundayDays
  set a := y % 19
  set b := y / 100
  set c := y % 100
  set d := b / 4
  set e := b % 4
  set f := (b + 8) / 25
  set g := (b - f + 1) / 3
  set h := (19 * a + b - d - g + 15) % 30
  set i := c / 4
  set k := c % 4
  set l := (32 + 2 * e + 2 * i - h - k) % 7
  set m := (a + 11 * h + 22 * l) / 451
  set p := h + l - 7 * m + 114
  set month := p / 31
  set day := p % 31 + 1
  have hp_lo : 114 ≤ p := hp.1
  have hp_hi : p ≤ 148 := hp.2
  have hdate : (month = 3 ∧ 22 ≤ day ∧ day ≤ 31) ∨ (month = 4 ∧ 1 ≤ day ∧ day ≤ 25) := by
    omega
  have hvalid : isValidCivilDate y month day := by
    rcases hdate with ⟨hm, hd1, hd2⟩ | ⟨hm, hd1, hd2⟩
    · exact ⟨by omega, by omega, by omega, by rw [hm]; change day ≤ 31; omega⟩
    · exact ⟨by omega, by omega, by omega, by rw [hm]; change day ≤ 30; omega⟩
  have hcivil : civilFromDays (daysFromCivil y month day) = (y, month, day) :=
    civilFromDays_daysFromCivil hvalid
  have hdow : dayOfWeekMonday0 (daysFromCivil y month day) = 6 := by
    unfold dayOfWeekMonday0 daysFromCivil
    have hm_gt2 : 2 < month := by omega
    have hm_not_le2 : ¬(month ≤ 2) := by omega
    simp only [hm_not_le2, ↓reduceIte, hm_gt2, sub_zero]
    have hb_eq : y / 100 = b := rfl
    have hc_eq : y % 100 = c := rfl
    have hd_eq : b / 4 = d := rfl
    have he_eq : b % 4 = e := rfl
    have hi_eq : c / 4 = i := rfl
    have hk_eq : c % 4 = k := rfl
    have hl_eq : l = (32 + 2 * e + 2 * i - h - k) % 7 := rfl
    have hp_eq : p = h + l - 7 * m + 114 := rfl
    have hmonth_eq : month = p / 31 := rfl
    have hday_eq : day = p % 31 + 1 := rfl
    have hy_decomp : y = 100 * b + c := by omega
    have hy_div400 : y / 400 = d := by omega
    have hyoe_eq : y - (y / 400) * 400 = 100 * e + c := by omega
    have hyoe_div4 : (y - (y / 400) * 400) / 4 = 25 * e + i := by omega
    have hyoe_div100 : (y - (y / 400) * 400) / 100 = e := by omega
    have hy_div_cases : month = 3 ∨ month = 4 := by omega
    rcases hy_div_cases with hm | hm <;>
      (rw [hm]; omega)
  rw [hcivil]
  exact ⟨hdow, rfl, hdate⟩

/-- Good Friday (`easterSundayDays y - 2`) is always a Friday (`dow = 4`) in year `y`
within `[Mar 20, Apr 23]` for ALL `y : ℤ`. -/
theorem goodFridayDays_spec (y : ℤ) :
    dayOfWeekMonday0 (easterSundayDays y - 2) = 4 ∧
      (civilFromDays (easterSundayDays y - 2)).1 = y ∧
      (((civilFromDays (easterSundayDays y - 2)).2.1 = 3 ∧
          20 ≤ (civilFromDays (easterSundayDays y - 2)).2.2 ∧
          (civilFromDays (easterSundayDays y - 2)).2.2 ≤ 31) ∨
       ((civilFromDays (easterSundayDays y - 2)).2.1 = 4 ∧
          1 ≤ (civilFromDays (easterSundayDays y - 2)).2.2 ∧
          (civilFromDays (easterSundayDays y - 2)).2.2 ≤ 23)) := by
  have he := easterSundayDays_spec y
  have hdow : dayOfWeekMonday0 (easterSundayDays y - 2) = 4 := by
    have := he.1
    unfold dayOfWeekMonday0 at *
    omega
  set ez := easterSundayDays y
  have he_eq : ez = daysFromCivil (civilFromDays ez).1 (civilFromDays ez).2.1 (civilFromDays ez).2.2 :=
    (daysFromCivil_civilFromDays ez).symm
  rcases he.2.2 with ⟨hm, hd1, hd2⟩ | ⟨hm, hd1, hd2⟩
  · have hgf_eq : ez - 2 = daysFromCivil y 3 ((civilFromDays ez).2.2 - 2) := by
      have h1 := he_eq
      rw [he.2.1, hm] at h1
      conv_lhs => rw [h1]
      unfold daysFromCivil
      simp only [show ¬(3 ≤ (2 : ℤ)) by omega, ↓reduceIte, show (2 : ℤ) < 3 by omega]
      ring
    have hvalid : isValidCivilDate y 3 ((civilFromDays ez).2.2 - 2) :=
      ⟨by omega, by omega, by omega, by change _ ≤ 31; omega⟩
    have hcivil : civilFromDays (ez - 2) = (y, 3, (civilFromDays ez).2.2 - 2) := by
      rw [hgf_eq]; exact civilFromDays_daysFromCivil hvalid
    rw [hcivil]
    exact ⟨hdow, rfl, Or.inl ⟨rfl, by dsimp only; omega, by dsimp only; omega⟩⟩
  · by_cases hd3 : 3 ≤ (civilFromDays ez).2.2
    · have hgf_eq : ez - 2 = daysFromCivil y 4 ((civilFromDays ez).2.2 - 2) := by
        have h1 := he_eq
        rw [he.2.1, hm] at h1
        conv_lhs => rw [h1]
        unfold daysFromCivil
        simp only [show ¬(4 ≤ (2 : ℤ)) by omega, ↓reduceIte, show (2 : ℤ) < 4 by omega]
        ring
      have hvalid : isValidCivilDate y 4 ((civilFromDays ez).2.2 - 2) :=
        ⟨by omega, by omega, by omega, by change _ ≤ 30; omega⟩
      have hcivil : civilFromDays (ez - 2) = (y, 4, (civilFromDays ez).2.2 - 2) := by
        rw [hgf_eq]; exact civilFromDays_daysFromCivil hvalid
      rw [hcivil]
      exact ⟨hdow, rfl, Or.inr ⟨rfl, by dsimp only; omega, by dsimp only; omega⟩⟩
    · have hgf_eq : ez - 2 = daysFromCivil y 3 ((civilFromDays ez).2.2 + 29) := by
        have h1 := he_eq
        rw [he.2.1, hm] at h1
        conv_lhs => rw [h1]
        unfold daysFromCivil
        simp only [show ¬(4 ≤ (2 : ℤ)) by omega, show ¬(3 ≤ (2 : ℤ)) by omega,
          ↓reduceIte, show (2 : ℤ) < 4 by omega, show (2 : ℤ) < 3 by omega]
        omega
      have hvalid : isValidCivilDate y 3 ((civilFromDays ez).2.2 + 29) :=
        ⟨by omega, by omega, by omega, by change _ ≤ 31; omega⟩
      have hcivil : civilFromDays (ez - 2) = (y, 3, (civilFromDays ez).2.2 + 29) := by
        rw [hgf_eq]; exact civilFromDays_daysFromCivil hvalid
      rw [hcivil]
      exact ⟨hdow, rfl, Or.inl ⟨rfl, by dsimp only; omega, by dsimp only; omega⟩⟩

/-- The six **candidate** holidays checked in `_business_days_in_range` for year `y`
(Python subtracts only those falling on weekdays within `[start_day, end_day]`, so Easter Sunday
is always excluded by `dow < 5`; `_business_days_in_range` itself is not formalized here). -/
def yearHolidays (y : ℤ) : List ℤ :=
  [ daysFromCivil y 1 1,
    easterSundayDays y - 2,
    easterSundayDays y,
    daysFromCivil y 7 4,
    usThanksgivingDays y,
    daysFromCivil y 12 25 ]

/-- Pairwise disjointness of all 6 holidays in `_business_days_in_range` for every year `y : ℤ`
(proving zero double-subtraction). -/
theorem yearHolidays_nodup (y : ℤ) : (yearHolidays y).Nodup := by
  have hjan : (civilFromDays (daysFromCivil y 1 1)).2.1 = 1 := by
    rw [civilFromDays_daysFromCivil ⟨by omega, by omega, by omega, by change (1 : ℤ) ≤ 31; omega⟩]
  have hgf := (goodFridayDays_spec y).2.2
  have he := (easterSundayDays_spec y).2.2
  have hjul : (civilFromDays (daysFromCivil y 7 4)).2.1 = 7 := by
    rw [civilFromDays_daysFromCivil ⟨by omega, by omega, by omega, by change (4 : ℤ) ≤ 31; omega⟩]
  have hthx : (civilFromDays (usThanksgivingDays y)).2.1 = 11 :=
    (usThanksgivingDays_spec y).2.2.1
  have hdec : (civilFromDays (daysFromCivil y 12 25)).2.1 = 12 := by
    rw [civilFromDays_daysFromCivil ⟨by omega, by omega, by omega, by change (25 : ℤ) ≤ 31; omega⟩]
  have hgf_m : (civilFromDays (easterSundayDays y - 2)).2.1 = 3 ∨
      (civilFromDays (easterSundayDays y - 2)).2.1 = 4 := by omega
  have he_m : (civilFromDays (easterSundayDays y)).2.1 = 3 ∨
      (civilFromDays (easterSundayDays y)).2.1 = 4 := by omega
  have ne_of_month {a b : ℤ}
      (hm : (civilFromDays a).2.1 ≠ (civilFromDays b).2.1) : a ≠ b :=
    fun hab => hm (by rw [hab])
  unfold yearHolidays
  have hne_gf_e : easterSundayDays y - 2 ≠ easterSundayDays y := by omega
  have hdisj :
      [daysFromCivil y 1 1, easterSundayDays y - 2, easterSundayDays y,
        daysFromCivil y 7 4, usThanksgivingDays y, daysFromCivil y 12 25].Pairwise (· ≠ ·) := by
    refine List.Pairwise.cons ?_ (List.Pairwise.cons ?_ (List.Pairwise.cons ?_
      (List.Pairwise.cons ?_ (List.Pairwise.cons ?_ (List.Pairwise.cons ?_ List.Pairwise.nil)))))
    · intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl <;> exact ne_of_month (by omega)
    · intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl
      · exact hne_gf_e
      · exact ne_of_month (by omega)
      · exact ne_of_month (by omega)
      · exact ne_of_month (by omega)
    · intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl | rfl <;> exact ne_of_month (by omega)
    · intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> exact ne_of_month (by omega)
    · intro x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rw [hx]; exact ne_of_month (by omega)
    · intro x hx; simp at hx
  exact hdisj

/-! ## `int64` Nanosecond Overflow Safety -/

/-- For `|days| ≤ 106_750` and `0 ≤ sec < 86_400`, `(days * 86_400 + sec) * 10^9` fits strictly
inside signed 64-bit two's complement `[-2^63, 2^63)`. -/
theorem daysSecondsToNs_int64_safe {days sec : ℤ}
    (hdays : |days| ≤ 106_750) (hsec0 : 0 ≤ sec) (hsec1 : sec < 86_400) :
    -(2 ^ 63 : ℤ) ≤ daysSecondsToNs days sec ∧ daysSecondsToNs days sec < (2 ^ 63 : ℤ) := by
  have hd_lo : -106_750 ≤ days := by
    have := abs_le.mp hdays; exact this.1
  have hd_hi : days ≤ 106_750 := by
    have := abs_le.mp hdays; exact this.2
  unfold daysSecondsToNs
  omega

/-- Each individual intermediate product in `days * _NS_PER_DAY + sec * _NS_PER_SECOND`
also stays strictly inside signed 64-bit two's complement `[-2^63, 2^63)`. -/
theorem daysSecondsToNs_parts_int64_safe {days sec : ℤ}
    (hdays : |days| ≤ 106_750) (hsec0 : 0 ≤ sec) (hsec1 : sec < 86_400) :
    (-(2 ^ 63 : ℤ) ≤ days * 86_400_000_000_000 ∧ days * 86_400_000_000_000 < (2 ^ 63 : ℤ)) ∧
    (-(2 ^ 63 : ℤ) ≤ sec * 1_000_000_000 ∧ sec * 1_000_000_000 < (2 ^ 63 : ℤ)) := by
  have hd_lo : -106_750 ≤ days := (abs_le.mp hdays).1
  have hd_hi : days ≤ 106_750 := (abs_le.mp hdays).2
  constructor <;> constructor <;> omega

/-! ## Business-Day Counting (`_business_days_in_range`), ISO-8601 Week (`_iso_week_of_year0`) & `ME`/`QE` Stepping -/

/-- Closed-form weekday count matching the weekday loop in
`aiono/processes/calendar.py::_business_days_in_range`. -/
def weekdaysInRangeFormula (startDay endDay : ℤ) : ℤ :=
  let totalD := endDay - startDay + 1
  let fullWeeks := totalD / 7
  let rem := totalD % 7
  let startDow := dayOfWeekMonday0 startDay
  fullWeeks * 5 +
    ∑ off ∈ Finset.range 6,
      (if (off : ℤ) < rem ∧ (startDow + (off : ℤ)) % 7 < 5 then (1 : ℤ) else 0)

/-- Exact business-day formula matching `aiono/processes/calendar.py::_business_days_in_range`. -/
def businessDaysInRange (y startDay endDay : ℤ) : ℤ :=
  weekdaysInRangeFormula startDay endDay -
    ((yearHolidays y).filter (fun h =>
      decide (startDay ≤ h ∧ h ≤ endDay ∧ dayOfWeekMonday0 h < 5))).length

private theorem weekdays_card_block7 (s : ℤ) :
    ((Finset.Icc s (s + 6)).filter (fun d => dayOfWeekMonday0 d < 5)).card = 5 := by
  have hIcc : Finset.Icc s (s + 6) =
      ({s, s + 1, s + 2, s + 3, s + 4, s + 5, s + 6} : Finset ℤ) := by
    ext x
    simp only [Finset.mem_Icc, Finset.mem_insert, Finset.mem_singleton]
    omega
  rw [hIcc]
  have hd : dayOfWeekMonday0 s = 0 ∨ dayOfWeekMonday0 s = 1 ∨ dayOfWeekMonday0 s = 2 ∨
      dayOfWeekMonday0 s = 3 ∨ dayOfWeekMonday0 s = 4 ∨ dayOfWeekMonday0 s = 5 ∨
      dayOfWeekMonday0 s = 6 := by
    unfold dayOfWeekMonday0; omega
  have hstep : ∀ k : ℤ, dayOfWeekMonday0 (s + k) = (dayOfWeekMonday0 s + k) % 7 := by
    intro k; unfold dayOfWeekMonday0; omega
  rcases hd with h | h | h | h | h | h | h <;>
    (simp only [Finset.filter_insert, Finset.filter_singleton, hstep, h];
     norm_num [Finset.card_insert_of_notMem,
       show ¬(s = s + 1) by omega, show ¬(s = s + 2) by omega,
       show ¬(s = s + 3) by omega, show ¬(s = s + 4) by omega,
       show ¬(s = s + 5) by omega, show ¬(s = s + 6) by omega,
       show ¬(s + 1 = s + 2) by omega, show ¬(s + 1 = s + 3) by omega,
       show ¬(s + 1 = s + 4) by omega, show ¬(s + 1 = s + 5) by omega,
       show ¬(s + 1 = s + 6) by omega, show ¬(s + 2 = s + 3) by omega,
       show ¬(s + 2 = s + 4) by omega, show ¬(s + 2 = s + 5) by omega,
       show ¬(s + 2 = s + 6) by omega, show ¬(s + 3 = s + 4) by omega,
       show ¬(s + 3 = s + 5) by omega, show ¬(s + 3 = s + 6) by omega,
       show ¬(s + 4 = s + 5) by omega, show ¬(s + 4 = s + 6) by omega,
       show ¬(s + 5 = s + 6) by omega])

private theorem weekdays_card_full_weeks (s : ℤ) (q : ℕ) :
    ((Finset.Icc s (s + 7 * (q : ℤ) - 1)).filter (fun d => dayOfWeekMonday0 d < 5)).card =
      5 * q := by
  induction q with
  | zero =>
    have hempty : Finset.Icc s (s + 7 * ((0 : ℕ) : ℤ) - 1) = ∅ := by
      ext x; simp only [Finset.mem_Icc, Finset.notMem_empty, iff_false]; omega
    rw [hempty]; simp
  | succ q ih =>
    have hunion : Finset.Icc s (s + 7 * ((q + 1 : ℕ) : ℤ) - 1) =
        Finset.Icc s (s + 7 * (q : ℤ) - 1) ∪ Finset.Icc (s + 7 * (q : ℤ)) (s + 7 * (q : ℤ) + 6) := by
      ext x; simp only [Finset.mem_Icc, Finset.mem_union]; push_cast; omega
    have hdisj : Disjoint (Finset.Icc s (s + 7 * (q : ℤ) - 1))
        (Finset.Icc (s + 7 * (q : ℤ)) (s + 7 * (q : ℤ) + 6)) := by
      rw [Finset.disjoint_left]; intro x h1 h2
      simp only [Finset.mem_Icc] at h1 h2; omega
    rw [hunion, Finset.filter_union, Finset.card_union_of_disjoint
        (Finset.disjoint_filter_filter hdisj), ih, weekdays_card_block7]
    omega

/-- Exact weekday-counting theorem certifying the loop in `_business_days_in_range` for all
`startDay ≤ endDay`. -/
theorem weekdaysInRangeFormula_eq_card {startDay endDay : ℤ} (hle : startDay ≤ endDay) :
    weekdaysInRangeFormula startDay endDay =
      (((Finset.Icc startDay endDay).filter (fun d => dayOfWeekMonday0 d < 5)).card : ℤ) := by
  set totalD := endDay - startDay + 1
  set q := (totalD / 7).toNat
  set rem := totalD % 7
  have hq_nn : 0 ≤ totalD / 7 := by omega
  have hq_cast : (q : ℤ) = totalD / 7 := Int.toNat_of_nonneg hq_nn
  have hrem_range : 0 ≤ rem ∧ rem ≤ 6 := by omega
  have htotal_eq : totalD = 7 * (q : ℤ) + rem := by omega
  set tailStart := startDay + 7 * (q : ℤ)
  have hunion : Finset.Icc startDay endDay =
      Finset.Icc startDay (tailStart - 1) ∪ Finset.Icc tailStart (tailStart + rem - 1) := by
    ext x; simp only [Finset.mem_Icc, Finset.mem_union, tailStart]; omega
  have hdisj : Disjoint (Finset.Icc startDay (tailStart - 1))
      (Finset.Icc tailStart (tailStart + rem - 1)) := by
    rw [Finset.disjoint_left]; intro x h1 h2
    simp only [Finset.mem_Icc] at h1 h2; omega
  have hcard_tail :
      (((Finset.Icc tailStart (tailStart + rem - 1)).filter
          (fun d => dayOfWeekMonday0 d < 5)).card : ℤ) =
        ∑ off ∈ Finset.range 6,
          (if (off : ℤ) < rem ∧ (dayOfWeekMonday0 startDay + (off : ℤ)) % 7 < 5 then (1 : ℤ) else 0) := by
    have hbij :
        ((Finset.Icc tailStart (tailStart + rem - 1)).filter
            (fun d => dayOfWeekMonday0 d < 5)).card =
          ((Finset.range 6).filter
            (fun off : ℕ => (off : ℤ) < rem ∧ (dayOfWeekMonday0 startDay + (off : ℤ)) % 7 < 5)).card := by
      refine Finset.card_bij (fun d _ => (d - tailStart).toNat) ?_ ?_ ?_
      · intro d hd
        simp only [Finset.mem_filter, Finset.mem_Icc] at hd
        simp only [Finset.mem_filter, Finset.mem_range]
        have hd_off : ((d - tailStart).toNat : ℤ) = d - tailStart := Int.toNat_of_nonneg (by omega)
        have hdow : (dayOfWeekMonday0 startDay + (d - tailStart)) % 7 = dayOfWeekMonday0 d := by
          unfold dayOfWeekMonday0 tailStart; omega
        refine ⟨by omega, by omega, by rw [hd_off, hdow]; exact hd.2⟩
      · intro d₁ hd₁ d₂ hd₂ heq
        simp only [Finset.mem_filter, Finset.mem_Icc] at hd₁ hd₂
        have h1 : ((d₁ - tailStart).toNat : ℤ) = d₁ - tailStart := Int.toNat_of_nonneg (by omega)
        have h2 : ((d₂ - tailStart).toNat : ℤ) = d₂ - tailStart := Int.toNat_of_nonneg (by omega)
        have : ((d₁ - tailStart).toNat : ℤ) = ((d₂ - tailStart).toNat : ℤ) := by exact_mod_cast heq
        omega
      · intro off hoff
        simp only [Finset.mem_filter, Finset.mem_range] at hoff
        refine ⟨tailStart + (off : ℤ), ?_, by omega⟩
        simp only [Finset.mem_filter, Finset.mem_Icc]
        have hdow : dayOfWeekMonday0 (tailStart + (off : ℤ)) =
            (dayOfWeekMonday0 startDay + (off : ℤ)) % 7 := by
          unfold dayOfWeekMonday0 tailStart; omega
        refine ⟨⟨by omega, by omega⟩, by rw [hdow]; exact hoff.2.2⟩
    have hcard_eq :
        ((Finset.range 6).filter (fun off : ℕ =>
            (off : ℤ) < rem ∧ (dayOfWeekMonday0 startDay + (off : ℤ)) % 7 < 5)).card =
          ∑ off ∈ Finset.range 6,
            (if (off : ℤ) < rem ∧ (dayOfWeekMonday0 startDay + (off : ℤ)) % 7 < 5
             then 1 else 0) := by
      rw [Finset.card_eq_sum_ones, Finset.sum_filter]
    rw [hbij, hcard_eq]
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.cast_add, Nat.cast_ite,
      Nat.cast_one, Nat.cast_zero]
  rw [hunion, Finset.filter_union, Finset.card_union_of_disjoint
      (Finset.disjoint_filter_filter hdisj), Nat.cast_add, weekdays_card_full_weeks, hcard_tail]
  unfold weekdaysInRangeFormula
  dsimp only
  push_cast
  rw [hq_cast]
  ring

/-- Exact set-cardinality equality for `_business_days_in_range` using `yearHolidays_nodup`.
Note: subtracts only calendar year `y`'s 6 holidays, matching Python's single-year holiday list
(exact non-holiday weekday count when `[startDay, endDay]` stays within year `y`, as in `ME`/`QE`). -/
theorem businessDaysInRange_eq_card_sdiff (y : ℤ) {startDay endDay : ℤ} (hle : startDay ≤ endDay) :
    businessDaysInRange y startDay endDay =
      ((((Finset.Icc startDay endDay).filter (fun d => dayOfWeekMonday0 d < 5)) \
          (yearHolidays y).toFinset).card : ℤ) := by
  let W : Finset ℤ := (Finset.Icc startDay endDay).filter (fun d => dayOfWeekMonday0 d < 5)
  let H : Finset ℤ := (yearHolidays y).toFinset
  have hfilter_nodup :
      ((yearHolidays y).filter (fun h =>
          decide (startDay ≤ h ∧ h ≤ endDay ∧ dayOfWeekMonday0 h < 5))).Nodup :=
    (yearHolidays_nodup y).filter _
  have hlen_eq :
      ((yearHolidays y).filter (fun h =>
          decide (startDay ≤ h ∧ h ≤ endDay ∧ dayOfWeekMonday0 h < 5))).length =
        (W ∩ H).card := by
    have htofin :
        ((yearHolidays y).filter (fun h =>
            decide (startDay ≤ h ∧ h ≤ endDay ∧ dayOfWeekMonday0 h < 5))).toFinset = W ∩ H := by
      ext d
      simp only [List.mem_toFinset, List.mem_filter, decide_eq_true_eq,
        Finset.mem_inter, W, H, Finset.mem_filter, Finset.mem_Icc]
      tauto
    rw [← htofin, List.toFinset_card_of_nodup hfilter_nodup]
  have hpart : (W \ H).card + (W ∩ H).card = W.card := Finset.card_sdiff_add_card_inter W H
  unfold businessDaysInRange
  rw [weekdaysInRangeFormula_eq_card hle, hlen_eq]
  change (W.card : ℤ) - ((W ∩ H).card : ℤ) = ((W \ H).card : ℤ)
  omega

/-- `_business_days_in_range` always lies inside `[0, endDay - startDay + 1]`. -/
theorem businessDaysInRange_bounds (y : ℤ) {startDay endDay : ℤ} (hle : startDay ≤ endDay) :
    0 ≤ businessDaysInRange y startDay endDay ∧
      businessDaysInRange y startDay endDay ≤ endDay - startDay + 1 := by
  rw [businessDaysInRange_eq_card_sdiff y hle]
  refine ⟨Nat.cast_nonneg _, ?_⟩
  have hsub :
      (((Finset.Icc startDay endDay).filter (fun d => dayOfWeekMonday0 d < 5)) \
          (yearHolidays y).toFinset).card ≤ (Finset.Icc startDay endDay).card :=
    le_trans (Finset.card_le_card Finset.sdiff_subset)
      (Finset.card_filter_le _ _)
  have hcard : ((Finset.Icc startDay endDay).card : ℤ) = endDay - startDay + 1 := by
    rw [Int.card_Icc]
    have : 0 ≤ endDay + 1 - startDay := by omega
    rw [Int.toNat_of_nonneg this]
    omega
  exact le_trans (by exact_mod_cast hsub) (le_of_eq hcard)

/-- 0-indexed ISO-8601 week of year (`0..52`, matching `aiono/processes/calendar.py::_iso_week_of_year0`).
Lean certifies the `[0, 52]` range and 7-day Monday–Sunday constancy (not the full ISO-8601
week-year rollover specification). -/
def isoWeek0 (daysSinceEpoch : ℤ) : ℤ :=
  let dow := dayOfWeekMonday0 daysSinceEpoch
  let thuDays := daysSinceEpoch + (3 - dow)
  let thuYear := (civilFromDays thuDays).1
  let thuJan1 := daysFromCivil thuYear 1 1
  (thuDays - thuJan1) / 7

private theorem daysFromCivil_mar1_sub_jan1 (y : ℤ) :
    daysFromCivil y 3 1 - daysFromCivil y 1 1 = if isLeapYear y then 60 else 59 := by
  unfold daysFromCivil
  simp only [show ¬((3 : ℤ) ≤ 2) by omega, show (1 : ℤ) ≤ 2 by omega,
    show (2 : ℤ) < 3 by omega, show ¬((2 : ℤ) < 1) by omega, ↓reduceIte]
  unfold isLeapYear
  set q := (y - 1) / 400
  set r := (y - 1) - q * 400
  have hr : 0 ≤ r ∧ r < 400 := by omega
  by_cases h399 : r = 399
  · have hy : y = (q + 1) * 400 := by omega
    have h4 : y % 4 = 0 := by omega
    have h100 : y % 100 = 0 := by omega
    have h400 : y % 400 = 0 := by omega
    simp only [h4, h100, h400, decide_true, Bool.or_true, ↓reduceIte]
    have hdiv : y / 400 = q + 1 := by omega
    omega
  · have hy_div : y / 400 = q := by omega
    have hy_rem : y - q * 400 = r + 1 := by omega
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
    by_cases hl : ((r + 1) % 4 = 0 ∧ (r + 1) % 100 ≠ 0)
    · have hl' : (y % 4 = 0 ∧ y % 100 ≠ 0) ∨ y % 400 = 0 := Or.inl (by omega)
      simp only [hl', ↓reduceIte]; omega
    · have hnot : ¬ ((y % 4 = 0 ∧ y % 100 ≠ 0) ∨ y % 400 = 0) := by omega
      simp only [hnot, ↓reduceIte]; omega

private theorem daysFromCivil_jan1_and_dec31_bounds (daysSinceEpoch : ℤ) :
    let y := (civilFromDays daysSinceEpoch).1
    daysFromCivil y 1 1 ≤ daysSinceEpoch ∧
      daysSinceEpoch ≤ daysFromCivil y 12 31 ∧
      daysFromCivil y 12 31 - daysFromCivil y 1 1 = if isLeapYear y then 365 else 364 := by
  set y := (civilFromDays daysSinceEpoch).1
  set m := (civilFromDays daysSinceEpoch).2.1
  set d := (civilFromDays daysSinceEpoch).2.2
  have hvalid : isValidCivilDate y m d := civilFromDays_isValid daysSinceEpoch
  have hrt : daysFromCivil y m d = daysSinceEpoch := daysFromCivil_civilFromDays daysSinceEpoch
  have hmar := daysFromCivil_mar1_sub_jan1 y
  have hdec_mar : daysFromCivil y 12 31 - daysFromCivil y 3 1 = 305 := by
    unfold daysFromCivil
    simp only [show ¬((12 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
      show (2 : ℤ) < 12 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]
    ring
  have hyear_len : daysFromCivil y 12 31 - daysFromCivil y 1 1 =
      if isLeapYear y then 365 else 364 := by
    split_ifs at hmar ⊢ <;> omega
  have hjan_le : daysFromCivil y 1 1 ≤ daysFromCivil y m d ∧
      daysFromCivil y m d ≤ daysFromCivil y 12 31 := by
    rcases hvalid with ⟨hm1, hm12, hd1, hd_ub⟩
    have hm_cases :
        m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨
        m = 7 ∨ m = 8 ∨ m = 9 ∨ m = 10 ∨ m = 11 ∨ m = 12 := by omega
    rcases hm_cases with hm | hm | hm | hm | hm | hm | hm | hm | hm | hm | hm | hm
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 1 d - daysFromCivil y 1 1 = d - 1 := by
        unfold daysFromCivil; simp only [show (1 : ℤ) ≤ 2 by omega, show ¬((2 : ℤ) < 1) by omega, ↓reduceIte]; ring
      split_ifs at hyear_len <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 2 d - daysFromCivil y 1 1 = 31 + d - 1 := by
        unfold daysFromCivil; simp only [show (2 : ℤ) ≤ 2 by omega, show (1 : ℤ) ≤ 2 by omega,
          show ¬((2 : ℤ) < 2) by omega, show ¬((2 : ℤ) < 1) by omega, ↓reduceIte]; omega
      split_ifs at hyear_len hd_ub <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 3 d - daysFromCivil y 3 1 = d - 1 := by
        unfold daysFromCivil; simp only [show ¬((3 : ℤ) ≤ 2) by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; ring
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 4 d - daysFromCivil y 3 1 = 31 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((4 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 4 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 5 d - daysFromCivil y 3 1 = 61 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((5 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 5 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 6 d - daysFromCivil y 3 1 = 92 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((6 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 6 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 7 d - daysFromCivil y 3 1 = 122 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((7 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 7 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 8 d - daysFromCivil y 3 1 = 153 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((8 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 8 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 9 d - daysFromCivil y 3 1 = 184 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((9 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 9 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 10 d - daysFromCivil y 3 1 = 214 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((10 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 10 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 11 d - daysFromCivil y 3 1 = 245 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((11 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 11 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
    · rw [hm] at hd_ub ⊢; simp only [daysInMonth] at hd_ub
      have hdiff : daysFromCivil y 12 d - daysFromCivil y 3 1 = 275 + d - 1 := by
        unfold daysFromCivil; simp only [show ¬((12 : ℤ) ≤ 2) by omega, show ¬((3 : ℤ) ≤ 2) by omega,
          show (2 : ℤ) < 12 by omega, show (2 : ℤ) < 3 by omega, ↓reduceIte]; omega
      split_ifs at hmar <;> omega
  rw [hrt] at hjan_le
  exact ⟨hjan_le.1, hjan_le.2, hyear_len⟩

/-- `0 ≤ isoWeek0 d ≤ 52` for EVERY integer day `d : ℤ` (incl. pre-1970 negative days). -/
theorem isoWeek0_bounds (daysSinceEpoch : ℤ) :
    0 ≤ isoWeek0 daysSinceEpoch ∧ isoWeek0 daysSinceEpoch ≤ 52 := by
  unfold isoWeek0
  set dow := dayOfWeekMonday0 daysSinceEpoch
  set thuDays := daysSinceEpoch + (3 - dow)
  have hb := daysFromCivil_jan1_and_dec31_bounds thuDays
  change 0 ≤ (thuDays - daysFromCivil (civilFromDays thuDays).1 1 1) / 7 ∧
    (thuDays - daysFromCivil (civilFromDays thuDays).1 1 1) / 7 ≤ 52
  dsimp only at hb
  rcases hb with ⟨hlo, hhi, hspan⟩
  split_ifs at hspan <;> omega

/-- `isoWeek0` is constant across all days sharing the same ISO-week Monday. -/
theorem isoWeek0_eq_of_same_monday {d₁ d₂ : ℤ}
    (hsame : d₁ - dayOfWeekMonday0 d₁ = d₂ - dayOfWeekMonday0 d₂) :
    isoWeek0 d₁ = isoWeek0 d₂ := by
  unfold isoWeek0
  have hthu : d₁ + (3 - dayOfWeekMonday0 d₁) = d₂ + (3 - dayOfWeekMonday0 d₂) := by omega
  simp only [hthu]

/-- `isoWeek0` is constant across all 7 days (`Mon..Sun`) of every ISO week. -/
theorem isoWeek0_const_on_week {mon k : ℤ} (hmon : dayOfWeekMonday0 mon = 0)
    (hk0 : 0 ≤ k) (hk6 : k ≤ 6) :
    isoWeek0 (mon + k) = isoWeek0 mon := by
  apply isoWeek0_eq_of_same_monday
  unfold dayOfWeekMonday0 at hmon ⊢
  omega

/-- Month-end day index matching `freq == "ME"` in `aiono/processes/calendar.py::sample_calendar_timeline`. -/
def monthEndDays (mIdx : ℤ) : ℤ :=
  let y := mIdx / 12
  let m := mIdx % 12 + 1
  daysFromCivil y m (daysInMonth y m)

/-- Quarter-end day index matching `freq == "QE"` in `aiono/processes/calendar.py::sample_calendar_timeline`. -/
def quarterEndDays (qIdx : ℤ) : ℤ :=
  let y := qIdx / 4
  let m := qIdx % 4 * 3 + 3
  daysFromCivil y m (daysInMonth y m)

/-- Every `monthEndDays mIdx` encodes a valid Gregorian month-end civil date. -/
theorem monthEndDays_isValid (mIdx : ℤ) :
    let y := mIdx / 12
    let m := mIdx % 12 + 1
    isValidCivilDate y m (daysInMonth y m) ∧
      civilFromDays (monthEndDays mIdx) = (y, m, daysInMonth y m) := by
  set y := mIdx / 12
  set m := mIdx % 12 + 1
  have hm_lo : 1 ≤ m := by omega
  have hm_hi : m ≤ 12 := by omega
  have hdim_pos : 1 ≤ daysInMonth y m := by
    have hm_cases :
        m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨
        m = 7 ∨ m = 8 ∨ m = 9 ∨ m = 10 ∨ m = 11 ∨ m = 12 := by omega
    rcases hm_cases with h | h | h | h | h | h | h | h | h | h | h | h
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; split_ifs <;> omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
    · rw [h]; simp only [daysInMonth]; omega
  have hvalid : isValidCivilDate y m (daysInMonth y m) := ⟨hm_lo, hm_hi, hdim_pos, le_rfl⟩
  exact ⟨hvalid, civilFromDays_daysFromCivil hvalid⟩

/-- Stepping `mIdx → mIdx + 1` advances `monthEndDays` by exactly the length of the next month. -/
theorem monthEndDays_succ_sub (mIdx : ℤ) :
    monthEndDays (mIdx + 1) - monthEndDays mIdx =
      daysInMonth ((mIdx + 1) / 12) ((mIdx + 1) % 12 + 1) := by
  unfold monthEndDays
  set y := mIdx / 12
  set m := mIdx % 12 + 1
  have hm_cases :
      m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨
      m = 7 ∨ m = 8 ∨ m = 9 ∨ m = 10 ∨ m = 11 ∨ m = 12 := by omega
  have hy_next : (mIdx + 1) / 12 = if m = 12 then y + 1 else y := by omega
  have hm_next : (mIdx + 1) % 12 + 1 = if m = 12 then 1 else m + 1 := by omega
  rw [hy_next, hm_next]
  rcases hm_cases with h | h | h | h | h | h | h | h | h | h | h | h <;>
    (rw [h]; simp only [show ¬((1 : ℤ) = 12) by omega, show ¬((2 : ℤ) = 12) by omega,
        show ¬((3 : ℤ) = 12) by omega, show ¬((4 : ℤ) = 12) by omega,
        show ¬((5 : ℤ) = 12) by omega, show ¬((6 : ℤ) = 12) by omega,
        show ¬((7 : ℤ) = 12) by omega, show ¬((8 : ℤ) = 12) by omega,
        show ¬((9 : ℤ) = 12) by omega, show ¬((10 : ℤ) = 12) by omega,
        show ¬((11 : ℤ) = 12) by omega, ↓reduceIte];
     unfold daysFromCivil daysInMonth isLeapYear;
     by_cases h4 : y % 4 = 0 <;> by_cases h100 : y % 100 = 0 <;> by_cases h400 : y % 400 = 0 <;>
       simp [h4, h100, h400] <;> omega)

/-- `monthEndDays` is strictly increasing under civil-month stepping (`mIdx ↦ mIdx + 1`). -/
theorem monthEndDays_strictMono : StrictMono monthEndDays := by
  have hstep : ∀ mIdx : ℤ, monthEndDays mIdx < monthEndDays (mIdx + 1) := by
    intro mIdx
    have hdiff := monthEndDays_succ_sub mIdx
    have hpos : 28 ≤ daysInMonth ((mIdx + 1) / 12) ((mIdx + 1) % 12 + 1) := by
      set m := (mIdx + 1) % 12 + 1
      have hm_cases :
          m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨
          m = 7 ∨ m = 8 ∨ m = 9 ∨ m = 10 ∨ m = 11 ∨ m = 12 := by omega
      rcases hm_cases with h | h | h | h | h | h | h | h | h | h | h | h
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; split_ifs <;> omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
      · rw [h]; simp only [daysInMonth]; omega
    omega
  intro a b hab
  have hpos_k : ∀ n : ℕ, monthEndDays a < monthEndDays (a + (n + 1 : ℕ)) := by
    intro n
    induction n with
    | zero => simpa using hstep a
    | succ n ih =>
      have h1 := hstep (a + ((n + 1 : ℕ) : ℤ))
      have heq : a + ((n + 1 : ℕ) : ℤ) + 1 = a + ((n + 2 : ℕ) : ℤ) := by push_cast; ring
      rw [heq] at h1
      exact lt_trans ih h1
  have hlt := hpos_k (b - a - 1).toNat
  have hb_eq : a + (((b - a - 1).toNat + 1 : ℕ) : ℤ) = b := by omega
  rwa [hb_eq] at hlt

/-- `quarterEndDays qIdx` equals `monthEndDays (qIdx * 3 + 2)` (Mar 31 / Jun 30 / Sep 30 / Dec 31). -/
theorem quarterEndDays_eq_monthEndDays (qIdx : ℤ) :
    quarterEndDays qIdx = monthEndDays (qIdx * 3 + 2) := by
  unfold quarterEndDays monthEndDays
  have hy : (qIdx * 3 + 2) / 12 = qIdx / 4 := by omega
  have hm : (qIdx * 3 + 2) % 12 + 1 = qIdx % 4 * 3 + 3 := by omega
  rw [hy, hm]

/-- Every `quarterEndDays qIdx` lands on a valid quarter-end date (`Mar 31`, `Jun 30`, `Sep 30`, or `Dec 31`). -/
theorem quarterEndDays_isValid (qIdx : ℤ) :
    let (y, m, d) := civilFromDays (quarterEndDays qIdx)
    isValidCivilDate y m d ∧
      ((m = 3 ∧ d = 31) ∨ (m = 6 ∧ d = 30) ∨ (m = 9 ∧ d = 30) ∨ (m = 12 ∧ d = 31)) := by
  rw [quarterEndDays_eq_monthEndDays]
  have hv := monthEndDays_isValid (qIdx * 3 + 2)
  rw [hv.2]
  refine ⟨hv.1, ?_⟩
  have hm : (qIdx * 3 + 2) % 12 + 1 = 3 ∨ (qIdx * 3 + 2) % 12 + 1 = 6 ∨
      (qIdx * 3 + 2) % 12 + 1 = 9 ∨ (qIdx * 3 + 2) % 12 + 1 = 12 := by omega
  rcases hm with h | h | h | h <;> rw [h] <;> simp [daysInMonth]

/-- `quarterEndDays` is strictly increasing under civil-quarter stepping (`qIdx ↦ qIdx + 1`). -/
theorem quarterEndDays_strictMono : StrictMono quarterEndDays := by
  intro a b hab
  rw [quarterEndDays_eq_monthEndDays, quarterEndDays_eq_monthEndDays]
  exact monthEndDays_strictMono (by omega)

end Aiono.Calendar
