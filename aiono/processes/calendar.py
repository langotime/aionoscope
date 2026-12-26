"""Clean-room vectorized Gregorian calendar timeline and Tier-1 ``CalendarProfileNode``.

Attribution:
    ``CalendarProfileNode`` is a clean-room PyTorch GPU implementation inspired
    by ``Abel-ai-lab/Simons/synth/calendar.py`` (commit ``6e90b7ed``, Apache-2.0):
    multi-bump workday/Saturday/Sunday intraday profiles, holidays, bridge days,
    night floor, softplus saturation, and causal AR(1) residuals.

    Civil-date arithmetic uses standard Gregorian floor-division formulas
    (Howard Hinnant), Anonymous Gregorian Easter Computus, and ISO-8601 week
    numbering. Holiday observance is non-shifted calendar-date (New Year Jan 1,
    Good Friday, Easter Sunday, US Independence Jul 4, US Thanksgiving 4th Thu
    of Nov, Christmas Dec 25).

Lean: ``lean/Aiono/Calendar/Gregorian.lean``.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..core.types import ChannelContract
from ._scan import _fp32_no_autocast, blelloch_affine_scan
from ._tier1_common import sample_uniform_range, validate_range, validate_tier1_dims
from .graph import ProcessNode, ProcessState

CALENDAR_FREQS: tuple[str, ...] = ("15min", "30min", "h", "2h", "6h", "D", "W", "ME", "QE")
CALENDAR_FREQ_TO_ID: dict[str, int] = {freq: idx for idx, freq in enumerate(CALENDAR_FREQS)}
CALENDAR_ID_TO_FREQ: tuple[str, ...] = CALENDAR_FREQS
_SUBDAILY_STEP_SECONDS: dict[str, int] = {
    "15min": 900,
    "30min": 1800,
    "h": 3600,
    "2h": 7200,
    "6h": 21600,
}
MAX_CALENDAR_CHANNELS: int = 4
CALENDAR_KNOWN_FUTURE_ROLE: str = "calendar_known_future"
CALENDAR_ROLE_ID: int = 5  # Follows the 5 roles in SUPPORTED_COVARIATE_ROLES (0..4).
ALL_COVARIATE_ROLES: tuple[str, ...] = (
    "genuine_driver",
    "confounded_proxy",
    "consequence",
    "indirect_cause",
    "independent_decoy",
    CALENDAR_KNOWN_FUTURE_ROLE,
)

_SECONDS_PER_DAY: int = 86_400
_NS_PER_SECOND: int = 1_000_000_000
_NS_PER_DAY: int = _SECONDS_PER_DAY * _NS_PER_SECOND
# Safe int64-nanosecond day bounds (1677-09-23 .. 2262-04-10) leaving margin for seconds_of_day.
_SAFE_NS_MIN_DAYS: int = -106_750
_SAFE_NS_MAX_DAYS: int = 106_750
_SAFE_NS_MIN_YEAR: int = 1677
_SAFE_NS_MAX_YEAR: int = 2262

_MONTH_LENGTHS_COMMON: tuple[int, ...] = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _floor_div(num: torch.Tensor, den: int) -> torch.Tensor:
    return torch.div(num, den, rounding_mode="floor")


def _days_from_civil_int(year: int, month: int, day: int) -> int:
    """Arbitrary-precision Python Gregorian civil-date conversion (zero ``int64`` wrap)."""
    y_adj = year - (1 if month <= 2 else 0)
    era = y_adj // 400
    yoe = y_adj - era * 400
    m_adj = month + (-3 if month > 2 else 9)
    doy = (153 * m_adj + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146_097 + doe - 719_468


def _days_in_month_int(year: int, month: int) -> int:
    """Return Gregorian month length using arbitrary-precision Python ints."""
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    if month == 2 and is_leap:
        return 29
    return _MONTH_LENGTHS_COMMON[month - 1]


def _month_end_day_int(month_index: int) -> int:
    """Convert zero-based Gregorian month index ``year * 12 + (month - 1)`` to month-end day."""
    year = month_index // 12
    month = (month_index % 12) + 1
    return _days_from_civil_int(year, month, _days_in_month_int(year, month))


def _quarter_end_day_int(quarter_index: int) -> int:
    """Convert zero-based Gregorian quarter index ``year * 4 + (q - 1)`` to quarter-end day."""
    year = quarter_index // 4
    month = (quarter_index % 4) * 3 + 3
    return _days_from_civil_int(year, month, _days_in_month_int(year, month))


def validate_calendar_timeline_bounds(
    *,
    freq: str,
    history_len: int,
    seq_len: int,
    start_year_range: tuple[int, int],
) -> tuple[int, int]:
    """Validate joint ``(freq, history_len, seq_len, start_year_range)`` ``int64``-ns feasibility.

    Computes exact worst-case earliest and latest generated days in
    arbitrary-precision Python ints (including backward ``history_len`` burn-in
    and forward ``seq_len - 1`` visible steps) and rejects any configuration
    that could overflow ``int64`` nanoseconds (``1677-09-23..2262-04-10``).
    """
    validate_calendar_freq(freq)
    validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=1)
    y_lo, y_hi = _validate_start_year_range(start_year_range)

    if freq in _SUBDAILY_STEP_SECONDS:
        step_s = _SUBDAILY_STEP_SECONDS[freq]
        steps_per_day = _SECONDS_PER_DAY // step_s
        anchor_s_min = _days_from_civil_int(y_lo, 1, 1) * _SECONDS_PER_DAY
        anchor_s_max = (
            _days_from_civil_int(y_hi, 12, 31) * _SECONDS_PER_DAY
            + (steps_per_day - 1) * step_s
        )
        min_day = (anchor_s_min - history_len * step_s) // _SECONDS_PER_DAY
        max_day = (anchor_s_max + (seq_len - 1) * step_s) // _SECONDS_PER_DAY
    elif freq == "D":
        min_day = _days_from_civil_int(y_lo, 1, 1) - history_len
        max_day = _days_from_civil_int(y_hi, 12, 31) + (seq_len - 1)
    elif freq == "W":
        raw_min = _days_from_civil_int(y_lo, 1, 1)
        raw_max = _days_from_civil_int(y_hi, 12, 31)
        anchor_min_mon = raw_min - ((raw_min + 3) % 7)
        anchor_max_mon = raw_max - ((raw_max + 3) % 7)
        min_day = anchor_min_mon - history_len * 7
        max_day = anchor_max_mon + (seq_len - 1) * 7
    elif freq == "ME":
        min_day = _month_end_day_int(y_lo * 12 - history_len)
        max_day = _month_end_day_int(y_hi * 12 + 11 + (seq_len - 1))
    else:
        min_day = _quarter_end_day_int(y_lo * 4 - history_len)
        max_day = _quarter_end_day_int(y_hi * 4 + 3 + (seq_len - 1))

    if min_day < _SAFE_NS_MIN_DAYS or max_day > _SAFE_NS_MAX_DAYS:
        raise ValueError(
            f"Calendar timeline (freq={freq!r}, history_len={history_len}, seq_len={seq_len}, "
            f"start_year_range=({y_lo}, {y_hi})) spans days [{min_day}, {max_day}], exceeding "
            f"safe int64 nanosecond bounds [{_SAFE_NS_MIN_DAYS}, {_SAFE_NS_MAX_DAYS}] "
            "(1677-09-23..2262-04-10)."
        )
    return y_lo, y_hi


def days_from_civil(
    year: torch.Tensor,
    month: torch.Tensor,
    day: torch.Tensor,
) -> torch.Tensor:
    """Convert Gregorian civil dates ``(year, month[1..12], day[1..31])`` to ``int64`` days since 1970-01-01.

    Performs unchecked ``int64`` arithmetic (exact without wrap for ``|year| <= 1e15``).
    """
    y = year.to(dtype=torch.int64)
    m = month.to(dtype=torch.int64)
    d = day.to(dtype=torch.int64)
    y_adj = y - (m <= 2).to(dtype=torch.int64)
    era = _floor_div(y_adj, 400)
    yoe = y_adj - era * 400
    m_adj = m + torch.where(m > 2, torch.full_like(m, -3), torch.full_like(m, 9))
    doy = _floor_div(153 * m_adj + 2, 5) + d - 1
    doe = yoe * 365 + _floor_div(yoe, 4) - _floor_div(yoe, 100) + doy
    return era * 146_097 + doe - 719_468


def civil_from_days(days_since_epoch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ``int64`` days since 1970-01-01 to Gregorian ``(year, month[1..12], day[1..31])``.

    Performs unchecked ``int64`` arithmetic (exact without wrap for ``|days_since_epoch| <= 2**62``).
    """
    z = days_since_epoch.to(dtype=torch.int64) + 719_468
    era = _floor_div(z, 146_097)
    doe = z - era * 146_097
    yoe = _floor_div(
        doe - _floor_div(doe, 1460) + _floor_div(doe, 36_524) - _floor_div(doe, 146_096),
        365,
    )
    year = yoe + era * 400
    doy = doe - (365 * yoe + _floor_div(yoe, 4) - _floor_div(yoe, 100))
    mp = _floor_div(5 * doy + 2, 153)
    day = doy - _floor_div(153 * mp + 2, 5) + 1
    month = mp + torch.where(mp < 10, torch.full_like(mp, 3), torch.full_like(mp, -9))
    year = year + (month <= 2).to(dtype=torch.int64)
    return year, month, day


def _is_leap_year(year: torch.Tensor) -> torch.Tensor:
    return ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)


def _days_in_month(year: torch.Tensor, month: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(_MONTH_LENGTHS_COMMON, dtype=torch.int64, device=year.device)
    dim = table[(month - 1).clamp(0, 11)]
    return dim + ((month == 2) & _is_leap_year(year)).to(dtype=torch.int64)


def _day_of_week_monday0(days_since_epoch: torch.Tensor) -> torch.Tensor:
    # 1970-01-01 was Thursday (3 in Mon=0..Sun=6).
    return torch.remainder(days_since_epoch + 3, 7)


def _iso_week_of_year0(days_since_epoch: torch.Tensor) -> torch.Tensor:
    """Return 0-indexed ISO-8601 week of year (``0..52`` corresponding to ISO weeks ``1..53``)."""
    dow = _day_of_week_monday0(days_since_epoch)
    thu_days = days_since_epoch + (3 - dow)
    thu_year, _, _ = civil_from_days(thu_days)
    thu_jan1 = days_from_civil(thu_year, torch.ones_like(thu_year), torch.ones_like(thu_year))
    return _floor_div(thu_days - thu_jan1, 7)


def easter_sunday_days(year: torch.Tensor) -> torch.Tensor:
    """Return ``int64`` days since epoch for Gregorian Easter Sunday (Anonymous Computus)."""
    y = year.to(dtype=torch.int64)
    a = torch.remainder(y, 19)
    b = _floor_div(y, 100)
    c = torch.remainder(y, 100)
    d = _floor_div(b, 4)
    e = torch.remainder(b, 4)
    f = _floor_div(b + 8, 25)
    g = _floor_div(b - f + 1, 3)
    h = torch.remainder(19 * a + b - d - g + 15, 30)
    i = _floor_div(c, 4)
    k = torch.remainder(c, 4)
    l = torch.remainder(32 + 2 * e + 2 * i - h - k, 7)
    m = _floor_div(a + 11 * h + 22 * l, 451)
    month = _floor_div(h + l - 7 * m + 114, 31)
    day = torch.remainder(h + l - 7 * m + 114, 31) + 1
    return days_from_civil(y, month, day)


def us_thanksgiving_days(year: torch.Tensor) -> torch.Tensor:
    """Return ``int64`` days since epoch for US Thanksgiving (4th Thursday of November)."""
    y = year.to(dtype=torch.int64)
    nov1 = days_from_civil(y, torch.full_like(y, 11), torch.ones_like(y))
    nov1_dow = _day_of_week_monday0(nov1)
    first_thu_offset = torch.remainder(3 - nov1_dow, 7)
    return nov1 + first_thu_offset + 21


def _is_holiday_days(days_since_epoch: torch.Tensor) -> torch.Tensor:
    """Return bool mask marking non-shifted calendar-date holidays on ``days_since_epoch``."""
    year, month, day = civil_from_days(days_since_epoch)
    is_fixed = ((month == 1) & (day == 1)) | ((month == 7) & (day == 4)) | ((month == 12) & (day == 25))
    easter = easter_sunday_days(year)
    good_friday = easter - 2
    thanksgiving = us_thanksgiving_days(year)
    return (
        is_fixed
        | (days_since_epoch == easter)
        | (days_since_epoch == good_friday)
        | (days_since_epoch == thanksgiving)
    )


def _is_bridge_day(days_since_epoch: torch.Tensor) -> torch.Tensor:
    """Return bool mask marking non-holiday weekdays directly adjacent (``±1`` day) to a holiday."""
    dow = _day_of_week_monday0(days_since_epoch)
    is_hol = _is_holiday_days(days_since_epoch)
    adj_hol = _is_holiday_days(days_since_epoch - 1) | _is_holiday_days(days_since_epoch + 1)
    return (~is_hol) & (dow < 5) & adj_hol


def _business_days_in_range(
    year: torch.Tensor,
    start_day: torch.Tensor,
    end_day: torch.Tensor,
) -> torch.Tensor:
    """Count exact weekdays excluding non-shifted holidays inside inclusive ``[start_day, end_day]``."""
    total_d = end_day - start_day + 1
    full_weeks = _floor_div(total_d, 7)
    rem = torch.remainder(total_d, 7)
    start_dow = _day_of_week_monday0(start_day)
    weekdays = full_weeks * 5
    for offset in range(6):
        is_wd = torch.remainder(start_dow + offset, 7) < 5
        weekdays = weekdays + ((offset < rem) & is_wd).to(dtype=torch.int64)

    # Disjoint holidays inside year `year` (Easter is always Sunday so excluded by dow < 5).
    ones = torch.ones_like(year)
    easter = easter_sunday_days(year)
    holidays = (
        days_from_civil(year, ones, ones),
        easter - 2,
        easter,
        days_from_civil(year, torch.full_like(year, 7), torch.full_like(year, 4)),
        us_thanksgiving_days(year),
        days_from_civil(year, torch.full_like(year, 12), torch.full_like(year, 25)),
    )
    weekday_holidays = torch.zeros_like(weekdays)
    for hol in holidays:
        in_rng = (hol >= start_day) & (hol <= end_day) & (_day_of_week_monday0(hol) < 5)
        weekday_holidays = weekday_holidays + in_rng.to(dtype=torch.int64)
    return weekdays - weekday_holidays


def days_seconds_to_timestamps_ns(
    days_since_epoch: torch.Tensor,
    seconds_of_day: torch.Tensor,
) -> torch.Tensor:
    """Convert ``(days_since_epoch, seconds_of_day)`` to ``int64`` ns after checking overflow bounds."""
    if days_since_epoch.shape != seconds_of_day.shape:
        raise ValueError(
            f"days_since_epoch shape {tuple(days_since_epoch.shape)} does not match "
            f"seconds_of_day shape {tuple(seconds_of_day.shape)}."
        )
    if days_since_epoch.dtype != torch.int64 or seconds_of_day.dtype != torch.int64:
        raise ValueError("days_since_epoch and seconds_of_day must both have dtype torch.int64.")
    if days_since_epoch.numel() > 0:
        bad_days = torch.any(
            (days_since_epoch < _SAFE_NS_MIN_DAYS) | (days_since_epoch > _SAFE_NS_MAX_DAYS)
        )
        bad_sec = torch.any((seconds_of_day < 0) | (seconds_of_day >= _SECONDS_PER_DAY))
        flags = torch.stack([bad_days, bad_sec])
        if torch.any(flags):
            flag_list = flags.tolist()
            if flag_list[0]:
                raise ValueError(
                    "Calendar timeline days_since_epoch exceeds safe int64 nanosecond bounds "
                    f"[{_SAFE_NS_MIN_DAYS}, {_SAFE_NS_MAX_DAYS}] (1677-09-23..2262-04-10)."
                )
            if flag_list[1]:
                raise ValueError(
                    f"Calendar timeline seconds_of_day must lie in [0, {_SECONDS_PER_DAY - 1}]."
                )
    return days_since_epoch * _NS_PER_DAY + seconds_of_day * _NS_PER_SECOND


def validate_calendar_freq(freq: str) -> str:
    """Validate and return a supported calendar frequency string."""
    if freq not in CALENDAR_FREQ_TO_ID:
        raise ValueError(f"Unsupported calendar freq {freq!r}; allowed={CALENDAR_FREQS}.")
    return freq


def calendar_channel_names(freq: str) -> tuple[str, ...]:
    """Return canonical discrete calendar covariate channel names for ``freq``."""
    validate_calendar_freq(freq)
    if freq in _SUBDAILY_STEP_SECONDS:
        return ("hour_of_day", "day_of_week", "day_of_year", "holiday_flag")
    if freq == "D":
        return ("day_of_week", "day_of_year", "holiday_flag")
    if freq == "W":
        return ("week_of_year", "holiday_within_3d")
    if freq == "ME":
        return ("month", "business_days")
    return ("quarter", "business_days")


def _validate_start_year_range(start_year_range: tuple[int, int]) -> tuple[int, int]:
    """Validate ``start_year_range`` in arbitrary-precision Python ints against ``[1677, 2262]``.

    Note: ``sample_calendar_timeline`` samples uniformly across each full year,
    so ``validate_calendar_timeline_bounds`` enforces worst-case day safety
    (``1677-09-23..2262-04-10``), effectively rejecting boundary years ``1677``
    and ``2262`` in favor of ``[1678, 2261]`` or narrower feasible ranges.
    """
    if (
        len(start_year_range) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in start_year_range)
        or start_year_range[1] < start_year_range[0]
    ):
        raise ValueError(
            f"start_year_range must be a pair of ints (low <= high), got {start_year_range!r}."
        )
    y_lo, y_hi = start_year_range
    if y_lo < _SAFE_NS_MIN_YEAR or y_hi > _SAFE_NS_MAX_YEAR:
        raise ValueError(
            f"Calendar timeline start_year_range ({y_lo}, {y_hi}) exceeds safe int64 "
            f"nanosecond year bounds [{_SAFE_NS_MIN_YEAR}, {_SAFE_NS_MAX_YEAR}] "
            "(1677-09-23..2262-04-10)."
        )
    return y_lo, y_hi


def sample_calendar_timeline(
    batch_size: int,
    *,
    seq_len: int,
    history_len: int,
    freq: str,
    start_year_range: tuple[int, int] = (2000, 2025),
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample aligned ``(days_since_epoch, seconds_of_day, timestamps_ns, freq_id)``.

    The sampled start represents the **first visible step (index ``history_len``)**,
    snapped to the frequency anchor; burn-in ``0..history_len-1`` extends strictly
    backward. Monthly (``"ME"``) and quarterly (``"QE"``) grids use exact integer
    civil-month arithmetic snapped to month-end dates.
    """
    validate_calendar_freq(freq)
    total_len = validate_tier1_dims(seq_len=seq_len, history_len=history_len, channels=1)
    y_lo, y_hi = validate_calendar_timeline_bounds(
        freq=freq,
        history_len=history_len,
        seq_len=seq_len,
        start_year_range=start_year_range,
    )
    start_y_min = _days_from_civil_int(y_lo, 1, 1)
    start_y_max = _days_from_civil_int(y_hi, 12, 31)

    t_offset = torch.arange(total_len, device=device, dtype=torch.int64) - history_len  # [T]
    freq_id = torch.full(
        (batch_size,), CALENDAR_FREQ_TO_ID[freq], dtype=torch.int64, device=device
    )  # [B]

    if freq in _SUBDAILY_STEP_SECONDS:
        step_s = _SUBDAILY_STEP_SECONDS[freq]
        steps_per_day = _SECONDS_PER_DAY // step_s
        anchor_day = torch.randint(
            start_y_min, start_y_max + 1, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        anchor_step = torch.randint(
            0, steps_per_day, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        anchor_total_s = anchor_day * _SECONDS_PER_DAY + anchor_step * step_s  # [B]
        total_s = anchor_total_s[:, None] + t_offset[None, :] * step_s  # [B, T]
        days = _floor_div(total_s, _SECONDS_PER_DAY)  # [B, T]
        seconds = torch.remainder(total_s, _SECONDS_PER_DAY)  # [B, T]
    elif freq == "D":
        anchor_day = torch.randint(
            start_y_min, start_y_max + 1, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        days = anchor_day[:, None] + t_offset[None, :]  # [B, T]
        seconds = torch.zeros_like(days)  # [B, T]
    elif freq == "W":
        anchor_raw = torch.randint(
            start_y_min, start_y_max + 1, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        # Snap to Monday UTC anchor.
        anchor_mon = anchor_raw - _day_of_week_monday0(anchor_raw)  # [B]
        days = anchor_mon[:, None] + t_offset[None, :] * 7  # [B, T]
        seconds = torch.zeros_like(days)  # [B, T]
    elif freq == "ME":
        m_lo = y_lo * 12
        m_hi = y_hi * 12 + 11
        anchor_m = torch.randint(
            m_lo, m_hi + 1, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        m_idx = anchor_m[:, None] + t_offset[None, :]  # [B, T]
        year = _floor_div(m_idx, 12)  # [B, T]
        month = torch.remainder(m_idx, 12) + 1  # [B, T]
        day = _days_in_month(year, month)  # [B, T]
        days = days_from_civil(year, month, day)  # [B, T]
        seconds = torch.zeros_like(days)  # [B, T]
    else:
        # freq == "QE": Mar 31 / Jun 30 / Sep 30 / Dec 31 via civil-month arithmetic.
        q_lo = y_lo * 4
        q_hi = y_hi * 4 + 3
        anchor_q = torch.randint(
            q_lo, q_hi + 1, (batch_size,), generator=rng, device=device, dtype=torch.int64
        )  # [B]
        q_idx = anchor_q[:, None] + t_offset[None, :]  # [B, T]
        year = _floor_div(q_idx, 4)  # [B, T]
        month = torch.remainder(q_idx, 4) * 3 + 3  # [B, T] in {3, 6, 9, 12}
        day = _days_in_month(year, month)  # [B, T]
        days = days_from_civil(year, month, day)  # [B, T]
        seconds = torch.zeros_like(days)  # [B, T]

    timestamps_ns = days_seconds_to_timestamps_ns(days, seconds)
    return days, seconds, timestamps_ns, freq_id


def build_calendar_features(
    days_since_epoch: torch.Tensor,
    seconds_of_day: torch.Tensor,
    freq: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
    """Build exact ``float32`` discrete calendar features strictly from ``int64`` timestamps.

    Always returns ``float32`` (never ``bf16``, which cannot represent every
    integer ``day_of_year > 256`` exactly).

    Returns:
        ``(features: float32[B, C_cal, T], is_binary: bool[B, C_cal], channel_names)``.
    """
    validate_calendar_freq(freq)
    if days_since_epoch.ndim != 2 or seconds_of_day.shape != days_since_epoch.shape:
        raise ValueError(
            "build_calendar_features expects matching 2-D [B, T] int64 tensors, "
            f"got {tuple(days_since_epoch.shape)} and {tuple(seconds_of_day.shape)}."
        )
    if days_since_epoch.dtype != torch.int64 or seconds_of_day.dtype != torch.int64:
        raise ValueError("days_since_epoch and seconds_of_day must both have dtype torch.int64.")
    batch_size = int(days_since_epoch.shape[0])
    device = days_since_epoch.device
    names = calendar_channel_names(freq)

    year, month, _ = civil_from_days(days_since_epoch)
    dow = _day_of_week_monday0(days_since_epoch)  # [B, T] 0..6
    jan1 = days_from_civil(year, torch.ones_like(year), torch.ones_like(year))
    doy0 = days_since_epoch - jan1  # [B, T] 0..365

    if freq in _SUBDAILY_STEP_SECONDS:
        hour = _floor_div(seconds_of_day, 3600)  # [B, T] 0..23
        hol = _is_holiday_days(days_since_epoch)  # [B, T] bool
        feats = torch.stack(
            [
                hour.to(dtype=torch.float32),
                dow.to(dtype=torch.float32),
                doy0.to(dtype=torch.float32),
                hol.to(dtype=torch.float32),
            ],
            dim=1,
        )  # [B, 4, T]
        is_bin = torch.tensor([False, False, False, True], dtype=torch.bool, device=device)[
            None, :
        ].expand(batch_size, 4).clone()
        return feats, is_bin, names

    if freq == "D":
        hol = _is_holiday_days(days_since_epoch)  # [B, T] bool
        feats = torch.stack(
            [
                dow.to(dtype=torch.float32),
                doy0.to(dtype=torch.float32),
                hol.to(dtype=torch.float32),
            ],
            dim=1,
        )  # [B, 3, T]
        is_bin = torch.tensor([False, False, True], dtype=torch.bool, device=device)[
            None, :
        ].expand(batch_size, 3).clone()
        return feats, is_bin, names

    if freq == "W":
        woy0 = _iso_week_of_year0(days_since_epoch)  # [B, T] 0..52
        hol3 = torch.zeros_like(days_since_epoch, dtype=torch.bool)
        for offset in range(-3, 4):
            hol3 = hol3 | _is_holiday_days(days_since_epoch + offset)
        feats = torch.stack(
            [woy0.to(dtype=torch.float32), hol3.to(dtype=torch.float32)],
            dim=1,
        )  # [B, 2, T]
        is_bin = torch.tensor([False, True], dtype=torch.bool, device=device)[
            None, :
        ].expand(batch_size, 2).clone()
        return feats, is_bin, names

    if freq == "ME":
        dim_days = _days_in_month(year, month)
        m_start = days_from_civil(year, month, torch.ones_like(month))
        m_end = days_from_civil(year, month, dim_days)
        bdays = _business_days_in_range(year, m_start, m_end)
        feats = torch.stack(
            [(month - 1).to(dtype=torch.float32), bdays.to(dtype=torch.float32)],
            dim=1,
        )  # [B, 2, T]
        is_bin = torch.zeros((batch_size, 2), dtype=torch.bool, device=device)
        return feats, is_bin, names

    # freq == "QE"
    quarter0 = _floor_div(month - 1, 3)  # [B, T] 0..3
    q_start_m = quarter0 * 3 + 1
    q_end_m = q_start_m + 2
    q_end_dim = _days_in_month(year, q_end_m)
    q_start = days_from_civil(year, q_start_m, torch.ones_like(q_start_m))
    q_end = days_from_civil(year, q_end_m, q_end_dim)
    bdays = _business_days_in_range(year, q_start, q_end)
    feats = torch.stack(
        [quarter0.to(dtype=torch.float32), bdays.to(dtype=torch.float32)],
        dim=1,
    )  # [B, 2, T]
    is_bin = torch.zeros((batch_size, 2), dtype=torch.bool, device=device)
    return feats, is_bin, names


def _emit_calendar_covariates(
    state: ProcessState,
    *,
    days: torch.Tensor,
    seconds: torch.Tensor,
    freq: str,
    pad_to_max_channels: bool,
    total_len: int,
    calendar_out_key: str,
    calendar_contract_key: str,
) -> None:
    """Build and attach aligned discrete calendar covariates and their contract."""
    batch_size = int(days.shape[0])
    device = days.device
    cal_feats, cal_is_bin, cal_names = build_calendar_features(days, seconds, freq)
    native_c = int(cal_feats.shape[1])
    if pad_to_max_channels and native_c < MAX_CALENDAR_CHANNELS:
        pad_c = MAX_CALENDAR_CHANNELS - native_c
        cal_feats = torch.cat(
            [
                cal_feats,
                torch.zeros((batch_size, pad_c, total_len), dtype=torch.float32, device=device),
            ],
            dim=1,
        )
        cal_is_bin = torch.cat(
            [cal_is_bin, torch.zeros((batch_size, pad_c), dtype=torch.bool, device=device)],
            dim=1,
        )
        cal_ch_mask = torch.cat(
            [
                torch.ones((batch_size, native_c), dtype=torch.bool, device=device),
                torch.zeros((batch_size, pad_c), dtype=torch.bool, device=device),
            ],
            dim=1,
        )
        cal_names_out = cal_names + tuple(f"calendar_pad_{i}" for i in range(pad_c))
    else:
        cal_ch_mask = torch.ones((batch_size, native_c), dtype=torch.bool, device=device)
        cal_names_out = cal_names
    out_c = int(cal_feats.shape[1])
    cal_cutoff = torch.where(
        cal_ch_mask,
        torch.full((batch_size, out_c), total_len, dtype=torch.int64, device=device),
        torch.zeros((batch_size, out_c), dtype=torch.int64, device=device),
    )
    cal_contract = ChannelContract._construct_unchecked(
        channel_mask=cal_ch_mask,
        target_mask=torch.zeros((batch_size, out_c), dtype=torch.bool, device=device),
        known_future_mask=cal_ch_mask.clone(),
        is_binary=cal_is_bin,
        obs_mask=cal_ch_mask[:, :, None].expand(batch_size, out_c, total_len).clone(),
        origin=torch.full((batch_size,), total_len, dtype=torch.int64, device=device),
        future_cutoff=cal_cutoff,
        is_categorical=torch.zeros((batch_size, out_c), dtype=torch.bool, device=device),
    )
    state.data[calendar_out_key] = cal_feats
    state.data[calendar_contract_key] = cal_contract
    state.meta["calendar_covariate_names"] = list(cal_names_out)


class _CalendarCovariatesNode(ProcessNode):
    """Emit aligned discrete calendar covariates without overwriting target ``latent``."""

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        freq: str = "h",
        start_year_range: tuple[int, int] = (2000, 2025),
        pad_to_max_channels: bool = True,
        calendar_out_key: str = "calendar_covariates",
        calendar_contract_key: str = "calendar_contract",
        node_name: str = "_CalendarCovariatesNode",
    ) -> None:
        super().__init__()
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=1
        )
        y_lo, y_hi = validate_calendar_timeline_bounds(
            freq=freq,
            history_len=history_len,
            seq_len=seq_len,
            start_year_range=start_year_range,
        )
        self.seq_len = seq_len
        self.history_len = history_len
        self.freq = freq
        self.start_year_range = (y_lo, y_hi)
        self.pad_to_max_channels = bool(pad_to_max_channels)
        self.calendar_out_key = calendar_out_key
        self.calendar_contract_key = calendar_contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Sample a Gregorian timeline and emit aligned calendar covariates."""
        self._record_seed(state, rng)
        days, seconds, timestamps_ns, freq_id = sample_calendar_timeline(
            state.batch_size,
            seq_len=self.seq_len,
            history_len=self.history_len,
            freq=self.freq,
            start_year_range=self.start_year_range,
            rng=rng,
            device=state.device,
        )
        state.meta["calendar_timeline"] = {
            "days_since_epoch": days,
            "seconds_of_day": seconds,
            "timestamps_ns": timestamps_ns,
            "freq_id": freq_id,
        }
        _emit_calendar_covariates(
            state,
            days=days,
            seconds=seconds,
            freq=self.freq,
            pad_to_max_channels=self.pad_to_max_channels,
            total_len=self.total_len,
            calendar_out_key=self.calendar_out_key,
            calendar_contract_key=self.calendar_contract_key,
        )
        return state


class CalendarProfileNode(ProcessNode):
    """Tier-1 GPU root emitting calendar-coupled targets and synchronized calendar covariates.

    Clean-room PyTorch implementation inspired by ``Abel-ai-lab/Simons/synth/calendar.py``
    (``6e90b7ed``, Apache-2.0):
    - Sub-daily: multi-bump workday/Saturday/Sunday intraday profiles + low-order
      Fourier diurnal shape, holiday/bridge-day effect, annual wave, night floor,
      optional softplus saturation, and causal AR(1) residual.
    - Daily (``"D"``): day-of-week profile, holiday/bridge-day effect, annual
      wave, and causal AR(1) residual.
    - Weekly (``"W"``): annual wave, ``holiday_within_3d`` impulse effect, and
      causal AR(1) residual.
    - Monthly (``"ME"``) / Quarterly (``"QE"``): month/quarter harmonic profile,
      proportional ``business_days`` modulation, and causal AR(1) residual.

    Emits **strictly targets** to ``state.data[out_key]`` / ``state.data[contract_key]``
    and synchronized discrete calendar covariates separately to
    ``state.data[calendar_out_key]`` / ``state.data[calendar_contract_key]`` plus
    ``state.meta["calendar_timeline"]``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        history_len: int,
        channels: int,
        freq: str = "h",
        start_year_range: tuple[int, int] = (2000, 2025),
        emit_calendar_covariates: bool = True,
        pad_to_max_channels: bool = False,
        ar_phi_range: tuple[float, float] = (0.35, 0.75),
        ar_sigma_range: tuple[float, float] = (0.15, 0.40),
        use_softplus: bool = True,
        out_key: str = "latent",
        contract_key: str = "channel_contract",
        calendar_out_key: str = "calendar_covariates",
        calendar_contract_key: str = "calendar_contract",
        node_name: str = "CalendarProfileNode",
    ) -> None:
        super().__init__()
        self.total_len = validate_tier1_dims(
            seq_len=seq_len, history_len=history_len, channels=channels
        )
        validate_calendar_freq(freq)
        y_lo, y_hi = validate_calendar_timeline_bounds(
            freq=freq,
            history_len=history_len,
            seq_len=seq_len,
            start_year_range=start_year_range,
        )
        phi_lo, phi_hi = validate_range(ar_phi_range, name="ar_phi_range", positive=False)
        phi_lo_f32 = float(torch.tensor(phi_lo, dtype=torch.float32).item())
        phi_hi_f32 = float(torch.tensor(phi_hi, dtype=torch.float32).item())
        if not (-1.0 < phi_lo <= phi_hi < 1.0) or not (-1.0 < phi_lo_f32 <= phi_hi_f32 < 1.0):
            raise ValueError(
                f"ar_phi_range must lie strictly inside (-1, 1) in float32, got {ar_phi_range!r}."
            )
        sig_lo, sig_hi = validate_range(ar_sigma_range, name="ar_sigma_range", positive=False)
        if sig_lo < 0.0:
            raise ValueError(f"ar_sigma_range must be non-negative, got {ar_sigma_range!r}.")
        self.seq_len = seq_len
        self.history_len = history_len
        self.channels = channels
        self.freq = freq
        self.start_year_range = (y_lo, y_hi)
        self.emit_calendar_covariates = bool(emit_calendar_covariates)
        self.pad_to_max_channels = bool(pad_to_max_channels)
        self.ar_phi_range = (phi_lo, phi_hi)
        self._phi_lo_f32 = phi_lo_f32
        self._phi_hi_f32 = phi_hi_f32
        self.ar_sigma_range = (sig_lo, sig_hi)
        self.use_softplus = bool(use_softplus)
        self.out_key = out_key
        self.contract_key = contract_key
        self.calendar_out_key = calendar_out_key
        self.calendar_contract_key = calendar_contract_key
        self.node_name = node_name

    @_fp32_no_autocast
    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Generate calendar-coupled target series and aligned discrete calendar covariates."""
        self._record_seed(state, rng)
        batch_size = state.batch_size
        device = state.device
        total_len = self.total_len
        channels = self.channels

        days, seconds, timestamps_ns, freq_id = sample_calendar_timeline(
            batch_size,
            seq_len=self.seq_len,
            history_len=self.history_len,
            freq=self.freq,
            start_year_range=self.start_year_range,
            rng=rng,
            device=device,
        )
        year, month, _ = civil_from_days(days)
        dow = _day_of_week_monday0(days)  # [B, T]
        jan1 = days_from_civil(year, torch.ones_like(year), torch.ones_like(year))
        doy0 = days - jan1  # [B, T]
        annual_angle = (2.0 * math.pi / 365.2425) * doy0.to(dtype=torch.float32)  # [B, T]
        ann_cos = sample_uniform_range((0.25, 0.75), (batch_size, channels, 1), rng=rng, device=device)
        ann_phase = sample_uniform_range((0.0, 2.0 * math.pi), (batch_size, channels, 1), rng=rng, device=device)
        annual_wave = ann_cos * torch.cos(annual_angle[:, None, :] - ann_phase)  # [B, C, T]

        if self.freq in _SUBDAILY_STEP_SECONDS:
            hour_f = seconds.to(dtype=torch.float32) / 3600.0  # [B, T]
            is_hol = _is_holiday_days(days)  # [B, T]
            is_bridge = _is_bridge_day(days)  # [B, T]

            # Multi-bump circular intraday profiles for workdays vs shifted/attenuated Sundays.
            c1 = sample_uniform_range((7.0, 10.5), (batch_size, channels, 1), rng=rng, device=device)
            c2 = sample_uniform_range((16.0, 20.0), (batch_size, channels, 1), rng=rng, device=device)
            w1 = sample_uniform_range((1.5, 3.2), (batch_size, channels, 1), rng=rng, device=device)
            w2 = sample_uniform_range((1.8, 3.5), (batch_size, channels, 1), rng=rng, device=device)
            a1 = sample_uniform_range((0.9, 1.8), (batch_size, channels, 1), rng=rng, device=device)
            a2 = sample_uniform_range((0.8, 1.7), (batch_size, channels, 1), rng=rng, device=device)
            d1 = torch.remainder(hour_f[:, None, :] - c1 + 12.0, 24.0) - 12.0
            d2 = torch.remainder(hour_f[:, None, :] - c2 + 12.0, 24.0) - 12.0
            diurnal_f_amp = sample_uniform_range((0.15, 0.45), (batch_size, channels, 1), rng=rng, device=device)
            diurnal_f_phi = sample_uniform_range((0.0, 2.0 * math.pi), (batch_size, channels, 1), rng=rng, device=device)
            diurnal_f = diurnal_f_amp * torch.cos((2.0 * math.pi / 24.0) * hour_f[:, None, :] - diurnal_f_phi)
            workday_prof = a1 * torch.exp(-0.5 * (d1 / w1).square()) + a2 * torch.exp(-0.5 * (d2 / w2).square()) + diurnal_f

            sun_shift = sample_uniform_range((1.0, 3.0), (batch_size, channels, 1), rng=rng, device=device)
            sun_scale = sample_uniform_range((0.35, 0.70), (batch_size, channels, 1), rng=rng, device=device)
            ds1 = torch.remainder(hour_f[:, None, :] - (c1 + sun_shift) + 12.0, 24.0) - 12.0
            ds2 = torch.remainder(hour_f[:, None, :] - (c2 + 0.5 * sun_shift) + 12.0, 24.0) - 12.0
            sunday_prof = sun_scale * (
                a1 * torch.exp(-0.5 * (ds1 / (w1 * 1.2)).square())
                + a2 * torch.exp(-0.5 * (ds2 / (w2 * 1.15)).square())
                + 0.5 * diurnal_f
            )
            sat_blend = sample_uniform_range((0.30, 0.70), (batch_size, channels, 1), rng=rng, device=device)
            sat_prof = sat_blend * workday_prof + (1.0 - sat_blend) * sunday_prof

            is_sat = (dow == 5)[:, None, :]
            is_sun = (dow == 6)[:, None, :]
            base_prof = torch.where(is_sun, sunday_prof, torch.where(is_sat, sat_prof, workday_prof))

            hol_sign = torch.where(
                torch.rand((batch_size, channels, 1), generator=rng, device=device) < 0.75,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            hol_eff = hol_sign * sample_uniform_range((0.8, 1.8), (batch_size, channels, 1), rng=rng, device=device)
            bridge_eff = hol_eff * sample_uniform_range((0.3, 0.6), (batch_size, channels, 1), rng=rng, device=device)
            profile = (
                base_prof
                + annual_wave
                + hol_eff * is_hol[:, None, :].to(dtype=torch.float32)
                + bridge_eff * is_bridge[:, None, :].to(dtype=torch.float32)
            )
            floor = sample_uniform_range((0.1, 0.5), (batch_size, channels, 1), rng=rng, device=device)
            raw_level = profile + floor
            if self.use_softplus:
                sharpness = 2.0
                det = torch.nn.functional.softplus(sharpness * (raw_level - floor)) / sharpness + floor
            else:
                det = raw_level
        elif self.freq == "D":
            dow_levels = torch.randn((batch_size, channels, 7), generator=rng, device=device) * 0.9
            dow_levels = dow_levels - dow_levels.mean(dim=-1, keepdim=True)
            dow_eff = torch.gather(
                dow_levels, dim=2, index=dow[:, None, :].expand(batch_size, channels, total_len)
            )
            is_hol = _is_holiday_days(days)
            is_bridge = _is_bridge_day(days)
            hol_sign = torch.where(
                torch.rand((batch_size, channels, 1), generator=rng, device=device) < 0.75,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            hol_eff = hol_sign * sample_uniform_range((1.0, 2.2), (batch_size, channels, 1), rng=rng, device=device)
            bridge_eff = hol_eff * sample_uniform_range((0.3, 0.6), (batch_size, channels, 1), rng=rng, device=device)
            det = (
                dow_eff
                + annual_wave
                + hol_eff * is_hol[:, None, :].to(dtype=torch.float32)
                + bridge_eff * is_bridge[:, None, :].to(dtype=torch.float32)
            )
        elif self.freq == "W":
            woy0 = _iso_week_of_year0(days)
            woy_angle = (2.0 * math.pi / 52.1775) * woy0.to(dtype=torch.float32)
            ann_w = ann_cos * torch.cos(woy_angle[:, None, :] - ann_phase)
            hol3 = torch.zeros_like(days, dtype=torch.bool)
            for offset in range(-3, 4):
                hol3 = hol3 | _is_holiday_days(days + offset)
            hol_sign = torch.where(
                torch.rand((batch_size, channels, 1), generator=rng, device=device) < 0.75,
                -torch.ones((1,), device=device),
                torch.ones((1,), device=device),
            )
            hol_eff = hol_sign * sample_uniform_range((1.0, 2.2), (batch_size, channels, 1), rng=rng, device=device)
            det = ann_w + hol_eff * hol3[:, None, :].to(dtype=torch.float32)
        elif self.freq == "ME":
            dim_days = _days_in_month(year, month)
            m_start = days_from_civil(year, month, torch.ones_like(month))
            m_end = days_from_civil(year, month, dim_days)
            bdays = _business_days_in_range(year, m_start, m_end).to(dtype=torch.float32)
            m_angle = (2.0 * math.pi / 12.0) * (month - 1).to(dtype=torch.float32)
            m_amp = sample_uniform_range((0.6, 1.4), (batch_size, channels, 1), rng=rng, device=device)
            m_wave = m_amp * torch.cos(m_angle[:, None, :] - ann_phase)
            bday_slope = sample_uniform_range((0.6, 1.4), (batch_size, channels, 1), rng=rng, device=device)
            det = m_wave + bday_slope * ((bdays[:, None, :] - 21.7) / 1.5)
        else:
            # freq == "QE"
            quarter0 = _floor_div(month - 1, 3)
            q_start_m = quarter0 * 3 + 1
            q_end_m = q_start_m + 2
            q_end_dim = _days_in_month(year, q_end_m)
            q_start = days_from_civil(year, q_start_m, torch.ones_like(q_start_m))
            q_end = days_from_civil(year, q_end_m, q_end_dim)
            bdays = _business_days_in_range(year, q_start, q_end).to(dtype=torch.float32)
            q_angle = (2.0 * math.pi / 4.0) * quarter0.to(dtype=torch.float32)
            q_amp = sample_uniform_range((0.6, 1.4), (batch_size, channels, 1), rng=rng, device=device)
            q_wave = q_amp * torch.cos(q_angle[:, None, :] - ann_phase)
            bday_slope = sample_uniform_range((0.6, 1.4), (batch_size, channels, 1), rng=rng, device=device)
            det = q_wave + bday_slope * ((bdays[:, None, :] - 65.2) / 2.5)

        # Interpolate in float64 and clamp to validated float32 endpoints so float32
        # rounding can never overshoot to |phi| == 1.0 (zero innovation gain).
        phi_f64 = sample_uniform_range(
            self.ar_phi_range,
            (batch_size, channels, 1),
            rng=rng,
            device=device,
            dtype=torch.float64,
        )
        phi = phi_f64.to(dtype=torch.float32).clamp(
            min=self._phi_lo_f32, max=self._phi_hi_f32
        )
        sigma = sample_uniform_range(self.ar_sigma_range, (batch_size, channels, 1), rng=rng, device=device)
        gain = torch.sqrt((1.0 - phi.to(dtype=torch.float64).square()).clamp(min=0.0)).to(
            dtype=phi.dtype
        )
        eps = torch.randn((batch_size, channels, total_len), generator=rng, device=device)
        y0 = sigma.squeeze(-1) * torch.randn((batch_size, channels), generator=rng, device=device)
        residual = blelloch_affine_scan(
            phi.expand(batch_size, channels, total_len),
            sigma * gain * eps,
            y0=y0,
        )  # [B, C, T]
        targets = det + residual  # [B, C, T]
        tgt_contract = ChannelContract.default_univariate(
            batch_size, channels, total_len, device=device
        )

        state.data[self.out_key] = targets
        state.data[self.contract_key] = tgt_contract
        state.meta["calendar_timeline"] = {
            "days_since_epoch": days,
            "seconds_of_day": seconds,
            "timestamps_ns": timestamps_ns,
            "freq_id": freq_id,
        }

        if self.emit_calendar_covariates:
            _emit_calendar_covariates(
                state,
                days=days,
                seconds=seconds,
                freq=self.freq,
                pad_to_max_channels=self.pad_to_max_channels,
                total_len=total_len,
                calendar_out_key=self.calendar_out_key,
                calendar_contract_key=self.calendar_contract_key,
            )

        return state


class CalendarCovariateMergeNode(ProcessNode):
    """Merge synchronized calendar covariates into the covariate branch BEFORE ``CovariateEffectsNode``.

    Appends calendar covariates alongside ``LinkedDriversNode`` / ``CovariateDriversNode``
    outputs, keeping them **out** of ``genuine_indices`` (so ``CovariateEffectsNode``
    never adds a second random effect to ``hour_of_day``), marking them with
    dedicated role ``"calendar_known_future"`` (ID ``5``), preserving full
    ``y["covariate_roles"]`` width alignment for ``VariatePermutationView``,
    and recording ``_calendar_exempt_cov_mask`` so ``CovariateForecastNode``
    never corrupts them even when ``keep_exact_families=()``.
    """

    def __init__(
        self,
        *,
        calendar_key: str = "calendar_covariates",
        calendar_contract_key: str = "calendar_contract",
        covariate_key: str = "covariates",
        covariate_contract_key: str = "covariate_contract",
        link_state_key: str = "_covariate_link_state",
        node_name: str = "CalendarCovariateMergeNode",
    ) -> None:
        super().__init__()
        self.calendar_key = calendar_key
        self.calendar_contract_key = calendar_contract_key
        self.covariate_key = covariate_key
        self.covariate_contract_key = covariate_contract_key
        self.link_state_key = link_state_key
        self.node_name = node_name

    def forward(self, state: ProcessState, *, rng: torch.Generator) -> ProcessState:
        """Append synchronized calendar covariates, contract, role IDs, and exemptions."""
        self._record_seed(state, rng)
        if self.calendar_key not in state.data:
            return state
        if self.calendar_contract_key not in state.data:
            raise ValueError(
                f"{self.node_name} requires '{self.calendar_contract_key}' in state.data."
            )
        cal_x = state.data[self.calendar_key]  # [B, C_cal, T]
        cal_c = state.data[self.calendar_contract_key]
        if not isinstance(cal_c, ChannelContract):
            raise TypeError(
                f"{self.node_name} expects '{self.calendar_contract_key}' to be a ChannelContract."
            )
        cal_c.validate_for_signal(cal_x, name=self.node_name)
        assert cal_c.is_categorical is not None

        batch_size, num_cal, total_len = cal_x.shape
        device = cal_x.device
        cal_names = list(
            state.meta.get(
                "calendar_covariate_names",
                [f"calendar_{idx}" for idx in range(num_cal)],
            )
        )
        cal_role_ids = torch.full(
            (batch_size, num_cal), CALENDAR_ROLE_ID, dtype=torch.int64, device=device
        )

        if self.covariate_key not in state.data:
            if "_shared_origin" in state.data and isinstance(state.data["_shared_origin"], torch.Tensor):
                origin = state.data["_shared_origin"]
            elif "channel_contract" in state.data and isinstance(
                state.data["channel_contract"], ChannelContract
            ):
                origin = state.data["channel_contract"].origin
            else:
                origin = cal_c.origin
            aligned_cal_c = ChannelContract._construct_unchecked(
                channel_mask=cal_c.channel_mask,
                target_mask=cal_c.target_mask,
                known_future_mask=cal_c.known_future_mask,
                is_binary=cal_c.is_binary,
                obs_mask=cal_c.obs_mask,
                origin=origin,
                future_cutoff=cal_c.future_cutoff,
                is_categorical=cal_c.is_categorical,
            )
            state.data[self.covariate_key] = cal_x
            state.data[self.covariate_contract_key] = aligned_cal_c
            cal_ex_early = torch.ones((batch_size, num_cal), dtype=torch.bool, device=device)
            state.data["_calendar_exempt_cov_mask"] = cal_ex_early
            cal_ex_map_e = dict(state.meta.get("_calendar_exempt_cov_mask_by_key", {}))
            cal_ex_map_e[self.covariate_key] = cal_ex_early
            state.meta["_calendar_exempt_cov_mask_by_key"] = cal_ex_map_e
            state.meta["_calendar_exempt_cov_mask_out_key"] = self.covariate_key
            next_src_e = int(state.meta.get("_next_signal_source_id", 0)) + 1
            state.meta["_next_signal_source_id"] = next_src_e
            src_map_e = dict(state.meta.get("_signal_source_id", {}))
            src_map_e[self.covariate_key] = next_src_e
            state.meta["_signal_source_id"] = src_map_e
            tok_map_e = dict(state.meta.get("_signal_source_tokens", {}))
            tok_map_e[self.covariate_key] = [("id", next_src_e)]
            state.meta["_signal_source_tokens"] = tok_map_e
            from .graph import invalidate_fq_if_owner

            invalidate_fq_if_owner(
                state.meta,
                self.covariate_key,
                data=state.data,
                contract_out_key=self.covariate_contract_key,
            )
            early_fam_ids = torch.zeros((batch_size, num_cal), dtype=torch.int64, device=device)
            early_exact = torch.ones((batch_size, num_cal), dtype=torch.bool, device=device)
            early_scales = torch.ones((batch_size, num_cal), dtype=torch.float32, device=device)
            early_periods = torch.zeros((batch_size, num_cal), dtype=torch.int64, device=device)
            early_link: dict[str, Any] = {
                "out_key": self.covariate_key,
                "source_id": next_src_e,
                "roles": [CALENDAR_KNOWN_FUTURE_ROLE] * num_cal,
                "role_ids": cal_role_ids,
                "driver_family_ids": early_fam_ids,
                "driver_family_names": ["calendar_timeline"],
                "exact_mask": early_exact,
                "driver_scales": early_scales,
                "calendar_periods": early_periods,
                "genuine_indices": [],
                "proxy_indices": [],
                "consequence_indices": [],
                "indirect_indices": [],
                "decoy_indices": [],
                "calendar_indices": list(range(num_cal)),
                "matched_decoy_pairs": {},
                "unmatched_decoy_channels": [],
                "confounder_u": None,
                "proxy_target_weights": None,
                "indirect_specs": [],
                "indirect_max_lag": 0,
                "intermediate_base": {},
                "consequence_base": None,
                "consequence_lags": None,
                "consequence_weights": None,
                "consequence_max_lag": 0,
                "_calendar_covariate_key": self.covariate_key,
            }
            state.data[self.link_state_key] = early_link
            ls_by_key_e = dict(state.meta.get("_covariate_link_state_by_key", {}))
            ls_by_key_e[self.covariate_key] = early_link
            state.meta["_covariate_link_state_by_key"] = ls_by_key_e
            dm_by_key_e = dict(state.meta.get("_covariate_driver_meta_by_key", {}))
            dm_by_key_e[self.covariate_key] = {
                "out_key": self.covariate_key,
                "source_id": next_src_e,
                "exact_mask": early_exact,
                "driver_family_ids": early_fam_ids,
                "driver_family_names": ["calendar_timeline"],
                "calendar_periods": early_periods,
                "driver_scales": early_scales,
            }
            state.meta["_covariate_driver_meta_by_key"] = dm_by_key_e
            early_roles: dict[str, Any] = {
                "out_key": self.covariate_key,
                "source_id": next_src_e,
                "role_names": [CALENDAR_KNOWN_FUTURE_ROLE] * num_cal,
                "role_vocab": list(ALL_COVARIATE_ROLES),
                "role_ids": cal_role_ids,
                "calendar_covariate_names": cal_names,
                "calendar_indices": list(range(num_cal)),
            }
            state.meta["covariate_roles"] = early_roles
            rm_by_key_e = dict(state.meta.get("_covariate_roles_by_key", {}))
            rm_by_key_e[self.covariate_key] = dict(early_roles)
            state.meta["_covariate_roles_by_key"] = rm_by_key_e
            state.y["covariate_roles"] = cal_role_ids
            state.meta["_covariate_roles_y_source_id"] = next_src_e
            if isinstance(state.meta.get("_effects_forecast_meta_by_key"), dict):
                fx_ev_e = dict(state.meta["_effects_forecast_meta_by_key"])
                fx_ev_e.pop(self.covariate_key, None)
                state.meta["_effects_forecast_meta_by_key"] = fx_ev_e
            if state.meta.get("_covariate_exact_mask_out_key") == self.covariate_key:
                state.meta["_covariate_exact_mask_out_key"] = "__stale__"
            if state.meta.get("_covariate_exempt_always_mask_out_key") == self.covariate_key:
                state.meta["_covariate_exempt_always_mask_out_key"] = "__stale__"
            return state

        cov_x = state.data[self.covariate_key]  # [B, C_cov, T]
        cov_c = state.data[self.covariate_contract_key]
        if not isinstance(cov_c, ChannelContract):
            raise TypeError(
                f"{self.node_name} expects '{self.covariate_contract_key}' to be a ChannelContract."
            )
        cov_c.validate_for_signal(cov_x, name=self.node_name)
        assert cov_c.is_categorical is not None
        if cov_x.shape[0] != batch_size or cov_x.shape[2] != total_len:
            raise ValueError(
                f"{self.node_name} covariate shape {tuple(cov_x.shape)} incompatible "
                f"with calendar covariates shape {tuple(cal_x.shape)}."
            )
        num_cov = int(cov_x.shape[1])

        ls_by_key_pre = state.meta.get("_covariate_link_state_by_key")
        if (
            isinstance(ls_by_key_pre, dict)
            and self.covariate_key in ls_by_key_pre
            and isinstance(ls_by_key_pre[self.covariate_key], dict)
            and ls_by_key_pre[self.covariate_key].get("__incompatible_roles__")
        ):
            raise ValueError(
                f"{self.node_name} cannot consume '{self.covariate_key}': active upstream branches "
                "have incompatible covariate structural role layouts."
            )

        merged_x = torch.cat([cov_x, cal_x.to(dtype=cov_x.dtype)], dim=1)  # [B, C_cov + C_cal, T]
        merged_c = ChannelContract._construct_unchecked(
            channel_mask=torch.cat([cov_c.channel_mask, cal_c.channel_mask], dim=1),
            target_mask=torch.cat([cov_c.target_mask, cal_c.target_mask], dim=1),
            known_future_mask=torch.cat([cov_c.known_future_mask, cal_c.known_future_mask], dim=1),
            is_binary=torch.cat([cov_c.is_binary, cal_c.is_binary], dim=1),
            obs_mask=torch.cat([cov_c.obs_mask, cal_c.obs_mask], dim=1),
            origin=cov_c.origin,
            future_cutoff=torch.cat([cov_c.future_cutoff, cal_c.future_cutoff], dim=1),
            is_categorical=torch.cat([cov_c.is_categorical, cal_c.is_categorical], dim=1),
        )
        cal_indices = list(range(num_cov, num_cov + num_cal))
        state.data[self.covariate_key] = merged_x
        state.data[self.covariate_contract_key] = merged_c
        prev_cal_ex_map = state.meta.get("_calendar_exempt_cov_mask_by_key")
        prev_cal_ex = (
            prev_cal_ex_map.get(self.covariate_key)
            if isinstance(prev_cal_ex_map, dict)
            else None
        )
        if (
            not isinstance(prev_cal_ex, torch.Tensor)
            and state.meta.get("_calendar_exempt_cov_mask_out_key") == self.covariate_key
        ):
            prev_cal_ex = state.data.get("_calendar_exempt_cov_mask")
        if (
            isinstance(prev_cal_ex, torch.Tensor)
            and prev_cal_ex.dtype == torch.bool
            and prev_cal_ex.shape == (batch_size, num_cov)
        ):
            base_cal_ex = prev_cal_ex.to(device=device, dtype=torch.bool)
        else:
            base_cal_ex = torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device)
        cal_ex_m = torch.cat(
            [
                base_cal_ex,
                torch.ones((batch_size, num_cal), dtype=torch.bool, device=device),
            ],
            dim=1,
        )
        state.data["_calendar_exempt_cov_mask"] = cal_ex_m
        cal_ex_map = dict(prev_cal_ex_map) if isinstance(prev_cal_ex_map, dict) else {}
        cal_ex_map[self.covariate_key] = cal_ex_m
        state.meta["_calendar_exempt_cov_mask_by_key"] = cal_ex_map
        state.meta["_calendar_exempt_cov_mask_out_key"] = self.covariate_key
        src_map_cal = dict(state.meta.get("_signal_source_id", {})) if isinstance(state.meta.get("_signal_source_id"), dict) else {}
        cur_cal_src = src_map_cal.get(self.covariate_key)
        tok_map_cal = dict(state.meta.get("_signal_source_tokens", {})) if isinstance(state.meta.get("_signal_source_tokens"), dict) else {}
        if cur_cal_src is None:
            raw_next_c = state.meta.get("_next_signal_source_id")
            cur_cal_src = (
                int(raw_next_c) if isinstance(raw_next_c, int) and not isinstance(raw_next_c, bool) else 0
            ) + 1
            state.meta["_next_signal_source_id"] = cur_cal_src
            src_map_cal[self.covariate_key] = cur_cal_src
            state.meta["_signal_source_id"] = src_map_cal
            # Preserve any existing composite ancestry tokens (e.g., X3 effects output) (H1 / H2).
            if self.covariate_key not in tok_map_cal:
                tok_map_cal[self.covariate_key] = [("id", cur_cal_src)]
                state.meta["_signal_source_tokens"] = tok_map_cal
        from .graph import invalidate_fq_if_owner

        invalidate_fq_if_owner(
            state.meta,
            self.covariate_key,
            data=state.data,
            contract_out_key=self.covariate_contract_key,
        )
        cur_cal_toks = (
            sorted(set(tok_map_cal[self.covariate_key]))
            if self.covariate_key in tok_map_cal
            else None
        )
        # Preserve prior forecast_noised_mask entries on pre-existing channels when appending calendar cols (M2 / L2).
        raw_fn_cal = state.meta.get("_forecast_noised_mask_by_key")
        if isinstance(raw_fn_cal, dict) and self.covariate_key in raw_fn_cal:
            fn_ev_c = dict(raw_fn_cal)
            old_fn_e = raw_fn_cal[self.covariate_key]
            if (
                isinstance(old_fn_e, dict)
                and isinstance(old_fn_e.get("mask"), torch.Tensor)
                and old_fn_e["mask"].shape == (batch_size, num_cov)
                and (
                    "source_tokens" not in old_fn_e
                    or cur_cal_toks is None
                    or sorted(set(old_fn_e["source_tokens"])) == cur_cal_toks
                )
            ):
                new_fn_e: dict[str, Any] = {
                    "mask": torch.cat(
                        [
                            old_fn_e["mask"].to(device=device, dtype=torch.bool),
                            torch.zeros((batch_size, num_cal), dtype=torch.bool, device=device),
                        ],
                        dim=1,
                    )
                }
                if cur_cal_toks is not None:
                    new_fn_e["source_tokens"] = list(cur_cal_toks)
                fn_ev_c[self.covariate_key] = new_fn_e
            else:
                fn_ev_c.pop(self.covariate_key, None)
            state.meta["_forecast_noised_mask_by_key"] = fn_ev_c

        def _cal_meta_valid(entry: Any, *, role_check: bool = False) -> bool:
            if not isinstance(entry, dict):
                return False
            if entry.get("out_key") not in (None, self.covariate_key):
                return False
            if "source_id" in entry and cur_cal_src is not None and int(entry["source_id"]) != int(cur_cal_src):
                return False
            if "source_tokens" in entry and cur_cal_toks is not None and sorted(set(entry["source_tokens"])) != cur_cal_toks:
                return False
            if role_check:
                r_ids = entry.get("role_ids")
                if isinstance(r_ids, torch.Tensor) and (r_ids.ndim != 2 or tuple(r_ids.shape) != (batch_size, num_cov)):
                    return False
                r_names = entry.get("role_names")
                if isinstance(r_names, (list, tuple)) and len(r_names) != num_cov:
                    return False
                r_list = entry.get("roles")
                if isinstance(r_list, (list, tuple)) and len(r_list) != num_cov:
                    return False
                ex_m = entry.get("exact_mask")
                if isinstance(ex_m, torch.Tensor) and (ex_m.ndim != 2 or tuple(ex_m.shape) != (batch_size, num_cov)):
                    return False
                df_ids = entry.get("driver_family_ids")
                if isinstance(df_ids, torch.Tensor) and (df_ids.ndim != 2 or tuple(df_ids.shape) != (batch_size, num_cov)):
                    return False
            else:
                ex_m = entry.get("exact_mask")
                if isinstance(ex_m, torch.Tensor) and (ex_m.ndim != 2 or tuple(ex_m.shape) != (batch_size, num_cov)):
                    return False
                df_ids = entry.get("driver_family_ids")
                if isinstance(df_ids, torch.Tensor) and (df_ids.ndim != 2 or tuple(df_ids.shape) != (batch_size, num_cov)):
                    return False
            return True

        ls_by_key_raw = state.meta.get("_covariate_link_state_by_key")
        cand_legacy = state.data.get(self.link_state_key)
        legacy_valid = _cal_meta_valid(cand_legacy, role_check=True)
        has_keyed_ls = isinstance(ls_by_key_raw, dict) and self.covariate_key in ls_by_key_raw
        cand_keyed = ls_by_key_raw[self.covariate_key] if has_keyed_ls else None
        prefer_keyed = has_keyed_ls and (
            self.link_state_key == "_covariate_link_state"
            or (isinstance(cand_keyed, dict) and bool(cand_keyed.get("_prefer_keyed_over_legacy")))
            or not legacy_valid
        )
        if prefer_keyed:
            raw_link = cand_keyed if _cal_meta_valid(cand_keyed, role_check=True) else None
        else:
            raw_link = cand_legacy if legacy_valid else None
        if isinstance(raw_link, dict):
            link_copy = dict(raw_link)
            prev_roles = list(raw_link["roles"])
            prev_role_ids = raw_link["role_ids"]
            prev_fam_ids = raw_link["driver_family_ids"]
            prev_fam_names = list(raw_link["driver_family_names"])
            prev_exact = raw_link["exact_mask"]
            prev_scales = raw_link.get("driver_scales")
            prev_periods = raw_link.get("calendar_periods")
            if "calendar_timeline" in prev_fam_names:
                cal_fam_id = prev_fam_names.index("calendar_timeline")
            else:
                cal_fam_id = len(prev_fam_names)
                prev_fam_names.append("calendar_timeline")
            link_copy["roles"] = [*prev_roles, *([CALENDAR_KNOWN_FUTURE_ROLE] * num_cal)]
            link_copy["role_ids"] = torch.cat([prev_role_ids, cal_role_ids], dim=1)
            link_copy["driver_family_ids"] = torch.cat(
                [prev_fam_ids, torch.full((batch_size, num_cal), cal_fam_id, dtype=torch.int64, device=device)],
                dim=1,
            )
            link_copy["driver_family_names"] = prev_fam_names
            link_copy["exact_mask"] = torch.cat(
                [prev_exact, torch.ones((batch_size, num_cal), dtype=torch.bool, device=device)],
                dim=1,
            )
            if isinstance(prev_scales, torch.Tensor):
                link_copy["driver_scales"] = torch.cat(
                    [prev_scales, torch.ones((batch_size, num_cal), dtype=prev_scales.dtype, device=device)],
                    dim=1,
                )
            if isinstance(prev_periods, torch.Tensor):
                link_copy["calendar_periods"] = torch.cat(
                    [prev_periods, torch.zeros((batch_size, num_cal), dtype=prev_periods.dtype, device=device)],
                    dim=1,
                )
            link_copy["calendar_indices"] = [
                *list(raw_link.get("calendar_indices", [])),
                *cal_indices,
            ]
            link_copy["_calendar_covariate_key"] = self.covariate_key
            link_copy["source_id"] = int(cur_cal_src)
            state.data[self.link_state_key] = link_copy
        else:
            dm_by_key = state.meta.get("_covariate_driver_meta_by_key")
            if isinstance(dm_by_key, dict) and self.covariate_key in dm_by_key:
                cand_dm = dm_by_key[self.covariate_key]
                drv_meta = cand_dm if _cal_meta_valid(cand_dm) else {}
            else:
                cand_dm = state.data.get("_covariate_driver_meta")
                drv_meta = cand_dm if _cal_meta_valid(cand_dm) else {}
            raw_prev_names = list(drv_meta.get("driver_family_names", []))
            if not raw_prev_names and "driver_family_ids" not in drv_meta:
                prev_fam_names = ["unknown"]
            else:
                prev_fam_names = raw_prev_names
            prev_fam_ids = drv_meta.get(
                "driver_family_ids",
                torch.zeros((batch_size, num_cov), dtype=torch.int64, device=device),
            )
            if "calendar_timeline" in prev_fam_names:
                cal_fam_id = prev_fam_names.index("calendar_timeline")
            else:
                cal_fam_id = len(prev_fam_names)
                prev_fam_names.append("calendar_timeline")
            prev_exact = drv_meta.get(
                "exact_mask",
                torch.zeros((batch_size, num_cov), dtype=torch.bool, device=device),
            )
            prev_scales = drv_meta.get(
                "driver_scales",
                torch.ones((batch_size, num_cov), dtype=torch.float32, device=device),
            )
            prev_periods = drv_meta.get(
                "calendar_periods",
                torch.zeros((batch_size, num_cov), dtype=torch.int64, device=device),
            )
            role_ids_all = torch.cat(
                [torch.zeros((batch_size, num_cov), dtype=torch.int64, device=device), cal_role_ids],
                dim=1,
            )
            synth_link: dict[str, Any] = {
                "roles": [*["genuine_driver"] * num_cov, *([CALENDAR_KNOWN_FUTURE_ROLE] * num_cal)],
                "role_ids": role_ids_all,
                "driver_family_ids": torch.cat(
                    [prev_fam_ids, torch.full((batch_size, num_cal), cal_fam_id, dtype=torch.int64, device=device)],
                    dim=1,
                ),
                "driver_family_names": prev_fam_names,
                "exact_mask": torch.cat(
                    [prev_exact, torch.ones((batch_size, num_cal), dtype=torch.bool, device=device)],
                    dim=1,
                ),
                "driver_scales": torch.cat(
                    [prev_scales, torch.ones((batch_size, num_cal), dtype=prev_scales.dtype, device=device)],
                    dim=1,
                ),
                "calendar_periods": torch.cat(
                    [prev_periods, torch.zeros((batch_size, num_cal), dtype=prev_periods.dtype, device=device)],
                    dim=1,
                ),
                "genuine_indices": list(range(num_cov)),
                "proxy_indices": [],
                "consequence_indices": [],
                "indirect_indices": [],
                "decoy_indices": [],
                "calendar_indices": cal_indices,
                "matched_decoy_pairs": {},
                "unmatched_decoy_channels": [],
                "confounder_u": None,
                "proxy_target_weights": None,
                "indirect_specs": [],
                "indirect_max_lag": 0,
                "intermediate_base": {},
                "consequence_base": None,
                "consequence_lags": None,
                "consequence_weights": None,
                "consequence_max_lag": 0,
                "_calendar_covariate_key": self.covariate_key,
            }
            if "cat_max_classes" in drv_meta:
                synth_link["cat_max_classes"] = int(drv_meta["cat_max_classes"])
            synth_link["source_id"] = int(cur_cal_src)
            synth_link["out_key"] = self.covariate_key
            state.data[self.link_state_key] = synth_link

        resolved_link = state.data[self.link_state_key]
        if isinstance(resolved_link, dict):
            resolved_link.setdefault("out_key", self.covariate_key)
            ls_by_key_out = dict(state.meta.get("_covariate_link_state_by_key", {}))
            ls_by_key_out[self.covariate_key] = resolved_link
            state.meta["_covariate_link_state_by_key"] = ls_by_key_out
            dm_by_key_out = dict(state.meta.get("_covariate_driver_meta_by_key", {}))
            dm_merged: dict[str, Any] = {
                "out_key": self.covariate_key,
                "exact_mask": resolved_link["exact_mask"],
                "driver_family_ids": resolved_link["driver_family_ids"],
                "driver_family_names": list(resolved_link["driver_family_names"]),
                "calendar_periods": resolved_link.get("calendar_periods"),
                "driver_scales": resolved_link.get("driver_scales"),
            }
            if "cat_max_classes" in resolved_link:
                dm_merged["cat_max_classes"] = int(resolved_link["cat_max_classes"])
            dm_merged["source_id"] = int(resolved_link.get("source_id", cur_cal_src))
            dm_by_key_out[self.covariate_key] = dm_merged
            state.meta["_covariate_driver_meta_by_key"] = dm_by_key_out
        rm_by_key = state.meta.get("_covariate_roles_by_key")
        if isinstance(rm_by_key, dict) and self.covariate_key in rm_by_key:
            cand_rm = rm_by_key[self.covariate_key]
            roles_meta = dict(cand_rm) if _cal_meta_valid(cand_rm, role_check=True) else {}
        else:
            cand_rm = state.meta.get("covariate_roles")
            roles_meta = dict(cand_rm) if _cal_meta_valid(cand_rm, role_check=True) else {}
        if roles_meta:
            roles_meta["role_vocab"] = list(ALL_COVARIATE_ROLES)
            roles_meta["role_names"] = [
                *list(roles_meta.get("role_names", [])),
                *([CALENDAR_KNOWN_FUTURE_ROLE] * num_cal),
            ]
            if isinstance(roles_meta.get("role_ids"), torch.Tensor):
                roles_meta["role_ids"] = torch.cat([roles_meta["role_ids"], cal_role_ids], dim=1)
            if isinstance(roles_meta.get("driver_family_ids"), torch.Tensor):
                fam_names_m = list(roles_meta.get("driver_family_names", []))
                if "calendar_timeline" in fam_names_m:
                    cf_id = fam_names_m.index("calendar_timeline")
                else:
                    cf_id = len(fam_names_m)
                    fam_names_m.append("calendar_timeline")
                roles_meta["driver_family_names"] = fam_names_m
                roles_meta["driver_family_ids"] = torch.cat(
                    [
                        roles_meta["driver_family_ids"],
                        torch.full((batch_size, num_cal), cf_id, dtype=torch.int64, device=device),
                    ],
                    dim=1,
                )
            if isinstance(roles_meta.get("calendar_periods"), torch.Tensor):
                roles_meta["calendar_periods"] = torch.cat(
                    [
                        roles_meta["calendar_periods"],
                        torch.zeros((batch_size, num_cal), dtype=torch.int64, device=device),
                    ],
                    dim=1,
                )
            if isinstance(roles_meta.get("uncoupled_calendar_mask"), torch.Tensor):
                roles_meta["uncoupled_calendar_mask"] = torch.cat(
                    [
                        roles_meta["uncoupled_calendar_mask"],
                        torch.zeros((batch_size, num_cal), dtype=torch.bool, device=device),
                    ],
                    dim=1,
                )
            roles_meta["out_key"] = self.covariate_key
            roles_meta["calendar_indices"] = cal_indices
            roles_meta["calendar_covariate_names"] = cal_names
            state.meta["covariate_roles"] = roles_meta
        else:
            roles_meta = {
                "out_key": self.covariate_key,
                "role_names": list(resolved_link["roles"]),
                "role_vocab": list(ALL_COVARIATE_ROLES),
                "role_ids": resolved_link["role_ids"],
                "driver_family_names": list(resolved_link["driver_family_names"]),
                "driver_family_ids": resolved_link["driver_family_ids"],
                "calendar_indices": cal_indices,
                "calendar_covariate_names": cal_names,
            }
            state.meta["covariate_roles"] = roles_meta
        if cur_cal_src is not None:
            roles_meta["source_id"] = int(cur_cal_src)
        rm_by_key_out = dict(state.meta.get("_covariate_roles_by_key", {}))
        rm_by_key_out[self.covariate_key] = dict(roles_meta)
        state.meta["_covariate_roles_by_key"] = rm_by_key_out
        if isinstance(state.meta.get("_effects_forecast_meta_by_key"), dict):
            fx_ev_m = dict(state.meta["_effects_forecast_meta_by_key"])
            fx_ev_m.pop(self.covariate_key, None)
            state.meta["_effects_forecast_meta_by_key"] = fx_ev_m
        if state.meta.get("_covariate_exact_mask_out_key") == self.covariate_key:
            state.meta["_covariate_exact_mask_out_key"] = "__stale__"
        if state.meta.get("_covariate_exempt_always_mask_out_key") == self.covariate_key:
            state.meta["_covariate_exempt_always_mask_out_key"] = "__stale__"

        emit_role_label = bool(
            roles_meta.get("emit_role_label", resolved_link.get("emit_role_label", True))
        )
        src_map_cal = state.meta.get("_signal_source_id", {})
        cur_cal_src = src_map_cal.get(self.covariate_key) if isinstance(src_map_cal, dict) else None
        y_src_cal = state.meta.get("_covariate_roles_y_source_id")
        y_matches_cal = (
            "covariate_roles" in state.y
            and isinstance(state.y["covariate_roles"], torch.Tensor)
            and state.y["covariate_roles"].shape == (batch_size, num_cov)
            and (y_src_cal is None or cur_cal_src is None or int(y_src_cal) == int(cur_cal_src))
        )
        if y_matches_cal:
            state.y["covariate_roles"] = torch.cat([state.y["covariate_roles"], cal_role_ids], dim=1)
            if cur_cal_src is not None:
                state.meta["_covariate_roles_y_source_id"] = int(cur_cal_src)
        elif emit_role_label:
            state.y["covariate_roles"] = state.meta["covariate_roles"]["role_ids"]
            if cur_cal_src is not None:
                state.meta["_covariate_roles_y_source_id"] = int(cur_cal_src)
        return state
