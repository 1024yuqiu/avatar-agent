"""每问成本折算：LLM 按 token × 单价（区分缓存命中、高峰/非高峰时段），TTS 按字符 × 单价，ASR 本地 CPU 记 0。

单价全部来自配置（.env），代码里不写死任何价格；评测报告把所用单价与来源原样列出。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any


class PeakHoursError(ValueError):
    pass


@dataclass(frozen=True)
class PeakHours:
    tz: timezone
    weekdays: frozenset[int]          # ISO 星期：1=周一 … 7=周日
    ranges: tuple[tuple[int, int], ...]  # [起, 止) 小时

    def is_peak(self, ts: float) -> bool:
        dt = datetime.fromtimestamp(ts, self.tz)
        return dt.isoweekday() in self.weekdays and any(a <= dt.hour < b for a, b in self.ranges)


def parse_peak_hours(spec: str) -> PeakHours:
    """格式：+08:00|1-5|09-12,14-18（UTC 偏移 | ISO 星期范围 | 小时段，左闭右开）。"""
    try:
        off, days, hours = (x.strip() for x in spec.split("|"))
        sign = -1 if off.startswith("-") else 1
        hh, mm = off.lstrip("+-").split(":")
        tz = timezone(sign * timedelta(hours=int(hh), minutes=int(mm)))
        d0, d1 = (int(x) for x in days.split("-"))
        ranges = tuple(tuple(int(x) for x in r.split("-")) for r in hours.split(","))
    except ValueError as exc:
        raise PeakHoursError(f"{spec!r}（应形如 +08:00|1-5|09-12,14-18）") from exc
    if not (1 <= d0 <= d1 <= 7) or any(len(r) != 2 or not (0 <= r[0] < r[1] <= 24) for r in ranges):
        raise PeakHoursError(f"{spec!r}（星期 1–7、小时 0–24 且起小于止）")
    return PeakHours(tz, frozenset(range(d0, d1 + 1)), ranges)  # type: ignore[arg-type]


def llm_cost(settings: Any, usage: dict[str, Any]) -> dict[str, Any]:
    """返回 {"yuan": 实际时段折算, "yuan_peak": 按高峰价折算（上限口径）, "peak": 是否高峰}。"""
    hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    miss = int(usage.get("prompt_cache_miss_tokens") if usage.get("prompt_cache_miss_tokens") is not None
               else prompt - hit)
    out = int(usage.get("completion_tokens") or 0)
    base = (miss * settings.llm_price_input_per_1k_tokens + hit * settings.llm_price_cache_hit_per_1k_tokens
            + out * settings.llm_price_output_per_1k_tokens) / 1000
    peak = True
    if settings.llm_price_peak_hours and usage.get("started_at"):
        peak = parse_peak_hours(settings.llm_price_peak_hours).is_peak(float(usage["started_at"]))
    factor = 1.0 if peak else settings.llm_price_offpeak_factor
    return {"yuan": base * factor, "yuan_peak": base, "peak": peak}


def tts_cost(settings: Any, chars: int) -> float:
    return chars * settings.tts_price_per_1k_chars / 1000
