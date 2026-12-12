"""7 个内部接口（任务书第 4 章接口清单）。build_registry() 按清单顺序注册并核对名称。"""

from __future__ import annotations

from . import asr, avatar, evaluation, kb, session, tts
from .registry import EXPECTED_INTERFACES, InterfaceRegistry, InterfaceSpec


def build_registry() -> InterfaceRegistry:
    specs: dict[str, InterfaceSpec] = {
        s.name: s for s in (asr.SPEC, *kb.SPECS, tts.SPEC, avatar.SPEC, session.SPEC, evaluation.SPEC)
    }
    if set(specs) != set(EXPECTED_INTERFACES):
        raise RuntimeError(f"接口清单与任务书不一致：实际 {sorted(specs)}，应为 {list(EXPECTED_INTERFACES)}")
    registry = InterfaceRegistry()
    for name in EXPECTED_INTERFACES:
        registry.register(specs[name])
    return registry


__all__ = ["EXPECTED_INTERFACES", "InterfaceRegistry", "build_registry"]
