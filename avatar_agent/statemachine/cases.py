"""时序场景用例回放：逐条用例新建状态机、按时间投递事件、核对结果。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import StateMachineConfig
from .engine import AvatarStateMachine, StateMachineError

_EXPECT_KEYS = ("outcome", "state", "effective_at_ms", "superseded", "transition_id", "effects")


@dataclass(frozen=True)
class CaseResult:
    name: str
    passed: bool
    detail: str


def load_cases(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "avatar-state-machine-cases":
        raise ValueError('用例文件 schema 必须为 "avatar-state-machine-cases"')
    if not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("用例文件 cases 不能为空")
    return data


def run_case(cfg: StateMachineConfig, case: dict[str, Any]) -> CaseResult:
    name = case.get("name", "<未命名>")
    sm = AvatarStateMachine(cfg, start_ms=0)
    for i, step in enumerate(case.get("steps", []), start=1):
        at = step["at"]
        expect = step.get("expect", {})
        unknown = set(expect) - set(_EXPECT_KEYS)
        if unknown:
            return CaseResult(name, False, f"第 {i} 步 expect 含未知键 {sorted(unknown)}")
        try:
            if "event" in step:
                res = sm.dispatch(step["event"], at, step.get("target")).to_dict()
                res["effects"] = list(res["effects"])
            else:
                sm.advance(at)
                res = {}
        except StateMachineError as exc:
            return CaseResult(name, False, f"第 {i} 步抛错：{exc}")
        for key, want in expect.items():
            got = sm.state if key == "state" else res.get(key)
            if got != want:
                what = step.get("event", "推进时钟")
                return CaseResult(name, False, f"第 {i} 步（t={at}，{what}）{key} 期望 {want!r}，实际 {got!r}")
    if "expect_path" in case:
        path = [cfg.initial_state] + [r.to_state for r in sm.history]
        if path != case["expect_path"]:
            return CaseResult(name, False, f"状态路径期望 {case['expect_path']}，实际 {path}")
    if "expect_last_effects" in case:
        got = list(sm.history[-1].effects) if sm.history else []
        if got != case["expect_last_effects"]:
            return CaseResult(name, False, f"最后一次切换的清理动作期望 {case['expect_last_effects']}，实际 {got}")
    return CaseResult(name, True, f"{len(case.get('steps', []))} 步")


def run_cases(cfg: StateMachineConfig, cases_doc: dict[str, Any]) -> list[CaseResult]:
    want = cases_doc.get("config_version")
    if want != cfg.version:
        return [CaseResult("用例与配置版本一致", False, f"用例 config_version={want!r}，配置 version={cfg.version!r}")]
    return [run_case(cfg, case) for case in cases_doc["cases"]]
