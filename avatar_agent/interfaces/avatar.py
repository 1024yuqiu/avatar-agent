"""avatar_set_state：状态机入口，按转移配置做合法性与最小驻留校验。

运行时的权威状态机在前端（第三期，JS）；后端这份是读同一配置的影子实现，
用于评测无界面运行、状态时间线记录与时序抽查。两边行为以场景用例对齐。
"""

from __future__ import annotations

from typing import Any

from ..contracts import ErrorCode, ServiceError
from ..statemachine import STATES
from ..statemachine.config import FORCE_EVENT
from .registry import Field, InterfaceSpec


def _handler(ctx: Any, p: dict[str, Any]) -> dict[str, Any]:
    target, event = p["target_state"], p["reason_event"]
    if target not in STATES:
        raise ServiceError(ErrorCode.UNKNOWN_STATE, f"目标状态不合法：{target}", {"allowed": list(STATES)})
    svc = ctx.avatar
    with svc.lock:
        m = svc.machine
        if event not in m.cfg.events:
            raise ServiceError(ErrorCode.UNKNOWN_EVENT, f"未声明的事件：{event}",
                               {"declared": sorted(m.cfg.events)})
        now = svc.now_ms()
        # 只结算早于 now 的定时器：恰好在 now 到点的定时器要排在本事件之后（同毫秒外部事件优先，
        # 与 engine.dispatch 及时序用例 18 同一约定）。先前这里用 advance(now)，会让同刻到点的
        # speaking_silence 抢在 playback_end 前面落成 playback_stalled。
        m.settle_before(now)
        previous = m.state
        rejected = None
        if event != FORCE_EVENT:
            t = m.cfg.lookup(m.state, event)
            if t is not None and t.to_state != target:
                rejected = f"按转移表 {t.id}，{m.state} 收到 {event} 应切到 {t.to_state}，不是 {target}"
            elif t is None and event in m.cfg.states[m.state].handles and target != m.state:
                rejected = f"{event} 在 {m.state} 只是状态内事件，不换状态"
        if rejected is not None:
            outcome, result = "rejected", None
            m.advance(now)  # 被拒的请求不改状态；同刻到点的定时器照常在它之后结算
        else:
            result = m.dispatch(event, now, target if event == FORCE_EVENT else None)
            outcome = result.outcome
        return {
            "outcome": outcome,
            "accepted": outcome in ("applied", "deferred", "handled"),
            "requested_target": target,
            "reason_event": event,
            "previous_state": previous,
            "current_state": m.state,
            "effective_at_ms": None if result is None else result.effective_at_ms,
            "transition_id": None if result is None else result.transition_id,
            "rule": None if result is None else result.rule,
            "superseded": None if result is None else result.superseded,
            "effects": [] if result is None else list(result.effects),
            "rejected_reason": rejected,
            "server_time_ms": now,
            "snapshot": m.snapshot(),
        }


SPEC = InterfaceSpec(
    name="avatar_set_state",
    summary="请求切换数字人状态：按转移表与最小驻留校验后立即生效、顺延生效或拒绝",
    mode="unary",
    inputs=(
        Field("target_state", "string", required=True, description="目标状态：" + " / ".join(STATES)),
        Field("reason_event", "string", required=True,
              description="触发事件（状态机配置 events 中声明的名称）；force_state 表示控制台强制切换"),
    ),
    input_rules=("非 force_state 事件时，target_state 必须与转移表里该事件的终点一致，否则 outcome=rejected",),
    outputs=(
        Field("outcome", "string", required=True, description="处理结果",
              enum=("applied", "deferred", "handled", "ignored", "rejected")),
        Field("accepted", "boolean", required=True, description="applied / deferred / handled 为 true"),
        Field("requested_target", "string", required=True, description="请求的目标状态"),
        Field("reason_event", "string", required=True, description="触发事件"),
        Field("previous_state", "string", required=True, description="处理前状态"),
        Field("current_state", "string", required=True, description="处理后状态（deferred 时仍是旧状态）"),
        Field("effective_at_ms", "integer", required=True, nullable=True,
              description="生效时刻（服务端单调时钟）；deferred 时播放器按此时刻起播"),
        Field("transition_id", "string", required=True, nullable=True, description="命中的转移编号 Txx"),
        Field("rule", "string", required=True, nullable=True, description="转移依据（含硬规则编号）"),
        Field("superseded", "string", required=True, nullable=True, description="被本次覆盖的挂起事件"),
        Field("effects", "array", required=True,
              description="切换生效时前端要执行的清理动作（stop_playback / abort_requests / mark_truncated）"),
        Field("rejected_reason", "string", required=True, nullable=True, description="rejected 时的原因"),
        Field("server_time_ms", "integer", required=True, description="服务端处理时刻"),
        Field("snapshot", "object", required=True, description="状态机快照：state / pending / timers"),
    ),
    errors=(ErrorCode.INVALID_INPUT, ErrorCode.UNKNOWN_STATE, ErrorCode.UNKNOWN_EVENT, ErrorCode.INTERNAL),
    handler=_handler,
    example_input={"target_state": "listening", "reason_event": "user_speech_start"},
    implementation="参考实现：读 web/config/avatar-state-machine.json，校验逻辑为真实逻辑（非桩）",
    notes="ignored 不是错误：越序或闭麦期间的事件按设计丢弃并记日志。",
)
