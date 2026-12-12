"""状态机参考实现（纯逻辑、时钟由调用方注入，便于确定性回放）。

用途：
- 后端 avatar_set_state 的影子状态机（记录状态时间线，供时序抽查与评测无界面运行）。
- 场景用例回放：web/config/avatar-state-machine.cases.json 里的时序用例由它执行；
  第三期前端 JS 状态机必须跑通同一份用例，两边行为以用例为准对齐。

语义要点（详见 docs/architecture.md 6.4–6.7）：
- 常规事件受「当前状态最小驻留」约束：驻留未满则挂起为待生效转移（pending），到点生效；
  挂起期间再来一个合法常规事件，后者覆盖前者（记 superseded）。
- bypass_dwell 事件（打断、重置、强制切换）立即生效并清掉挂起转移。
- 不在转移表、也不在本状态 handles 里的事件一律忽略（记 ignored），不报错。
- 定时器在进入状态时按 start_on 布防，状态内事件可重新布防或取消；离开状态全部撤防。
- 同一毫秒：挂起转移先结算；外部事件先于恰好同刻到点的定时器；多个定时器同刻到点按声明顺序。
- 每次切换带上转移的清理动作 effects（停播、中止请求、标注截断），由前端在切换生效时执行。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import ENTRY_TRIGGER, FORCE_EVENT, STATES, StateMachineConfig, TimerDef, Transition


class StateMachineError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code  # UNKNOWN_EVENT / UNKNOWN_STATE / INVALID_INPUT


@dataclass(frozen=True)
class TransitionRecord:
    at_ms: int
    requested_at_ms: int
    from_state: str
    to_state: str
    event: str
    transition_id: str | None
    forced: bool
    effects: tuple[str, ...] = ()


@dataclass(frozen=True)
class DispatchResult:
    outcome: str  # applied / deferred / handled / ignored
    event: str
    from_state: str
    state: str  # 本次处理后的当前状态
    to_state: str | None
    effective_at_ms: int | None
    transition_id: str | None
    rule: str | None
    superseded: str | None = None
    effects: tuple[str, ...] = ()  # 切换生效时执行；deferred 时到 effective_at_ms 才执行

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _Pending:
    transition: Transition
    due_ms: int
    requested_at_ms: int


class AvatarStateMachine:
    def __init__(self, cfg: StateMachineConfig, start_ms: int = 0):
        self.cfg = cfg
        self.now_ms = start_ms
        self.state = cfg.initial_state
        self.entered_at_ms = start_ms
        self.pending: _Pending | None = None
        self.timers: dict[str, tuple[int, TimerDef]] = {}
        self.history: list[TransitionRecord] = []
        self._arm_entry_timers(via=None, at_ms=start_ms)

    # ------------------------------------------------------------ 对外

    def dispatch(self, event: str, now_ms: int, target: str | None = None) -> DispatchResult:
        """同一毫秒的处理顺序：先结算到期的挂起转移与「早于 now」的定时器，再处理本事件，
        最后结算恰好在 now 到点、且仍布防着的定时器。即外部事件优先于同刻到点的定时器。"""
        self._advance(now_ms, timers_at_now=False)
        result = self._handle(event, now_ms, target)
        self._advance(now_ms, timers_at_now=True)
        return result

    def advance(self, now_ms: int) -> list[TransitionRecord]:
        """把时钟推进到 now_ms，按时间顺序结算到期的挂起转移与定时器。"""
        return self._advance(now_ms, timers_at_now=True)

    def settle_before(self, now_ms: int) -> list[TransitionRecord]:
        """外部事件到达前的结算：只结算早于 now_ms 的定时器（挂起转移到点即结算），
        恰好在 now_ms 到点的定时器留给事件之后，保持「同毫秒外部事件优先」。"""
        return self._advance(now_ms, timers_at_now=False)

    def _advance(self, now_ms: int, timers_at_now: bool) -> list[TransitionRecord]:
        """同刻排序：挂起转移先于定时器；多个定时器同刻到点按配置中的声明顺序。"""
        if now_ms < self.now_ms:
            raise StateMachineError("INVALID_INPUT", f"时间不能倒流：{now_ms} < {self.now_ms}")
        start = len(self.history)
        order = {tm.name: i for i, tm in enumerate(self.cfg.states[self.state].timers)}
        while True:
            due, which, rank = None, None, None
            if self.pending is not None and self.pending.due_ms <= now_ms:
                due, which, rank = self.pending.due_ms, "@pending", -1
            for name, (deadline, _) in self.timers.items():
                if deadline > now_ms or (deadline == now_ms and not timers_at_now):
                    continue
                key = (deadline, order.get(name, 0))
                if due is None or key < (due, rank):
                    due, which, rank = deadline, name, order.get(name, 0)
            if due is None:
                break
            self.now_ms = due
            if which == "@pending":
                p = self.pending
                assert p is not None
                self._apply(p.transition.to_state, p.transition.event, due, p.transition, p.requested_at_ms)
            else:
                _, tm = self.timers.pop(which)
                self._handle(tm.emit, due, None)
            order = {tm.name: i for i, tm in enumerate(self.cfg.states[self.state].timers)}
        self.now_ms = now_ms
        return self.history[start:]

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "label": self.cfg.states[self.state].label,
            "entered_at_ms": self.entered_at_ms,
            "now_ms": self.now_ms,
            "pending": None if self.pending is None else {
                "to_state": self.pending.transition.to_state,
                "event": self.pending.transition.event,
                "effective_at_ms": self.pending.due_ms,
            },
            "timers": {name: deadline for name, (deadline, _) in sorted(self.timers.items())},
        }

    # ------------------------------------------------------------ 内部

    def _handle(self, event: str, at_ms: int, target: str | None) -> DispatchResult:
        if event not in self.cfg.events:
            raise StateMachineError("UNKNOWN_EVENT", f"未声明的事件：{event}")
        frm = self.state

        if event == FORCE_EVENT:
            if target not in STATES:
                raise StateMachineError("UNKNOWN_STATE", f"强制切换的目标状态不合法：{target!r}")
            effects = self.cfg.events[FORCE_EVENT].effects
            self._apply(target, event, at_ms, None, at_ms, forced=True, effects=effects)
            return DispatchResult("applied", event, frm, self.state, target, at_ms, None, "控制台强制切换",
                                  effects=effects)

        t = self.cfg.lookup(frm, event)
        if t is None:
            if event in self.cfg.states[frm].handles:
                self._on_in_state_event(event, at_ms)
                return DispatchResult("handled", event, frm, self.state, None, None, None, None)
            return DispatchResult("ignored", event, frm, self.state, None, None, None, None)

        if self.cfg.events[event].bypass_dwell:
            self._apply(t.to_state, event, at_ms, t, at_ms)
            return DispatchResult("applied", event, frm, self.state, t.to_state, at_ms, t.id, t.rule,
                                  effects=t.effects)

        due = self.entered_at_ms + self.cfg.states[frm].min_dwell_ms
        if due <= at_ms and self.pending is None:
            self._apply(t.to_state, event, at_ms, t, at_ms)
            return DispatchResult("applied", event, frm, self.state, t.to_state, at_ms, t.id, t.rule,
                                  effects=t.effects)

        superseded = self.pending.transition.event if self.pending is not None else None
        effective = max(due, at_ms)
        self.pending = _Pending(t, effective, at_ms)
        return DispatchResult("deferred", event, frm, self.state, t.to_state, effective, t.id, t.rule, superseded,
                              t.effects)

    def _apply(
        self,
        to_state: str,
        event: str,
        at_ms: int,
        t: Transition | None,
        requested_at_ms: int,
        forced: bool = False,
        effects: tuple[str, ...] | None = None,
    ) -> None:
        self.history.append(TransitionRecord(
            at_ms=at_ms,
            requested_at_ms=requested_at_ms,
            from_state=self.state,
            to_state=to_state,
            event=event,
            transition_id=None if t is None else t.id,
            forced=forced,
            effects=effects if effects is not None else (() if t is None else t.effects),
        ))
        self.state = to_state
        self.entered_at_ms = at_ms
        self.pending = None
        self.timers.clear()
        self._arm_entry_timers(via=event, at_ms=at_ms)

    def _arm_entry_timers(self, via: str | None, at_ms: int) -> None:
        for tm in self.cfg.states[self.state].timers:
            if ENTRY_TRIGGER in tm.start_on or (via is not None and f"{ENTRY_TRIGGER}:{via}" in tm.start_on):
                self.timers[tm.name] = (at_ms + tm.after_ms, tm)

    def _on_in_state_event(self, event: str, at_ms: int) -> None:
        for tm in self.cfg.states[self.state].timers:
            if event in tm.cancel_on:
                self.timers.pop(tm.name, None)
            if event in tm.start_on:
                self.timers[tm.name] = (at_ms + tm.after_ms, tm)
