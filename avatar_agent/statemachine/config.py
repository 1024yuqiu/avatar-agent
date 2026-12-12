"""状态机转移配置的加载与校验。

配置文件：web/config/avatar-state-machine.json（前端与后端共读）。
校验分两层：
1. 结构层：字段齐全、类型正确、引用的状态与事件都已声明。
2. 语义层：任务书第 4 章「时序硬规则」逐条落成不变量（见 HARD_RULES 与 _check_semantics），
   改配置时一旦破坏硬规则，校验直接失败。硬规则写在代码里而不是配置里，
   防止有人改配置顺手把规则也改掉。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STATES: tuple[str, ...] = ("idle", "listening", "thinking", "speaking", "fallback")
EVENT_SOURCES = frozenset({"vad", "backend", "player", "timer", "console"})
MIC_MODES = frozenset({"open", "gated"})
CLIP_POLICIES = frozenset({"single_loop", "random_no_repeat"})
FORCE_EVENT = "force_state"
ENTRY_TRIGGER = "@entry"

# 任务书第 4 章时序硬规则 → 必须存在的转移边（起点, 事件, 终点）
HARD_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("H1", "idle", "user_speech_start", "listening"),
    ("H2", "listening", "vad_end", "thinking"),
    ("H3", "thinking", "tts_first_chunk", "speaking"),
    ("H4", "speaking", "playback_end", "idle"),
    ("H5a", "thinking", "refusal", "fallback"),
    ("H5b", "fallback", "playback_end", "idle"),
    ("H6a", "speaking", "interrupt", "listening"),
    ("H6b", "fallback", "interrupt", "listening"),
    ("H6c", "thinking", "interrupt", "listening"),
)
# 这些事件必须绕过最小驻留（「立即」类要求）
MUST_BYPASS_DWELL = ("interrupt", "session_reset", FORCE_EVENT)
# 打断只在有在途请求或正在播报的状态有效
INTERRUPTIBLE = ("thinking", "speaking", "fallback")
# 切换生效时前端执行的清理动作（配置 effects 里写说明，名称固定）
KNOWN_EFFECTS = frozenset({"stop_playback", "abort_requests", "mark_truncated"})
# 各状态封顶定时器：到点去向与时长上限（ms）
CAP_TIMERS: dict[str, tuple[str, int]] = {
    "listening": ("thinking", 60_000),
    "thinking": ("fallback", 30_000),
    "speaking": ("idle", 300_000),
    "fallback": ("idle", 60_000),
}
SILENCE_MAX_MS = 5_000  # 无声超时上限：再长就是对着静音动嘴
TIMER_MAX_MS = 300_000  # 任何定时器的上限


class StateMachineConfigError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("状态机配置校验失败：\n  - " + "\n  - ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class TimerDef:
    name: str
    after_ms: int
    start_on: tuple[str, ...]
    cancel_on: tuple[str, ...]
    emit: str


@dataclass(frozen=True)
class StateDef:
    name: str
    label: str
    min_dwell_ms: int
    mic: str
    clip_policy: str
    handles: tuple[str, ...]
    timers: tuple[TimerDef, ...]


@dataclass(frozen=True)
class EventDef:
    name: str
    source: str
    label: str
    bypass_dwell: bool
    requires_target: bool
    effects: tuple[str, ...] = ()  # 只有 force_state 用：强制切换时执行的清理动作


@dataclass(frozen=True)
class Transition:
    id: str
    from_state: str
    event: str
    to_state: str
    rule: str
    fallback_kind: str | None
    effects: tuple[str, ...] = ()  # 切换生效时前端执行的清理动作，见配置 effects


@dataclass
class StateMachineConfig:
    version: str
    initial_state: str
    states: dict[str, StateDef]
    events: dict[str, EventDef]
    transitions: list[Transition]  # 已把 from="*" 展开
    effects: dict[str, str]
    fallback_kinds: dict[str, str]
    vad: dict[str, int]
    alignment: dict[str, Any]
    presentation: dict[str, Any]
    source_path: Path | None = None
    table: dict[tuple[str, str], Transition] = field(default_factory=dict)

    def lookup(self, state: str, event: str) -> Transition | None:
        return self.table.get((state, event))

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "states": len(self.states),
            "events": len(self.events),
            "transitions": len(self.transitions),
            "timers": sum(len(s.timers) for s in self.states.values()),
        }


# ---------------------------------------------------------------- 结构层


def _req(obj: dict, key: str, typ: type | tuple[type, ...], where: str, problems: list[str]) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        problems.append(f"{where} 缺少字段 {key}")
        return None
    value = obj[key]
    if typ is int and isinstance(value, bool):
        problems.append(f"{where}.{key} 应为整数")
        return None
    if not isinstance(value, typ):
        problems.append(f"{where}.{key} 类型不对（期望 {typ}，实际 {type(value).__name__}）")
        return None
    return value


def _str_list(obj: dict, key: str, where: str, problems: list[str]) -> tuple[str, ...]:
    value = _req(obj, key, list, where, problems)
    if value is None:
        return ()
    if not all(isinstance(x, str) for x in value):
        problems.append(f"{where}.{key} 只能是字符串列表")
        return ()
    return tuple(value)


def parse_config(raw: Any, source_path: Path | None = None) -> StateMachineConfig:
    """解析并校验；有任何问题抛 StateMachineConfigError（一次列出全部问题）。"""
    problems: list[str] = []
    if not isinstance(raw, dict):
        raise StateMachineConfigError(["顶层必须是 JSON 对象"])
    if raw.get("schema") != "avatar-state-machine":
        problems.append('schema 必须为 "avatar-state-machine"')
    version = _req(raw, "version", str, "根", problems) or ""
    initial = _req(raw, "initial_state", str, "根", problems) or ""

    # 事件
    events: dict[str, EventDef] = {}
    for name, ev in (_req(raw, "events", dict, "根", problems) or {}).items():
        where = f"events.{name}"
        source = _req(ev, "source", str, where, problems)
        label = _req(ev, "label", str, where, problems) or name
        if source is not None and source not in EVENT_SOURCES:
            problems.append(f"{where}.source={source!r} 不在 {sorted(EVENT_SOURCES)} 内")
        events[name] = EventDef(
            name=name,
            source=source or "",
            label=label,
            bypass_dwell=bool(ev.get("bypass_dwell", False)) if isinstance(ev, dict) else False,
            requires_target=bool(ev.get("requires_target", False)) if isinstance(ev, dict) else False,
            effects=_str_list(ev, "effects", where, problems) if isinstance(ev, dict) and "effects" in ev else (),
        )

    # 状态
    states: dict[str, StateDef] = {}
    raw_states = _req(raw, "states", dict, "根", problems) or {}
    if set(raw_states) != set(STATES):
        problems.append(f"states 必须恰好是五状态 {list(STATES)}，实际 {sorted(raw_states)}")
    for name, st in raw_states.items():
        where = f"states.{name}"
        timers: list[TimerDef] = []
        for i, tm in enumerate(_req(st, "timers", list, where, problems) or []):
            tw = f"{where}.timers[{i}]"
            timers.append(TimerDef(
                name=_req(tm, "name", str, tw, problems) or f"#{i}",
                after_ms=_req(tm, "after_ms", int, tw, problems) or 0,
                start_on=_str_list(tm, "start_on", tw, problems),
                cancel_on=_str_list(tm, "cancel_on", tw, problems),
                emit=_req(tm, "emit", str, tw, problems) or "",
            ))
        states[name] = StateDef(
            name=name,
            label=_req(st, "label", str, where, problems) or name,
            min_dwell_ms=_req(st, "min_dwell_ms", int, where, problems) or 0,
            mic=_req(st, "mic", str, where, problems) or "",
            clip_policy=_req(st, "clip_policy", str, where, problems) or "",
            handles=_str_list(st, "handles", where, problems),
            timers=tuple(timers),
        )

    # 转移（展开 from="*"）
    transitions: list[Transition] = []
    for i, tr in enumerate(_req(raw, "transitions", list, "根", problems) or []):
        where = f"transitions[{i}]"
        tid = _req(tr, "id", str, where, problems) or where
        src = _req(tr, "from", str, where, problems) or ""
        event = _req(tr, "event", str, where, problems) or ""
        dst = _req(tr, "to", str, where, problems) or ""
        rule = _req(tr, "rule", str, where, problems) or ""
        kind = tr.get("fallback_kind") if isinstance(tr, dict) else None
        effects = _str_list(tr, "effects", where, problems) if isinstance(tr, dict) and "effects" in tr else ()
        sources = list(STATES) if src == "*" else [src]
        for s in sources:
            transitions.append(Transition(tid, s, event, dst, rule, kind, effects))

    effect_defs = _req(raw, "effects", dict, "根", problems) or {}
    fallback_kinds = _req(raw, "fallback_kinds", dict, "根", problems) or {}
    vad = _req(raw, "vad", dict, "根", problems) or {}
    alignment = _req(raw, "alignment", dict, "根", problems) or {}
    presentation = _req(raw, "presentation", dict, "根", problems) or {}

    if problems:
        raise StateMachineConfigError(problems)

    cfg = StateMachineConfig(
        version=version,
        initial_state=initial,
        states=states,
        events=events,
        transitions=transitions,
        effects=effect_defs,
        fallback_kinds=fallback_kinds,
        vad=vad,
        alignment=alignment,
        presentation=presentation,
        source_path=source_path,
    )
    _check_semantics(cfg, problems)
    if problems:
        raise StateMachineConfigError(problems)
    return cfg


# ---------------------------------------------------------------- 语义层


def _check_semantics(cfg: StateMachineConfig, problems: list[str]) -> None:
    states, events = cfg.states, cfg.events

    if cfg.initial_state != "idle":
        problems.append("initial_state 必须是 idle（开场即待机）")
    if FORCE_EVENT not in events or not events[FORCE_EVENT].requires_target:
        problems.append(f"必须声明 {FORCE_EVENT} 事件且 requires_target=true")

    # 转移表：引用合法、无重复、禁止用控制台强制事件做表内转移
    for t in cfg.transitions:
        if t.from_state not in states:
            problems.append(f"{t.id}: 起点 {t.from_state!r} 不是已声明状态")
        if t.to_state not in states:
            problems.append(f"{t.id}: 终点 {t.to_state!r} 不是已声明状态")
        if t.event not in events:
            problems.append(f"{t.id}: 事件 {t.event!r} 未声明")
        if t.event == FORCE_EVENT:
            problems.append(f"{t.id}: {FORCE_EVENT} 不进转移表，由引擎统一处理")
        key = (t.from_state, t.event)
        if key in cfg.table:
            problems.append(f"{t.id}: ({t.from_state}, {t.event}) 与 {cfg.table[key].id} 重复，转移必须确定")
        else:
            cfg.table[key] = t
        if t.to_state == "fallback":
            if t.fallback_kind not in cfg.fallback_kinds:
                problems.append(f"{t.id}: 进兜底的转移必须带 fallback_kind 且在 fallback_kinds 中登记")
        elif t.fallback_kind is not None:
            problems.append(f"{t.id}: 只有进兜底的转移才能带 fallback_kind")
    if problems:
        return

    def is_normal(event: str) -> bool:
        return not events[event].bypass_dwell

    # 绕过驻留：「立即」类事件必须 bypass_dwell，其余事件不许 bypass
    for name in MUST_BYPASS_DWELL:
        if name in events and not events[name].bypass_dwell:
            problems.append(f"事件 {name} 必须 bypass_dwell=true（任务书要求「立即」）")
    for name, ev in events.items():
        if ev.bypass_dwell and name not in MUST_BYPASS_DWELL:
            problems.append(f"事件 {name} 不许绕过最小驻留（只有 {list(MUST_BYPASS_DWELL)} 可以）")

    # 硬规则边必须存在
    for rid, src, event, dst in HARD_RULES:
        t = cfg.lookup(src, event)
        if t is None or t.to_state != dst:
            problems.append(f"时序硬规则 {rid} 缺失：{src} --{event}--> {dst}")

    # 重置：任何状态都能一键回待机
    for s in STATES:
        t = cfg.lookup(s, "session_reset")
        if t is None or t.to_state != "idle":
            problems.append(f"状态 {s} 缺少 session_reset → idle")

    # 「TTS 首包未到不切说话」：进入说话的唯一途径是 思考 --tts_first_chunk-->
    for t in cfg.transitions:
        if t.to_state == "speaking" and (t.event != "tts_first_chunk" or t.from_state != "thinking"):
            problems.append(f"{t.id}: 只有 思考 --tts_first_chunk--> 能进入说话状态（TTS 首包未到不切说话、不许跳过思考）")
    if cfg.alignment.get("audio_start_gated_by_state") is not True:
        problems.append("alignment.audio_start_gated_by_state 必须为 true（起播受状态机门控，保证出声与张嘴同刻）")
    offset = cfg.alignment.get("max_av_offset_ms")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset <= 0:
        problems.append("alignment.max_av_offset_ms 必须是正整数（时序抽查的对齐误差阈值）")

    # 例外通道的去向也钉死：打断只回聆听、且只在思考/说话/兜底有效；重置只回待机
    for t in cfg.transitions:
        if t.event == "interrupt":
            if t.to_state != "listening":
                problems.append(f"{t.id}: 打断只能回聆听")
            if t.from_state not in INTERRUPTIBLE:
                problems.append(f"{t.id}: 打断只在 {list(INTERRUPTIBLE)} 有效")
        if t.event == "session_reset" and t.to_state != "idle":
            problems.append(f"{t.id}: 重置只能回待机")

    # 时序顺序钉死：思考只能从聆听进（常规事件），兜底只能从思考进（常规事件）
    for t in cfg.transitions:
        if not is_normal(t.event):
            continue
        if t.to_state == "thinking" and t.from_state != "listening":
            problems.append(f"{t.id}: 思考只能从聆听进入")
        if t.to_state == "fallback" and t.from_state != "thinking":
            problems.append(f"{t.id}: 兜底只能从思考进入")
        if t.to_state == "listening" and t.from_state != "idle":
            problems.append(f"{t.id}: 常规事件只能从待机进入聆听（其余靠打断）")
        if t.from_state == "listening" and t.to_state not in ("thinking", "idle"):
            problems.append(f"{t.id}: 聆听的常规出口只能是思考或待机")
        # 思考必须覆盖整段等待：常规出口只有说话与兜底
        if t.from_state == "thinking" and t.to_state not in ("speaking", "fallback"):
            problems.append(f"{t.id}: 思考的常规出口只能是说话或兜底（思考脸要覆盖检索+生成的等待）")
        # 说话与兜底播报期间保持，常规出口只有待机
        if t.from_state in ("speaking", "fallback") and t.to_state != "idle":
            problems.append(f"{t.id}: {t.from_state} 的常规出口只能是待机")

    # 清理动作：引用必须已声明；非正常收尾的切换必须带够清理动作，防止切走后残留音频或请求
    for name in cfg.effects:
        if name not in KNOWN_EFFECTS:
            problems.append(f"effects 中的 {name} 不是已知清理动作 {sorted(KNOWN_EFFECTS)}")
    for name in KNOWN_EFFECTS:
        if name not in cfg.effects:
            problems.append(f"effects 缺少清理动作 {name} 的说明")
    for t in cfg.transitions:
        for e in t.effects:
            if e not in cfg.effects:
                problems.append(f"{t.id}: 清理动作 {e} 未在 effects 中声明")
        need: set[str] = set()
        if t.from_state in ("speaking", "fallback") and t.event != "playback_end":
            need |= {"stop_playback", "abort_requests"}
            if t.from_state == "speaking" and t.event != "session_reset":  # 重置会清掉整段会话，无需标注截断
                need.add("mark_truncated")
        if t.from_state == "thinking" and t.event not in ("tts_first_chunk", "refusal", "asr_empty"):
            need.add("abort_requests")
        if t.event == "session_reset":
            need |= {"stop_playback", "abort_requests"}
        missing = sorted(need - set(t.effects))
        if missing:
            problems.append(f"{t.id}（{t.from_state} --{t.event}-->）缺少清理动作 {missing}")
    force_missing = sorted({"stop_playback", "abort_requests"} - set(events[FORCE_EVENT].effects))
    if force_missing:
        problems.append(f"{FORCE_EVENT} 缺少清理动作 {force_missing}")

    # 驻留与淡入淡出：驻留不能短于淡入淡出，否则会出现半截淡变就被切走
    crossfade = cfg.presentation.get("crossfade_ms")
    if not isinstance(crossfade, int) or isinstance(crossfade, bool) or crossfade < 0:
        problems.append("presentation.crossfade_ms 必须是非负整数")
        crossfade = 0
    for s in states.values():
        if s.min_dwell_ms < crossfade:
            problems.append(f"状态 {s.name} 的 min_dwell_ms={s.min_dwell_ms} 短于 crossfade_ms={crossfade}")
        if s.min_dwell_ms > 5000:
            problems.append(f"状态 {s.name} 的 min_dwell_ms={s.min_dwell_ms} 过长（上限 5000）")
        if s.mic not in MIC_MODES:
            problems.append(f"状态 {s.name} 的 mic={s.mic!r} 不在 {sorted(MIC_MODES)} 内")
        if s.clip_policy not in CLIP_POLICIES:
            problems.append(f"状态 {s.name} 的 clip_policy={s.clip_policy!r} 不在 {sorted(CLIP_POLICIES)} 内")
    if states["speaking"].clip_policy != "random_no_repeat":
        problems.append("说话状态必须 random_no_repeat（多段随机轮换、相邻两问不重复）")
    for s in ("idle", "listening"):
        if states[s].mic != "open":
            problems.append(f"状态 {s} 必须开麦（mic=open）")
    for s in ("thinking", "speaking", "fallback"):
        if states[s].mic != "gated":
            problems.append(f"状态 {s} 必须闭麦（mic=gated）：轻量打断只认点击/按键，避免回声误触发")

    # 状态内事件：不能同时是转移事件，且必须已声明
    for s in states.values():
        for ev in s.handles:
            if ev not in events:
                problems.append(f"状态 {s.name}.handles 引用了未声明事件 {ev}")
            elif cfg.lookup(s.name, ev) is not None:
                problems.append(f"状态 {s.name}.handles 中的 {ev} 同时是转移事件，语义冲突")

    # 定时器
    entering_events = {s: {t.event for t in cfg.transitions if t.to_state == s} for s in STATES}
    timer_emits: set[str] = set()
    for s in states.values():
        names = [tm.name for tm in s.timers]
        if len(names) != len(set(names)):
            problems.append(f"状态 {s.name} 定时器重名")
        for tm in s.timers:
            where = f"{s.name}.{tm.name}"
            timer_emits.add(tm.emit)
            if tm.after_ms <= s.min_dwell_ms:
                problems.append(f"{where}: after_ms 必须大于该状态 min_dwell_ms（否则定时器会被驻留推迟）")
            if tm.after_ms > TIMER_MAX_MS:
                problems.append(f"{where}: after_ms={tm.after_ms} 超过上限 {TIMER_MAX_MS}")
            if tm.emit not in events or events[tm.emit].source != "timer":
                problems.append(f"{where}: emit={tm.emit!r} 必须是 source=timer 的已声明事件")
            elif cfg.lookup(s.name, tm.emit) is None:
                problems.append(f"{where}: 状态 {s.name} 没有处理 {tm.emit} 的转移，定时器到点无效")
            if not tm.start_on:
                problems.append(f"{where}: start_on 不能为空")
            for trig in tm.start_on:
                if trig == ENTRY_TRIGGER:
                    continue
                if trig.startswith(ENTRY_TRIGGER + ":"):
                    via = trig.split(":", 1)[1]
                    if via not in entering_events[s.name] and via != FORCE_EVENT:
                        problems.append(f"{where}: {trig} 中的 {via} 不是进入 {s.name} 的事件")
                elif trig not in s.handles:
                    problems.append(f"{where}: start_on 事件 {trig} 必须列在 {s.name}.handles 中")
            for ev in tm.cancel_on:
                if ev not in s.handles:
                    problems.append(f"{where}: cancel_on 事件 {ev} 必须列在 {s.name}.handles 中")

    for name, ev in events.items():
        if ev.source == "timer" and name not in timer_emits:
            problems.append(f"事件 {name} 声明为 timer 来源，但没有任何定时器发出它")

    def goes_to(state: str, tm: TimerDef) -> str | None:
        t = cfg.lookup(state, tm.emit)
        return None if t is None else t.to_state

    # 封顶定时器：进状态即起算、只靠进入布防、中途不可取消也不可重布防，时长有上限。
    # 聆听、思考、说话、兜底各一道，保证没有任何状态能无限停留。
    for s, (dst, limit) in CAP_TIMERS.items():
        caps = [tm for tm in states[s].timers
                if tm.start_on == (ENTRY_TRIGGER,) and not tm.cancel_on and goes_to(s, tm) == dst]
        if not caps:
            problems.append(f"状态 {s} 缺少封顶定时器（start_on 只能是 [\"@entry\"]、cancel_on 为空、到点去 {dst}）")
        elif min(tm.after_ms for tm in caps) > limit:
            problems.append(f"状态 {s} 的封顶定时器超过上限 {limit} ms")

    # 「播完超时强制回落」：说话与兜底都要有无声超时——进入即起算（首句起播后迟迟没真正出声也要回落）、
    # 队列播空重新起算、恢复出声撤防、到点回待机、时长有上限
    for s in ("speaking", "fallback"):
        ok = any(
            set(tm.start_on) == {ENTRY_TRIGGER, "audio_idle"} and tm.cancel_on == ("audio_resume",)
            and goes_to(s, tm) == "idle" and tm.after_ms <= SILENCE_MAX_MS
            for tm in states[s].timers
        )
        if not ok:
            problems.append(
                f"状态 {s} 缺少无声超时强制回落定时器（start_on=[@entry, audio_idle]、cancel_on=[audio_resume]、"
                f"到点回待机、after_ms ≤ {SILENCE_MAX_MS}）"
            )

    # 可达性：从待机出发能到全部状态；每个状态都能回到待机
    reach = {"idle"}
    frontier = ["idle"]
    while frontier:
        cur = frontier.pop()
        for t in cfg.transitions:
            if t.from_state == cur and t.to_state not in reach:
                reach.add(t.to_state)
                frontier.append(t.to_state)
    for s in STATES:
        if s not in reach:
            problems.append(f"状态 {s} 从待机不可达")
    for s in STATES:
        seen, stack, ok = {s}, [s], False
        while stack and not ok:
            cur = stack.pop()
            for t in cfg.transitions:
                if t.from_state != cur or not is_normal(t.event):
                    continue
                if t.to_state == "idle":
                    ok = True
                    break
                if t.to_state not in seen:
                    seen.add(t.to_state)
                    stack.append(t.to_state)
        if s != "idle" and not ok:
            problems.append(f"状态 {s} 不靠重置就回不到待机")

    # VAD 参数
    for key in ("speech_start_min_ms", "end_silence_ms", "min_speech_ms"):
        v = cfg.vad.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            problems.append(f"vad.{key} 必须是正整数")
    if not problems:
        listening_max = max(
            (tm.after_ms for tm in states["listening"].timers if ENTRY_TRIGGER in tm.start_on), default=0
        )
        if cfg.vad["end_silence_ms"] >= listening_max:
            problems.append("vad.end_silence_ms 必须小于聆听总长封顶")


def load_state_machine_config(path: Path) -> StateMachineConfig:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise StateMachineConfigError([f"找不到配置文件：{path}"]) from None
    except json.JSONDecodeError as exc:
        raise StateMachineConfigError([f"配置不是合法 JSON：{exc}"]) from None
    return parse_config(raw, source_path=path)
