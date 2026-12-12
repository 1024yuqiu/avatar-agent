"""内部接口注册表：契约描述（InterfaceSpec）+ 入参校验 + 统一调用入口。

契约写在代码里，是唯一来源：
- `python -m avatar_agent list-interfaces` 打印全部契约；
- HTTP `GET /api/interfaces` 返回同一份 JSON；
- 入参在这里按契约统一校验，handler 只处理已校验的数据。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from ..contracts import ERROR_CATALOG, ErrorCode, ServiceError

# 任务书第 4 章接口清单，顺序与名称都以此为准
EXPECTED_INTERFACES: tuple[str, ...] = (
    "asr_transcribe",
    "kb_search",
    "kb_answer",
    "tts_synthesize",
    "avatar_set_state",
    "session_reset",
    "eval_run",
)

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    required: bool = False
    description: str = ""
    enum: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    default: Any = None
    nullable: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "type": self.type, "required": self.required,
                               "description": self.description}
        for key in ("enum", "minimum", "maximum", "min_length", "max_length", "default"):
            value = getattr(self, key)
            if value is not None:
                out[key] = list(value) if key == "enum" else value
        if self.nullable:
            out["nullable"] = True
        return out


@dataclass(frozen=True)
class StreamEvent:
    type: str
    description: str
    fields: tuple[Field, ...] = ()
    terminal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "description": self.description, "terminal": self.terminal,
                "fields": [f.to_dict() for f in self.fields]}


Handler = Callable[[Any, dict[str, Any]], "dict[str, Any] | Iterator[dict[str, Any]]"]


@dataclass(frozen=True)
class InterfaceSpec:
    name: str
    summary: str
    mode: str  # unary / stream
    inputs: tuple[Field, ...]
    errors: tuple[str, ...]
    handler: Handler
    example_input: dict[str, Any]
    outputs: tuple[Field, ...] = ()  # unary 的 data 字段
    stream_events: tuple[StreamEvent, ...] = ()  # stream 的逐行事件
    implementation: str = ""  # 当前实现状态（桩 / 真实）
    notes: str = ""
    input_rules: tuple[str, ...] = field(default_factory=tuple)  # 跨字段约束的文字说明

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "summary": self.summary,
            "mode": self.mode,
            "inputs": [f.to_dict() for f in self.inputs],
            "input_rules": list(self.input_rules),
            "errors": [{"code": c, "http_status": ERROR_CATALOG[c][0], "retryable": ERROR_CATALOG[c][1],
                        "meaning": ERROR_CATALOG[c][2]} for c in self.errors],
            "implementation": self.implementation,
            "notes": self.notes,
            "example_input": self.example_input,
        }
        if self.mode == "unary":
            out["outputs"] = [f.to_dict() for f in self.outputs]
        else:
            out["stream_events"] = [e.to_dict() for e in self.stream_events]
        return out


def _type_ok(value: Any, typ: str) -> bool:
    if typ in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _TYPES[typ])


def validate_input(spec: InterfaceSpec, payload: Any) -> dict[str, Any]:
    """按契约校验入参，返回补齐默认值后的副本；不通过抛 INVALID_INPUT。"""
    if not isinstance(payload, dict):
        raise ServiceError(ErrorCode.INVALID_INPUT, "入参必须是 JSON 对象")
    known = {f.name for f in spec.inputs}
    extra = sorted(set(payload) - known)
    if extra:
        raise ServiceError(ErrorCode.INVALID_INPUT, f"未知字段：{extra}", {"unknown_fields": extra})
    out: dict[str, Any] = {}
    for f in spec.inputs:
        if f.name not in payload or (payload[f.name] is None and not f.nullable):
            if f.required:
                raise ServiceError(ErrorCode.INVALID_INPUT, f"缺少必填字段 {f.name}", {"field": f.name})
            if f.default is not None:
                out[f.name] = f.default
            continue
        value = payload[f.name]
        if value is None:
            out[f.name] = None
            continue

        def bad(problem: str) -> ServiceError:
            return ServiceError(ErrorCode.INVALID_INPUT, f"字段 {f.name} {problem}", {"field": f.name})

        if not _type_ok(value, f.type):
            raise bad(f"类型应为 {f.type}")
        if f.enum is not None and value not in f.enum:
            raise bad(f"取值应在 {list(f.enum)} 内")
        if f.minimum is not None and value < f.minimum:
            raise bad(f"不能小于 {f.minimum}")
        if f.maximum is not None and value > f.maximum:
            raise bad(f"不能大于 {f.maximum}")
        if f.min_length is not None and len(value) < f.min_length:
            raise bad(f"长度不能小于 {f.min_length}")
        if f.max_length is not None and len(value) > f.max_length:
            raise bad(f"长度不能大于 {f.max_length}")
        out[f.name] = value
    return out


class InterfaceRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, InterfaceSpec] = {}

    def register(self, spec: InterfaceSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"接口重复注册：{spec.name}")
        if spec.mode not in ("unary", "stream"):
            raise ValueError(f"{spec.name}: mode 只能是 unary 或 stream")
        for code in spec.errors:
            if code not in ERROR_CATALOG:
                raise ValueError(f"{spec.name}: 未登记的错误码 {code}")
        if spec.mode == "stream" and not any(e.terminal for e in spec.stream_events):
            raise ValueError(f"{spec.name}: 流式接口至少要有一个终止事件")
        validate_input(spec, spec.example_input)  # 示例入参本身必须合法
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._specs)

    def get(self, name: str) -> InterfaceSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise ServiceError(ErrorCode.UNKNOWN_INTERFACE, f"接口不存在：{name}",
                               {"available": self.names()}) from None

    def describe(self) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in self._specs.values()]

    def invoke(self, name: str, payload: Any, ctx: Any) -> dict[str, Any] | Iterator[dict[str, Any]]:
        """校验入参后调用。unary 返回 data 字典；stream 返回事件迭代器。

        流式接口的 handler 必须在返回迭代器之前做完全部前置校验，
        这样调用方在流开始前就能拿到出错信封。
        """
        spec = self.get(name)
        data = validate_input(spec, payload)
        return spec.handler(ctx, data)
