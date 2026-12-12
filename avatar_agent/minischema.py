"""极简 JSON Schema 校验器（只实现素材清单 schema 用到的关键字）。

为什么不用 jsonschema 库：运行时依赖保持为零。Colab 笔记本那边可以直接用 jsonschema 库
校验同一份 schema 文件。遇到未实现的关键字直接报错，避免「看似校验过、其实没校验」。
"""

from __future__ import annotations

import re
from typing import Any

_ANNOTATIONS = {"$schema", "$id", "$comment", "title", "description", "examples", "default"}
_SUPPORTED = {
    "type", "properties", "required", "additionalProperties", "items", "enum", "const",
    "minimum", "maximum", "minLength", "minItems", "pattern", "$ref", "$defs",
}
_TYPE_CHECK = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


class SchemaUnsupported(Exception):
    pass


def validate(instance: Any, schema: dict[str, Any]) -> list[str]:
    """返回问题列表（空列表即通过）。"""
    problems: list[str] = []
    _validate(instance, schema, schema, "$", problems)
    return problems


def _resolve(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/$defs/"):
        raise SchemaUnsupported(f"只支持 #/$defs/ 形式的 $ref：{ref}")
    return root["$defs"][ref[len("#/$defs/"):]]


def _validate(inst: Any, sch: dict[str, Any], root: dict[str, Any], path: str, out: list[str]) -> None:
    unknown = set(sch) - _SUPPORTED - _ANNOTATIONS
    if unknown:
        raise SchemaUnsupported(f"{path}: 未实现的 schema 关键字 {sorted(unknown)}")
    if "$ref" in sch:
        _validate(inst, _resolve(sch["$ref"], root), root, path, out)
        return
    if "type" in sch:
        types = sch["type"] if isinstance(sch["type"], list) else [sch["type"]]
        if not any(_TYPE_CHECK[t](inst) for t in types):
            out.append(f"{path}: 类型应为 {types}，实际 {type(inst).__name__}")
            return
    if "const" in sch and inst != sch["const"]:
        out.append(f"{path}: 应为 {sch['const']!r}")
    if "enum" in sch and inst not in sch["enum"]:
        out.append(f"{path}: {inst!r} 不在 {sch['enum']} 内")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in sch and inst < sch["minimum"]:
            out.append(f"{path}: {inst} 小于 {sch['minimum']}")
        if "maximum" in sch and inst > sch["maximum"]:
            out.append(f"{path}: {inst} 大于 {sch['maximum']}")
    if isinstance(inst, str):
        if "minLength" in sch and len(inst) < sch["minLength"]:
            out.append(f"{path}: 长度小于 {sch['minLength']}")
        if "pattern" in sch and not re.search(sch["pattern"], inst):
            out.append(f"{path}: {inst!r} 不匹配 {sch['pattern']}")
    if isinstance(inst, list):
        if "minItems" in sch and len(inst) < sch["minItems"]:
            out.append(f"{path}: 至少 {sch['minItems']} 项")
        if "items" in sch:
            for i, item in enumerate(inst):
                _validate(item, sch["items"], root, f"{path}[{i}]", out)
    if isinstance(inst, dict):
        for key in sch.get("required", []):
            if key not in inst:
                out.append(f"{path}: 缺少字段 {key}")
        props = sch.get("properties", {})
        extra = sch.get("additionalProperties", True)
        for key, value in inst.items():
            if key in props:
                _validate(value, props[key], root, f"{path}.{key}", out)
            elif extra is False:
                out.append(f"{path}: 不允许的字段 {key}")
            elif isinstance(extra, dict):
                _validate(value, extra, root, f"{path}.{key}", out)
