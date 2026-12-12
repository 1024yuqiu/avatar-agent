"""第三道闸：模板问答。

问题先整句匹配预定义模板（正则全匹配），命中后按模板声明的参数类型逐个校验、规范化，
得到绑定值；SQL 是模板里写死的、带 :name 占位符的语句，用户的话一个字也进不了 SQL 文本。

模板文件（默认 data/db/templates.json）加载时整份校验：每条 SQL 过一遍仅 SELECT 与
白名单闸门，占位符必须与参数声明一一对应，有一条不合格整份拒载。
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .guard import GuardedSql, SqlRejected, check_select

PARAM_TYPES = ("person", "dept", "int", "year", "month")
DERIVE_FUNCS = ("month_start", "next_month_start")
_PERSON_RE = re.compile(r"^[\u4e00-\u9fff]{2,4}$")
_TRAILING = "?？。.!！,，、~～"
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


class TemplateConfigError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("数据库问答模板不合格：" + "；".join(problems))
        self.problems = problems


class ParamInvalid(Exception):
    def __init__(self, param: str, label: str, message: str):
        super().__init__(message)
        self.param = param
        self.label = label
        self.message = message


@dataclass(frozen=True)
class ParamDef:
    name: str
    type: str
    label: str
    minimum: int | None = None
    maximum: int | None = None
    optional: bool = False
    default: Any = None


@dataclass(frozen=True)
class Template:
    id: str
    title: str
    patterns: tuple[re.Pattern[str], ...]
    intent_hint: re.Pattern[str] | None
    params: tuple[ParamDef, ...]
    derived: dict[str, tuple[str, tuple[str, ...]]]
    guarded: GuardedSql
    answer: dict[str, str]
    table_labels: dict[str, str]


@dataclass(frozen=True)
class TemplateSet:
    version: str
    notice: str
    templates: tuple[Template, ...]
    departments: dict[str, str]  # 别名 → 规范部门名
    people: frozenset[str]
    db_anchor: re.Pattern[str]
    write_intent: re.Pattern[str]
    sensitive: re.Pattern[str]
    refusals: dict[str, str]
    examples: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Match:
    template: Template
    raw: dict[str, str]
    binds: dict[str, Any]

    def bind_args(self) -> tuple[Any, ...]:
        return tuple(self.binds[name] for name in self.template.guarded.placeholders)


def normalize_question(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = "".join(ch for ch in s if not ch.isspace())
    return s.rstrip(_TRAILING)


def cn_to_int(text: str) -> int | None:
    """阿拉伯数字或 1–999 的中文数字（十二、二十五、一百零八）。"""
    if text.isdigit():
        return int(text)
    if not text or any(ch not in _CN_DIGITS and ch not in "十百" for ch in text):
        return None
    total, num = 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch == "百":
            total += (num or 1) * 100
            num = 0
        elif ch == "十":
            total += (num or 1) * 10
            num = 0
    return total + num


# ------------------------------------------------------------------ 加载与校验


def _compile(pattern: str, where: str, problems: list[str]) -> re.Pattern[str] | None:
    try:
        return re.compile(pattern)
    except re.error as exc:
        problems.append(f"{where} 正则不合法：{exc}")
        return None


def load_templates(path: Path, allowlist: frozenset[str]) -> TemplateSet:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemplateConfigError([f"读不了模板文件 {path}：{exc}"]) from None
    return parse_templates(doc, allowlist)


def parse_templates(doc: Any, allowlist: frozenset[str]) -> TemplateSet:
    problems: list[str] = []
    if not isinstance(doc, dict) or doc.get("schema") != "avatar-db-templates":
        raise TemplateConfigError(["schema 应为 avatar-db-templates"])
    vocab = doc.get("vocab", {})
    departments: dict[str, str] = {}
    for canon, aliases in (vocab.get("departments") or {}).items():
        departments[canon] = canon
        for a in aliases:
            departments[a] = canon
    people = frozenset(vocab.get("people") or ())
    routing = doc.get("routing", {})
    anchor = _compile(routing.get("db_anchor", ""), "routing.db_anchor", problems)
    write = _compile(routing.get("write_intent", ""), "routing.write_intent", problems)
    sensitive = _compile(routing.get("sensitive", ""), "routing.sensitive", problems)
    refusals = dict(doc.get("refusals") or {})
    for key in ("write_forbidden", "table_forbidden", "param_invalid", "no_template"):
        if not refusals.get(key):
            problems.append(f"refusals.{key} 缺失")

    templates: list[Template] = []
    seen: set[str] = set()
    for i, raw in enumerate(doc.get("templates") or ()):
        tid = str(raw.get("id") or f"#{i}")
        where = f"模板 {tid}"
        if tid in seen:
            problems.append(f"{where} id 重复")
        seen.add(tid)
        pats = tuple(p for p in (_compile(x, f"{where}.patterns", problems) for x in raw.get("patterns") or ()) if p)
        if not pats:
            problems.append(f"{where} 没有可用的 patterns")
        hint = _compile(raw["intent_hint"], f"{where}.intent_hint", problems) if raw.get("intent_hint") else None
        params: list[ParamDef] = []
        for name, spec in (raw.get("params") or {}).items():
            if spec.get("type") not in PARAM_TYPES:
                problems.append(f"{where} 参数 {name} 类型 {spec.get('type')!r} 不在 {PARAM_TYPES}")
                continue
            params.append(ParamDef(name, spec["type"], spec.get("label", name), spec.get("min"), spec.get("max"),
                                   bool(spec.get("optional")), spec.get("default")))
        groups = set().union(*(p.groupindex for p in pats)) if pats else set()
        for p in params:
            if not p.optional and any(p.name not in pat.groupindex for pat in pats):
                problems.append(f"{where} 必填参数 {p.name} 不是每条 pattern 都有同名分组")
            if p.optional and p.default is None and p.type != "year":
                problems.append(f"{where} 可选参数 {p.name} 缺 default")
        extra_groups = groups - {p.name for p in params}
        if extra_groups:
            problems.append(f"{where} pattern 分组 {sorted(extra_groups)} 没有参数声明")
        derived: dict[str, tuple[str, tuple[str, ...]]] = {}
        for name, spec in (raw.get("derived") or {}).items():
            fn, args = spec.get("fn"), tuple(spec.get("args") or ())
            if fn not in DERIVE_FUNCS:
                problems.append(f"{where} 派生参数 {name} 的函数 {fn!r} 不在 {DERIVE_FUNCS}")
            if any(a not in {p.name for p in params} for a in args):
                problems.append(f"{where} 派生参数 {name} 引用了未声明的参数")
            derived[name] = (fn, args)
        try:
            guarded = check_select(raw.get("sql", ""), allowlist)
        except SqlRejected as exc:
            problems.append(f"{where} SQL 未过闸门（{exc.rule}）：{exc.message}")
            continue
        bindable = {p.name for p in params} | set(derived)
        if set(guarded.placeholders) - bindable:
            problems.append(f"{where} SQL 占位符 {sorted(set(guarded.placeholders) - bindable)} 没有参数来源")
        used = set(guarded.placeholders) | {a for name, (_, args) in derived.items() for a in args}
        if bindable - used:
            problems.append(f"{where} 参数 {sorted(bindable - used)} 没用在 SQL 里")
        answer = dict(raw.get("answer") or {})
        if not (answer.get("one") or answer.get("each")) or not answer.get("empty"):
            problems.append(f"{where} answer 至少要有 one 或 each，以及 empty")
        templates.append(Template(tid, raw.get("title", tid), pats, hint, tuple(params), derived, guarded,
                                  answer, dict(raw.get("table_labels") or {})))
    if not templates and not problems:
        problems.append("一条模板都没有")
    if problems:
        raise TemplateConfigError(problems)
    assert anchor and write and sensitive
    return TemplateSet(str(doc.get("version", "")), str(doc.get("notice", "")), tuple(templates), departments,
                       people, anchor, write, sensitive, refusals, tuple(doc.get("examples") or ()))


# ------------------------------------------------------------------ 匹配


def _convert(p: ParamDef, raw: str | None, tset: TemplateSet, defaults: dict[str, Any]) -> Any:
    if raw is None or raw == "":
        if p.type == "year":
            return int(defaults.get("year", _dt.date.today().year))
        if p.optional:
            return p.default
        raise ParamInvalid(p.name, p.label, f"缺少{p.label}")
    if p.type == "person":
        if not _PERSON_RE.match(raw):
            raise ParamInvalid(p.name, p.label, f"{p.label}只许 2–4 个汉字")
        if tset.people and raw not in tset.people:
            raise ParamInvalid(p.name, p.label, f"示例库员工名单里没有「{raw}」")
        return raw
    if p.type == "dept":
        canon = tset.departments.get(raw)
        if canon is None:
            raise ParamInvalid(p.name, p.label, f"示例库里没有「{raw}」这个部门")
        return canon
    value = cn_to_int(raw)
    if value is None:
        raise ParamInvalid(p.name, p.label, f"{p.label}应为数字")
    lo, hi = p.minimum, p.maximum
    if p.type == "month":
        lo, hi = 1, 12
    elif p.type == "year":
        lo, hi = 2000, 2100
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ParamInvalid(p.name, p.label, f"{p.label}超出范围")
    return value


def _derive(fn: str, args: list[Any]) -> Any:
    year, month = args
    if fn == "month_start":
        return _dt.date(year, month, 1)
    if fn == "next_month_start":
        return _dt.date(year + (month == 12), month % 12 + 1, 1)
    raise ValueError(fn)


def match_template(tset: TemplateSet, question: str, defaults: dict[str, Any]) -> Match | None:
    """整句全匹配。命中但参数不合格抛 ParamInvalid；没有任何模板命中返回 None。"""
    q = normalize_question(question)
    for t in tset.templates:
        for pat in t.patterns:
            m = pat.fullmatch(q)
            if not m:
                continue
            raw = {k: v for k, v in m.groupdict().items() if v is not None}
            binds: dict[str, Any] = {}
            for p in t.params:
                binds[p.name] = _convert(p, raw.get(p.name), tset, defaults)
            for name, (fn, args) in t.derived.items():
                binds[name] = _derive(fn, [binds[a] for a in args])
            return Match(t, raw, binds)
    return None
