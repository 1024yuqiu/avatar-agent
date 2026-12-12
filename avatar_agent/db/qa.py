"""数据库语音问答：识别数据库问题 → 模板查询 → 组织播报文本与出处。

路由顺序（只看文字，不连库）：
1. 整句命中某个模板 → 校验参数 → 查询；参数不合格 → 拒答（param_invalid）。
2. 没命中模板，但句子落在示例库范围内（提到示例库/数据库/某张表，或提到设定集里的人名）：
   带改写意图（改成、删除、新增、UPDATE、DROP……）→ 拒答（write_forbidden）；
   问的是白名单外的数据（工资、密码、系统表……）→ 拒答（table_forbidden）；
3. 没命中模板，但像某个模板的问法（intent_hint）→ 拒答（param_invalid）。
4. 其余都不是数据库问题，交回文档问答。

数据库问答不经过大模型：播报文本由模板的答句格式填入查询结果生成，数字原样来自示例库。
"""

from __future__ import annotations

import datetime as _dt
import decimal
import json
import logging
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .connector import DEFAULT_PORTS, DbConfig, DbUnavailable, QueryResult, run_select
from .guard import SYSTEM_SCHEMAS, SqlRejected, check_select
from .templates import Match, ParamInvalid, TemplateSet, load_templates, match_template, normalize_question

log = logging.getLogger("avatar_agent.db")

DATA_NOTICE = "以上数据来自屿杉科技示例库，均为虚构演示数据。"
SOURCE_LABEL = "屿杉科技示例库（虚构数据）"
_FIELD_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ASCII_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
MAX_SENTENCE = 280


@dataclass(frozen=True)
class DbRoute:
    kind: str  # answer / refuse
    match: Match | None = None
    reason: str = ""  # refuse 时：write_forbidden / table_forbidden / param_invalid / no_template
    say: str = ""  # refuse 时的播报文本
    detail: str = ""
    corrections: tuple[tuple[str, str], ...] = ()  # 同音人名纠正（语音识别把「唐棠」听成「糖糖」之类）


@dataclass
class DbAnswer:
    template_id: str
    sentences: list[str]
    sources: list[dict[str, Any]]
    row_count: int
    truncated: bool
    elapsed_ms: float
    tables: tuple[str, ...]
    data_source: dict[str, Any] = field(default_factory=dict)


def fmt_value(v: Any) -> str:
    if v is None:
        return "未登记"
    if isinstance(v, bool):
        return "有" if v else "无"
    if isinstance(v, decimal.Decimal):
        s = format(v.normalize(), "f")
        return s
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, _dt.datetime):
        return f"{v.year}年{v.month}月{v.day}日"
    if isinstance(v, _dt.date):
        return f"{v.year}年{v.month}月{v.day}日"
    return str(v)


def render(fmt: str, values: dict[str, Any]) -> str:
    """只认 {字段名} 的极简替换（不用 str.format，杜绝属性/下标访问）。"""
    return _FIELD_RE.sub(lambda m: fmt_value(values[m.group(1)]) if m.group(1) in values else m.group(0), fmt)


def _split(text: str) -> list[str]:
    if len(text) <= MAX_SENTENCE:
        return [text]
    return [text[i:i + MAX_SENTENCE] for i in range(0, len(text), MAX_SENTENCE)]


class DbQA:
    def __init__(self, cfg: DbConfig, tset: TemplateSet, defaults: dict[str, Any], audit_path: Path | None):
        self.cfg = cfg
        self.tset = tset
        self.defaults = defaults
        self.audit_path = audit_path
        self._audit_lock = threading.Lock()

    # -------------------------------------------------------------- 构造

    @classmethod
    def from_settings(cls, s: Any) -> "DbQA | None":
        if s.db_engine == "off":
            return None
        allow = frozenset(x.strip().lower() for x in s.db_table_allowlist.split(",") if x.strip())
        cfg = DbConfig(engine=s.db_engine, host=s.db_host, port=s.db_port or DEFAULT_PORTS[s.db_engine],
                       database=s.db_name, user=s.db_user, allowlist=allow, timeout_ms=s.db_timeout_ms,
                       max_rows=s.db_max_rows, password=s.db_password)
        tset = load_templates(s.db_templates, allow)
        raw = json.loads(s.db_templates.read_text(encoding="utf-8"))
        return cls(cfg, tset, dict(raw.get("defaults") or {}), s.log_dir / "db-audit.jsonl")

    # -------------------------------------------------------------- 路由

    def correct_names(self, question: str) -> tuple[str, tuple[tuple[str, str], ...]]:
        """把与设定集人名同音（不计声调）的字串换成正确人名。

        语音识别对人名常写成同音字（实测「唐棠」→「堂堂」「糖糖」），模板要求人名整词命中，
        不纠正就会被当成文档问题拒答。只在拼音完全一致、长度一致、且该字串不是已知人名时替换；
        pypinyin 没装时原样返回。
        """
        try:
            from pypinyin import lazy_pinyin
        except ImportError:
            return question, ()
        if not self.tset.people:
            return question, ()
        index: dict[tuple[int, tuple[str, ...]], str] = {}
        for name in self.tset.people:
            index.setdefault((len(name), tuple(lazy_pinyin(name))), name)
        lengths = sorted({k[0] for k in index}, reverse=True)
        out, fixes, i = [], [], 0
        while i < len(question):
            for n in lengths:
                seg = question[i:i + n]
                if len(seg) == n and all("\u4e00" <= c <= "\u9fff" for c in seg) and seg not in self.tset.people:
                    name = index.get((n, tuple(lazy_pinyin(seg))))
                    if name is not None:
                        out.append(name)
                        fixes.append((seg, name))
                        i += n
                        break
            else:
                out.append(question[i])
                i += 1
        return "".join(out), tuple(fixes)

    def route(self, question: str) -> DbRoute | None:
        r = self._route(question)
        if r is not None:
            return r
        # 原句不是数据库问题时才试同音纠正；纠正后必须整句对上某个查询模板（或是对人名的改写请求），
        # 才采用纠正结果。否则「核价」「这周预计」「沉默」这类普通词会被改成人名、把文档问题截走（审查发现）。
        fixed, corrections = self.correct_names(question)
        if not corrections:
            return None
        r = self._route(fixed)
        if r is None or not (r.kind == "answer" or r.reason == "write_forbidden"):
            return None
        return replace(r, corrections=corrections)

    def _route(self, question: str) -> DbRoute | None:
        q = normalize_question(question)
        in_scope = self._in_scope(q)
        try:
            m = match_template(self.tset, question, self.defaults)
        except ParamInvalid as exc:
            if not in_scope:
                return None  # 「新员工年假有多少天」「公司一共有多少人」这类泛化问法交回文档问答
            say = render(self.tset.refusals["param_invalid"], {"label": exc.label})
            return DbRoute("refuse", reason="param_invalid", say=say, detail=exc.message)
        if m is not None:
            return DbRoute("answer", match=m)
        if in_scope and self.tset.write_intent.search(q):
            return DbRoute("refuse", reason="write_forbidden", say=self.tset.refusals["write_forbidden"],
                           detail="问题带改写意图，示例库只读")
        if in_scope and (self.tset.sensitive.search(q) or self._names_outside_allowlist(q)):
            return DbRoute("refuse", reason="table_forbidden", say=self.tset.refusals["table_forbidden"],
                           detail="问到的数据不在白名单表内")
        if not in_scope:
            return None
        for t in self.tset.templates:
            if t.intent_hint is not None and t.intent_hint.search(q):
                say = render(self.tset.refusals["param_invalid"], {"label": "查询条件"})
                return DbRoute("refuse", reason="param_invalid", say=say,
                               detail=f"像模板 {t.id} 的问法，但整句没对上模板")
        if self.tset.db_anchor.search(q):
            return DbRoute("refuse", reason="no_template", say=self.tset.refusals["no_template"],
                           detail="提到示例库，但没有对应的查询模板")
        return None

    def _in_scope(self, q: str) -> bool:
        """句子落在示例库范围内：提到示例库/数据库/某张表/SQL 痕迹，或提到设定集里的人名。"""
        return bool(self.tset.db_anchor.search(q)) or any(p in q for p in self.tset.people)

    # -------------------------------------------------------------- 执行

    def _names_outside_allowlist(self, q: str) -> list[str]:
        """句中出现的 demo_ 表名或系统库名，凡不在白名单的都算越界。"""
        out = []
        for word in _ASCII_NAME_RE.findall(q):
            for part in word.lower().split("."):
                if part in self.cfg.allowlist:
                    continue
                if part.startswith(("demo_", "pg_")) or part in SYSTEM_SCHEMAS:
                    out.append(part)
        return out

    def answer(self, route: DbRoute) -> DbAnswer:
        assert route.kind == "answer" and route.match is not None
        m = route.match
        t = m.template
        # 执行前再过一遍闸门（防止模板对象在内存里被改）
        guarded = check_select(t.guarded.sql, self.cfg.allowlist)
        args = m.bind_args()
        result: QueryResult = run_select(self.cfg, guarded, args)
        values_base = dict(m.binds)
        values_base["row_count"] = len(result.rows)
        sentences: list[str] = []
        if not result.rows:
            sentences.append(render(t.answer["empty"], values_base))
        elif t.answer.get("one") and len(result.rows) == 1 and not t.answer.get("each"):
            sentences.append(render(t.answer["one"], {**values_base, **result.rows[0]}))
        else:
            if t.answer.get("head"):
                sentences.append(render(t.answer["head"], {**values_base, **result.rows[0]}))
            fmt = t.answer.get("each") or t.answer["one"]
            for row in result.rows:
                sentences.append(render(fmt, {**values_base, **row}))
            if result.truncated:
                sentences.append(f"结果较多，只播报前 {len(result.rows)} 条。")
        sentences.append(DATA_NOTICE)
        out: list[str] = []
        for s in sentences:
            out.extend(_split(s))
        data_source = {
            "kind": "database",
            "label": SOURCE_LABEL,
            "engine": self.cfg.engine,
            "engine_label": self.cfg.label,
            "database": self.cfg.database,
            "tables": list(guarded.tables),
            "template_id": t.id,
            "fictional": True,
        }
        sources = []
        for table in guarded.tables:
            label = t.table_labels.get(table, table)
            sources.append({
                "doc_name": f"示例库 · {table}",
                "doc_title": f"{SOURCE_LABEL} · {label}",
                "chunk_id": f"db:{self.cfg.engine}:{t.id}:{table}",
                "snippet": f"{label}（{table}）；模板「{t.title}」；{self.cfg.label} 只读查询返回 {len(result.rows)} 行。"
                           f"数据均为虚构，仅做演示用途。",
                "score": 1.0,
                "retriever": "database",
                "data_source": data_source,
            })
        self.audit({"outcome": "answered", "template": t.id, "tables": list(guarded.tables),
                    "binds": {k: fmt_value(v) for k, v in m.binds.items()}, "row_count": len(result.rows),
                    "elapsed_ms": result.elapsed_ms})
        return DbAnswer(t.id, out, sources, len(result.rows), result.truncated, result.elapsed_ms,
                        guarded.tables, data_source)

    def audit(self, record: dict[str, Any]) -> None:
        if self.audit_path is None:
            return
        rec = {"ts": _dt.datetime.now().astimezone().isoformat(timespec="milliseconds"),
               "engine": self.cfg.engine, **record}
        try:
            with self._audit_lock:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            # 审计写盘失败不挡问答，但要留痕
            log.warning("数据库审计日志写入失败：%s", exc)


__all__ = ["DbQA", "DbRoute", "DbAnswer", "DbUnavailable", "SqlRejected", "DATA_NOTICE", "SOURCE_LABEL"]
