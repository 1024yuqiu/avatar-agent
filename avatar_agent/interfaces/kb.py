"""kb_search / kb_answer：知识库检索与问答。第二期接双路检索（向量 + 关键词）与 LLM 流式生成。"""

from __future__ import annotations

import time
import uuid
from typing import Any, Iterator

from ..contracts import ErrorCode, ServiceError
from .registry import Field, InterfaceSpec, StreamEvent

_HIT_FIELDS = (
    Field("doc_name", "string", required=True, description="文档文件名（出处栏显示）"),
    Field("doc_title", "string", required=True, description="文档标题"),
    Field("chunk_id", "string", required=True, description="片段编号，可点开核对原文"),
    Field("snippet", "string", required=True, description="片段原文"),
    Field("score", "number", required=True, description="融合相似度，0–1"),
    Field("retriever", "string", required=True, description="命中来源；database=示例库模板查询",
          enum=("vector", "keyword", "hybrid", "database")),
)


def _placeholder_hits(query: str, top_k: int) -> list[dict[str, Any]]:
    hit = {
        "doc_name": "（占位）doc-00-placeholder.md",
        "doc_title": "（占位）文档集未导入",
        "chunk_id": "doc-00#0",
        "snippet": f"（检索桩）未建索引，查询「{query[:40]}」无真实结果。",
        "score": 0.0,
        "retriever": "hybrid",
    }
    return [hit][:top_k]


def _search_handler(ctx: Any, p: dict[str, Any]) -> dict[str, Any]:
    query = p["query"].strip()
    if not query:
        raise ServiceError(ErrorCode.INVALID_INPUT, "query 不能全是空白", {"field": "query"})
    top_k = p.get("top_k", ctx.settings.kb_top_k)
    t0 = time.perf_counter()
    answerer = getattr(ctx, "answerer", None)
    if answerer is not None:
        hits = [h.to_dict() for h in answerer.retriever.search(query, top_k)]
        return {"query": query, "top_k": top_k, "hits": hits,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3), "is_stub": False}
    hits = _placeholder_hits(query, top_k)
    return {
        "query": query,
        "top_k": top_k,
        "hits": hits,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        "is_stub": True,
    }


SEARCH_SPEC = InterfaceSpec(
    name="kb_search",
    summary="双路检索（向量 + 关键词）合成文档集，返回带出处的片段",
    mode="unary",
    inputs=(
        Field("query", "string", required=True, description="检索语句", min_length=1, max_length=500),
        Field("top_k", "integer", description="返回片段数；不填取 KB_TOP_K", minimum=1, maximum=20),
    ),
    outputs=(
        Field("query", "string", required=True, description="去首尾空白后的检索语句"),
        Field("top_k", "integer", required=True, description="实际使用的 top_k"),
        Field("hits", "array", required=True, description="片段列表，按 score 降序；元素字段见 hit_fields"),
        Field("elapsed_ms", "number", required=True, description="检索耗时（分段日志的检索段）"),
        Field("is_stub", "boolean", required=True, description="是否桩结果"),
    ),
    errors=(ErrorCode.INVALID_INPUT, ErrorCode.INDEX_NOT_READY, ErrorCode.INTERNAL),
    handler=_search_handler,
    example_input={"query": "出差住宿报销标准是多少", "top_k": 3},
    implementation="LLM_PROVIDER 非桩时为真实现：10 篇合成文档按节切块，BM25（字二元组）+ bge-small-zh CPU 向量，RRF 融合；否则 1 条占位片段",
    notes="hits 元素字段：" + "、".join(f"{f.name}（{f.description}）" for f in _HIT_FIELDS),
)


# ---------------------------------------------------------------- kb_answer


def _answer_handler(ctx: Any, p: dict[str, Any]) -> Iterator[dict[str, Any]]:
    # 前置校验全部在返回迭代器之前完成，流开始前就能按出错信封返回
    question = p["question"].strip()
    if not question:
        raise ServiceError(ErrorCode.INVALID_INPUT, "question 不能全是空白", {"field": "question"})
    session_id = ctx.sessions.resolve(p.get("session_id"))
    if not session_id:
        raise ServiceError(ErrorCode.SESSION_NOT_FOUND, "会话不存在或已被重置",
                           {"session_id": p.get("session_id"), "current": ctx.sessions.current_id})
    db = getattr(ctx, "db", None)
    if db is not None:
        route = db.route(question)  # 只看文字、不连库；不是数据库问题返回 None，交回文档问答
        if route is not None:
            return _db_stream(ctx, db, route, question, session_id)
    s = ctx.settings
    if s.llm_provider != "stub":
        if not s.llm_credentials_present:
            raise ServiceError(ErrorCode.CREDENTIALS_MISSING, "LLM_API_KEY 未设置")
        if getattr(ctx, "answerer", None) is None:
            raise ServiceError(ErrorCode.INDEX_NOT_READY, "文档问答未初始化")
        return _doc_stream(ctx, question, session_id)
    history = ctx.sessions.history(session_id)

    def stream() -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        turn_ref = "a-" + uuid.uuid4().hex[:8]
        yield {"type": "meta", "answer_id": turn_ref, "session_id": session_id, "history_turns": len(history)}
        hits = _placeholder_hits(question, s.kb_top_k)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 3)
        yield {"type": "sources", "sources": hits}
        sentences = ["（问答桩）语音问答链路尚未接入。", "第二期接入检索与大模型后，这里逐句给出答案。"]
        first_token_ms = round((time.perf_counter() - t0) * 1000, 3)
        for i, text in enumerate(sentences):
            yield {"type": "sentence", "index": i, "text": text}
        answer = "".join(sentences)
        turn_id = ctx.sessions.append(session_id, question, answer, refused=False)
        yield {
            "type": "done",
            "turn_id": turn_id,
            "refused": False,
            "sentence_count": len(sentences),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "timings": {
                "retrieval_ms": retrieval_ms,
                "llm_first_token_ms": first_token_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000, 3),
            },
            "is_stub": True,
        }

    return stream()


def _doc_stream(ctx: Any, question: str, session_id: str) -> Iterator[dict[str, Any]]:
    """文档问答真实现：检索 → 拒答判定 → LLM 流式生成 → 逐句发出。被打断（生成器关闭）时不写会话。"""
    from ..pricing import llm_cost

    answerer = ctx.answerer
    history = ctx.sessions.history(session_id)

    def stream() -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        yield {"type": "meta", "answer_id": "a-" + uuid.uuid4().hex[:8], "session_id": session_id,
               "history_turns": len(history), "retriever": answerer.retriever.mode}
        for ev in answerer.answer(question, history):
            if ev["type"] == "sources":
                yield {"type": "sources", "sources": [h.to_dict() for h in ev["hits"]]}
            elif ev["type"] == "sentence":
                yield {"type": "sentence", "index": ev["index"], "text": ev["text"]}
            else:
                out = ev["outcome"]
                usage = out.usage.as_dict()
                cost = llm_cost(ctx.settings, usage) if out.usage.prompt_tokens else {"yuan": 0.0, "yuan_peak": 0.0,
                                                                                       "peak": None}
                timings = {"retrieval_ms": out.retrieval_ms, "llm_first_token_ms": out.usage.first_token_ms,
                           "first_sentence_ms": out.first_sentence_ms, "llm_total_ms": out.usage.total_ms,
                           "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
                if ev["type"] == "refusal":
                    ctx.sessions.append(session_id, question, out.say, refused=True)
                    top = ev.get("hits") or []
                    yield {"type": "refusal", "reason": out.reason, "fallback_kind": "out_of_scope",
                           "detail": f"{out.reason}" + (f"：最高分 {top[0].score:.3f}" if top else ""),
                           "say": out.say, "usage": usage, "cost": cost, "timings": timings}
                    return
                answer = "".join(out.sentences)
                turn_id = ctx.sessions.append(session_id, question, answer, refused=False)
                yield {"type": "done", "turn_id": turn_id, "refused": False, "sentence_count": len(out.sentences),
                       "usage": usage, "cost": cost, "timings": timings, "is_stub": False}
                return

    return stream()


def _db_stream(ctx: Any, db: Any, route: Any, question: str, session_id: str) -> Iterator[dict[str, Any]]:
    """数据库问答分支：与文档问答同一套流式事件，前端照常逐句送 TTS、驱动状态机。"""
    from ..db.connector import DbUnavailable
    from ..db.guard import SqlRejected

    history_turns = len(ctx.sessions.history(session_id))

    def stream() -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        meta = {"type": "meta", "answer_id": "a-" + uuid.uuid4().hex[:8], "session_id": session_id,
                "history_turns": history_turns, "route": "database"}
        if route.corrections:
            meta["name_corrections"] = [{"heard": a, "name": b} for a, b in route.corrections]
        yield meta
        if route.kind == "refuse":
            db.audit({"outcome": "refused", "rule": route.reason, "detail": route.detail, "question": question})
            ctx.sessions.append(session_id, question, route.say, refused=True)
            ms = round((time.perf_counter() - t0) * 1000, 3)
            yield {"type": "refusal", "reason": "db_rejected", "fallback_kind": "out_of_scope",
                   "detail": f"{route.reason}：{route.detail}", "db_rule": route.reason, "say": route.say,
                   "timings": {"retrieval_ms": ms, "llm_first_token_ms": ms, "total_ms": ms}}
            return
        try:
            ans = db.answer(route)
        except (DbUnavailable, SqlRejected) as exc:
            rule = getattr(exc, "rule", "db_unavailable")
            db.audit({"outcome": "error", "rule": rule, "detail": str(exc), "question": question})
            yield {"type": "error", "error": ServiceError(
                ErrorCode.DB_UNAVAILABLE, "示例库查询失败", {"engine": db.cfg.engine, "rule": rule}).to_dict()}
            return
        query_ms = round((time.perf_counter() - t0) * 1000, 3)
        yield {"type": "sources", "sources": ans.sources, "data_source": ans.data_source}
        for i, text in enumerate(ans.sentences):
            yield {"type": "sentence", "index": i, "text": text}
        turn_id = ctx.sessions.append(session_id, question, "".join(ans.sentences), refused=False)
        yield {
            "type": "done",
            "turn_id": turn_id,
            "refused": False,
            "sentence_count": len(ans.sentences),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "timings": {"retrieval_ms": query_ms, "llm_first_token_ms": query_ms, "db_query_ms": ans.elapsed_ms,
                        "total_ms": round((time.perf_counter() - t0) * 1000, 3)},
            "route": "database",
            "data_source": ans.data_source,
            "row_count": ans.row_count,
            "is_stub": False,
        }

    return stream()


ANSWER_SPEC = InterfaceSpec(
    name="kb_answer",
    summary="结合会话上下文回答问题：流式逐句吐出答案与出处，或以拒答标记结束",
    mode="stream",
    inputs=(
        Field("question", "string", required=True, description="用户问题（ASR 文本或预置问题）",
              min_length=1, max_length=500),
        Field("session_id", "string", description="会话 id；不填用当前会话。上下文由服务端会话提供"),
    ),
    stream_events=(
        StreamEvent("meta", "流的第一行", (
            Field("answer_id", "string", required=True, description="本次回答 id"),
            Field("session_id", "string", required=True, description="所用会话"),
            Field("history_turns", "integer", required=True, description="带入的上文轮数"),
            Field("route", "string", description="database=走示例库模板查询；不带则为文档问答",
                  enum=("database",)),
            Field("name_corrections", "array", description="数据库问答：按设定集人名做的同音纠正（heard→name）"),
            Field("retriever", "string", description="文档问答：hybrid / keyword"),
        )),
        StreamEvent("sources", "检索完成即发，出处栏用；拒答时不发", (
            Field("sources", "array", required=True, description="片段列表，元素字段同 kb_search.hits；"
                  "数据库问答时 retriever=database，另带 data_source"),
            Field("data_source", "object", description="数据库问答时：label（示例库·虚构数据）/ engine / tables / "
                  "template_id / fictional"),
        )),
        StreamEvent("sentence", "句子级切分后逐句发出，前端逐句送 tts_synthesize", (
            Field("index", "integer", required=True, description="句序号，从 0 起"),
            Field("text", "string", required=True, description="一句答案正文（不含出处标注）"),
        )),
        StreamEvent("done", "正常结束（终止事件）", (
            Field("turn_id", "string", required=True, description="写入会话的轮次 id"),
            Field("refused", "boolean", required=True, description="恒为 false"),
            Field("sentence_count", "integer", required=True, description="句数"),
            Field("usage", "object", required=True, description="prompt_tokens / completion_tokens，用于成本折算"),
            Field("timings", "object", required=True, description="retrieval_ms / llm_first_token_ms / total_ms；"
                  "文档问答另有 first_sentence_ms / llm_total_ms，数据库问答另有 db_query_ms"),
            Field("is_stub", "boolean", required=True, description="是否桩结果"),
            Field("route", "string", description="database=示例库模板查询", enum=("database",)),
            Field("data_source", "object", description="同 sources.data_source"),
            Field("row_count", "integer", description="数据库问答返回行数"),
            Field("cost", "object", description="文档问答：yuan（调用时段实付价）/ yuan_peak（全按高峰价）/ peak"),
        ), terminal=True),
        StreamEvent("refusal", "拒答（终止事件）：前端据此发状态机 refusal 事件进兜底", (
            Field("reason", "string", required=True, description="拒答原因；db_rejected=数据库问题被受控查询拒绝",
                  enum=("no_hits", "low_confidence", "blocked_topic", "db_rejected")),
            Field("fallback_kind", "string", required=True, description="兜底话术类别，见状态机 fallback_kinds",
                  enum=("out_of_scope",)),
            Field("detail", "string", description="给日志看的说明（不播报）"),
            Field("db_rule", "string", description="db_rejected 时的具体规则",
                  enum=("write_forbidden", "table_forbidden", "param_invalid", "no_template")),
            Field("say", "string", description="兜底播报文本（文档问答为话术变体轮换；db_rejected 为具体拒绝原因）"),
            Field("usage", "object", description="文档问答：本次 LLM 调用的 token（拒答也照实计费）"),
            Field("cost", "object", description="文档问答：yuan（调用时段实付价）/ yuan_peak（全按高峰价）/ peak"),
            Field("timings", "object", required=True, description="同 done.timings"),
        ), terminal=True),
        StreamEvent("error", "流中途出错（终止事件）：前端据此发状态机 pipeline_error 事件", (
            Field("error", "object", required=True, description="同出错信封的 error 对象"),
        ), terminal=True),
    ),
    errors=(
        ErrorCode.INVALID_INPUT, ErrorCode.SESSION_NOT_FOUND, ErrorCode.INDEX_NOT_READY,
        ErrorCode.CREDENTIALS_MISSING, ErrorCode.ENGINE_NOT_IMPLEMENTED, ErrorCode.UPSTREAM_ERROR,
        ErrorCode.UPSTREAM_TIMEOUT, ErrorCode.DB_UNAVAILABLE, ErrorCode.INTERNAL,
    ),
    handler=_answer_handler,
    example_input={"question": "出差住宿报销标准是多少？"},
    implementation=("文档问答：LLM_PROVIDER=openai_compatible 时为真实现（凭据在 .env）——敏感过滤 → 双路检索（BM25 + CPU 向量，RRF）"
                    " → 检索门槛 → LLM 流式生成（资料答不了输出拒答标记）→ 句子级切分逐句发出；LLM_PROVIDER=stub 时为两句占位答案。"
                    "数据库问答为真实现（DB_ENGINE=mysql/postgresql）：模板匹配 → 只读查询示例库 → 逐句播报文本"),
    notes="客户端断开连接即视为打断：生成器被关闭，上游 LLM 流随之关闭，被打断的这一问不写入会话。",
)

SPECS = (SEARCH_SPEC, ANSWER_SPEC)
