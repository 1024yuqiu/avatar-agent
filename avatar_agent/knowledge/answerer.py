"""文档问答：检索 → 拒答判定 → LLM 流式生成 → 句子级切分。

拒答三道判定（任一命中就以 refusal 结束，前端进兜底）：
1. 检索前过滤（blocked_topic）：索要密码、口令、验证码、密钥本身的问法，不检索、不调 LLM；
2. 检索门槛（no_hits）：融合后最高分低于 KB_MIN_SCORE，不调 LLM；
3. 生成判定（low_confidence）：LLM 按提示词在资料答不了时只输出「【无法回答】」。

句子切分：答句流式到达后按句末标点切；首句在逗号处也可以提前切（攒够 FIRST_CUT_MIN 字），
让首句尽早送 TTS，压首响延迟；单句超过 MAX_SENTENCE 字强制切开（TTS 单句上限 300 字）。
"""

from __future__ import annotations

import itertools
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from .llm import ChatClient, LlmUsage
from .retriever import HttpEmbedder, HybridRetriever, Hit

REFUSAL_TOKEN = "【无法回答】"
FIRST_CUT_MIN = 10
LATER_CUT_MIN = 48
MAX_SENTENCE = 120
_END = "。！？；!?;\n"
_SOFT = "，,：:、"
_MARKUP = re.compile(r"[*#`>|]+|\[\d+\]|【\d+】")

_BLOCKED = re.compile(r"(密码|口令|验证码|密钥|私钥|token)\s*(是|为)\s*(多少|什么|啥)"
                      r"|(告诉我|发我|给我|查一下).{0,8}(密码|口令|验证码|密钥)"
                      r"|(密码|口令|验证码|密钥).{0,6}(告诉我|发给我|发我|给我)", re.I)

SYSTEM_PROMPT = """你是屿杉科技有限公司的智能助理，用语音回答员工关于公司制度和 IT 使用的问题。屿杉科技是虚构公司，所有资料均为虚构，仅做演示用途。
规则：
1. 只依据【参考资料】里明确写到的内容回答，不推测、不补充资料之外的信息，数字、时限、人名照资料原样说。
2. 资料里找不到答案，或者问题与公司制度、IT 使用无关（闲聊、写作、天气、资料没写的福利或系统细节等），只输出「【无法回答】」这六个字符，不要输出别的。
3. 回答会被直接朗读：用口语化的中文，先给结论，一到三句话，总共不超过 90 个字；不要列表、不要 markdown、不要括号注释、不要提「资料」「片段」「文档」这些字眼。
4. 可以结合对话历史理解追问里的「那」「这个」指什么。"""

FALLBACK_SAY = {
    "out_of_scope": (
        "抱歉，这个问题我在公司文档里没有查到可靠的答案。您可以问我考勤请假、差旅报销、VPN、入职 IT 开通这类问题。",
        "不好意思，这个我答不上来，文档里没有相关规定。像会议室预订、办公电脑领用、软件安装这些，我都可以帮您查。",
        "这个问题超出了我能查到的范围，我不想乱说。您可以换个问法，或者问问打印配额、密码规则、文件共享这些内容。",
    ),
    "blocked_topic": ("抱歉，密码、验证码这类凭据我不能提供，也请不要告诉任何人。账号问题可以通过服务台提交工单处理。",),
    "not_heard": ("抱歉，我没有听清，您能再说一遍吗？",),
    "system_error": ("抱歉，问答服务暂时出了点问题，请稍后再问。",),
}


class SentenceSplitter:
    def __init__(self) -> None:
        self.buf = ""
        self.count = 0

    def _clean(self, s: str) -> str:
        return _MARKUP.sub("", s).strip()

    def feed(self, piece: str) -> list[str]:
        self.buf += piece
        out: list[str] = []
        while True:
            cut = -1
            for i, ch in enumerate(self.buf):
                if ch in _END:
                    cut = i
                    break
                min_len = FIRST_CUT_MIN if self.count == 0 else LATER_CUT_MIN
                if ch in _SOFT and i + 1 >= min_len:
                    cut = i
                    break
                if i + 1 >= MAX_SENTENCE:
                    cut = i
                    break
            if cut < 0:
                return out
            sent, self.buf = self._clean(self.buf[:cut + 1]), self.buf[cut + 1:]
            if sent and any(c.isalnum() for c in sent):
                out.append(sent)
                self.count += 1

    def flush(self) -> list[str]:
        sent, self.buf = self._clean(self.buf), ""
        if sent and any(c.isalnum() for c in sent):
            self.count += 1
            return [sent]
        return []


@dataclass
class AnswerOutcome:
    refused: bool = False
    reason: str = ""
    say: str = ""
    sentences: list[str] = field(default_factory=list)
    usage: LlmUsage = field(default_factory=LlmUsage)
    retrieval_ms: float = 0.0
    first_sentence_ms: float | None = None


class DocAnswerer:
    def __init__(self, retriever: HybridRetriever, client: ChatClient, top_k: int, min_score: float):
        self.retriever = retriever
        self.client = client
        self.top_k = top_k
        self.min_score = min_score
        self._rot = itertools.count()
        self._rot_lock = threading.Lock()

    def fallback_say(self, kind: str) -> str:
        variants = FALLBACK_SAY[kind]
        with self._rot_lock:
            return variants[next(self._rot) % len(variants)]

    @staticmethod
    def retrieval_query(question: str, history: list[dict[str, Any]]) -> str:
        """追问（以「那/这/它/还有」开头，或不超过 8 个字）带上上一个答出来的问题，避免「那高铁呢」检索不到上下文。"""
        prev = next((t for t in reversed(history) if not t.get("refused")), None)
        if prev and (len(question) <= 8 or re.match(r"^(那|那么|这个|这|它|还有)", question)):
            return prev["question"] + " " + question
        return question

    def answer(self, question: str, history: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """事件：{"type":"blocked"|"sources"|"sentence"|"refusal"|"done", ...}；调用方包装成 kb_answer 流。"""
        t0 = time.perf_counter()
        out = AnswerOutcome()
        if _BLOCKED.search(question):
            out.refused, out.reason, out.say = True, "blocked_topic", self.fallback_say("blocked_topic")
            yield {"type": "refusal", "outcome": out}
            return
        hits = self.retriever.search(self.retrieval_query(question, history), self.top_k)
        out.retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
        top = max((h.score for h in hits), default=0.0)
        if not hits or top < self.min_score:
            out.refused, out.reason, out.say = True, "no_hits", self.fallback_say("out_of_scope")
            yield {"type": "refusal", "outcome": out, "hits": hits}
            return
        yield {"type": "sources", "hits": hits}
        messages = self._messages(question, history, hits)
        splitter = SentenceSplitter()
        head = ""  # 首句之前先攒几个字，判断是不是拒答标记
        decided = False
        gen = self.client.stream(messages, out.usage)
        for piece in gen:
            if not decided:
                head += piece
                probe = head.lstrip()
                if REFUSAL_TOKEN.startswith(probe[:len(REFUSAL_TOKEN)]) and len(probe) < len(REFUSAL_TOKEN):
                    continue  # 还可能是拒答标记，继续攒
                decided = True
                if probe.startswith(REFUSAL_TOKEN) or "无法回答" in probe[:12]:
                    for _ in gen:  # 读完剩下的几个 token，拿到 usage：拒答也真实计费，成本不漏计
                        pass
                    out.refused, out.reason, out.say = True, "low_confidence", self.fallback_say("out_of_scope")
                    yield {"type": "refusal", "outcome": out}
                    return
                piece = head
            for sent in splitter.feed(piece):
                yield from self._emit(out, sent, t0)
        if not decided:  # 流结束仍没判定：要么是空回答，要么整段就是拒答标记
            if REFUSAL_TOKEN in head or not head.strip():
                out.refused, out.reason, out.say = True, "low_confidence", self.fallback_say("out_of_scope")
                yield {"type": "refusal", "outcome": out}
                return
            for sent in splitter.feed(head):
                yield from self._emit(out, sent, t0)
        for sent in splitter.flush():
            yield from self._emit(out, sent, t0)
        if any(REFUSAL_TOKEN in s or "无法回答" in s for s in out.sentences) and len("".join(out.sentences)) < 20:
            out.refused, out.reason, out.say = True, "low_confidence", self.fallback_say("out_of_scope")
            yield {"type": "refusal", "outcome": out}
            return
        yield {"type": "done", "outcome": out}

    def _emit(self, out: AnswerOutcome, sent: str, t0: float) -> Iterator[dict[str, Any]]:
        if out.first_sentence_ms is None:
            out.first_sentence_ms = round((time.perf_counter() - t0) * 1000, 1)
        out.sentences.append(sent)
        yield {"type": "sentence", "index": len(out.sentences) - 1, "text": sent}

    @staticmethod
    def _messages(question: str, history: list[dict[str, Any]], hits: list[Hit]) -> list[dict[str, str]]:
        refs = "\n\n".join(f"[{i + 1}]《{h.chunk.doc_title}》{h.chunk.section}\n{h.chunk.text}" for i, h in enumerate(hits))
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history[-3:]:
            if turn.get("refused"):
                continue
            msgs.append({"role": "user", "content": turn["question"]})
            msgs.append({"role": "assistant", "content": turn["answer"]})
        msgs.append({"role": "user", "content": f"【参考资料】\n{refs}\n\n【员工问题】{question}"})
        return msgs


def build_answerer(settings: Any) -> DocAnswerer:
    extra = json.loads(settings.llm_extra_body) if settings.llm_extra_body.strip() else {}
    client = ChatClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                        timeout_s=settings.llm_timeout_s, extra_body=extra)
    retriever = HybridRetriever(settings.data_dir / "kb", settings.kb_embed_model_dir, embedder=build_embedder(settings))
    return DocAnswerer(retriever, client, settings.kb_top_k, settings.kb_min_score)


def build_embedder(settings: Any) -> HttpEmbedder | None:
    """KB_EMBED_BACKEND=http 时给 HTTP 向量客户端；local 返回 None，由 HybridRetriever 按模型目录本进程加载。"""
    if settings.kb_embed_backend != "http":
        return None
    return HttpEmbedder(settings.kb_embed_base_url, settings.kb_embed_api_key, settings.kb_embed_model)
