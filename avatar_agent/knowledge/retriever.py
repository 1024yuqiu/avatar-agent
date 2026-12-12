"""双路检索：关键词（BM25，字二元组）＋向量（CPU 句向量模型，本进程加载或调向量服务），按 RRF 融合。

- 关键词路：中文按字切 unigram + bigram，英文数字按词，BM25（k1=1.5, b=0.75）。对数字、专名（「B 厅」「VPN」）敏感。
- 向量路：KB_EMBED_MODEL_DIR 指向的 BGE 类句向量模型（CPU 推理，CLS 池化 + L2 归一化），块向量建索引时一次算好。
  模型目录不存在时向量路关闭、只走关键词路，并在 retriever 字段里如实标 keyword。
  KB_EMBED_BACKEND=http 时改调 OpenAI 形状的向量服务（POST {base}/embeddings，同一份 bge-small-zh-v1.5 权重），
  本进程不导入 torch；查询前缀、单位化与余弦口径与本地版相同。
- 融合：RRF（k=60）排序；返回的 score 取该块的向量余弦（有向量路时）或归一化 BM25，0–1，供拒答门槛使用。
"""

from __future__ import annotations

import http.client
import json
import math
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..contracts import ErrorCode, ServiceError
from .corpus import Chunk, load_corpus

_WORD = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
_STOP = set("的了吗呢吧啊么是在要和与及或我你他她它们这那哪个几多少什么怎么如何能会可以需要请问一下")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    units = _WORD.findall(text.lower())
    toks = [u for u in units if not (len(u) == 1 and u in _STOP)]
    cjk = [u for u in units if len(u) == 1 and "\u4e00" <= u <= "\u9fff"]
    toks += [a + b for a, b in zip(cjk, cjk[1:])]
    return toks


class Bm25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # bge-zh 官方检索指令，只加在查询上，块文本不加


class Embedder:
    """BGE 类模型的 CPU 句向量（transformers + torch，按需导入）。"""

    QUERY_PREFIX = QUERY_PREFIX
    thread_safe = False  # 同一个模型对象不并发前向，查询时加锁

    def __init__(self, model_dir: Path, threads: int = 4):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModel.from_pretrained(str(model_dir)).eval()
        self.name = model_dir.name

    def encode(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        torch = self._torch
        out: list[list[float]] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt")
                vec = self.model(**enc).last_hidden_state[:, 0]
                vec = torch.nn.functional.normalize(vec, dim=-1)
                out.extend(vec.tolist())
        return out


class HttpEmbedder:
    """OpenAI 形状向量服务的客户端：POST {base_url}/embeddings，body {model, input[]}，读 data[].embedding。

    与 Embedder 同一个 encode(texts) 接口，只用标准库，不导入 torch。服务端须是同一份 bge-small-zh-v1.5 权重
    （CLS 池化 + L2 单位化）；这里再单位化一次（对单位向量是恒等变换），余弦口径与本地版一致。
    回环地址不走代理（系统代理变量常不排除 127.0.0.1）；其余地址照 urllib 默认读代理环境变量。
    """

    QUERY_PREFIX = QUERY_PREFIX
    thread_safe = True  # 每次调用各开一条 HTTP 连接，不共享可变状态（dim 只在首次应答时写一次）

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 15.0, batch: int = 32):
        self.url = base_url.rstrip("/") + "/embeddings"
        self._key = api_key
        self.model = model
        self.name = model
        self.timeout_s = timeout_s
        self.batch = batch
        self.dim: int | None = None
        host = (urlsplit(self.url).hostname or "").lower()
        loopback = host in ("localhost", "::1") or host.startswith("127.")
        self._opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if loopback else []))

    def __repr__(self) -> str:  # 不打印令牌
        return f"HttpEmbedder(url={self.url!r}, model={self.model!r})"

    def encode(self, texts: list[str], batch: int | None = None) -> list[list[float]]:
        step = batch or self.batch
        out: list[list[float]] = []
        for i in range(0, len(texts), step):
            out.extend(self._post(texts[i:i + step]))
        return out

    def _post(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts}, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._key:
            headers["Authorization"] = "Bearer " + self._key
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", "replace")
            raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"向量服务返回 HTTP {exc.code}",
                               {"status": exc.code, "body": detail}) from None
        except (socket.timeout, TimeoutError):
            raise ServiceError(ErrorCode.UPSTREAM_TIMEOUT, "向量服务超时") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:  # 含连接被重置、应答被截断
            raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"向量服务连不上或应答中断：{type(exc).__name__}: {exc}") from None
        except ValueError as exc:  # 应答不是 UTF-8 JSON
            raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"向量服务应答不是 JSON：{exc}") from None
        return self._parse(obj, len(texts))

    def _parse(self, obj: Any, n: int) -> list[list[float]]:
        def bad(msg: str) -> ServiceError:
            return ServiceError(ErrorCode.UPSTREAM_ERROR, f"向量服务应答不合契约：{msg}")

        data = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(data, list) or len(data) != n:
            raise bad(f"data 应为 {n} 条，实为 {len(data) if isinstance(data, list) else type(data).__name__}")
        if all(isinstance(d, dict) and isinstance(d.get("index"), int) for d in data):
            data = sorted(data, key=lambda d: d["index"])
            if [d["index"] for d in data] != list(range(n)):
                raise bad("data[].index 不是 0..n-1")
        vecs: list[list[float]] = []
        for d in data:
            v = d.get("embedding") if isinstance(d, dict) else None
            if not isinstance(v, list) or not v or not all(isinstance(x, (int, float)) for x in v):
                raise bad("embedding 应为非空浮点数组（encoding_format=float）")
            norm = math.sqrt(sum(x * x for x in v))
            if not norm > 0:
                raise bad("embedding 是零向量")
            vecs.append([x / norm for x in v])
        dims = {len(v) for v in vecs}
        if len(dims) != 1 or (self.dim is not None and dims != {self.dim}):
            raise bad(f"向量维度不一致：{sorted(dims)}（此前 {self.dim}）")
        self.dim = dims.pop()
        return vecs


@dataclass
class Hit:
    chunk: Chunk
    score: float
    retriever: str
    bm25: float
    cosine: float | None

    def to_dict(self) -> dict[str, Any]:
        return {"doc_name": self.chunk.doc_name, "doc_title": self.chunk.doc_title, "chunk_id": self.chunk.chunk_id,
                "section": self.chunk.section, "snippet": self.chunk.text, "score": round(self.score, 4),
                "retriever": self.retriever, "bm25": round(self.bm25, 3),
                "cosine": None if self.cosine is None else round(self.cosine, 4)}


class HybridRetriever:
    def __init__(self, kb_dir: Path, embed_model_dir: Path | None, embedder: Embedder | HttpEmbedder | None = None):
        """embedder 不为空时直接用它（HTTP 向量后端）；否则 embed_model_dir 有模型就本进程加载，没有就只走关键词路。"""
        t0 = time.perf_counter()
        self.chunks = load_corpus(kb_dir)
        if not self.chunks:
            raise FileNotFoundError(f"文档集为空：{kb_dir}")
        self.bm25 = Bm25([c.search_text for c in self.chunks])
        self.embedder: Embedder | HttpEmbedder | None = embedder
        self.vectors: list[list[float]] = []
        if self.embedder is None and embed_model_dir is not None and (embed_model_dir / "config.json").is_file():
            self.embedder = Embedder(embed_model_dir)
        if self.embedder is not None:
            self.vectors = self.embedder.encode([c.search_text for c in self.chunks])
        self.build_ms = round((time.perf_counter() - t0) * 1000, 1)
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        return "hybrid" if self.embedder else "keyword"

    def search(self, query: str, top_k: int) -> list[Hit]:
        bm = self.bm25.scores(query)
        bm_max = max(bm) or 1.0
        order_bm = sorted(range(len(bm)), key=lambda i: -bm[i])
        rank_bm = {i: r for r, i in enumerate(order_bm)}
        cos: list[float] | None = None
        if self.embedder is not None:
            if self.embedder.thread_safe:
                qv = self.embedder.encode([QUERY_PREFIX + query])[0]
            else:
                with self._lock:  # 模型推理不保证线程安全
                    qv = self.embedder.encode([QUERY_PREFIX + query])[0]
            cos = [sum(a * b for a, b in zip(qv, v)) for v in self.vectors]
            order_v = sorted(range(len(cos)), key=lambda i: -cos[i])
            rank_v = {i: r for r, i in enumerate(order_v)}
            fused = {i: 1 / (RRF_K + rank_bm[i]) + 1 / (RRF_K + rank_v[i]) for i in range(len(bm))}
        else:
            fused = {i: 1 / (RRF_K + rank_bm[i]) for i in range(len(bm))}
        best = sorted(fused, key=lambda i: -fused[i])[:top_k]
        hits = []
        for i in best:
            score = cos[i] if cos is not None else bm[i] / bm_max
            hits.append(Hit(self.chunks[i], max(0.0, min(1.0, score)), self.mode, bm[i],
                            None if cos is None else cos[i]))
        return hits
