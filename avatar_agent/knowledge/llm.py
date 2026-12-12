"""OpenAI 兼容 /chat/completions 流式客户端（标准库 urllib，不引 SDK）。

只用到流式对话：逐个吐出 content 增量，最后给出 usage（含 DeepSeek 的缓存命中/未命中 token）。
凭据只从 Settings 取，不进日志；连接走系统代理环境变量（urllib 默认行为）。
"""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..contracts import ErrorCode, ServiceError


@dataclass
class LlmUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reported: bool = False  # 流里真收到了 usage 块；False 时 token 为 0 是「没拿到」，不是「没花钱」
    reasoning_chars: int = 0  # 思考模式增量（reasoning_content）字数；LLM_EXTRA_BODY 关掉思考时应为 0
    started_at: float = 0.0  # time.time()，用于按调用时段折算单价
    first_token_ms: float | None = None
    total_ms: float | None = None
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prompt_cache_hit_tokens": self.cache_hit_tokens,
            "prompt_cache_miss_tokens": self.cache_miss_tokens,
            "usage_reported": self.reported,
            "model": self.model,
            "started_at": round(self.started_at, 3),
        }


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 30.0,
                 extra_body: dict[str, Any] | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.extra_body = extra_body or {}

    def __repr__(self) -> str:  # 不打印凭据
        return f"ChatClient(url={self.url!r}, model={self.model!r})"

    def stream(self, messages: list[dict[str, str]], usage: LlmUsage, *, max_tokens: int = 300,
               temperature: float = 0.0) -> Iterator[str]:
        # stream / stream_options 放在 LLM_EXTRA_BODY 之后：附加参数只能加字段，不能把流式 usage 关掉
        extra_opts = self.extra_body.get("stream_options")
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                **self.extra_body, "stream": True,
                "stream_options": {**(extra_opts if isinstance(extra_opts, dict) else {}), "include_usage": True}}
        req = urllib.request.Request(self.url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                     headers={"Authorization": "Bearer " + self._key,
                                              "Content-Type": "application/json",
                                              "Accept": "text/event-stream"})
        usage.model = self.model
        usage.started_at = time.time()
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", "replace")
            raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"LLM 接口返回 HTTP {exc.code}",
                               {"status": exc.code, "body": detail}) from None
        except (socket.timeout, TimeoutError):
            raise ServiceError(ErrorCode.UPSTREAM_TIMEOUT, "LLM 接口连接超时") from None
        except (urllib.error.URLError, OSError) as exc:
            raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"LLM 接口连不上：{exc}") from None
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    u = obj["usage"]
                    usage.raw = u
                    usage.reported = True
                    usage.prompt_tokens = int(u.get("prompt_tokens") or 0)
                    usage.completion_tokens = int(u.get("completion_tokens") or 0)
                    hit = u.get("prompt_cache_hit_tokens")
                    if hit is None:
                        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                    usage.cache_hit_tokens = int(hit)
                    usage.cache_miss_tokens = int(u.get("prompt_cache_miss_tokens",
                                                        usage.prompt_tokens - usage.cache_hit_tokens))
                for ch in obj.get("choices") or ():
                    delta = ch.get("delta") or {}
                    usage.reasoning_chars += len(delta.get("reasoning_content") or "")
                    piece = delta.get("content")
                    if piece:
                        if usage.first_token_ms is None:
                            usage.first_token_ms = round((time.perf_counter() - t0) * 1000, 1)
                        yield piece
        except (socket.timeout, TimeoutError):
            raise ServiceError(ErrorCode.UPSTREAM_TIMEOUT, "LLM 流式输出中途超时") from None
        except (http.client.HTTPException, ConnectionError, OSError) as exc:
            # 连接被重置、响应被截断（IncompleteRead）等：转成上游错误，调用方按链路出错兜底
            raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"LLM 流式输出中途断开：{type(exc).__name__}") from None
        finally:
            usage.total_ms = round((time.perf_counter() - t0) * 1000, 1)
            resp.close()
