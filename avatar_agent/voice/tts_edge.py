"""云端流式 TTS：微软 Edge「大声朗读」在线语音服务（WebSocket 流式返回 MP3）。

- 选型理由与单价口径见 README「语音链路」一节：该服务免费、无需账号，按 0 元计成本；
  它不是微软对外承诺 SLA 的商用接口，生产环境应换同层的 Azure Speech / 讯飞 / 阿里云适配（备接项）。
- 协议细节（地址、鉴权头、SSML 封装）复用 edge-tts 库的公开工具函数，连接管理自己做：
  edge-tts 每次合成都新建一条 WebSocket，本机实测建连约 1.9 s、热连接上首包约 0.6 s（踩坑流水有记），
  所以这里维护一个热连接池（默认 2 条，对应一问里最多两句并行合成），一条连接上顺序发多次合成请求。
- 输出：audio-24khz-48kbitrate-mono-mp3（48 kbps 恒定码率），分片时长按字节数折算（字节 × 8 / 48 毫秒）。
- 打断：同步生成器被关闭（客户端断开）时取消后台合成任务，那条连接中途作废、直接关掉，不回池。
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterator
from xml.sax.saxutils import escape

from ..contracts import ErrorCode, ServiceError

MP3_KBPS = 48
SAMPLE_RATE = 24000
PIECE_BYTES = 1536          # 首个分片到手即发；之后攒到 1.5 KB 左右再发（太大会推迟浏览器 canplay，踩坑流水 #9）
POOL_SIZE = 2
KEEPALIVE_S = 15.0          # 空闲连接每 15 s 重发一次 speech.config 保活（不保活时空闲 60 s 内会被服务端断开）
MAX_AGE_S = 600.0           # 连接最长用 10 分钟就换新，避免鉴权参数过期
_SPEECH_CONFIG = ('{"context":{"synthesis":{"audio":{"metadataoptions":{"sentenceBoundaryEnabled":"false",'
                  '"wordBoundaryEnabled":"false"},"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}')


def mp3_ms(n_bytes: int) -> int:
    return int(n_bytes * 8 / MP3_KBPS)


@dataclass
class _Conn:
    ws: Any
    opened: float
    last_used: float
    uses: int = 0
    last_ping: float = 0.0


class _Retryable(Exception):
    pass


class EdgeTtsPool:
    def __init__(self, size: int = POOL_SIZE):
        self.size = size
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name="edge-tts-pool", daemon=True)
        self._thread.start()
        self._idle: deque[_Conn] = deque()
        self._session: Any = None
        self._refilling = False
        self.stats = {"opened": 0, "reused": 0, "retried": 0}
        asyncio.run_coroutine_threadsafe(self._maintain(), self.loop)

    # ---------------------------------------------------------------- 连接管理（只在事件循环线程里跑）

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(trust_env=True)
        return self._session

    async def _open(self) -> _Conn:
        from edge_tts.constants import SEC_MS_GEC_VERSION, WSS_HEADERS, WSS_URL
        from edge_tts.drm import DRM
        from edge_tts.network import SSL_CTX
        from edge_tts.protocol import connect_id, date_to_string

        session = await self._get_session()
        ws = await session.ws_connect(
            f"{WSS_URL}&ConnectionId={connect_id()}&Sec-MS-GEC={DRM.generate_sec_ms_gec()}"
            f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}",
            compress=15, headers=DRM.headers_with_muid(WSS_HEADERS), ssl=SSL_CTX, timeout=10)
        await ws.send_str(f"X-Timestamp:{date_to_string()}\r\nContent-Type:application/json; charset=utf-8\r\n"
                          f"Path:speech.config\r\n\r\n{_SPEECH_CONFIG}\r\n")
        self.stats["opened"] += 1
        now = time.monotonic()
        return _Conn(ws, now, now)

    def _fresh(self, c: _Conn) -> bool:
        now = time.monotonic()
        return (not c.ws.closed and now - c.opened < MAX_AGE_S
                and now - max(c.last_used, c.last_ping) < KEEPALIVE_S * 3)

    async def _ping(self, c: _Conn) -> None:
        from edge_tts.protocol import date_to_string

        await c.ws.send_str(f"X-Timestamp:{date_to_string()}\r\nContent-Type:application/json; charset=utf-8\r\n"
                            f"Path:speech.config\r\n\r\n{_SPEECH_CONFIG}\r\n")
        c.last_ping = time.monotonic()

    async def _acquire(self) -> _Conn:
        while self._idle:
            c = self._idle.popleft()
            if self._fresh(c):
                self.stats["reused"] += 1
                return c
            await c.ws.close()
        return await self._open()

    async def _refill(self) -> None:
        if self._refilling:
            return
        self._refilling = True
        try:
            for c in [c for c in self._idle if not self._fresh(c)]:
                self._idle.remove(c)
                await c.ws.close()
            while len(self._idle) < self.size:
                self._idle.append(await self._open())
        except Exception:  # noqa: BLE001  预热失败不影响按需建连
            pass
        finally:
            self._refilling = False

    async def _maintain(self) -> None:
        while True:
            await asyncio.sleep(5)
            if not self._idle:
                continue
            now = time.monotonic()
            for c in list(self._idle):
                if now - max(c.last_used, c.last_ping) >= KEEPALIVE_S and not c.ws.closed:
                    try:
                        await self._ping(c)
                    except Exception:  # noqa: BLE001  保活失败的连接在 _refill 里被换掉
                        pass
            await self._refill()

    # ---------------------------------------------------------------- 合成

    async def _synth_once(self, c: _Conn, text: str, voice: str, rate: str, out: queue.Queue[Any],
                          timeout_s: float) -> None:
        import aiohttp
        from edge_tts.config import TTSConfig
        from edge_tts.protocol import connect_id, date_to_string, mkssml, ssml_headers_plus_data

        cfg = TTSConfig(voice, rate, "+0%", "+0Hz", "SentenceBoundary")
        got_audio = False
        try:
            await c.ws.send_str(ssml_headers_plus_data(connect_id(), date_to_string(), mkssml(cfg, escape(text))))
            while True:
                msg = await c.ws.receive(timeout=timeout_s)
                if msg.type == aiohttp.WSMsgType.TEXT:
                    if "Path:turn.end" in msg.data:
                        return
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    hl = int.from_bytes(msg.data[:2], "big")
                    data = msg.data[2 + hl:]
                    if data:
                        got_audio = True
                        out.put(("audio", data))
                else:  # CLOSE / CLOSED / ERROR：空闲连接被服务端断开
                    raise _Retryable(f"连接已断开（{msg.type.name}）") if not got_audio else ConnectionError("合成中途断开")
        except (aiohttp.ClientError, ConnectionResetError, asyncio.TimeoutError) as exc:
            if got_audio:
                raise
            raise _Retryable(str(exc)) from exc

    async def _synth(self, text: str, voice: str, rate: str, out: queue.Queue[Any], timeout_s: float) -> None:
        conn: _Conn | None = None
        try:
            for attempt in range(2):
                conn = await self._acquire()
                try:
                    await self._synth_once(conn, text, voice, rate, out, timeout_s)
                except _Retryable:
                    await conn.ws.close()
                    conn = None
                    if attempt == 0:
                        self.stats["retried"] += 1
                        continue
                    raise
                conn.last_used = time.monotonic()
                conn.uses += 1
                if len(self._idle) < self.size:
                    self._idle.append(conn)
                else:
                    await conn.ws.close()
                conn = None
                out.put(("end", None))
                return
        except asyncio.CancelledError:
            if conn is not None:
                await conn.ws.close()  # 合成到一半被打断：这条连接上还有未读完的音频，作废
            out.put(("end", None))
            raise
        except BaseException as exc:  # noqa: BLE001  交给同步消费方转成接口错误
            if conn is not None:
                await conn.ws.close()
            out.put(("error", exc))
        finally:
            asyncio.ensure_future(self._refill())

    def warm(self) -> None:
        asyncio.run_coroutine_threadsafe(self._refill(), self.loop)

    def synthesize_stream(self, text: str, voice: str, rate: str = "+0%",
                          timeout_s: float = 20.0) -> Iterator[dict[str, Any]]:
        q: queue.Queue[Any] = queue.Queue()
        t0 = time.perf_counter()
        fut = asyncio.run_coroutine_threadsafe(self._synth(text, voice, rate, q, timeout_s), self.loop)
        buf = bytearray()
        sent_first = False
        total = 0
        try:
            while True:
                try:
                    kind, payload = q.get(timeout=timeout_s + 12)
                except queue.Empty:
                    raise ServiceError(ErrorCode.UPSTREAM_TIMEOUT, f"云端 TTS {timeout_s:.0f} 秒内没有返回音频") from None
                if kind == "audio":
                    buf += payload
                    if not sent_first or len(buf) >= PIECE_BYTES:
                        total += len(buf)
                        yield {"kind": "audio", "data": bytes(buf),
                               "arrived_ms": round((time.perf_counter() - t0) * 1000, 1)}
                        buf.clear()
                        sent_first = True
                elif kind == "error":
                    exc = payload
                    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                        raise ServiceError(ErrorCode.UPSTREAM_TIMEOUT, "云端 TTS 超时") from None
                    raise ServiceError(ErrorCode.UPSTREAM_ERROR, f"云端 TTS 出错：{type(exc).__name__}: {exc}") from None
                else:
                    if buf:
                        total += len(buf)
                        yield {"kind": "audio", "data": bytes(buf),
                               "arrived_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    if total == 0:
                        raise ServiceError(ErrorCode.UPSTREAM_ERROR, "云端 TTS 没有返回音频（文本可能全是符号）")
                    yield {"kind": "done", "bytes": total, "audio_ms": mp3_ms(total),
                           "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    return
        finally:
            if not fut.done():
                fut.cancel()


_POOL: EdgeTtsPool | None = None
_POOL_LOCK = threading.Lock()


def get_pool() -> EdgeTtsPool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = EdgeTtsPool()
        return _POOL


def synthesize_stream(text: str, voice: str, rate: str = "+0%", timeout_s: float = 20.0) -> Iterator[dict[str, Any]]:
    """逐片产出 {"kind": "audio", "data": bytes, "arrived_ms": float}，最后 {"kind": "done", ...}。"""
    return get_pool().synthesize_stream(text, voice, rate, timeout_s)
