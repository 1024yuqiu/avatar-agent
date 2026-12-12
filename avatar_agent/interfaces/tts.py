"""tts_synthesize：逐句文本 → 流式音频。必做走云端流式 TTS；本地引擎（可选）实现同一契约。"""

from __future__ import annotations

import base64
import time
from typing import Any, Iterator

from ..audio import WIRE_SAMPLE_RATE, make_silent_wav
from ..contracts import ErrorCode, ServiceError
from .registry import Field, InterfaceSpec, StreamEvent

MAX_SENTENCE_CHARS = 300
_STUB_CHUNK_MS = 200


def _edge_stream(text: str, voice: str, rate: str, s: Any) -> Iterator[dict[str, Any]]:
    from ..voice.tts_edge import SAMPLE_RATE, mp3_ms, synthesize_stream

    def stream() -> Iterator[dict[str, Any]]:
        seq = 0
        first_chunk_ms = None
        for ev in synthesize_stream(text, voice, rate=rate):
            if ev["kind"] == "audio":
                if first_chunk_ms is None:
                    first_chunk_ms = ev["arrived_ms"]
                yield {"type": "audio", "seq": seq, "format": "mp3", "sample_rate": SAMPLE_RATE,
                       "duration_ms": mp3_ms(len(ev["data"])), "audio_b64": base64.b64encode(ev["data"]).decode("ascii"),
                       "arrived_ms": ev["arrived_ms"]}
                seq += 1
            else:
                yield {"type": "done", "provider": "edge", "voice": voice, "char_count": len(text), "chunk_count": seq,
                       "audio_ms": ev["audio_ms"], "first_chunk_ms": first_chunk_ms or ev["total_ms"],
                       "total_ms": ev["total_ms"], "cost_yuan": round(len(text) * s.tts_price_per_1k_chars / 1000, 6),
                       "is_stub": False}

    return stream()


def _handler(ctx: Any, p: dict[str, Any]) -> Iterator[dict[str, Any]]:
    text = p["text"].strip()
    if not text:
        raise ServiceError(ErrorCode.INVALID_INPUT, "text 不能全是空白", {"field": "text"})
    s = ctx.settings
    if s.tts_provider == "edge":
        return _edge_stream(text, p.get("voice") or s.tts_voice, s.tts_rate, s)
    if s.tts_provider != "stub":
        if not s.tts_credentials_present:
            raise ServiceError(ErrorCode.CREDENTIALS_MISSING, "TTS_API_KEY 未设置")
        raise ServiceError(ErrorCode.ENGINE_NOT_IMPLEMENTED, f"TTS 接口 {s.tts_provider} 未实现（备接项）")
    voice = p.get("voice") or s.tts_voice

    def stream() -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        chunk = base64.b64encode(make_silent_wav(_STUB_CHUNK_MS)).decode("ascii")
        first_chunk_ms = round((time.perf_counter() - t0) * 1000, 3)
        yield {"type": "audio", "seq": 0, "format": "wav", "sample_rate": WIRE_SAMPLE_RATE,
               "duration_ms": _STUB_CHUNK_MS, "audio_b64": chunk}
        yield {
            "type": "done",
            "provider": s.tts_provider,
            "voice": voice,
            "char_count": len(text),
            "chunk_count": 1,
            "audio_ms": _STUB_CHUNK_MS,
            "first_chunk_ms": first_chunk_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000, 3),
            "is_stub": True,
        }

    return stream()


SPEC = InterfaceSpec(
    name="tts_synthesize",
    summary="把一句答案合成为流式音频，记录首包耗时与字符数",
    mode="stream",
    inputs=(
        Field("text", "string", required=True, description="一句话（句子级切分后的单句）",
              min_length=1, max_length=MAX_SENTENCE_CHARS),
        Field("voice", "string", description="音色名；不填取 TTS_VOICE"),
        Field("sentence_index", "integer", description="句序号，只用于日志对齐", minimum=0),
    ),
    stream_events=(
        StreamEvent("audio", "音频分片，按 seq 顺序播放；第 0 片到达即「首包」", (
            Field("seq", "integer", required=True, description="分片序号，从 0 起"),
            Field("format", "string", required=True, description="分片格式：wav=桩静音；mp3=edge 云端（24 kHz 48 kbps，"
                  "一句的分片按 seq 拼接后整体解码）", enum=("wav", "mp3")),
            Field("sample_rate", "integer", required=True, description="采样率"),
            Field("duration_ms", "integer", required=True, description="分片时长"),
            Field("audio_b64", "string", required=True, description="分片字节的 base64"),
            Field("arrived_ms", "number", description="该分片相对请求开始的到达时刻（云端实现）"),
        )),
        StreamEvent("done", "合成结束（终止事件）", (
            Field("provider", "string", required=True, description="实际使用的 TTS 实现"),
            Field("voice", "string", required=True, description="实际音色"),
            Field("char_count", "integer", required=True, description="计费字符数（去首尾空白后的字符数）"),
            Field("chunk_count", "integer", required=True, description="分片数"),
            Field("audio_ms", "integer", required=True, description="音频总时长"),
            Field("first_chunk_ms", "number", required=True, description="首包耗时（分段日志的 TTS 首包段）"),
            Field("total_ms", "number", required=True, description="合成总耗时"),
            Field("is_stub", "boolean", required=True, description="是否桩结果"),
            Field("cost_yuan", "number", description="本句 TTS 成本（字符数 × TTS_PRICE_PER_1K_CHARS）"),
        ), terminal=True),
        StreamEvent("error", "合成中途出错（终止事件）", (
            Field("error", "object", required=True, description="同出错信封的 error 对象"),
        ), terminal=True),
    ),
    errors=(
        ErrorCode.INVALID_INPUT, ErrorCode.CREDENTIALS_MISSING, ErrorCode.ENGINE_NOT_IMPLEMENTED,
        ErrorCode.UPSTREAM_ERROR, ErrorCode.UPSTREAM_TIMEOUT, ErrorCode.INTERNAL,
    ),
    handler=_handler,
    example_input={"text": "出差住宿按城市分档报销。", "sentence_index": 0},
    implementation=("TTS_PROVIDER=edge：微软 Edge 在线朗读（云端 WebSocket 流式，MP3 分片边到边发）；"
                    "TTS_PROVIDER=stub：一片 200 ms 静音 WAV"),
    notes="首包到达不等于起播：播放器拿到首包后先向状态机申请切说话，按状态机给出的生效时刻起播。",
)
