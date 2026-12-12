"""音频小工具（标准库 wave）。

链路约定的线上音频格式：WAV 容器、PCM 16 位、单声道、16 kHz（SenseVoice 的输入口径）。
浏览器端录音后在前端编码成这个格式再上传（第二期），后端不做转码，少一个依赖。
"""

from __future__ import annotations

import io
import wave

from .contracts import ErrorCode, ServiceError

WIRE_SAMPLE_RATE = 16000


def make_silent_wav(duration_ms: int, sample_rate: int = WIRE_SAMPLE_RATE) -> bytes:
    frames = int(sample_rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def inspect_wav(raw: bytes) -> dict[str, int]:
    """读 WAV 头，返回时长与格式；不是 PCM16 WAV 抛 AUDIO_FORMAT_UNSUPPORTED。"""
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
    except (wave.Error, EOFError) as exc:
        raise ServiceError(ErrorCode.AUDIO_FORMAT_UNSUPPORTED, f"不是可读的 WAV：{exc}") from None
    if width != 2:
        raise ServiceError(ErrorCode.AUDIO_FORMAT_UNSUPPORTED, f"只支持 16 位 PCM，实际 {width * 8} 位",
                           {"sample_width_bits": width * 8})
    if channels != 1 or rate != WIRE_SAMPLE_RATE:
        raise ServiceError(ErrorCode.AUDIO_FORMAT_UNSUPPORTED,
                           f"只支持单声道 {WIRE_SAMPLE_RATE} Hz，实际 {channels} 声道 {rate} Hz（后端不转码）",
                           {"channels": channels, "sample_rate": rate})
    return {
        "channels": channels,
        "sample_rate": rate,
        "frames": frames,
        "audio_ms": int(frames * 1000 / rate) if rate else 0,
    }
