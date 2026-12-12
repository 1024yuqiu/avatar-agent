"""asr_transcribe：音频 → 文本 + 耗时。第二期接 SenseVoice（FunASR，CPU 推理）。"""

from __future__ import annotations

import base64
import binascii
import time
from pathlib import Path
from typing import Any

from ..audio import inspect_wav, make_silent_wav
from ..contracts import ErrorCode, ServiceError
from .registry import Field, InterfaceSpec

MAX_AUDIO_MS = 60_000


def _resolve_audio_path(ctx: Any, rel: str) -> Path:
    """评测走文件输入：只许读 data/eval/ 下的文件，防目录穿越。"""
    allowed = (ctx.settings.data_dir / "eval").resolve()
    candidate = (ctx.settings.repo_root / rel).resolve()
    if not candidate.is_relative_to(allowed):
        raise ServiceError(ErrorCode.AUDIO_PATH_FORBIDDEN, "audio_path 只能指向 data/eval/ 下的文件",
                           {"audio_path": rel})
    if not candidate.is_file():
        raise ServiceError(ErrorCode.AUDIO_NOT_FOUND, "音频文件不存在", {"audio_path": rel})
    return candidate


def _pcm_frames(raw: bytes) -> bytes:
    import io
    import wave

    with wave.open(io.BytesIO(raw), "rb") as w:
        return w.readframes(w.getnframes())


def _handler(ctx: Any, p: dict[str, Any]) -> dict[str, Any]:
    has_b64, has_path = "audio_b64" in p, "audio_path" in p
    if has_b64 == has_path:
        raise ServiceError(ErrorCode.INVALID_INPUT, "audio_b64 与 audio_path 必须且只能给一个")
    if has_b64:
        try:
            raw = base64.b64decode(p["audio_b64"], validate=True)
        except (binascii.Error, ValueError):
            raise ServiceError(ErrorCode.INVALID_INPUT, "audio_b64 不是合法 base64", {"field": "audio_b64"}) from None
    else:
        raw = _resolve_audio_path(ctx, p["audio_path"]).read_bytes()

    info = inspect_wav(raw)
    if info["frames"] == 0:
        raise ServiceError(ErrorCode.AUDIO_EMPTY, "音频没有采样")
    if info["audio_ms"] > MAX_AUDIO_MS:
        raise ServiceError(ErrorCode.AUDIO_TOO_LONG, f"单问音频不超过 {MAX_AUDIO_MS} ms",
                           {"audio_ms": info["audio_ms"]})
    if ctx.settings.asr_engine != "stub":
        engine = getattr(ctx, "asr", None)
        if engine is None:
            raise ServiceError(ErrorCode.ENGINE_NOT_IMPLEMENTED, f"ASR 引擎 {ctx.settings.asr_engine} 未加载")
        frames = _pcm_frames(raw)
        try:
            r = engine.transcribe_pcm16(frames, "zh" if p["language"] == "zh" else "auto")
        except Exception as exc:  # 推理失败交给链路走 pipeline_error → 兜底，不让服务崩
            raise ServiceError(ErrorCode.INTERNAL, f"ASR 推理失败：{type(exc).__name__}") from None
        return {
            "text": r["text"],
            "raw_text": r["raw_text"],
            "language": p["language"],
            "audio_ms": info["audio_ms"],
            "sample_rate": info["sample_rate"],
            "elapsed_ms": r["elapsed_ms"],
            "level_dbfs": r["level_dbfs"],
            "silence_gated": r["gated"],
            "engine": "sensevoice",
            "device": ctx.settings.asr_device,
            "model": engine.model_dir.name,
            "threads": engine.threads,
            "is_stub": False,
        }

    t0 = time.perf_counter()
    text = "（ASR 桩：未接入真实引擎，此处为占位转写）"
    return {
        "text": text,
        "language": p["language"],
        "audio_ms": info["audio_ms"],
        "sample_rate": info["sample_rate"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        "engine": ctx.settings.asr_engine,
        "device": ctx.settings.asr_device,
        "is_stub": True,
    }


SPEC = InterfaceSpec(
    name="asr_transcribe",
    summary="把一段用户语音转成文字并记录耗时（SenseVoice 本地 CPU 推理）",
    mode="unary",
    inputs=(
        Field("audio_b64", "string", description="WAV（PCM16）字节的 base64；与 audio_path 二选一"),
        Field("audio_path", "string", description="仓库内相对路径，只许 data/eval/ 下（评测走文件输入）"),
        Field("format", "string", description="音频容器格式", enum=("wav",), default="wav"),
        Field("language", "string", description="识别语言", enum=("zh", "auto"), default="zh"),
    ),
    input_rules=("audio_b64 与 audio_path 必须且只能给一个", f"音频时长不超过 {MAX_AUDIO_MS} ms"),
    outputs=(
        Field("text", "string", required=True, description="转写文本（已去掉语种/情绪/事件标签）；为空时链路发 asr_empty 事件"),
        Field("raw_text", "string", description="引擎原始输出（含 SenseVoice 标签），只供日志排查"),
        Field("language", "string", required=True, description="识别语言"),
        Field("audio_ms", "integer", required=True, description="音频时长"),
        Field("sample_rate", "integer", required=True, description="采样率"),
        Field("elapsed_ms", "number", required=True, description="ASR 推理耗时（分段日志的 ASR 段）"),
        Field("engine", "string", required=True, description="实际使用的引擎"),
        Field("device", "string", required=True, description="推理设备，恒为 cpu"),
        Field("is_stub", "boolean", required=True, description="是否桩结果"),
        Field("model", "string", description="模型目录名（真实引擎时）"),
        Field("threads", "integer", description="CPU 推理线程数（真实引擎时）"),
        Field("level_dbfs", "number", description="最响 20 ms 帧的电平（dBFS），低于 -45 视为没说话"),
        Field("silence_gated", "boolean", description="true=电平太低未送模型，直接返回空文本"),
    ),
    errors=(
        ErrorCode.INVALID_INPUT, ErrorCode.AUDIO_FORMAT_UNSUPPORTED, ErrorCode.AUDIO_EMPTY,
        ErrorCode.AUDIO_TOO_LONG, ErrorCode.AUDIO_PATH_FORBIDDEN, ErrorCode.AUDIO_NOT_FOUND,
        ErrorCode.ENGINE_NOT_IMPLEMENTED, ErrorCode.INTERNAL,
    ),
    handler=_handler,
    example_input={"audio_b64": base64.b64encode(make_silent_wav(20)).decode("ascii"), "format": "wav"},
    implementation=("ASR_ENGINE=sensevoice：SenseVoice-Small 本地 CPU 推理，服务启动时加载并预热；"
                    "ASR_BACKEND=torch（默认）走 FunASR + PyTorch，ASR_BACKEND=onnx 走官方 int8 量化 ONNX（onnxruntime），"
                    "两者静音门限、判空与文本清洗共用同一份代码；"
                    "ASR_ENGINE=stub：校验 WAV 头与时长后返回占位文本"),
    notes="一问一段整段识别；流式识别不在必做范围。空文本或只有语气词时 text 为空串，前端发 asr_empty 进兜底。",
)
