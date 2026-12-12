"""SenseVoice-Small 本地 CPU 识别（FunASR 工具链）。

- 模型：ModelScope 官方仓库 iic/SenseVoiceSmall（获取脚本 scripts/voice/fetch_models.py，版本见 README）。
- 设备恒为 cpu（配置层已卡死 ASR_DEVICE 只许 cpu）；线程数取 ASR_THREADS。
- 一问一段整段识别：前端（或评测）给 16 kHz 单声道 PCM16 WAV，这里转 float32 后送 generate()。
- 输出清洗：去掉 SenseVoice 的语种/情绪/事件标签（<|zh|><|NEUTRAL|><|Speech|><|withitn|>），
  只剩语气词或空串时返回空文本，链路据此发 asr_empty 走兜底「没听清」。
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

from ..contracts import ErrorCode, ServiceError

_TAG = re.compile(r"<\|[^|>]*\|>")
_FILLERS = {"嗯", "啊", "呃", "哦", "额", "唔", "哎", "诶", "嗯嗯", "啊啊", "喂"}
_NON_WORD = re.compile(r"[^\w\u4e00-\u9fff]+")
SILENCE_DBFS = -45.0  # 最响的 20 ms 帧都低于它，视为没说话，不送模型


def clean_text(raw: str) -> str:
    text = _TAG.sub("", raw or "").strip()
    core = _NON_WORD.sub("", text)
    # 单个字不会是一个问题：SenseVoice 对纯静音会幻听出「我。」这类单字（踩坑流水有记）
    if len(core) <= 1 or core in _FILLERS or all(ch in "嗯啊呃哦额唔哎诶" for ch in core):
        return ""
    return text


def speech_level_dbfs(audio: "Any") -> float:
    """20 ms 一帧取 RMS，返回最响帧的 dBFS；纯静音或底噪时很低，用来在送模型前判空。"""
    import numpy as np

    n = 320
    if len(audio) < n:
        return -120.0
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    rms = float(np.sqrt((frames ** 2).mean(axis=1)).max())
    return 20 * float(np.log10(max(rms, 1e-6)))


class SenseVoiceEngine:
    def __init__(self, model_dir: Path, threads: int = 4):
        if not (model_dir / "model.pt").is_file():
            raise ServiceError(ErrorCode.ENGINE_NOT_IMPLEMENTED,
                               f"SenseVoice 模型目录不完整：{model_dir}（先跑 scripts/voice/fetch_models.py）",
                               {"model_dir": str(model_dir)})
        t0 = time.perf_counter()
        import numpy as np
        import torch
        from funasr import AutoModel

        torch.set_num_threads(threads)
        self._np = np
        self.model_dir = model_dir
        self.threads = threads
        self.model = AutoModel(model=str(model_dir), device="cpu", disable_update=True, disable_pbar=True,
                               disable_log=True)
        self._lock = threading.Lock()
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)
        # 预热一次：首个真实请求不背模型初始化的冷启动开销
        t1 = time.perf_counter()
        tone = (np.sin(np.arange(16000) * 2 * np.pi * 220 / 16000) * 3000).astype("<i2").tobytes()
        self.transcribe_pcm16(tone)  # 一秒 220 Hz 正弦，高于静音门限，确保真的跑一遍模型
        self.warmup_ms = round((time.perf_counter() - t1) * 1000, 1)

    def transcribe_pcm16(self, frames: bytes, language: str = "zh") -> dict[str, Any]:
        np = self._np
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        level = speech_level_dbfs(audio)
        if level < SILENCE_DBFS:
            return {"raw_text": "", "text": "", "elapsed_ms": 0.0, "level_dbfs": round(level, 1), "gated": True}
        t0 = time.perf_counter()
        with self._lock:
            res = self.model.generate(input=audio, cache={}, language=language, use_itn=True, batch_size_s=60,
                                      fs=16000)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        raw = res[0]["text"] if res else ""
        return {"raw_text": raw, "text": clean_text(raw), "elapsed_ms": elapsed, "level_dbfs": round(level, 1),
                "gated": False}


_ENGINE: SenseVoiceEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine(model_dir: Path, threads: int) -> SenseVoiceEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None or _ENGINE.model_dir != model_dir:
            _ENGINE = SenseVoiceEngine(model_dir, threads)
        return _ENGINE
