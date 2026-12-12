"""SenseVoice-Small 的 ONNX int8 量化版本地 CPU 识别（ASR_BACKEND=onnx，部署小内存机用）。

- 模型：ModelScope 官方仓库 iic/SenseVoiceSmall-onnx 的 model_quant.onnx（FunASR 导出的 int8 动态量化），
  分词模型 chn_jpn_yue_eng_ko_spectok.bpe.model 取自 iic/SenseVoiceSmall；获取脚本
  scripts/voice/fetch_models.py --models SenseVoiceSmall-onnx，版本与哈希见 README「ONNX 后端部署」。
- 运行期只要 onnxruntime、kaldi-native-fbank、sentencepiece、numpy、PyYAML，不导入 torch / funasr。
- 前端、解码与 PyTorch 版同一口径：Kaldi fbank（80 维、25 ms / 10 ms、hamming）→ LFR(7, 6) → CMVN（am.mvn）
  → 模型（language=zh 时传 3、use_itn=True 即 withitn=14）→ CTC 贪心解码（去重、去 blank）→ sentencepiece 解码。
  唯一差别：fbank 不加 dither（PyTorch 版沿用 FunASR 默认 dither=1.0，会给每次识别加极小随机噪声），
  这里取 0，同一段音频每次结果相同。
- 外围行为与 PyTorch 版共用同一份代码：-45 dBFS 静音门限（speech_level_dbfs / SILENCE_DBFS）、
  语气词与单字判空和标签清洗（clean_text），从 asr_sensevoice 直接导入，不另写一份。
- 对外接口与 SenseVoiceEngine 相同：transcribe_pcm16(frames, language) → raw_text / text / elapsed_ms /
  level_dbfs / gated，属性 model_dir、threads、load_ms、warmup_ms。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from ..contracts import ErrorCode, ServiceError
from .asr_sensevoice import SILENCE_DBFS, clean_text, speech_level_dbfs

MODEL_FILE = "model_quant.onnx"
BPE_FILE = "chn_jpn_yue_eng_ko_spectok.bpe.model"
REQUIRED = (MODEL_FILE, "config.yaml", "am.mvn", BPE_FILE)
# 与 funasr SenseVoiceSmall.lid_dict / textnorm_dict 一致（模型内嵌的查询向量下标）
LID = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
TEXTNORM = {"withitn": 14, "woitn": 15}
BLANK_ID = 0


def load_cmvn(path: Path) -> "Any":
    """读 Kaldi nnet 格式的 am.mvn：<AddShift> 一行是均值取负，<Rescale> 一行是 1/标准差。"""
    import numpy as np

    lines = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.split()]
    shift = scale = None
    for i, item in enumerate(lines[:-1]):
        nxt = lines[i + 1]
        if nxt[0] != "<LearnRateCoef>":
            continue
        if item[0] == "<AddShift>":
            shift = nxt[3:-1]
        elif item[0] == "<Rescale>":
            scale = nxt[3:-1]
    if not shift or not scale:
        raise ValueError(f"am.mvn 里没有 <AddShift>/<Rescale> 统计量：{path}")
    return np.array([shift, scale], dtype=np.float64)


def apply_lfr(feat: "Any", lfr_m: int, lfr_n: int) -> "Any":
    """低帧率拼帧：左侧复制首帧补 (m-1)//2 帧，每 n 帧取连续 m 帧拼成一帧，末尾不够用最后一帧补（同 FunASR）。"""
    import numpy as np

    t = feat.shape[0]
    t_lfr = int(np.ceil(t / lfr_n))
    pad = (lfr_m - 1) // 2
    x = np.vstack([np.tile(feat[0], (pad, 1)), feat])
    t += pad
    out = []
    for i in range(t_lfr):
        if lfr_m <= t - i * lfr_n:
            out.append(x[i * lfr_n: i * lfr_n + lfr_m].reshape(-1))
        else:
            frame = x[i * lfr_n:].reshape(-1)
            out.append(np.hstack([frame] + [x[-1]] * (lfr_m - (t - i * lfr_n))))
    return np.vstack(out).astype(np.float32)


class SenseVoiceOnnxEngine:
    def __init__(self, model_dir: Path, threads: int = 4):
        missing = [f for f in REQUIRED if not (model_dir / f).is_file()]
        if missing:
            raise ServiceError(ErrorCode.ENGINE_NOT_IMPLEMENTED,
                               f"SenseVoice ONNX 模型目录不完整：{model_dir} 缺 {missing}"
                               "（先跑 scripts/voice/fetch_models.py --models SenseVoiceSmall-onnx）",
                               {"model_dir": str(model_dir), "missing": missing})
        t0 = time.perf_counter()
        try:
            import kaldi_native_fbank as knf
            import numpy as np
            import onnxruntime as ort
            import sentencepiece as spm
            import yaml
        except ImportError as exc:
            raise ServiceError(ErrorCode.ENGINE_NOT_IMPLEMENTED,
                               f"ASR_BACKEND=onnx 缺依赖 {exc.name}（先装 pip install -e .[voice-onnx]）",
                               {"missing_module": exc.name}) from None

        self._np, self._knf = np, knf
        self.model_dir = model_dir
        self.threads = threads
        conf = (yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8")) or {}).get("frontend_conf")
        if not isinstance(conf, dict):
            raise ServiceError(ErrorCode.ENGINE_NOT_IMPLEMENTED, f"{model_dir / 'config.yaml'} 里没有 frontend_conf",
                               {"model_dir": str(model_dir)})
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = int(conf.get("fs", 16000))
        opts.frame_opts.dither = 0.0
        opts.frame_opts.window_type = conf.get("window", "hamming")
        opts.frame_opts.frame_shift_ms = float(conf.get("frame_shift", 10))
        opts.frame_opts.frame_length_ms = float(conf.get("frame_length", 25))
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = int(conf.get("n_mels", 80))
        opts.energy_floor = 0.0
        self._fbank_opts = opts
        self._lfr = (int(conf.get("lfr_m", 1)), int(conf.get("lfr_n", 1)))
        self._cmvn = load_cmvn(model_dir / "am.mvn")
        self._sp = spm.SentencePieceProcessor(model_file=str(model_dir / BPE_FILE))

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False  # 按需申请、用完归还，不让内存池按最长音频一直撑着（小内存机要紧）
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_dir / MODEL_FILE), sess_options=so,
                                            providers=["CPUExecutionProvider"])
        self._inputs = [i.name for i in self.session.get_inputs()]
        self._lock = threading.Lock()
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)
        # 预热一次，与 PyTorch 版相同：一秒 220 Hz 正弦，高于静音门限，确保真的跑一遍模型
        t1 = time.perf_counter()
        tone = (np.sin(np.arange(16000) * 2 * np.pi * 220 / 16000) * 3000).astype("<i2").tobytes()
        self.transcribe_pcm16(tone)
        self.warmup_ms = round((time.perf_counter() - t1) * 1000, 1)

    def _features(self, audio: "Any") -> "Any | None":
        np, knf = self._np, self._knf
        fb = knf.OnlineFbank(self._fbank_opts)
        fb.accept_waveform(self._fbank_opts.frame_opts.samp_freq, (audio * (1 << 15)).tolist())
        fb.input_finished()
        n = fb.num_frames_ready
        if n == 0:
            return None  # 不足一帧（< 25 ms）
        mat = np.empty((n, self._fbank_opts.mel_opts.num_bins), dtype=np.float32)
        for i in range(n):
            mat[i] = fb.get_frame(i)
        lfr_m, lfr_n = self._lfr
        feat = apply_lfr(mat, lfr_m, lfr_n) if (lfr_m, lfr_n) != (1, 1) else mat
        dim = feat.shape[1]
        return ((feat + self._cmvn[0, :dim]) * self._cmvn[1, :dim]).astype(np.float32)

    def _decode(self, audio: "Any", language: str) -> str:
        np = self._np
        feat = self._features(audio)
        if feat is None:
            # 不足一帧：PyTorch 版此时把帧长截到音频长度、最多解出一个字，clean_text 照样判空；这里直接给空串，外围结果相同
            return ""
        feeds = dict(zip(self._inputs, [
            feat[None, :, :],
            np.array([feat.shape[0]], dtype=np.int32),
            np.array([LID.get(language, 0)], dtype=np.int32),
            np.array([TEXTNORM["withitn"]], dtype=np.int32),  # 同 PyTorch 版 use_itn=True
        ]))
        logits, lens = self.session.run(None, feeds)
        yseq = logits[0, : int(lens[0]), :].argmax(axis=-1)
        yseq = yseq[np.concatenate(([True], np.diff(yseq) != 0))]
        return self._sp.DecodeIds([int(t) for t in yseq if t != BLANK_ID])

    def transcribe_pcm16(self, frames: bytes, language: str = "zh") -> dict[str, Any]:
        np = self._np
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        level = speech_level_dbfs(audio)
        if level < SILENCE_DBFS:
            return {"raw_text": "", "text": "", "elapsed_ms": 0.0, "level_dbfs": round(level, 1), "gated": True}
        t0 = time.perf_counter()
        with self._lock:
            raw = self._decode(audio, language)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return {"raw_text": raw, "text": clean_text(raw), "elapsed_ms": elapsed, "level_dbfs": round(level, 1),
                "gated": False}


_ENGINE: SenseVoiceOnnxEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine(model_dir: Path, threads: int) -> SenseVoiceOnnxEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None or _ENGINE.model_dir != model_dir:
            _ENGINE = SenseVoiceOnnxEngine(model_dir, threads)
        return _ENGINE
