"""为评测集合成「预录音频」：每题的 reference_text 用云端 TTS 朗读，转成 16 kHz 单声道 PCM16 WAV。

用法（仓库根目录）：.venv\\Scripts\\python scripts/eval/make_eval_audio.py [--force]

- 任务书第 5 章允许评测音频用 TTS 合成；为了不让 ASR 只认一种嗓音，题目轮流用 3 个音色、3 档语速
  （与数字人作答用的音色 zh-CN-XiaoxiaoNeural 不同），每题用了哪个写进 data/eval/audio/manifest.json。
- 合成音频比真人录音干净，ASR 字错率会偏乐观，评测报告里如实注明。
- 已存在的 WAV 默认跳过（--force 重做），保证评测集固定、可复跑。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from avatar_agent.voice.tts_edge import synthesize_stream  # noqa: E402

VOICES = ("zh-CN-YunxiNeural", "zh-CN-XiaoyiNeural", "zh-CN-YunjianNeural")
RATES = ("+0%", "+10%", "-10%")
TAIL_SILENCE_MS = 300


def mp3_to_wav16k(mp3: bytes) -> bytes:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    data, rate = sf.read(io.BytesIO(mp3), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != 16000:
        from math import gcd

        g = gcd(16000, rate)
        mono = resample_poly(mono, 16000 // g, rate // g)
    mono = np.concatenate([mono, np.zeros(int(16000 * TAIL_SILENCE_MS / 1000), dtype=np.float32)])
    pcm = (np.clip(mono, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    qs = json.loads((REPO / "data" / "eval" / "questions.json").read_text(encoding="utf-8"))
    out_dir = REPO / qs["audio_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"items": {}}
    made = 0
    for n, item in enumerate(qs["items"]):
        target = out_dir / f"{item['qid']}.wav"
        if target.is_file() and not args.force:
            continue
        voice, rate = VOICES[n % len(VOICES)], RATES[(n // len(VOICES)) % len(RATES)]
        mp3 = bytearray()
        for ev in synthesize_stream(item["reference_text"], voice, rate=rate):
            if ev["kind"] == "audio":
                mp3 += ev["data"]
        wav = mp3_to_wav16k(bytes(mp3))
        target.write_bytes(wav)
        with wave.open(io.BytesIO(wav)) as w:
            dur = round(w.getnframes() / w.getframerate(), 3)
        manifest["items"][item["qid"]] = {"file": f"{qs['audio_dir']}/{item['qid']}.wav", "text": item["reference_text"],
                                          "producer": "edge-tts（微软 Edge 在线朗读）", "voice": voice, "rate": rate,
                                          "format": "wav pcm16 mono 16000Hz", "duration_s": dur,
                                          "tail_silence_ms": TAIL_SILENCE_MS}
        made += 1
        print(f"{item['qid']} {voice} {rate} {dur}s {item['reference_text']}")
    manifest["note"] = "评测音频为 TTS 合成（任务书第 5 章允许），数据均为虚构，仅做演示用途。"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"新合成 {made} 条，共 {len(manifest['items'])} 条 → {manifest_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
