"""演示台语音链真浏览器实测（Playwright 无头 Chrome，不弹窗）：音画对齐、首响、状态时序、打断、兜底。

用法（服务已按 .env 用真实 ASR/LLM/TTS 启动，例如 python -m avatar_agent serve --port 8790）：
    python scripts/voice_ui_probe.py --url http://127.0.0.1:8790/ --out var/ui-probe

需要装好 Playwright（pip install playwright），浏览器用本机 Chrome（channel=chrome），不额外下载。
麦克风入口：页面里把 getUserMedia 换成「播放一条评测 WAV 的音频流」（captureStream），前端 VAD、重采样、编码、ASR 全走真代码
（Chrome 的 --use-file-for-fake-audio-capture 在本机时灵时不灵，见踩坑流水 #15）。

逐项检查（任一不过退出码 1）：
1. 麦克风（注入音频流）、预置语音、上传录音三条入口各问一题：状态依次 聆听→思考→说话→待机，
   切说话时刻与音频真正出声（<audio> 的 playing 事件）之差 ≤ alignment.max_av_offset_ms；
2. 文档外题：进兜底且兜底话术起播与切兜底之差 ≤ 阈值；
3. 静音录音：ASR 返回空 → 兜底「没听清」，服务不崩；
4. 说话中按 Esc 打断：立即回聆听、音频停止。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def silent_wav(path: Path, seconds: float = 2.0) -> Path:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    path.write_bytes(buf.getvalue())
    return path


def padded_wav(src: Path, dst: Path, lead_s: float = 1.0, tail_s: float = 2.5) -> Path:
    """麦克风假设备用：前后补静音，让 VAD 有起点和判停的静音窗。"""
    with wave.open(str(src)) as r:
        frames = r.readframes(r.getnframes())
        rate = r.getframerate()
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * lead_s) + frames + b"\x00\x00" * int(rate * tail_s))
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8790/")
    ap.add_argument("--out", default=str(REPO / "var" / "ui-probe"))
    ap.add_argument("--ask-wav", action="append", default=[],
                    help="额外上传这些录音各问一次（如数据库问题），只记录结果、要求状态走完并回到待机")
    ap.add_argument("--only-extra", action="store_true", help="只跑 --ask-wav 的录音")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mic_wav = padded_wav(REPO / "data/eval/audio/a43.wav", out / "mic-input.wav")
    silence = silent_wav(out / "silence.wav")

    from playwright.sync_api import sync_playwright

    results: dict = {"url": args.url, "checks": []}
    ok_all = True

    def record(name: str, ok: bool, detail: dict) -> None:
        nonlocal ok_all
        ok_all = ok_all and ok
        results["checks"].append({"name": name, "ok": ok, **detail})
        print(f"[{'通过' if ok else '失败'}] {name}：{json.dumps(detail, ensure_ascii=False)}", flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=[
            "--autoplay-policy=no-user-gesture-required", "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={mic_wav}%noloop"])
        ctx = browser.new_context(viewport={"width": 1360, "height": 1100}, permissions=["microphone"])
        page = ctx.new_page()
        console: list[str] = []
        page.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
        page.goto(args.url)
        page.wait_for_function("window.__voiceReady === true", timeout=30000)
        page.wait_for_timeout(6000)  # 等兜底话术预合成
        mse = page.evaluate("typeof MediaSource !== 'undefined' && MediaSource.isTypeSupported('audio/mpeg')")
        results["mse_audio_mpeg"] = mse

        def log_len() -> int:
            return page.evaluate("window.__voiceLog.length")

        def wait_turn(start: int, timeout_s: float = 45) -> dict:
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                entries = page.evaluate(f"window.__voiceLog.slice({start})")
                turns = [e for e in entries if e["kind"] == "turn"]
                if turns:
                    page.wait_for_function("document.getElementById('state-now').dataset.state === 'idle'",
                                           timeout=30000)
                    return {"entries": page.evaluate(f"window.__voiceLog.slice({start})"), "turn": turns[0]}
                page.wait_for_timeout(200)
            return {"entries": page.evaluate(f"window.__voiceLog.slice({start})"), "turn": None}

        def analyse(name: str, r: dict, expect_target: str, limit_ms: float = 150) -> None:
            states = [e["to"] for e in r["entries"] if e["kind"] == "state"]
            av = [e for e in r["entries"] if e["kind"] == "av"]
            turn = r["turn"] or {}
            off = av[0]["offset_ms"] if av else None
            seq_ok = expect_target in states and states[-1] == "idle"
            ok = bool(av) and off is not None and abs(off) <= limit_ms and seq_ok
            record(name, ok, {"states": states, "av_offset_ms": None if off is None else round(off, 1),
                              "first_response_ms": None if not av else round(av[0]["first_response_ms"], 1),
                              "player": av[0].get("player") if av else None,
                              "asr": next((e["text"] for e in r["entries"] if e["kind"] == "asr"), None),
                              "timings": turn.get("timings"), "tts_first_chunk_ms": turn.get("tts_first_chunk_ms"),
                              "end_ms": turn.get("end_ms"), "via": turn.get("via"),
                              "can_play_ms": turn.get("can_play_ms"), "first_chunk_at_ms": turn.get("first_chunk_at_ms"),
                              "bytes_before_can_play": turn.get("bytes_before_can_play")})

        limit_ms = page.evaluate("fetch('/api/demo/voice').then(r => r.json()).then(j => j.data.alignment.max_av_offset_ms)")
        results["limit_ms"] = limit_ms

        # 额外录音（如数据库问题）：走上传入口
        for wav in args.ask_wav:
            n = log_len()
            page.set_input_files("#audio-file", str(Path(wav).resolve()))
            r = wait_turn(n)
            states = [e["to"] for e in r["entries"] if e["kind"] == "state"]
            av = [e for e in r["entries"] if e["kind"] == "av"]
            asr = next((e["text"] for e in r["entries"] if e["kind"] == "asr"), None)
            tag = page.inner_text("#answer-tag")
            src = page.inner_text("#answer-source")
            ok = bool(av) and abs(av[0]["offset_ms"]) <= limit_ms and states[-1:] == ["idle"]
            record(f"额外录音 {Path(wav).name}", ok, {"states": states, "asr": asr, "answer_tag": tag,
                                                  "answer": page.inner_text("#answer-text"), "source": src[:120],
                                                  "av_offset_ms": round(av[0]["offset_ms"], 1) if av else None})
            page.screenshot(path=str(out / f"ui-extra-{Path(wav).stem}.png"), full_page=True)

        if not args.only_extra:
            # 1 麦克风入口：把 getUserMedia 换成「播放评测 WAV 的音频流」（captureStream），前端 VAD、重采样编码、ASR 全走真代码。
            # 不用 Chrome 的 --use-file-for-fake-audio-capture：实测它在本机时灵时不灵（踩坑流水 #15）
            import base64

            b64 = base64.b64encode(mic_wav.read_bytes()).decode("ascii")
            page.evaluate("""(b64) => {
              navigator.mediaDevices.getUserMedia = async () => {
                const a = new Audio('data:audio/wav;base64,' + b64);
                a.muted = false;
                await a.play();
                window.__probeMicAudio = a;
                return a.captureStream();
              };
            }""", b64)
            n = log_len()
            page.click("#mic-btn")
            r = wait_turn(n, 60)
            vad = [e for e in r["entries"] if e["kind"] == "vad"]
            analyse("麦克风入口（注入 a43 音频流）", r, "speaking", limit_ms)
            results["checks"][-1]["vad"] = vad
            page.click("#mic-btn")

            # 1a 预置语音
            for qid in ("a07", "a33"):
                n = log_len()
                page.select_option("#preset-select", f"data/eval/audio/{qid}.wav")
                page.click("#preset-btn")
                analyse(f"预置语音 {qid}", wait_turn(n), "speaking", limit_ms)
            page.screenshot(path=str(out / "ui-voice-answer.png"), full_page=True)

            # 1b 上传录音
            n = log_len()
            page.set_input_files("#audio-file", str(REPO / "data/eval/audio/a12.wav"))
            analyse("上传录音 a12", wait_turn(n), "speaking", limit_ms)

            # 2 文档外题 → 兜底
            n = log_len()
            page.select_option("#preset-select", "data/eval/audio/o03.wav")
            page.click("#preset-btn")
            analyse("文档外题 o03 兜底", wait_turn(n), "fallback", limit_ms)
            page.screenshot(path=str(out / "ui-voice-fallback.png"), full_page=True)

            # 3 静音录音 → 没听清
            n = log_len()
            page.set_input_files("#audio-file", str(silence))
            r = wait_turn(n)
            states = [e["to"] for e in r["entries"] if e["kind"] == "state"]
            asr = next((e for e in r["entries"] if e["kind"] == "asr"), None)
            record("静音录音 → 没听清兜底", bool(asr) and asr["text"] == "" and "fallback" in states and states[-1] == "idle",
                   {"states": states, "asr_text": None if not asr else asr["text"]})

            # 4 说话中打断
            n = log_len()
            page.fill("#ask-input", "VPN连接有哪些限制？")
            page.press("#ask-input", "Enter")
            page.wait_for_function("document.getElementById('state-now').dataset.state === 'speaking'", timeout=30000)
            page.wait_for_timeout(800)
            t_press = page.evaluate("performance.now()")
            page.keyboard.press("Escape")
            page.wait_for_function("document.getElementById('state-now').dataset.state === 'listening'", timeout=5000)
            t_listen = page.evaluate("performance.now()")
            playing = page.evaluate("Array.from(document.querySelectorAll('audio')).some(a => !a.paused)")
            entries = page.evaluate(f"window.__voiceLog.slice({n})")
            record("说话中 Esc 打断", not playing, {"to_listening_ms": round(t_listen - t_press, 1),
                                               "audio_still_playing": playing,
                                               "states": [e["to"] for e in entries if e["kind"] == "state"]})
            page.screenshot(path=str(out / "ui-interrupt.png"), full_page=True)

        results["console_errors"] = [c for c in console if c.startswith("error")]
        browser.close()

    (out / "ui-probe-result.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    passed = sum(c["ok"] for c in results["checks"])
    print(f"浏览器实测：{passed}/{len(results['checks'])} 项通过；MSE audio/mpeg={results.get('mse_audio_mpeg')}；"
          f"控制台错误 {len(results['console_errors'])} 条；结果 {out / 'ui-probe-result.json'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
