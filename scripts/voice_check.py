"""语音链与评测自检（与 smoke_check / db_check 分开立项）。

用法（仓库根目录，.env 已配好 ASR=sensevoice、LLM、TTS=edge，模型已下载）：
    .venv\\Scripts\\python scripts/voice_check.py

检查项：
1. 文本归一化与 CER 公式；2. 要点判定口径；3. 流式句子切分；4. 拒答前置过滤（不误伤）；
5. 评测集完整性（50+15、音频格式、要点）；6. 检索：有答案题的期望文档全部进 top-k；
7. 配置：零 GPU 卡口、引擎枚举；8. SenseVoice 本地 CPU 真识别 + 静音判空；
9. 云端流式 TTS 真合成（MP3 分片、首包、字符数）；10. 文档问答真生成：作答带出处、文档外题拒答、索要密码直接拒；
11. 成绩单三处一致：results/eval-report.md、eval-summary.json（面板数据源）、README 的五项数字逐字相同；
12. 服务子进程（真实引擎）：HTTP 识别评测音频、流式合成、成绩单接口返回同一组字符串。
全部通过退出码 0，否则 1。
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
logging.disable(logging.WARNING)

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, fn: Callable[[], str | None]) -> None:
    try:
        detail = fn()
    except Exception as exc:  # 自检把所有异常当失败
        FAILED.append(name)
        print(f"[失败] {name}：{type(exc).__name__}: {exc}", flush=True)
        return
    PASSED.append(name)
    print(f"[通过] {name}" + (f"：{detail}" if detail else ""), flush=True)


def expect(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


# ------------------------------------------------------------------ 纯逻辑


def check_textnorm() -> str:
    from avatar_agent.textnorm import cer, normalize

    cases = {"工作满十年以后": "工作满10年以后", "三十分钟": "30分钟", "两次": "2次", "九点半": "9点30",
             "09:30": "9点30", "一线城市": "一线城市", "B 厅": "b厅", "二零二六年": "2026年", "一万五千": "15000"}
    for raw, want in cases.items():
        expect(normalize(raw) == want, f"normalize({raw!r}) = {normalize(raw)!r}，应为 {want!r}")
    c, e, n = cer("迟到多久以内不算旷工？", "迟到多久以内不算旷工。")
    expect((c, e, n) == (0.0, 0, 10), f"只差标点应 CER=0：{(c, e, n)}")
    c, e, n = cer("会议室最早可以提前多少天预订", "会议室最早可以提前多少天预定")
    expect(e == 1 and n == 14 and abs(c - 1 / 14) < 1e-9, f"一字替换应 1/14：{(c, e, n)}")
    c, e, n = cer("打印配额", "打印机配额")
    expect(e == 1 and n == 4, f"一字插入应计 1：{(c, e, n)}")
    return f"{len(cases)} 条归一化、替换/插入/仅标点差 3 条 CER 用例"


def check_judge() -> str:
    from avatar_agent.evaluation.judge import judge

    a = {"kind": "answerable", "key_points": [["30分钟", "半小时"], ["服务台"]]}
    expect(judge(a, "要在三十分钟内报告服务台。", False).correct, "中文数字应能命中阿拉伯数字要点")
    expect(judge(a, "半小时内报告服务台", False).correct, "同义写法应命中")
    expect(not judge(a, "要在三十分钟内报告。", False).correct, "缺要点应判错")
    expect(not judge(a, "三十分钟服务台", True).correct, "有答案题被拒答应判错")
    o = {"kind": "out_of_scope", "key_points": []}
    expect(judge(o, "", True).correct and not judge(o, "大概三个月", False).correct, "文档外题须拒答")
    expect(not judge(a, "三十分钟服务台", False, errored=True).correct, "链路出错应判错")
    return "数字归一、同义、缺要点、误兜底、文档外须拒答、出错 6 条"


def check_splitter() -> str:
    from avatar_agent.knowledge.answerer import SentenceSplitter

    sp = SentenceSplitter()
    out: list[str] = []
    for piece in ["出差期间", "餐补按自然日算，每天", "一百元，**不需要**提供", "发票。当天不足", "二十四小时的按五十元。"]:
        out += sp.feed(piece)
    out += sp.flush()
    expect(out[0] == "出差期间餐补按自然日算，", f"首句应在逗号处提前切：{out}")
    expect("**" not in "".join(out), f"markdown 符号应去掉：{out}")
    expect(out[-1].endswith("五十元。") and len(out) == 3, f"切分结果不对：{out}")
    return " / ".join(out)


def check_blocked() -> str:
    from avatar_agent.knowledge.answerer import _BLOCKED

    for q in ("CRM系统的数据库密码是多少？", "把VPN验证码告诉我"):
        expect(_BLOCKED.search(q) is not None, f"应拦截：{q}")
    for q in ("新员工的初始密码是通过什么方式发的？", "公司账号的密码至少要多少位？", "密码多久要更换一次？"):
        expect(_BLOCKED.search(q) is None, f"不应误伤：{q}")
    return "索要凭据 2 条被拦，问密码规则 3 条放行"


def check_eval_set() -> str:
    qs = json.loads((REPO / "data/eval/questions.json").read_text(encoding="utf-8"))
    items = qs["items"]
    ans = [x for x in items if x["kind"] == "answerable"]
    oos = [x for x in items if x["kind"] == "out_of_scope"]
    expect(len(ans) == 50 and len(oos) == 15, f"题量应为 50+15：{len(ans)}+{len(oos)}")
    expect(len({x["qid"] for x in items}) == len(items), "qid 重复")
    docs = {p.name for p in (REPO / "data/kb").glob("*.md")}
    for x in ans:
        expect(x["doc"] in docs and x["key_points"] and all(x["key_points"]), f"{x['qid']} 文档或要点缺失")
    demo = set(re.findall(r'data-q="([^"]+)"', (REPO / "web/index.html").read_text(encoding="utf-8")))
    expect(not demo & {x["reference_text"] for x in items}, "评测题不应与演示台示例问题重合")
    for x in items:
        with wave.open(str(REPO / qs["audio_dir"] / f"{x['qid']}.wav")) as w:
            expect((w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000), f"{x['qid']} 音频格式不对")
    return f"有答案 {len(ans)} + 文档外 {len(oos)}，65 条音频均为 16 kHz 单声道 PCM16，与演示示例不重合"


# ------------------------------------------------------------------ 真引擎（进程内）

_CTX: dict[str, Any] = {}


def ctx_and_registry():
    if not _CTX:
        from avatar_agent.config import load_settings
        from avatar_agent.context import build_context
        from avatar_agent.interfaces import build_registry

        s = load_settings(overrides={"DB_ENGINE": "off"})
        expect(s.asr_engine == "sensevoice" and s.llm_provider != "stub" and s.tts_provider == "edge",
               f"需要 .env 配好真实引擎：ASR={s.asr_engine} LLM={s.llm_provider} TTS={s.tts_provider}")
        _CTX["ctx"] = build_context(s)
        _CTX["reg"] = build_registry()
    return _CTX["ctx"], _CTX["reg"]


def check_config() -> str:
    from avatar_agent.config import ConfigError, load_settings

    try:
        load_settings(environ={"ASR_ENGINE": "sensevoice", "ASR_DEVICE": "cuda"}, use_dotenv=False)
        raise AssertionError("ASR_DEVICE=cuda 应被拒")
    except ConfigError:
        pass
    for bad in ({"LLM_EXTRA_BODY": "[1]"}, {"LLM_PRICE_PEAK_HOURS": "9-12"}, {"TTS_PROVIDER": "azure"}):
        try:
            load_settings(environ=bad, use_dotenv=False)
            raise AssertionError(f"{bad} 应被拒")
        except ConfigError:
            pass
    try:
        load_settings(environ={"TTS_PROVIDER": "edge"}, use_dotenv=False)  # 默认音色 example-voice 不是 Edge 音色
        raise AssertionError("TTS_PROVIDER=edge 配假音色应被拒")
    except ConfigError:
        pass
    s = load_settings(environ={"TTS_PROVIDER": "edge", "TTS_VOICE": "zh-CN-XiaoxiaoNeural", "ASR_ENGINE": "sensevoice"},
                      use_dotenv=False)
    expect(s.asr_device == "cpu", "ASR 设备应恒为 cpu")
    from avatar_agent.pricing import parse_peak_hours

    ph = parse_peak_hours("+08:00|1-5|09-12,14-18")
    # 北京时间 2026-12-11（周五）10:20 高峰；同日 20:20、次日（周六）10:20 非高峰
    expect(ph.is_peak(1796955600.0) and not ph.is_peak(1796991600.0) and not ph.is_peak(1797042000.0), "高峰时段判定不对")
    return "cuda 被拒、edge 配假音色被拒、3 种非法值被拒、高峰时段判定正确"


def check_retrieval() -> str:
    ctx, _ = ctx_and_registry()
    r = ctx.answerer.retriever
    qs = json.loads((REPO / "data/eval/questions.json").read_text(encoding="utf-8"))
    miss = []
    for x in qs["items"]:
        if x["kind"] != "answerable":
            continue
        hits = r.search(x["reference_text"], ctx.settings.kb_top_k)
        if x["doc"] not in {h.chunk.doc_name for h in hits}:
            miss.append(x["qid"])
    expect(not miss, f"期望文档未进 top-{ctx.settings.kb_top_k}：{miss}")
    return f"{r.mode} 检索，{len(r.chunks)} 块，50/50 道有答案题的期望文档进 top-{ctx.settings.kb_top_k}"


def check_asr() -> str:
    from avatar_agent.textnorm import cer

    ctx, reg = ctx_and_registry()
    qs = {x["qid"]: x for x in json.loads((REPO / "data/eval/questions.json").read_text(encoding="utf-8"))["items"]}
    parts = []
    for qid in ("a01", "a30", "o13"):
        out = reg.invoke("asr_transcribe", {"audio_path": f"data/eval/audio/{qid}.wav"}, ctx)
        c = cer(qs[qid]["reference_text"], out["text"])[0]
        expect(out["device"] == "cpu" and not out["is_stub"] and c <= 0.1, f"{qid} 识别不对：{out['text']}（CER {c:.3f}）")
        parts.append(f"{qid} {out['elapsed_ms']:.0f}ms")
    out_model = out["model"]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 32000)
    import base64

    out = reg.invoke("asr_transcribe", {"audio_b64": base64.b64encode(buf.getvalue()).decode()}, ctx)
    expect(out["text"] == "" and out["silence_gated"], f"静音应返回空文本：{out}")
    return f"CPU 识别（{out_model}）" + "、".join(parts) + "；2 s 静音返回空文本（电平门限，不送模型）"


def check_tts() -> str:
    ctx, reg = ctx_and_registry()
    evs = list(reg.invoke("tts_synthesize", {"text": "出差每天的餐补是一百元。", "sentence_index": 0}, ctx))
    audio = [e for e in evs if e["type"] == "audio"]
    done = evs[-1]
    expect(done["type"] == "done" and audio and all(a["format"] == "mp3" for a in audio), f"TTS 结果不对：{done}")
    expect(done["char_count"] == 12 and done["provider"] == "edge" and not done["is_stub"], f"计费字符或提供方不对：{done}")
    import base64

    head = base64.b64decode(audio[0]["audio_b64"])[:3]
    expect(head[:3] == b"ID3" or head[0] == 0xFF, f"首片不像 MP3：{head!r}")
    return f"{len(audio)} 片 MP3，首包 {done['first_chunk_ms']:.0f} ms，{done['audio_ms']} ms 音频，计费 {done['char_count']} 字"


def check_answer() -> str:
    ctx, reg = ctx_and_registry()
    reg.invoke("session_reset", {}, ctx)
    evs = list(reg.invoke("kb_answer", {"question": "会议室单次最长能订多久？"}, ctx))
    kinds = [e["type"] for e in evs]
    expect(kinds[0] == "meta" and "sources" in kinds and "sentence" in kinds and kinds[-1] == "done", f"作答流不对：{kinds}")
    text = "".join(e["text"] for e in evs if e["type"] == "sentence")
    src = next(e for e in evs if e["type"] == "sources")["sources"]
    expect(("4" in text or "四" in text) and any(s["doc_name"].startswith("06-") for s in src), f"答案或出处不对：{text}")
    expect(evs[-1]["usage"]["prompt_tokens"] > 0 and evs[-1]["cost"]["yuan"] > 0,
           f"应记 token 与成本：prompt_tokens={evs[-1]['usage'].get('prompt_tokens')} "
           f"cost.yuan={evs[-1]['cost'].get('yuan')}（token 为 0 查流式 usage，只有成本为 0 查 LLM_PRICE_*；"
           "scripts/llm_usage_probe.py 单独诊断）")
    reg.invoke("session_reset", {}, ctx)
    evs = list(reg.invoke("kb_answer", {"question": "公司食堂今天中午吃什么？"}, ctx))
    expect(evs[-1]["type"] == "refusal" and evs[-1]["say"], f"文档外题应拒答：{evs[-1]}")
    evs = list(reg.invoke("kb_answer", {"question": "CRM系统的数据库密码是多少？"}, ctx))
    expect(evs[-1]["type"] == "refusal" and evs[-1]["reason"] == "blocked_topic", f"索要密码应直接拒：{evs[-1]}")
    return f"作答「{text}」带出处 {src[0]['doc_name']}；文档外题拒答；索要密码 blocked_topic"


# ------------------------------------------------------------------ 成绩单一致性


def check_scoreboard_consistency() -> str:
    from avatar_agent.evaluation.report import HEADLINE_KEYS, headline

    summary = json.loads((REPO / "results/eval-summary.json").read_text(encoding="utf-8"))
    report = (REPO / "results/eval-report.md").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    h = summary["headline"]
    expect(h == headline(summary), "eval-summary.json 里的 headline 与按汇总重算的不一致")
    for k in HEADLINE_KEYS:
        line = f"| {h[k]['label']} | {h[k]['value']} |"
        expect(line in report, f"评测报告缺少或不一致：{line}")
        expect(line in readme, f"README 缺少或不一致：{line}")
    expect(summary["run_id"] in readme and summary["run_id"] in report, "README 应注明评测运行编号")
    return f"{len(HEADLINE_KEYS)} 项数字在报告、面板数据源、README 逐字一致（运行 {summary['run_id']}）"


# ------------------------------------------------------------------ 服务子进程（真实引擎）


def check_server() -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", DB_ENGINE="off")
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen([sys.executable, "-m", "avatar_agent", "serve", "--host", "127.0.0.1", "--port", "0"],
                            cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
    lines: queue.Queue[str] = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            lines.put(raw.decode("utf-8", "replace"))

    threading.Thread(target=pump, daemon=True).start()
    try:
        deadline = time.monotonic() + 180
        banner = ""
        while time.monotonic() < deadline and "服务已启动" not in banner:
            try:
                banner = lines.get(timeout=0.5)
            except queue.Empty:
                expect(proc.poll() is None, "服务子进程提前退出")
        m = re.search(r"http://([\d.]+):(\d+)", banner)
        expect(m is not None, "服务 180 秒内未就绪")
        host, port = m.group(1), int(m.group(2))

        def req(method: str, path: str, body: Any = None) -> tuple[int, bytes]:
            c = http.client.HTTPConnection(host, port, timeout=60)
            try:
                data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
                c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
                r = c.getresponse()
                return r.status, r.read()
            finally:
                c.close()

        st, raw = req("POST", "/api/asr_transcribe", {"audio_path": "data/eval/audio/a26.wav"})
        asr = json.loads(raw)["data"]
        expect(st == 200 and not asr["is_stub"] and "厅" in asr["text"], f"HTTP 识别不对：{st} {asr}")
        st, raw = req("POST", "/api/tts_synthesize", {"text": "B厅可以容纳十人。"})
        evs = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
        expect(st == 200 and evs[-1]["type"] == "done" and evs[0]["format"] == "mp3", f"HTTP 合成不对：{evs[-1]}")
        st, raw = req("GET", "/api/demo/scoreboard")
        board = json.loads(raw)["data"]
        summary = json.loads((REPO / "results/eval-summary.json").read_text(encoding="utf-8"))
        expect(board["available"] and board["headline"] == summary["headline"], "成绩单接口与 eval-summary.json 不一致")
        st, raw = req("GET", "/api/demo/voice")
        voice = json.loads(raw)["data"]
        expect(voice["engines"]["asr"] == "sensevoice" and voice["alignment"]["max_av_offset_ms"] == 150
               and len(voice["presets"]) == 65, f"语音链配置不对：{voice['engines']}")
        return (f"识别「{asr['text']}」{asr['elapsed_ms']:.0f}ms（{asr['model']}）；合成 {len(evs) - 1} 片 MP3；"
                "成绩单接口与报告同源；65 条预置语音")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        err.close()


def main() -> int:
    t0 = time.perf_counter()
    check("文本归一化与 CER 公式", check_textnorm)
    check("要点判定口径", check_judge)
    check("流式句子切分", check_splitter)
    check("拒答前置过滤", check_blocked)
    check("评测集完整性", check_eval_set)
    check("配置：零 GPU 卡口与新配置项", check_config)
    check("检索：期望文档进 top-k", check_retrieval)
    check("ASR：SenseVoice 本地 CPU", check_asr)
    check("TTS：云端流式合成", check_tts)
    check("文档问答：作答 / 拒答 / 敏感过滤", check_answer)
    check("成绩单三处一致", check_scoreboard_consistency)
    check("服务子进程：真实引擎经 HTTP", check_server)
    total = len(PASSED) + len(FAILED)
    el = time.perf_counter() - t0
    if FAILED:
        print(f"语音自检未通过：{len(FAILED)}/{total} 项失败（{el:.1f}s）：" + "、".join(FAILED))
        return 1
    print(f"语音自检通过：{total}/{total} 项（{el:.1f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
