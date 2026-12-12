"""冒烟自检：可重复执行，零第三方依赖。

用法（仓库根目录）：python scripts/smoke_check.py

检查项：
1. 全部模块可导入
2. 配置加载：默认值、.env.example 与配置项一一对应且凭据为空、非法值被拒（含零 GPU 卡口）
3. 接口注册表：恰好 7 个接口，名称与顺序同任务书
4. 状态机转移配置：加载校验通过、时序场景用例全过；篡改配置后校验器能拦住（负例）
5. 素材清单：模板校验通过；违反约束的清单被拦住（负例）
6. 服务：子进程启动 → HTTP 列出 7 个接口 → 逐个用示例入参调用并核对返回结构 → 错误形态 → 静态文件 → 关闭
全部通过退出码 0，否则 1。
"""

from __future__ import annotations

import copy
import http.client
import importlib
import json
import os
import pkgutil
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import avatar_agent  # noqa: E402
from avatar_agent.config import ConfigError, load_settings, option_names, parse_dotenv, secret_option_names  # noqa: E402
from avatar_agent.interfaces import EXPECTED_INTERFACES, build_registry  # noqa: E402
from avatar_agent.manifest import check_manifest  # noqa: E402
from avatar_agent.statemachine import (  # noqa: E402
    StateMachineConfigError,
    load_cases,
    load_state_machine_config,
    parse_config,
    run_cases,
)

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, fn: Callable[[], str | None]) -> None:
    try:
        detail = fn()
    except Exception as exc:  # 自检脚本要把所有异常当失败记下来
        FAILED.append(name)
        print(f"[失败] {name}：{type(exc).__name__}: {exc}")
        return
    PASSED.append(name)
    print(f"[通过] {name}" + (f"：{detail}" if detail else ""))


def expect(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


# ------------------------------------------------------------------ 1. 导入


def check_imports() -> str:
    names = [m.name for m in pkgutil.walk_packages(avatar_agent.__path__, "avatar_agent.")]
    for name in names:
        importlib.import_module(name)
    return f"{len(names) + 1} 个模块"


# ------------------------------------------------------------------ 2. 配置


def check_settings_defaults() -> str:
    s = load_settings(environ={}, use_dotenv=False)
    expect(s.host == "127.0.0.1" and s.port == 8765, "默认监听应为 127.0.0.1:8765")
    expect(s.asr_device == "cpu", "默认 ASR 设备应为 cpu")
    expect((s.asr_engine, s.llm_provider, s.tts_provider) == ("stub", "stub", "stub"), "默认三引擎应为桩")
    expect("sk-" not in repr(s), "凭据不应出现在 repr 中")
    return f"{len(option_names())} 个配置项"


def check_env_example() -> str:
    parsed = parse_dotenv((REPO / ".env.example").read_text(encoding="utf-8"))
    expect(set(parsed) == set(option_names()),
           f".env.example 与配置项不一致：多 {sorted(set(parsed) - set(option_names()))}，"
           f"缺 {sorted(set(option_names()) - set(parsed))}")
    for key in secret_option_names():
        expect(parsed[key] == "", f"{key} 在 .env.example 中必须留空")
    for key, value in parsed.items():
        if key.endswith("_URL") and value:
            expect(".example.invalid" in value, f"{key} 只能用 .example.invalid 假地址")
    load_settings(environ={}, use_dotenv=True, dotenv_path=REPO / ".env.example")
    return f"{len(parsed)} 项一一对应，凭据 {len(secret_option_names())} 项为空，可被加载"


def check_settings_rejects() -> str:
    bad = {
        "ASR_DEVICE": "cuda",
        "AVATAR_PORT": "99999",
        "TTS_PROVIDER": "bogus",
        "KB_TOP_K": "abc",
    }
    for key, value in bad.items():
        try:
            load_settings(environ={key: value}, use_dotenv=False)
        except ConfigError:
            continue
        raise AssertionError(f"{key}={value} 应被拒绝")
    try:  # 接真实 LLM、配了凭据却没填单价（默认 0）：成本会静默记 0
        load_settings(environ={"LLM_PROVIDER": "openai_compatible", "LLM_API_KEY": "x"}, use_dotenv=False)
        raise AssertionError("接真实 LLM 不填单价应被拒")
    except ConfigError:
        pass
    return "ASR_DEVICE=cuda 等 4 种非法值均被拒；接真实 LLM 不填单价被拒"


def check_http_embedder() -> str:
    """KB_EMBED_BACKEND=http：进程内假向量服务验配置接线、契约解析、单位化、Bearer 令牌与出错转换，且不导入 torch。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from avatar_agent.contracts import ServiceError
    from avatar_agent.knowledge.answerer import build_answerer
    from avatar_agent.knowledge.retriever import HttpEmbedder

    for bad in ({"KB_EMBED_BACKEND": "torch"}, {"KB_EMBED_BACKEND": "http", "KB_EMBED_BASE_URL": "127.0.0.1:8090/v1"},
                {"KB_EMBED_BACKEND": "http", "KB_EMBED_BASE_URL": "http://embed.example.invalid/v1"}):
        try:
            load_settings(environ=bad, use_dotenv=False)
        except ConfigError:
            continue
        raise AssertionError(f"{bad} 应被拒")
    token = "smoke-token"
    seen: list[tuple[str, int]] = []

    def fake_vec(text: str) -> list[float]:  # 字符散列到 64 维，故意不单位化
        v = [0.0] * 64
        for ch in text:
            v[ord(ch) % 64] += 1.0
        return v

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            if self.path != "/v1/embeddings" or self.headers.get("Authorization") != "Bearer " + token:
                raw = b'{"error": {"message": "bad token"}}'
                self.send_response(401)
            else:
                seen.append((body["model"], len(body["input"])))
                data = [{"object": "embedding", "index": i, "embedding": fake_vec(t)} for i, t in enumerate(body["input"])]
                raw = json.dumps({"object": "list", "data": data[::-1], "model": body["model"]}).encode()  # 倒序给
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    torch_before = "torch" in sys.modules
    try:
        s = load_settings(environ={"LLM_PROVIDER": "openai_compatible", "LLM_API_KEY": "x", "KB_EMBED_BACKEND": "http",
                                   "LLM_PRICE_INPUT_PER_1K_TOKENS": "0.002", "LLM_PRICE_OUTPUT_PER_1K_TOKENS": "0.008",
                                   "KB_EMBED_BASE_URL": base, "KB_EMBED_API_KEY": token,
                                   "KB_EMBED_MODEL_DIR": "var/models/__absent__"}, use_dotenv=False)
        r = build_answerer(s).retriever
        hits = r.search("会议室单次最长能订多久", 5)
        expect(r.mode == "hybrid" and len(r.vectors) == len(r.chunks) and hits and hits[0].cosine is not None,
               f"http 后端应建成双路检索：{r.mode} {len(r.vectors)}/{len(r.chunks)}")
        expect({m for m, _ in seen} == {"bge-small-zh-v1.5"} and max(n for _, n in seen) <= 32, f"请求体不对：{seen}")
        want = fake_vec(r.chunks[0].search_text)
        norm = sum(x * x for x in want) ** 0.5
        expect(max(abs(a - b / norm) for a, b in zip(r.vectors[0], want)) < 1e-12, "应按 data[].index 归位并单位化")
        expect(torch_before or "torch" not in sys.modules, "http 后端不应导入 torch")
        try:
            HttpEmbedder(base, "wrong-token", "bge-small-zh-v1.5").encode(["x"])
            raise AssertionError("错令牌应报错")
        except ServiceError as exc:
            expect(exc.code == "UPSTREAM_ERROR" and exc.details.get("status") == 401, f"错令牌应转成上游 401：{exc.details}")
    finally:
        srv.shutdown()
        srv.server_close()
    try:
        HttpEmbedder(base, token, "bge-small-zh-v1.5", timeout_s=3).encode(["x"])
        raise AssertionError("服务停了应报错")
    except ServiceError as exc:
        expect(exc.code in ("UPSTREAM_ERROR", "UPSTREAM_TIMEOUT"), f"连不上应转成上游错误：{exc.code}")
    return (f"假服务上建成双路检索 {len(r.chunks)} 块（{len(seen)} 次请求，每批 ≤ 32 条），乱序应答按 index 归位并单位化，"
            "错令牌 401、服务停了均转上游错误，非法后端/无协议地址/外部明文 http 被拒，未导入 torch")


# ------------------------------------------------------------------ 3. 注册表


def check_registry() -> str:
    names = build_registry().names()
    expect(tuple(names) == EXPECTED_INTERFACES, f"接口清单不符：{names}")
    return "、".join(names)


# ------------------------------------------------------------------ 4. 状态机


SM_PATH = REPO / "web" / "config" / "avatar-state-machine.json"
CASES_PATH = REPO / "web" / "config" / "avatar-state-machine.cases.json"


def check_sm_config() -> str:
    cfg = load_state_machine_config(SM_PATH)
    return str(cfg.summary())


def check_sm_cases() -> str:
    cfg = load_state_machine_config(SM_PATH)
    results = run_cases(cfg, load_cases(CASES_PATH))
    bad = [f"{r.name}：{r.detail}" for r in results if not r.passed]
    expect(not bad, "；".join(bad))
    return f"{len(results)}/{len(results)} 条"


def _mutations() -> list[tuple[str, Callable[[dict[str, Any]], None], str]]:
    def drop_transition(tid: str) -> Callable[[dict[str, Any]], None]:
        return lambda raw: raw.__setitem__("transitions", [t for t in raw["transitions"] if t["id"] != tid])

    def add_transition(t: dict[str, Any]) -> Callable[[dict[str, Any]], None]:
        return lambda raw: raw["transitions"].append(t)

    def drop_timer(state: str, name: str) -> Callable[[dict[str, Any]], None]:
        def f(raw: dict[str, Any]) -> None:
            raw["states"][state]["timers"] = [x for x in raw["states"][state]["timers"] if x["name"] != name]
        return f

    return [
        ("删掉 思考→说话（H3）", drop_transition("T06"), "H3"),
        ("加一条 待机 --refusal--> 说话", add_transition(
            {"id": "X1", "from": "idle", "event": "refusal", "to": "speaking", "rule": "篡改"}),
         "只有 思考 --tts_first_chunk-->"),
        ("加一条 思考 --speech_discarded--> 待机（思考脸提前收场）", add_transition(
            {"id": "X2", "from": "thinking", "event": "speech_discarded", "to": "idle", "rule": "篡改"}),
         "思考的常规出口只能是说话或兜底"),
        ("思考驻留 100ms < 淡入淡出 200ms",
         lambda raw: raw["states"]["thinking"].__setitem__("min_dwell_ms", 100), "短于 crossfade_ms"),
        ("打断不再绕过驻留", lambda raw: raw["events"]["interrupt"].__setitem__("bypass_dwell", False), "interrupt"),
        ("删掉说话的无声超时强制回落", drop_timer("speaking", "speaking_silence"), "无声超时强制回落"),
        ("关掉起播门控", lambda raw: raw["alignment"].__setitem__("audio_start_gated_by_state", False),
         "audio_start_gated_by_state"),
        ("同一 (状态, 事件) 两条转移", add_transition(
            {"id": "X3", "from": "speaking", "event": "playback_end", "to": "listening", "rule": "篡改"}), "重复"),
        ("说话改成单段循环", lambda raw: raw["states"]["speaking"].__setitem__("clip_policy", "single_loop"),
         "random_no_repeat"),
        # 以下来自独立审查找出的反例
        ("加一条 待机 --tts_first_chunk--> 说话（跳过思考）", add_transition(
            {"id": "X4", "from": "idle", "event": "tts_first_chunk", "to": "speaking", "rule": "篡改"}),
         "只有 思考 --tts_first_chunk-->"),
        ("加一条 聆听 --tts_first_chunk--> 说话（跳过思考）", add_transition(
            {"id": "X5", "from": "listening", "event": "tts_first_chunk", "to": "speaking", "rule": "篡改"}),
         "只有 思考 --tts_first_chunk-->"),
        ("加一条 待机 --interrupt--> 思考", add_transition(
            {"id": "X6", "from": "idle", "event": "interrupt", "to": "thinking", "rule": "篡改"}), "打断只能回聆听"),
        ("思考封顶可被 asr_done 撤防",
         lambda raw: raw["states"]["thinking"]["timers"][0].__setitem__("cancel_on", ["asr_done"]), "封顶定时器"),
        ("聆听封顶可被开口撤防",
         lambda raw: raw["states"]["listening"]["timers"][0].__setitem__("cancel_on", ["user_speech_start"]),
         "封顶定时器"),
        ("说话封顶每句重新起算",
         lambda raw: raw["states"]["speaking"]["timers"][1].__setitem__("start_on", ["@entry", "audio_resume"]),
         "封顶定时器"),
        ("说话封顶 10 亿毫秒",
         lambda raw: raw["states"]["speaking"]["timers"][1].__setitem__("after_ms", 10 ** 9), "超过上限"),
        ("说话无声超时不在进入时起算",
         lambda raw: raw["states"]["speaking"]["timers"][0].__setitem__("start_on", ["audio_idle"]),
         "无声超时强制回落"),
        ("无声超时强制回落不再标注截断",
         lambda raw: next(t for t in raw["transitions"] if t["id"] == "T13").__setitem__(
             "effects", ["stop_playback", "abort_requests"]), "缺少清理动作"),
    ]


def check_sm_negative() -> str:
    base = json.loads(SM_PATH.read_text(encoding="utf-8"))
    for label, mutate, keyword in _mutations():
        raw = copy.deepcopy(base)
        mutate(raw)
        try:
            parse_config(raw)
        except StateMachineConfigError as exc:
            expect(any(keyword in p for p in exc.problems), f"「{label}」被拦住了，但问题列表里没有「{keyword}」：{exc.problems}")
            continue
        raise AssertionError(f"「{label}」没有被校验器拦住")
    return f"{len(_mutations())} 种篡改全部被拦住"


def _http_entry_rig(handler: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None):
    """avatar_set_state 入口的确定性试验台：时钟由测试拨，handler 可换成旧版做对照。"""
    from types import SimpleNamespace

    from avatar_agent.context import AvatarStateService
    from avatar_agent.interfaces import avatar as avatar_iface

    svc = AvatarStateService(load_state_machine_config(SM_PATH))
    clock = [0]
    svc.now_ms = lambda: clock[0]  # type: ignore[method-assign]
    ctx = SimpleNamespace(avatar=svc)
    h = handler or avatar_iface.SPEC.handler

    def call(at: int, target: str, event: str) -> dict[str, Any]:
        clock[0] = at
        return h(ctx, {"target_state": target, "reason_event": event})

    # 走到说话：400 开口 → 1000 判停 → 2000 首包（各状态驻留都已满足）；说话进入于 2000，
    # 无声超时 speaking_silence 在 2000 + 2000 = 4000 到点
    for at, target, event in ((400, "listening", "user_speech_start"), (1000, "thinking", "vad_end"),
                              (2000, "speaking", "tts_first_chunk")):
        r = call(at, target, event)
        expect(r["outcome"] == "applied" and r["current_state"] == target, f"预置步骤 {event} 失败：{r}")
    return svc, clock, ctx, call, h


def run_http_same_ms_cases(handler: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None) -> list[str]:
    """一期遗留 #1 的回归用例：返回失败说明列表（空表示全过）。"""
    problems: list[str] = []

    # 用例 A：外部 playback_end 与 speaking_silence 同在 4000 ms → 外部事件优先，走 T12 正常收尾
    svc, _, _, call, _ = _http_entry_rig(handler)
    r = call(4000, "idle", "playback_end")
    events = [h.event for h in svc.machine.history]
    if not (r["outcome"] == "applied" and r["transition_id"] == "T12" and r["previous_state"] == "speaking"):
        problems.append(f"A 同毫秒 playback_end 应走 T12，实际 outcome={r['outcome']} "
                        f"transition={r['transition_id']} previous={r['previous_state']}")
    if "playback_stalled" in events:
        problems.append(f"A 同毫秒不应落成 playback_stalled，时间线：{events}")

    # 用例 B：同毫秒到达的请求即便被拒，也先于定时器看到「说话」；被拒后定时器照常结算
    svc, _, _, call, _ = _http_entry_rig(handler)
    r = call(4000, "listening", "playback_end")
    if not (r["outcome"] == "rejected" and r["previous_state"] == "speaking"):
        problems.append(f"B 同毫秒错目标请求应在说话态被拒，实际 outcome={r['outcome']} previous={r['previous_state']}")
    if not (r["current_state"] == "idle" and svc.machine.history[-1].event == "playback_stalled"):
        problems.append(f"B 被拒后同刻到点的无声超时应照常回落，实际 {r['current_state']} "
                        f"{svc.machine.history[-1].event}")

    # 用例 C：定时器早 1 ms 到点仍然先结算（没有把「早于 now」的定时器也压后）
    svc, _, _, call, _ = _http_entry_rig(handler)
    r = call(4001, "idle", "playback_end")
    if not (r["outcome"] == "ignored" and svc.machine.history[-1].event == "playback_stalled"
            and svc.machine.history[-1].at_ms == 4000):
        problems.append(f"C 晚 1 ms 的 playback_end 应被忽略、无声超时在 4000 落地，实际 {r['outcome']} "
                        f"{svc.machine.history[-1].event}@{svc.machine.history[-1].at_ms}")

    # 用例 D：同毫秒并发 8 个线程打 playback_end → 恰好 1 个生效（T12），其余忽略，时间线只多一条
    svc, clock, ctx, _, h = _http_entry_rig(handler)
    clock[0] = 4000
    barrier = threading.Barrier(8)
    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        out = h(ctx, {"target_state": "idle", "reason_event": "playback_end"})
        with lock:
            results.append(out)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    outcomes = sorted(r["outcome"] for r in results)
    after = [x for x in svc.machine.history if x.at_ms >= 4000]
    if outcomes != ["applied"] + ["ignored"] * 7:
        problems.append(f"D 并发结果应为 1 applied + 7 ignored，实际 {outcomes}")
    if [(x.event, x.transition_id) for x in after] != [("playback_end", "T12")]:
        problems.append(f"D 4000 ms 之后的时间线应只有 playback_end/T12，实际 {[(x.event, x.transition_id) for x in after]}")
    return problems


def check_sm_http_same_ms() -> str:
    problems = run_http_same_ms_cases()
    expect(not problems, "；".join(problems))
    return "同毫秒外部事件优先（T12）、被拒请求先于定时器、早 1 ms 定时器照常先落、8 线程同毫秒并发只生效 1 次"


# ------------------------------------------------------------------ 5. 素材清单


MANIFEST = REPO / "assets" / "avatar" / "manifest.json"
SCHEMA = REPO / "assets" / "avatar" / "manifest.schema.json"


def _manifest_problems(manifest: dict[str, Any], repo: Path = REPO) -> list[str]:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    return check_manifest(manifest, schema, repo, load_state_machine_config(SM_PATH))


def check_manifest_template() -> str:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    problems = _manifest_problems(manifest)
    expect(not problems, "；".join(problems))
    per_state = {s: len(e["clips"]) for s, e in manifest["states"].items()}
    for state in per_state:
        expect((REPO / "assets" / "avatar" / "states" / state).is_dir(), f"缺少状态目录 {state}")
    return f"{len(manifest['clips'])} 段 {per_state}，五状态目录齐"


def check_manifest_negative() -> str:
    base = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases: list[tuple[str, Callable[[dict[str, Any]], None], str]] = [
        ("标为 accepted 却没回填实测值",
         lambda m: m["clips"][3].update(
             status="accepted", duration_s=None, width=None, height=None, fps=None), "必须回填"),
        ("说话只剩 1 段",
         lambda m: m["states"]["speaking"].__setitem__("clips", ["speaking-01"]), "至少需要 2 段"),
        ("声明用了真人照片",
         lambda m: m["avatar"].__setitem__("real_person_photo_used", True), "real_person_photo_used"),
        ("时长 12 秒",
         lambda m: m["clips"][0].__setitem__("duration_s", 12), "duration_s"),
        ("片段放错状态目录",
         lambda m: m["clips"][0].__setitem__("file", "assets/avatar/states/thinking/idle-01.mp4"), "states/idle/"),
        ("已生成片段引用未就绪源图",
         lambda m: m["clips"][0].update(status="generated", source_image="listening"), "ready 的源图"),
        ("已生成片段所在状态缺降级图",
         lambda m: m["clips"][0].__setitem__("status", "generated"), "降级静态图"),
    ]
    # schema 把 degrade_image 路径钉死为 states/<状态>/degrade.png，清单里改不出“缺图”；
    # 缺图只能靠文件系统：这个用例在临时副本里删掉 idle/degrade.png 再校验。
    needs_missing_degrade = {"已生成片段所在状态缺降级图"}
    for label, mutate, keyword in cases:
        m = copy.deepcopy(base)
        mutate(m)
        if label in needs_missing_degrade:
            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                shutil.copytree(REPO / "assets" / "avatar" / "states", stage / "assets" / "avatar" / "states")
                shutil.copytree(REPO / "production" / "source-images", stage / "production" / "source-images")
                (stage / "assets" / "avatar" / "states" / "idle" / "degrade.png").unlink()
                problems = _manifest_problems(m, stage)
        else:
            problems = _manifest_problems(m)
        expect(any(keyword in p for p in problems), f"「{label}」没有被拦住或提示不符：{problems}")
    return f"{len(cases)} 种违规全部被拦住"


# ------------------------------------------------------------------ 6. 服务


def _wav_b64(rate: int, channels: int) -> str:
    import base64
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * channels * (rate // 50))
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Server:
    def __init__(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in option_names()}
        env["PYTHONIOENCODING"] = "utf-8"
        self.stderr = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "avatar_agent", "--no-dotenv", "serve", "--host", "127.0.0.1", "--port", "0"],
            cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self.stderr,
        )
        lines: queue.Queue[str] = queue.Queue()

        def pump() -> None:
            assert self.proc.stdout is not None
            for raw in self.proc.stdout:
                lines.put(raw.decode("utf-8", "replace").rstrip())

        threading.Thread(target=pump, daemon=True).start()
        deadline = time.monotonic() + 20
        self.banner = ""
        while time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                if self.proc.poll() is not None:
                    break
                continue
            if "服务已启动" in line:
                self.banner = line
                break
        m = re.search(r"http://([\d.]+):(\d+)", self.banner)
        if not m:
            tail = self.stderr_tail()
            self.stop()
            raise RuntimeError(f"服务未在 20 秒内就绪；stderr 末尾：{tail}")
        self.host, self.port = m.group(1), int(m.group(2))

    def stderr_tail(self) -> str:
        self.stderr.seek(0)
        return self.stderr.read().decode("utf-8", "replace")[-800:]

    def request(self, method: str, path: str, body: Any = None) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers = {} if data is None else {"Content-Type": "application/json"}
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()

    def raw(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.putrequest(method, path)
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            if body:
                conn.send(body)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def stop(self) -> int | None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.stderr.close()
        return self.proc.returncode


def _required(fields: list[dict[str, Any]]) -> list[str]:
    return [f["name"] for f in fields if f["required"]]


def run_server_checks() -> None:
    srv: Server | None = None

    def start() -> str:
        nonlocal srv
        srv = Server()
        return srv.banner

    check("服务启动", start)
    if srv is None:
        return
    try:
        _server_checks(srv)
    finally:
        code = srv.stop()
        print(f"[信息] 服务子进程已关闭（退出码 {code}）")


def _server_checks(srv: Server) -> None:
    specs: list[dict[str, Any]] = []

    def healthz() -> str:
        status, _, body = srv.request("GET", "/healthz")
        data = json.loads(body)
        expect(status == 200 and data["ok"] and data["interfaces"] == 7, f"健康检查异常：{status} {data}")
        return f"版本 {data['version']}，接口 {data['interfaces']} 个，状态 {data['avatar_state']}"

    def list_interfaces() -> str:
        status, _, body = srv.request("GET", "/api/interfaces")
        data = json.loads(body)
        expect(status == 200 and data["ok"], f"列接口失败：{status}")
        specs.extend(data["data"]["interfaces"])
        names = [s["name"] for s in specs]
        expect(tuple(names) == EXPECTED_INTERFACES, f"HTTP 列出的接口不符：{names}")
        return f"{data['data']['count']} 个：" + "、".join(names)

    check("健康检查", healthz)
    check("HTTP 列出全部接口", list_interfaces)

    def call_example(spec: dict[str, Any]) -> Callable[[], str]:
        def run() -> str:
            status, headers, body = srv.request("POST", f"/api/{spec['name']}", spec["example_input"])
            expect(status == 200, f"HTTP {status}：{body[:300]!r}")
            if spec["mode"] == "unary":
                env = json.loads(body)
                expect(env["ok"] is True and env["interface"] == spec["name"], f"信封不对：{env}")
                missing = [k for k in _required(spec["outputs"]) if k not in env["data"]]
                expect(not missing, f"返回缺字段 {missing}")
                return f"unary，{len(env['data'])} 个字段齐"
            expect(headers.get("content-type", "").startswith("application/x-ndjson"), "流式应返回 NDJSON")
            events = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
            declared = {e["type"]: e for e in spec["stream_events"]}
            for ev in events:
                expect(ev.get("type") in declared, f"未声明的事件类型 {ev.get('type')}")
                missing = [k for k in _required(declared[ev["type"]]["fields"]) if k not in ev]
                expect(not missing, f"{ev['type']} 事件缺字段 {missing}")
            expect(declared[events[-1]["type"]]["terminal"], "最后一行必须是终止事件")
            expect(all(not declared[e["type"]]["terminal"] for e in events[:-1]), "终止事件之后不应再有事件")
            return "stream：" + " → ".join(e["type"] for e in events)
        return run

    for spec in specs:
        check(f"调用 {spec['name']}（示例入参）", call_example(spec))

    def expect_error(method: str, path: str, body: Any, status_want: int, code_want: str) -> Callable[[], str]:
        def run() -> str:
            status, _, raw = srv.request(method, path, body)
            env = json.loads(raw)
            expect(status == status_want, f"HTTP 状态 {status}，应为 {status_want}")
            expect(env["ok"] is False and env["error"]["code"] == code_want, f"错误信封不对：{env}")
            expect(set(env["error"]) == {"code", "message", "retryable", "details"}, "错误对象字段不齐")
            return f"{status} {code_want}"
        return run

    check("错误形态：空 query", expect_error("POST", "/api/kb_search", {"query": ""}, 400, "INVALID_INPUT"))
    check("错误形态：未知字段", expect_error("POST", "/api/kb_search", {"query": "a", "x": 1}, 400, "INVALID_INPUT"))
    check("错误形态：非 WAV 音频", expect_error(
        "POST", "/api/asr_transcribe", {"audio_b64": "aGVsbG8="}, 400, "AUDIO_FORMAT_UNSUPPORTED"))
    check("错误形态：音频路径越界", expect_error(
        "POST", "/api/asr_transcribe", {"audio_path": "../pyproject.toml"}, 403, "AUDIO_PATH_FORBIDDEN"))
    check("错误形态：未知状态", expect_error(
        "POST", "/api/avatar_set_state", {"target_state": "dancing", "reason_event": "force_state"}, 400,
        "UNKNOWN_STATE"))
    check("错误形态：未知接口", expect_error("POST", "/api/nope", {}, 404, "UNKNOWN_INTERFACE"))
    check("错误形态：多级路径也回 JSON 信封", expect_error("POST", "/api/a/b", {}, 404, "UNKNOWN_INTERFACE"))
    check("错误形态：44.1 kHz 立体声 WAV", expect_error(
        "POST", "/api/asr_transcribe", {"audio_b64": _wav_b64(44100, 2)}, 400, "AUDIO_FORMAT_UNSUPPORTED"))

    def raw_error(label: str, headers: dict[str, str], body: bytes, code_want: str) -> Callable[[], str]:
        def run() -> str:
            status, raw = srv.raw("POST", "/api/session_reset", body, headers)
            env = json.loads(raw)
            expect(status == 400 and env["error"]["code"] == code_want, f"{label}：{status} {env}")
            return f"{status} {code_want}"
        return run

    check("错误形态：Content-Length 为负", raw_error(
        "负长度", {"Content-Type": "application/json", "Content-Length": "-1"}, b"", "INVALID_INPUT"))
    check("错误形态：非 JSON 的 Content-Type（防跨站调用）", raw_error(
        "text/plain", {"Content-Type": "text/plain", "Content-Length": "2"}, b"{}", "INVALID_INPUT"))

    def avatar_flow() -> str:
        def post(name: str, body: dict[str, Any]) -> dict[str, Any]:
            status, _, raw = srv.request("POST", f"/api/{name}", body)
            expect(status == 200, f"{name} HTTP {status}")
            return json.loads(raw)["data"]

        r = post("session_reset", {})
        expect(r["avatar_state"] == "idle", "重置后应为待机")
        session_id = r["session_id"]
        status, _, raw = srv.request("POST", "/api/kb_answer", {"question": "测试一问", "session_id": session_id})
        last = json.loads(raw.decode("utf-8").strip().splitlines()[-1])
        expect(status == 200 and last["type"] == "done", f"kb_answer 应正常结束：{status} {last}")
        time.sleep(0.35)  # 待机最小驻留 300ms
        r = post("avatar_set_state", {"target_state": "speaking", "reason_event": "user_speech_start"})
        expect(r["outcome"] == "rejected", f"目标与转移表不符应 rejected，实际 {r['outcome']}")
        r = post("avatar_set_state", {"target_state": "listening", "reason_event": "user_speech_start"})
        expect(r["outcome"] == "applied" and r["current_state"] == "listening", f"应切到聆听：{r}")
        r = post("avatar_set_state", {"target_state": "speaking", "reason_event": "tts_first_chunk"})
        expect(r["outcome"] == "ignored" and r["current_state"] == "listening", f"聆听中首包应忽略：{r}")
        r = post("avatar_set_state", {"target_state": "thinking", "reason_event": "vad_end"})
        expect(r["outcome"] in ("applied", "deferred"), f"判停应进思考：{r}")
        r = post("session_reset", {})
        expect(r["avatar_state"] == "idle" and r["cleared_turns"] == 1 and r["previous_session_id"] == session_id,
               f"重置应清掉本会话 kb_answer 写入的 1 轮：{r}")
        status, _, raw = srv.request("POST", "/api/kb_answer", {"question": "测试一问", "session_id": session_id})
        expect(status == 404 and json.loads(raw)["error"]["code"] == "SESSION_NOT_FOUND", "旧会话 id 应失效")
        return "重置→写一轮问答→越序拒绝→开口进聆听→聆听中首包被忽略→判停进思考→重置清 1 轮回待机→旧会话失效"

    check("状态机经 HTTP 往返", avatar_flow)

    def static_files() -> str:
        checks = [
            ("/", "text/html"),
            ("/js/app.js", "text/javascript"),
            ("/js/state-machine.js", "text/javascript"),
            ("/config/avatar-state-machine.json", "application/json"),
            ("/assets/avatar/manifest.json", "application/json"),
        ]
        for path, ctype in checks:
            status, headers, _ = srv.request("GET", path)
            expect(status == 200 and headers.get("content-type", "").startswith(ctype),
                   f"{path} → {status} {headers.get('content-type')}")
        status, _, _ = srv.request("GET", "/%2e%2e/pyproject.toml")
        expect(status == 404, f"目录穿越应 404，实际 {status}")
        status, _, body = srv.request("GET", "/")
        expect("数据均为虚构，仅做演示用途" in body.decode("utf-8"), "首页缺少虚构数据标注")
        status, _, body = srv.request("GET", "/api/demo/states")
        data = json.loads(body)["data"]
        expect(status == 200 and [s["state"] for s in data["states"]]
               == ["idle", "listening", "thinking", "speaking", "fallback"], "演示台状态清单应为五态")
        return f"{len(checks)} 个静态文件可取，首页有虚构标注，状态清单 5 态，目录穿越被拒"

    check("演示台静态文件", static_files)


# ------------------------------------------------------------------ main


def main() -> int:
    t0 = time.perf_counter()
    print(f"冒烟自检 avatar-agent {avatar_agent.__version__} | Python {platform.python_version()} | {platform.system()}")
    check("导入全部模块", check_imports)
    check("配置：默认值", check_settings_defaults)
    check("配置：.env.example", check_env_example)
    check("配置：非法值被拒", check_settings_rejects)
    check("检索：HTTP 向量后端（假向量服务）", check_http_embedder)
    check("接口注册表：7 个接口", check_registry)
    check("状态机：转移配置加载校验", check_sm_config)
    check("状态机：时序场景用例", check_sm_cases)
    check("状态机：篡改配置被拦住", check_sm_negative)
    check("状态机：HTTP 入口同毫秒边界（一期遗留 #1 回归）", check_sm_http_same_ms)
    check("素材清单：模板校验", check_manifest_template)
    check("素材清单：违规被拦住", check_manifest_negative)
    run_server_checks()
    elapsed = time.perf_counter() - t0
    total = len(PASSED) + len(FAILED)
    if FAILED:
        print(f"冒烟自检未通过：{len(FAILED)}/{total} 项失败（{elapsed:.1f}s）：" + "、".join(FAILED))
        return 1
    print(f"冒烟自检通过：{total}/{total} 项（{elapsed:.1f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
