"""评测运行器：固定题集逐题走完整链路，产出逐题结果、汇总与 results/eval-report.md。

两路输入：
- audio：预录音频 → asr_transcribe（SenseVoice CPU）→ kb_answer（检索 + LLM 流式）→ 逐句 tts_synthesize（云端流式）。
  每题新开会话（session_reset），不串上文。答句一到就把这一句送 TTS（与前端同一编排：首句不等全文）。
- text：参考转写直接进 kb_answer，不走 ASR 与 TTS，只为算「语音损失」。

时延口径（全部来自代码里的单调时钟打点，不手填）：
- t0 =「提问结束」= 音频送进 ASR 的时刻（文件输入没有 VAD 判停；麦克风实时模式另有 VAD 判停静音窗，
  配置 vad.end_silence_ms，报告里单列）。
- 首句可播 = 首句 TTS 累计到达 ≥ CANPLAY_BYTES 字节的时刻（前端 MSE 流式播放，浏览器报 canplay 才投递首包起播）；
  拒答时兜底话术已在页面加载时预合成，可播时刻 = 拒答判定时刻。
- 首响总延迟 = 影子状态机给出的「切说话（或兜底）生效时刻」− t0；前端起播受状态机门控，切说话与起播是同一时刻，
  思考最小驻留未满时按驻留顺延，这段顺延也算进首响。
- 整问总时长 = 最后一句播完的时刻 − t0（按各句到齐时刻与音频时长模拟顺序播放）。
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

from ..contracts import ServiceError
from ..pricing import tts_cost
from ..statemachine import AvatarStateMachine
from ..textnorm import cer
from .judge import judge

NY = timezone(timedelta(hours=-5))


def p95(values: list[float]) -> float | None:
    """P95：最近秩法（nearest-rank），第 ceil(0.95·n) 小的值。"""
    if not values:
        return None
    import math

    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


NO_GPU = "无独立显卡（CPU 推理）"
# 只认这几家的 PCI 厂商号为真显卡；virtio(1af4)、QEMU/Bochs(1234)、Red Hat QXL(1b36)、Cirrus(1013)、
# VMware(15ad)、Hyper-V(1414)、ASPEED BMC(1a03) 等云主机/虚拟化显示设备一律不算
GPU_VENDORS = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}


def parse_cpuinfo(text: str) -> dict[str, Any]:
    """/proc/cpuinfo → {"cpu": 第一条非空 model name 或 None, "cores": 物理核数或 None}。"""
    cpu = None
    pairs: set[tuple[str, str]] = set()
    per_socket: dict[str, int] = {}
    phys = "0"
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key, val = key.strip(), val.strip()
        if key == "model name" and val and cpu is None:
            cpu = val
        elif key == "physical id":
            phys = val
        elif key == "core id":
            pairs.add((phys, val))
        elif key == "cpu cores" and val.isdigit():
            per_socket[phys] = int(val)
    cores = len(pairs) or sum(per_socket.values()) or None
    return {"cpu": cpu, "cores": cores}


def parse_lscpu(text: str) -> int | None:
    """lscpu（LC_ALL=C）→ Core(s) per socket × Socket(s)；缺任一项返回 None。"""
    vals: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if sep:
            vals[key.strip()] = val.strip()
    per, sockets = vals.get("Core(s) per socket", ""), vals.get("Socket(s)", "")
    return int(per) * int(sockets) if per.isdigit() and sockets.isdigit() and int(per) * int(sockets) > 0 else None


def parse_meminfo(text: str) -> float | None:
    """/proc/meminfo 的 MemTotal（kB）→ GB（按 1024³，与 Windows 分支同口径），保留 1 位小数。"""
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) > 0:
                return round(int(parts[1]) / 1024 ** 2, 1)
    return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=10, env={**os.environ, "LC_ALL": "C"})
        return out.stdout.decode("utf-8", "replace") if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _linux_installed_ram_gb(sys_root: Path) -> float | None:
    """内核内存块（/sys/devices/system/memory）合计在线容量：即机器装配的物理内存。
    MemTotal 扣掉了内核预留，2 GB 云主机常只有 1.8～1.9 GB，故优先用这个，读不到再退 MemTotal。"""
    base = sys_root / "devices" / "system" / "memory"
    size = int((_read(base / "block_size_bytes") or "").strip() or "0", 16)
    if size <= 0:
        return None
    online = sum(1 for d in base.glob("memory[0-9]*") if (_read(d / "online") or "").strip() == "1")
    return round(online * size / 1024 ** 3, 1) if online else None


def _linux_gpus(sys_root: Path, dev_root: Path) -> str:
    """真显卡探测：nvidia-smi 能列出型号，或 /dev/dri/renderD* 背后的 PCI 厂商是 NVIDIA/AMD/Intel。"""
    names: list[str] = [n.strip() for n in _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
                        .splitlines() if n.strip()]
    for node in sorted((dev_root / "dri").glob("renderD*")):
        devdir = sys_root / "class" / "drm" / node.name / "device"
        vendor = GPU_VENDORS.get((_read(devdir / "vendor") or "").strip().lower())
        if vendor is None or (vendor == "NVIDIA" and names):
            continue
        slot = devdir.resolve().name  # 形如 0000:00:02.0
        line = _run(["lspci", "-s", slot]).strip()
        model = line.split(": ", 1)[1].strip() if ": " in line else ""
        did = (_read(devdir / "device") or "").strip().lower()
        names.append(model or f"{vendor} GPU（PCI 设备号 {did or '?'}）")
    return "; ".join(dict.fromkeys(names)) or NO_GPU


def linux_hardware(proc_root: Path = Path("/proc"), sys_root: Path = Path("/sys"),
                   dev_root: Path = Path("/dev")) -> dict[str, Any]:
    """Linux 硬件信息：只用标准库＋/proc、/sys，每一步出错都退兜底，保证五个键齐、永不抛错。"""
    out: dict[str, Any] = {}
    threads = os.cpu_count()
    steps = {
        "cpu": lambda: parse_cpuinfo(_read(proc_root / "cpuinfo") or "")["cpu"],
        "cores": lambda: parse_lscpu(_run(["lscpu"])) or parse_cpuinfo(_read(proc_root / "cpuinfo") or "")["cores"],
        "ram_gb": lambda: _linux_installed_ram_gb(sys_root) or parse_meminfo(_read(proc_root / "meminfo") or ""),
        "display_adapters": lambda: _linux_gpus(sys_root, dev_root),
    }
    for key, fn in steps.items():
        try:
            out[key] = fn()
        except Exception:  # noqa: BLE001  硬件信息只是报告抬头，任何一步失败都退兜底，不能拖垮评测
            out[key] = None
    out["threads"] = threads or out.get("cores") or "未知"
    out["cpu"] = out["cpu"] or platform.processor() or "未知"
    out["cores"] = out["cores"] or out["threads"]
    out["ram_gb"] = out["ram_gb"] or "未知"
    out["display_adapters"] = out["display_adapters"] or NO_GPU
    return out


def hardware_info() -> dict[str, Any]:
    """评测报告抬头的运行环境；永不抛错，torch/cpu/cores/threads/ram_gb/display_adapters 六键必齐。"""
    try:
        info: dict[str, Any] = {"os": f"{platform.system()} {platform.release()} ({platform.version()})",
                                "python": platform.python_version(), "machine": platform.machine()}
    except Exception:  # noqa: BLE001
        info = {"os": sys.platform, "python": sys.version.split()[0], "machine": "未知"}
    # 只报本进程真用到的 torch：ONNX ASR + HTTP 向量后端的部署配置不导入 torch，这里也不去导入
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            info["torch"] = torch.__version__
            info["torch_cuda_available"] = bool(torch.cuda.is_available())
            info["torch_threads"] = torch.get_num_threads()
        except Exception:  # noqa: BLE001
            info.setdefault("torch", "未知")
    else:
        info["torch"] = "未导入"
    system = platform.system()
    try:
        if system == "Windows":
            _windows_hardware(info)
        elif system == "Linux":
            info.update(linux_hardware())
    except Exception:  # noqa: BLE001  同上：兜底值见下
        pass
    # 兜底：探测失败或返回空值时补齐，保证报告抬头不出现「?」
    fallbacks = {"cpu": _fallback_cpu, "threads": lambda: os.cpu_count() or "未知",
                 "cores": lambda: info["threads"], "ram_gb": lambda: "未知",
                 "display_adapters": lambda: NO_GPU if system == "Linux" else "未知"}
    for key, fn in fallbacks.items():
        if info.get(key) in (None, ""):
            info[key] = fn()
    return info


def _fallback_cpu() -> str:
    try:
        return platform.processor() or "未知"
    except Exception:  # noqa: BLE001
        return "未知"


def _windows_hardware(info: dict[str, Any]) -> None:
    ps = ("$c=Get-CimInstance Win32_Processor | Select-Object -First 1; "
          "$m=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); "
          "$g=(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join '; '; "
          "[pscustomobject]@{cpu=$c.Name.Trim(); cores=$c.NumberOfCores; threads=$c.NumberOfLogicalProcessors;"
          " ram_gb=$m; display_adapters=$g} | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=30,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        info.update(json.loads(out.stdout.decode("utf-8", "replace") or "{}"))
        # 只列物理显卡：远程桌面等软件装的虚拟显示适配器不算硬件，也不对外列出
        names = [n.strip() for n in str(info.get("display_adapters", "")).split(";") if n.strip()]
        virtual = ("virtual", "idd", "indirect", "remote", "mirror", "basic display")
        info["display_adapters"] = "; ".join(n for n in names if not any(v in n.lower() for v in virtual)) or "未知"
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass


# 浏览器（Chrome，MSE 流式）要攒到约 3 KB MP3（≈0.5 s 音频）才报 canplay：scripts/voice_ui_probe.py 实测，
# 首片到达后累计 2880 字节时 9 ms 内即 canplay。评测按「累计到达 ≥ 3072 字节」的时刻当作该句可起播。
CANPLAY_BYTES = 3072


def _consume_tts(registry: Any, ctx: Any, text: str, index: int, t0: float) -> dict[str, Any]:
    first = None
    playable = None
    cum = 0
    done: dict[str, Any] = {}
    try:
        for ev in registry.invoke("tts_synthesize", {"text": text, "sentence_index": index}, ctx):
            if ev["type"] == "audio":
                now = (time.perf_counter() - t0) * 1000
                if first is None:
                    first = now
                cum += len(ev["audio_b64"]) * 3 // 4
                if playable is None and cum >= CANPLAY_BYTES:
                    playable = now
            elif ev["type"] == "done":
                done = ev
            elif ev["type"] == "error":
                return {"error": ev["error"]["message"], "chars": len(text)}
    except ServiceError as exc:
        return {"error": exc.message, "chars": len(text)}
    ready = round((time.perf_counter() - t0) * 1000, 1)
    return {"first_chunk_at_ms": round(first or 0, 1), "playable_at_ms": round(playable if playable is not None else ready, 1),
            "ready_at_ms": ready,
            "first_chunk_ms": done.get("first_chunk_ms"), "audio_ms": done.get("audio_ms", 0), "chars": len(text),
            "provider": done.get("provider")}


def _simulate_playback(cfg: Any, speak_event: str, decision_at: float | None, tts: list[dict[str, Any]],
                       audio_ms: int, cached: bool = False) -> dict[str, Any]:
    """影子状态机 + 顺序播放模拟：返回首响、整问时长、状态时间线、无声间隙。时间单位 ms，t0=0。"""
    m = AvatarStateMachine(cfg, start_ms=-(audio_ms + 600))
    m.dispatch("user_speech_start", -audio_ms)
    m.dispatch("vad_end", 0)
    timeline: list[dict[str, Any]] = []
    target = "speaking" if speak_event == "speak" else "fallback"
    ok = [x for x in tts if "error" not in x]
    if not ok:
        return {"first_response_ms": None, "end_ms": None, "timeline": [], "gaps_ms": [], "deferred_ms": 0}
    first_ready = int(ok[0]["playable_at_ms"] if speak_event == "speak" else ok[0]["ready_at_ms"])
    deferred = 0
    if speak_event != "speak":
        # 前端：兜底话术先备好音频（预合成缓存命中则无等待），再投递拒答/没听清进兜底，生效时刻同时起播
        at = int(decision_at or 0) if cached else max(int(decision_at or 0), first_ready)
        r = m.dispatch(speak_event, at)
        start = r.effective_at_ms if r.effective_at_ms is not None else at
        deferred = start - at
        m.advance(start)
        m.dispatch("audio_resume", start)
    else:
        # 前端（MSE 流式）：首句首个分片进缓冲即投递 tts_first_chunk，生效时刻同时切说话与起播
        r = m.dispatch("tts_first_chunk", first_ready)
        start = r.effective_at_ms if r.effective_at_ms is not None else first_ready
        deferred = start - first_ready
        m.advance(start)
        m.dispatch("audio_resume", start)
    gaps: list[float] = []
    cursor = start
    for i, x in enumerate(ok):
        if i > 0:
            ready = int(x["playable_at_ms"])  # 流式：下一句攒够可播的数据就能接着播
            if ready > cursor:
                m.dispatch("audio_idle", int(cursor))
                gaps.append(ready - cursor)
                m.dispatch("audio_resume", ready)
                cursor = ready
        cursor += int(x["audio_ms"])
    m.dispatch("playback_end", int(cursor))
    m.advance(int(cursor))
    for h in m.history:
        timeline.append({"at_ms": h.at_ms, "from": h.from_state, "to": h.to_state, "event": h.event,
                         "transition": h.transition_id})
    reached = any(h.to_state == target for h in m.history)
    return {"first_response_ms": start if reached else None,
            "end_ms": cursor, "timeline": timeline, "gaps_ms": gaps, "deferred_ms": deferred,
            "stalled": any(h.event in ("playback_stalled", "playback_overrun") for h in m.history),
            "final_state": m.state}


def _answer(registry: Any, ctx: Any, question: str, t0: float, with_tts: bool, pool: ThreadPoolExecutor | None):
    sentences: list[str] = []
    futures: list[Future[dict[str, Any]]] = []
    terminal: dict[str, Any] = {}
    sources: list[dict[str, Any]] = []
    decision_at = None
    try:
        for ev in registry.invoke("kb_answer", {"question": question}, ctx):
            if ev["type"] == "sources":
                sources = ev["sources"]
            elif ev["type"] == "sentence":
                sentences.append(ev["text"])
                if with_tts and pool is not None:
                    futures.append(pool.submit(_consume_tts, registry, ctx, ev["text"], ev["index"], t0))
            elif ev["type"] in ("done", "refusal", "error"):
                terminal = ev
                decision_at = (time.perf_counter() - t0) * 1000
    except ServiceError as exc:
        terminal = {"type": "error", "error": exc.to_dict()}
    except Exception as exc:  # noqa: BLE001  上游连接重置等：本题记为链路出错，评测继续
        terminal = {"type": "error", "error": {"code": "INTERNAL", "message": f"{type(exc).__name__}: {exc}"}}
    if with_tts and pool is not None and terminal.get("type") == "refusal":
        futures.append(pool.submit(_consume_tts, registry, ctx, terminal["say"], 0, t0))
    tts = [f.result() for f in futures]
    return sentences, terminal, sources, tts, decision_at


def run_eval(ctx: Any, registry: Any, question_set: str = "default", input_mode: str = "both",
             limit: int | None = None, progress: Any = print) -> dict[str, Any]:
    s = ctx.settings
    qpath = s.data_dir / "eval" / ("questions.json" if question_set == "default" else f"{question_set}.json")
    qs = json.loads(qpath.read_text(encoding="utf-8"))
    items_in = qs["items"][:limit] if limit else qs["items"]
    # 音频一路整体先跑、文本一路后跑：同一题两路紧挨着跑时，后跑的那路会吃到前一路刚写进的提示词缓存，
    # 成本被低估（审查发现）。分两遍跑，音频路（成绩单成本的来源）不沾文本路的缓存。
    modes = ("audio", "text") if input_mode == "both" else (input_mode,)
    sm_cfg = ctx.avatar.cfg
    run_id = "eval-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    started = datetime.now(timezone.utc)
    t_run = time.perf_counter()
    results: list[dict[str, Any]] = []
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="eval-tts")
    try:
        for mode in modes:
            for item in items_in:
                registry.invoke("session_reset", {}, ctx)
                row: dict[str, Any] = {"qid": item["qid"], "kind": item["kind"], "input_mode": mode,
                                       "reference_text": item["reference_text"], "expected_doc": item.get("doc")}
                t0 = time.perf_counter()
                question = item["reference_text"]
                errored = False
                audio_ms = 0
                if mode == "audio":
                    try:
                        asr = registry.invoke("asr_transcribe", {"audio_path": f"{qs['audio_dir']}/{item['qid']}.wav"},
                                              ctx)
                    except Exception as exc:  # noqa: BLE001  单题出错记为错题，不让整轮评测作废
                        msg = exc.message if isinstance(exc, ServiceError) else f"{type(exc).__name__}: {exc}"
                        asr = {"text": "", "error": msg, "elapsed_ms": None, "audio_ms": 0}
                        errored = True
                    question = asr["text"]
                    audio_ms = asr.get("audio_ms") or 0
                    c, edits, n = cer(item["reference_text"], question)
                    row.update(asr_text=question, asr_raw=asr.get("raw_text"), asr_ms=asr.get("elapsed_ms"),
                               asr_error=asr.get("error"),
                               audio_ms=audio_ms, cer=round(c, 4), cer_edits=edits, cer_ref_chars=n)
                if mode == "audio" and not question:
                    # 没听清：前端发 asr_empty 进兜底，播「没听清」话术
                    say = ctx.answerer.fallback_say("not_heard") if ctx.answerer else "抱歉，我没有听清。"
                    tts = [_consume_tts(registry, ctx, say, 0, t0)]
                    terminal = {"type": "refusal", "reason": "asr_empty", "say": say, "usage": {}, "cost": {"yuan": 0}}
                    sentences, sources, decision_at = [], [], (time.perf_counter() - t0) * 1000
                else:
                    sentences, terminal, sources, tts, decision_at = _answer(
                        registry, ctx, question, t0, with_tts=(mode == "audio"), pool=pool)
                refused = terminal.get("type") == "refusal"
                # 没听清（ASR 空文本）不算正确兜底：文档外题也要真听清了再拒答才算对
                errored = (errored or terminal.get("type") == "error" or any("error" in x for x in tts)
                           or terminal.get("reason") == "asr_empty")
                answer_text = "".join(sentences)
                v = judge(item, answer_text, refused, errored)
                usage = terminal.get("usage") or {}
                llm_yuan = (terminal.get("cost") or {}).get("yuan", 0.0) or 0.0
                llm_yuan_peak = (terminal.get("cost") or {}).get("yuan_peak", 0.0) or 0.0
                tts_chars = sum(x.get("chars", 0) for x in tts)
                row.update(question_sent=question, answer_text=answer_text, sentences=sentences,
                           refused=refused, refusal_reason=terminal.get("reason"), say=terminal.get("say"),
                           error=((terminal.get("error") or {}).get("message") if terminal.get("type") == "error"
                                  else row.get("asr_error") or next((x["error"] for x in tts if "error" in x), None)),
                           usage_missing=terminal.get("type") in ("done", "refusal") and terminal.get("reason") not in
                           ("blocked_topic", "no_hits", "asr_empty", "db_rejected") and not (terminal.get("usage") or {}).get("prompt_tokens"),
                           sources=[{"doc_name": x["doc_name"], "chunk_id": x["chunk_id"], "score": x["score"]}
                                    for x in sources],
                           judged_correct=v.correct, judge_notes=v.reason,
                           usage={"prompt_tokens": usage.get("prompt_tokens", 0),
                                  "completion_tokens": usage.get("completion_tokens", 0),
                                  "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens", 0),
                                  "tts_chars": tts_chars},
                           cost={"llm_yuan": llm_yuan, "llm_yuan_peak": llm_yuan_peak,
                                 "tts_yuan": tts_cost(s, tts_chars), "asr_yuan": 0.0},
                           timings=dict(terminal.get("timings") or {}))
                if mode == "audio":
                    event = "speak" if not refused else ("asr_empty" if terminal.get("reason") == "asr_empty" else "refusal")
                    from ..knowledge.answerer import FALLBACK_SAY

                    cached = refused and terminal.get("say") in {x for v in FALLBACK_SAY.values() for x in v}
                    sim = _simulate_playback(sm_cfg, event, decision_at, tts, audio_ms, cached=cached)
                    row["fallback_audio_precached"] = cached if refused else None
                    first = tts[0] if tts else {}
                    row["timings"].update(asr_ms=row.get("asr_ms"), tts_first_chunk_ms=first.get("first_chunk_ms"),
                                          first_chunk_at_ms=first.get("first_chunk_at_ms"),
                                          first_playable_at_ms=first.get("playable_at_ms"),
                                          first_sentence_audio_ready_ms=first.get("ready_at_ms"),
                                          first_response_ms=sim["first_response_ms"], total_ms_e2e=sim["end_ms"],
                                          dwell_deferred_ms=sim["deferred_ms"])
                    row["state_timeline"] = sim["timeline"]
                    row["audio_gaps_ms"] = sim["gaps_ms"]
                    row["forced_fallback"] = sim.get("stalled", False)
                    row["tts"] = tts
                row["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                results.append(row)
                progress(f"[{len(results)}/{len(items_in) * len(modes)}] {item['qid']} {mode} "
                         f"{'对' if v.correct else '错'} {v.reason} | {row.get('asr_text', '')} | "
                         f"{answer_text[:40] or terminal.get('say', '')[:20]}")
    finally:
        pool.shutdown(wait=True)
    summary = summarize(results, s, modes, int(sm_cfg.vad.get("end_silence_ms", 0)))
    summary.update(run_id=run_id, started_at=started.isoformat(timespec="seconds"),
                   started_at_ny=started.astimezone(NY).isoformat(timespec="seconds"),
                   elapsed_s=round(time.perf_counter() - t_run, 1), question_set=question_set,
                   question_file=str(qpath.relative_to(s.repo_root)).replace("\\", "/"),
                   hardware=hardware_info(), engines=engine_info(ctx))
    return {"run_id": run_id, "summary": summary, "items": results}


def engine_info(ctx: Any) -> dict[str, Any]:
    s = ctx.settings
    out = {"asr": {"engine": s.asr_engine, "backend": s.asr_backend, "device": s.asr_device, "threads": s.asr_threads,
                   "model_dir": str(s.asr_model_path.relative_to(s.repo_root)).replace("\\", "/")},
           "llm": {"provider": s.llm_provider, "base_url": s.llm_base_url, "model": s.llm_model,
                   "extra_body": s.llm_extra_body,
                   "price_yuan_per_1k": {"input_cache_miss": s.llm_price_input_per_1k_tokens,
                                         "input_cache_hit": s.llm_price_cache_hit_per_1k_tokens,
                                         "output": s.llm_price_output_per_1k_tokens},
                   "offpeak_factor": s.llm_price_offpeak_factor, "peak_hours": s.llm_price_peak_hours},
           "tts": {"provider": s.tts_provider, "voice": s.tts_voice, "price_yuan_per_1k_chars": s.tts_price_per_1k_chars},
           "kb": {"top_k": s.kb_top_k, "min_score": s.kb_min_score}}
    if getattr(ctx, "answerer", None) is not None:
        out["kb"].update(retriever=ctx.answerer.retriever.mode, chunks=len(ctx.answerer.retriever.chunks),
                         embed_backend=s.kb_embed_backend,
                         embed_model=s.kb_embed_model if s.kb_embed_backend == "http" else s.kb_embed_model_dir.name)
    if getattr(ctx, "asr", None) is not None:
        out["asr"].update(load_ms=ctx.asr.load_ms, warmup_ms=ctx.asr.warmup_ms)
    return out


def _rate(rows: list[dict[str, Any]]) -> float | None:
    return round(sum(r["judged_correct"] for r in rows) / len(rows), 4) if rows else None


def summarize(results: list[dict[str, Any]], s: Any, modes: tuple[str, ...], vad_end_silence_ms: int = 700) -> dict[str, Any]:
    out: dict[str, Any] = {"modes": list(modes)}
    by = {m: [r for r in results if r["input_mode"] == m] for m in modes}
    for m, rows in by.items():
        ans = [r for r in rows if r["kind"] == "answerable"]
        oos = [r for r in rows if r["kind"] == "out_of_scope"]
        out[m] = {"n": len(rows), "n_answerable": len(ans), "n_out_of_scope": len(oos),
                  "correct": sum(r["judged_correct"] for r in rows), "accuracy": _rate(rows),
                  "answerable_accuracy": _rate(ans), "fallback_accuracy": _rate(oos),
                  "false_refusals": sum(1 for r in ans if r["refused"]),
                  "errors": sum(1 for r in rows if r.get("error")),
                  "asr_empty": sum(1 for r in rows if r.get("refusal_reason") == "asr_empty"),
                  "llm_usage_missing": sum(1 for r in rows if r.get("usage_missing"))}
    if "audio" in by and "text" in by:
        a, t = out["audio"]["accuracy"], out["text"]["accuracy"]
        out["voice_loss"] = None if a is None or t is None else round(t - a, 4)
        paired = {r["qid"]: r["judged_correct"] for r in by["text"]}
        out["flips"] = {"text_right_audio_wrong": [r["qid"] for r in by["audio"] if paired.get(r["qid"]) and not r["judged_correct"]],
                        "text_wrong_audio_right": [r["qid"] for r in by["audio"] if r["qid"] in paired and not paired[r["qid"]] and r["judged_correct"]]}
    if "audio" in by:
        rows = by["audio"]
        cers = [r["cer"] for r in rows]
        out["asr"] = {"n": len(rows), "cer_mean": round(mean(cers), 4) if cers else None,
                      "cer_corpus": round(sum(r["cer_edits"] for r in rows) / max(1, sum(r["cer_ref_chars"] for r in rows)), 4),
                      "edits": sum(r["cer_edits"] for r in rows), "ref_chars": sum(r["cer_ref_chars"] for r in rows),
                      "exact_after_norm": sum(1 for r in rows if r["cer_edits"] == 0),
                      "latency_ms_mean": (round(mean(x), 1) if (x := [r["asr_ms"] for r in rows if r["asr_ms"] is not None])
                                          else None),
                      "latency_ms_p95": p95([r["asr_ms"] for r in rows if r["asr_ms"] is not None]),
                      "audio_ms_mean": round(mean(r["audio_ms"] for r in rows), 1)}
        fr = [r["timings"]["first_response_ms"] for r in rows if r["timings"].get("first_response_ms") is not None]
        fr_ans = [r["timings"]["first_response_ms"] for r in rows
                  if not r["refused"] and r["timings"].get("first_response_ms") is not None]
        fr_ref = [r["timings"]["first_response_ms"] for r in rows
                  if r["refused"] and r["timings"].get("first_response_ms") is not None]

        def seg(key: str, pool_rows: list[dict[str, Any]]) -> dict[str, Any]:
            vals = [r["timings"][key] for r in pool_rows if r["timings"].get(key) is not None]
            return {"n": len(vals), "mean": round(mean(vals), 1) if vals else None, "p95": p95(vals)}

        spoke = [r for r in rows if not r["refused"]]
        out["latency"] = {
            "first_response": {"n": len(fr), "mean": round(mean(fr), 1) if fr else None, "p95": p95(fr)},
            "first_response_answered": {"n": len(fr_ans), "mean": round(mean(fr_ans), 1) if fr_ans else None,
                                        "p95": p95(fr_ans)},
            "first_response_fallback": {"n": len(fr_ref), "mean": round(mean(fr_ref), 1) if fr_ref else None,
                                        "p95": p95(fr_ref)},
            "asr_ms": seg("asr_ms", rows), "retrieval_ms": seg("retrieval_ms", spoke),
            "llm_first_token_ms": seg("llm_first_token_ms", spoke), "first_sentence_ms": seg("first_sentence_ms", spoke),
            "tts_first_chunk_ms": seg("tts_first_chunk_ms", spoke),
            "first_chunk_at_ms": seg("first_chunk_at_ms", spoke),
            "first_playable_at_ms": seg("first_playable_at_ms", spoke),
            "first_sentence_audio_ready_ms": seg("first_sentence_audio_ready_ms", spoke),
            "total_ms_e2e": seg("total_ms_e2e", rows), "vad_end_silence_ms": vad_end_silence_ms,
            "dwell_deferred": sum(1 for r in rows if r["timings"].get("dwell_deferred_ms")),
            "audio_gap_items": sum(1 for r in rows if r.get("audio_gaps_ms")),
            "forced_fallback_items": sum(1 for r in rows if r.get("forced_fallback")),
        }
        llm = [r["cost"]["llm_yuan"] for r in rows]
        llm_peak = [r["cost"]["llm_yuan_peak"] for r in rows]
        tts_y = [r["cost"]["tts_yuan"] for r in rows]
        # 冷缓存高峰上限：输入全按未命中缓存价、全按高峰价（DeepSeek 前缀缓存会跨评测轮次保留，实付里有大量命中）
        cold = [(r["usage"]["prompt_tokens"] * s.llm_price_input_per_1k_tokens
                 + r["usage"]["completion_tokens"] * s.llm_price_output_per_1k_tokens) / 1000 for r in rows]
        out["cost"] = {"n": len(rows), "per_question_yuan": round(mean(a + b for a, b in zip(llm, tts_y)), 6),
                       "per_question_yuan_cold_peak": round(mean(a + b for a, b in zip(cold, tts_y)), 6),
                       "per_question_yuan_peak": round(mean(a + b for a, b in zip(llm_peak, tts_y)), 6),
                       "llm_per_question_yuan": round(mean(llm), 6), "tts_per_question_yuan": round(mean(tts_y), 6),
                       "asr_per_question_yuan": 0.0, "gpu_render_yuan": 0.0,
                       "total_yuan": round(sum(llm) + sum(tts_y), 6),
                       "prompt_tokens_mean": round(mean(r["usage"]["prompt_tokens"] for r in rows), 1),
                       "completion_tokens_mean": round(mean(r["usage"]["completion_tokens"] for r in rows), 1),
                       "cache_hit_tokens_mean": round(mean(r["usage"]["prompt_cache_hit_tokens"] for r in rows), 1),
                       "tts_chars_mean": round(mean(r["usage"]["tts_chars"] for r in rows), 1),
                       "llm_calls": sum(1 for r in rows if r["usage"]["prompt_tokens"])}
    if "text" in by:
        rows = by["text"]
        out["cost_text_mode_total_yuan"] = round(sum(r["cost"]["llm_yuan"] for r in rows), 6)
    return out
