"""ASR 后端对比实测：同一批评测音频分别过 torch / onnx 后端，记转写、字错率、单条耗时与进程内存。

用法（仓库根目录；每个后端单独起一个进程，内存数互不干扰）：
    .venv\\Scripts\\python scripts/voice/asr_bench.py run --backend torch --out var/asr-bench/torch.json
    .venv\\Scripts\\python scripts/voice/asr_bench.py run --backend onnx  --out var/asr-bench/onnx.json
    .venv\\Scripts\\python scripts/voice/asr_bench.py run --backend onnx --full --out var/asr-bench/onnx-full.json
    .venv\\Scripts\\python scripts/voice/asr_bench.py compare var/asr-bench/torch.json var/asr-bench/onnx.json

- run：只加载 ASR 引擎（--full 则按 .env 建整套服务上下文：检索向量模型、TTS 热连接、ASR，与 serve 进程同一组对象），
  记「加载完（含预热）」和「连续推理 10 条后」两次内存，再把 15 条样本重复跑 --repeat 遍取每条耗时中位数。
- 样本固定 15 条：有答案题 a01、a06 … a46（每 5 题取 1，10 条）+ 文档外题 o01、o04、o07、o10、o13（每 3 题取 1，5 条）。
- 字错率口径与评测报告相同（avatar_agent.textnorm.cer：归一化后按字算 S+D+I / N）。
- 内存：Linux 读 /proc/self/status 的 VmRSS / VmHWM；Windows 取工作集 WorkingSetSize / PeakWorkingSetSize
  （Windows 上与 RSS 对应的量）和 PrivateUsage。
- 每次都真跑模型，不读任何缓存转写。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SAMPLE = [f"a{i:02d}" for i in range(1, 50, 5)] + ["o01", "o04", "o07", "o10", "o13"]
MEM_AFTER = 10


def memory_mb() -> dict[str, float]:
    if sys.platform.startswith("linux"):
        vals = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("VmRSS", "VmHWM", "RssAnon"):
                vals[key] = round(int(rest.split()[0]) / 1024, 1)
        return {"rss_mb": vals["VmRSS"], "peak_rss_mb": vals["VmHWM"], "anon_mb": vals.get("RssAnon")}
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            raise OSError("GetProcessMemoryInfo 失败")
        mb = 1024 * 1024
        return {"rss_mb": round(pmc.WorkingSetSize / mb, 1), "peak_rss_mb": round(pmc.PeakWorkingSetSize / mb, 1),
                "private_mb": round(pmc.PrivateUsage / mb, 1)}
    raise OSError(f"不支持的平台：{sys.platform}")


def read_frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


def cmd_run(args: argparse.Namespace) -> int:
    from avatar_agent.config import load_settings
    from avatar_agent.textnorm import cer

    mem_start = memory_mb()
    overrides = {"ASR_ENGINE": "sensevoice", "ASR_BACKEND": args.backend, "DB_ENGINE": "off"}
    if args.threads:
        overrides["ASR_THREADS"] = str(args.threads)
    s = load_settings(overrides=overrides)
    t0 = time.perf_counter()
    if args.full:
        from avatar_agent.context import build_context

        engine = build_context(s).asr
    elif args.backend == "onnx":
        from avatar_agent.voice.asr_sensevoice_onnx import get_engine

        engine = get_engine(s.asr_model_path, s.asr_threads)
    else:
        from avatar_agent.voice.asr_sensevoice import get_engine

        engine = get_engine(s.asr_model_path, s.asr_threads)
    ready_s = round(time.perf_counter() - t0, 2)
    mem_loaded = memory_mb()

    qs = {x["qid"]: x for x in json.loads((REPO / "data/eval/questions.json").read_text(encoding="utf-8"))["items"]}
    audio_dir = REPO / "data/eval/audio"
    frames = {q: read_frames(audio_dir / f"{q}.wav") for q in SAMPLE}
    rows, mem_after_n = [], None
    for i, q in enumerate(SAMPLE, start=1):
        r = engine.transcribe_pcm16(frames[q], "zh")
        c, e, n = cer(qs[q]["reference_text"], r["text"])
        rows.append({"qid": q, "kind": qs[q]["kind"], "reference_text": qs[q]["reference_text"], "text": r["text"],
                     "raw_text": r["raw_text"], "cer": round(c, 4), "edits": e, "ref_chars": n,
                     "audio_ms": round(len(frames[q]) / 32, 0), "elapsed_ms": [r["elapsed_ms"]]})
        if i == MEM_AFTER:
            mem_after_n = memory_mb()
    for _ in range(args.repeat - 1):
        for row in rows:
            r = engine.transcribe_pcm16(frames[row["qid"]], "zh")
            row["elapsed_ms"].append(r["elapsed_ms"])
            row.setdefault("text_repeats", []).append(r["text"])
    for row in rows:
        row["elapsed_ms_median"] = round(statistics.median(row["elapsed_ms"]), 1)
        row["stable"] = all(t == row["text"] for t in row.get("text_repeats", []))
    mem_end = memory_mb()

    versions = {}
    for mod in ("onnxruntime", "torch", "funasr", "numpy", "kaldi_native_fbank", "sentencepiece"):
        if mod in sys.modules:
            versions[mod] = getattr(sys.modules[mod], "__version__", "?")
    out = {
        "backend": args.backend, "full_context": args.full, "threads": engine.threads,
        "model_dir": str(engine.model_dir.relative_to(REPO)).replace("\\", "/") if engine.model_dir.is_relative_to(REPO)
        else engine.model_dir.name,
        "torch_imported": "torch" in sys.modules, "funasr_imported": "funasr" in sys.modules,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
        "python": platform.python_version(), "versions": versions,
        "engine_load_ms": engine.load_ms, "engine_warmup_ms": engine.warmup_ms, "ready_s": ready_s,
        "memory": {"start": mem_start, "after_load": mem_loaded, f"after_{MEM_AFTER}": mem_after_n, "end": mem_end},
        "repeat": args.repeat,
        "cer_mean": round(statistics.mean(r["cer"] for r in rows), 4),
        "cer_corpus": round(sum(r["edits"] for r in rows) / sum(r["ref_chars"] for r in rows), 4),
        "elapsed_ms_mean_of_medians": round(statistics.mean(r["elapsed_ms_median"] for r in rows), 1),
        "rtf": round(sum(r["elapsed_ms_median"] for r in rows) / sum(r["audio_ms"] for r in rows), 3),
        "items": rows,
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: out[k] for k in ("backend", "full_context", "threads", "torch_imported", "engine_load_ms",
                                   "ready_s", "memory", "cer_mean", "cer_corpus", "elapsed_ms_mean_of_medians", "rtf")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.base).read_text(encoding="utf-8"))
    b = json.loads(Path(args.other).read_text(encoding="utf-8"))
    rb = {r["qid"]: r for r in b["items"]}
    la, lb = a["backend"], b["backend"]
    print(f"| 题 | 参考转写 | {la} 转写 | {la} CER | {lb} 转写 | {lb} CER | 差异 |")
    print("|---|---|---|---|---|---|---|")
    same = 0
    for r in a["items"]:
        o = rb[r["qid"]]
        diff = "相同" if r["text"] == o["text"] else ("仅标点/写法（归一化后同分）" if r["cer"] == o["cer"] else "不同")
        same += r["text"] == o["text"]
        print(f"| {r['qid']} | {r['reference_text']} | {r['text']} | {r['cer']:.3f} | {o['text']} | {o['cer']:.3f} | {diff} |")
    print(f"\n逐字相同 {same}/{len(a['items'])}；CER 逐题均值 {la} {a['cer_mean']:.4f} vs {lb} {b['cer_mean']:.4f}；"
          f"语料级 {a['cer_corpus']:.4f} vs {b['cer_corpus']:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=("torch", "onnx"), required=True)
    r.add_argument("--threads", type=int, default=0, help="默认取 ASR_THREADS")
    r.add_argument("--repeat", type=int, default=5, help="15 条样本重复几遍（取每条耗时中位数）")
    r.add_argument("--full", action="store_true", help="按 .env 建整套服务上下文（检索、TTS、ASR）再测")
    r.add_argument("--out", default="")
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("other")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
