"""演示台只读接口：状态清单（GET /api/demo/states）。

只读：状态名与中文标签取自状态机配置，片段与降级图取自素材清单，
再按磁盘实际文件标注 available，前端据此决定播视频、用降级图还是用内嵌占位图，
不会去请求不存在的文件。不触碰状态机运行时，也不属于 7 个内部接口。
"""

from __future__ import annotations

import json
from typing import Any

from .context import ServiceContext

DISCLAIMER = "数据均为虚构，仅做演示用途"


def _asset_url(repo_rel: str) -> str:
    # manifest 里的路径形如 assets/avatar/...；对外统一挂在 /assets/ 下
    prefix = "assets/"
    return "/assets/" + (repo_rel[len(prefix):] if repo_rel.startswith(prefix) else repo_rel)


def build_demo_states(ctx: ServiceContext) -> dict[str, Any]:
    s = ctx.settings
    cfg = ctx.avatar.cfg
    manifest = json.loads(s.asset_manifest.read_text(encoding="utf-8"))
    repo_root = s.assets_dir.resolve().parent
    clips = {c["clip_id"]: c for c in manifest["clips"]}

    def exists(repo_rel: str) -> bool:
        target = (repo_root / repo_rel).resolve()
        return target.is_relative_to(s.assets_dir.resolve()) and target.is_file()

    states = []
    for name, sdef in cfg.states.items():
        entry = manifest["states"].get(name, {"degrade_image": None, "clips": []})
        degrade = entry["degrade_image"]
        states.append({
            "state": name,
            "label": sdef.label,
            "mic": sdef.mic,
            "clips": [
                {
                    "clip_id": cid,
                    "url": _asset_url(clips[cid]["file"]),
                    "status": clips[cid]["status"],
                    "available": exists(clips[cid]["file"]),
                }
                for cid in entry["clips"] if cid in clips
            ],
            "degrade_image": None if degrade is None else {
                "url": _asset_url(degrade),
                "available": exists(degrade),
            },
        })
    return {
        "disclaimer": DISCLAIMER,
        "initial_state": cfg.initial_state,
        "crossfade_ms": cfg.presentation.get("crossfade_ms"),
        "degrade": cfg.presentation.get("degrade"),
        "states": states,
    }


def build_demo_voice(ctx: ServiceContext) -> dict[str, Any]:
    """语音链配置（GET /api/demo/voice）：引擎档位、VAD 参数、音画对齐阈值、兜底话术、预置语音问题。"""
    s = ctx.settings
    cfg = ctx.avatar.cfg
    presets = []
    qpath = s.data_dir / "eval" / "questions.json"
    if qpath.is_file():
        qs = json.loads(qpath.read_text(encoding="utf-8"))
        for it in qs["items"]:
            wav = s.repo_root / qs["audio_dir"] / f"{it['qid']}.wav"
            if wav.is_file():
                presets.append({"qid": it["qid"], "kind": it["kind"], "text": it["reference_text"],
                                "audio_path": f"{qs['audio_dir']}/{it['qid']}.wav"})
    from .knowledge.answerer import FALLBACK_SAY

    return {
        "disclaimer": DISCLAIMER,
        "engines": {"asr": s.asr_engine, "asr_backend": s.asr_backend, "asr_device": s.asr_device,
                    "llm": s.llm_provider, "llm_model": s.llm_model,
                    "tts": s.tts_provider, "tts_voice": s.tts_voice,
                    "retriever": ctx.answerer.retriever.mode if getattr(ctx, "answerer", None) else "stub",
                    "embed_backend": s.kb_embed_backend,
                    "db": s.db_engine},
        "vad": cfg.vad,
        "alignment": cfg.alignment,
        "fallback_say": {k: list(v) for k, v in FALLBACK_SAY.items()},
        "presets": presets,
    }


def build_scoreboard(ctx: ServiceContext) -> dict[str, Any]:
    """成绩单面板（GET /api/demo/scoreboard）：只读 results/eval-summary.json，与评测报告同一份数据。"""
    path = ctx.settings.repo_root / "results" / "eval-summary.json"
    if not path.is_file():
        return {"available": False, "disclaimer": DISCLAIMER}
    s = json.loads(path.read_text(encoding="utf-8"))
    hw = s.get("hardware", {})
    torch_note = (f"CUDA 可用={hw.get('torch_cuda_available')}" if hw.get("torch") != "未导入"
                  else "本进程未导入 torch（ONNX＋HTTP 部署配置，纯 CPU 推理）")
    return {
        "available": True,
        "disclaimer": DISCLAIMER,
        "run_id": s.get("run_id"),
        "started_at_ny": s.get("started_at_ny"),
        "headline": s.get("headline"),
        "scale": f"有答案题 {s['audio']['n_answerable']} 道 + 文档外题 {s['audio']['n_out_of_scope']} 道，合成音频与文本各跑一遍",
        "hardware": f"{hw.get('cpu', '?')}，显卡 {hw.get('display_adapters', '?')}，{torch_note}",
        "report": "results/eval-report.md",
    }
