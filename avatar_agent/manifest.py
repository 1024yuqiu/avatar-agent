"""素材清单加载与校验。

结构层用 assets/avatar/manifest.schema.json（minischema 校验）；
本模块补 schema 表达不了的约束：交叉引用、按状态目录归档、
已生成/已验收条目必须回填实测值、与状态机配置的五状态与播放策略一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .minischema import validate as schema_validate
from .statemachine import STATES, StateMachineConfig


class ManifestError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("素材清单校验失败：\n  - " + "\n  - ".join(problems))
        self.problems = problems


def check_manifest(
    manifest: Any,
    schema: dict[str, Any],
    repo_root: Path,
    sm_cfg: StateMachineConfig | None = None,
) -> list[str]:
    problems = schema_validate(manifest, schema)
    if problems:
        return problems

    spec = manifest["render_spec"]
    if spec["clip_seconds_min"] > spec["clip_seconds_max"]:
        problems.append("render_spec.clip_seconds_min 不能大于 clip_seconds_max")

    images = {img["image_id"]: img for img in manifest["source_images"]}
    if len(images) != len(manifest["source_images"]):
        problems.append("source_images.image_id 有重复")
    for img in manifest["source_images"]:
        where = f"source_images[{img['image_id']}]"
        if img["origin"] == "derived" and img["derived_from"] not in images:
            problems.append(f"{where}: 派生图的 derived_from 必须指向已登记的源图")
        if img["status"] == "ready":
            if not (repo_root / img["file"]).is_file():
                problems.append(f"{where}: 标为 ready 但文件不存在：{img['file']}")
            if not img["license_note"]:
                problems.append(f"{where}: 标为 ready 必须写来源与授权说明 license_note")

    clips = {c["clip_id"]: c for c in manifest["clips"]}
    if len(clips) != len(manifest["clips"]):
        problems.append("clips.clip_id 有重复")
    listed: dict[str, str] = {}
    for state, entry in manifest["states"].items():
        if not entry["degrade_image"].startswith(f"assets/avatar/states/{state}/"):
            problems.append(f"states.{state}.degrade_image 必须放在本状态目录下")
        produced = [cid for cid in entry["clips"]
                    if cid in clips and clips[cid]["status"] in ("generated", "accepted")]
        if produced and not (repo_root / entry["degrade_image"]).is_file():
            problems.append(f"states.{state}: 已有生成的片段 {produced}，降级静态图 {entry['degrade_image']} 必须存在（不许黑屏）")
        for cid in entry["clips"]:
            c = clips.get(cid)
            if c is None:
                problems.append(f"states.{state}.clips 引用了不存在的 {cid}")
            elif c["state"] != state:
                problems.append(f"states.{state}.clips 中的 {cid} 实际属于 {c['state']}")
            if cid in listed:
                problems.append(f"{cid} 被多个状态重复列出")
            listed[cid] = state

    for c in manifest["clips"]:
        cid, where = c["clip_id"], f"clips[{c['clip_id']}]"
        if not cid.startswith(c["state"] + "-"):
            problems.append(f"{where}: clip_id 前缀须与 state 一致")
        if not c["file"].startswith(f"assets/avatar/states/{c['state']}/"):
            problems.append(f"{where}: 文件须放在 assets/avatar/states/{c['state']}/ 下")
        if cid not in listed:
            problems.append(f"{where}: 未在 states.{c['state']}.clips 中列出，播放器不会用到")
        if c["source_image"] not in images:
            problems.append(f"{where}: source_image={c['source_image']!r} 未在 source_images 登记")
        elif c["status"] in ("generated", "accepted") and images[c["source_image"]]["status"] != "ready":
            problems.append(f"{where}: 已生成的片段必须引用 ready 的源图（有文件、有授权说明），"
                            f"{c['source_image']} 仍是 {images[c['source_image']]['status']}")
        loop = c["loop"]
        if loop["method"] == "crossfade" and loop["crossfade_ms"] is None:
            problems.append(f"{where}: 循环方式为 crossfade 时必须登记 crossfade_ms")

        if c["status"] in ("generated", "accepted"):
            missing = [k for k, v in (
                ("duration_s", c["duration_s"]), ("width", c["width"]), ("height", c["height"]), ("fps", c["fps"]),
                ("generator.version", c["generator"]["version"]),
                ("generation.elapsed_s", c["generation"]["elapsed_s"]),
                ("generation.gpu", c["generation"]["gpu"]),
                ("generation.generated_at", c["generation"]["generated_at"]),
                ("generation.notebook", c["generation"]["notebook"]),
                ("driving_audio.producer", c["driving_audio"]["producer"]),
                ("loop.method", loop["method"]),
            ) if v is None]
            if missing:
                problems.append(f"{where}: 状态为 {c['status']}，以下实测/登记项必须回填：{missing}")
            if c["generation"]["attempts"] < 1:
                problems.append(f"{where}: 状态为 {c['status']}，generation.attempts 至少为 1")
            if c["duration_s"] is not None and not (
                spec["clip_seconds_min"] <= c["duration_s"] <= spec["clip_seconds_max"]
            ):
                problems.append(f"{where}: 时长 {c['duration_s']}s 超出 render_spec 范围")
            for key in ("width", "height", "fps"):
                if c[key] is not None and c[key] != spec[key]:
                    problems.append(f"{where}: {key}={c[key]} 与 render_spec.{key}={spec[key]} 不一致（成片须统一规格）")
            if not (repo_root / c["file"]).is_file():
                problems.append(f"{where}: 状态为 {c['status']} 但视频文件不存在：{c['file']}")
        if c["status"] == "accepted" and c["review"]["consistency"] != "pass":
            problems.append(f"{where}: 验收通过（accepted）要求 review.consistency=pass")
        if c["status"] == "rejected" and c["review"]["consistency"] != "fail":
            problems.append(f"{where}: 打回重做（rejected）要求 review.consistency=fail")

    if sm_cfg is not None:
        if set(manifest["states"]) != set(sm_cfg.states):
            problems.append("素材清单的状态集合与状态机配置不一致")
        for name, st in sm_cfg.states.items():
            n = len(manifest["states"].get(name, {}).get("clips", []))
            if st.clip_policy == "random_no_repeat" and n < 2:
                problems.append(f"状态 {name} 播放策略为 random_no_repeat，至少需要 2 段素材（现 {n} 段）")
    elif set(manifest["states"]) != set(STATES):
        problems.append("素材清单的状态集合必须是五状态")
    return problems


def load_manifest(manifest_path: Path, schema_path: Path, repo_root: Path,
                  sm_cfg: StateMachineConfig | None = None) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    problems = check_manifest(manifest, schema, repo_root, sm_cfg)
    if problems:
        raise ManifestError(problems)
    return manifest


def manifest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    for c in manifest["clips"]:
        by_status[c["status"]] = by_status.get(c["status"], 0) + 1
    return {
        "clips": len(manifest["clips"]),
        "per_state": {s: len(e["clips"]) for s, e in manifest["states"].items()},
        "by_status": by_status,
    }
