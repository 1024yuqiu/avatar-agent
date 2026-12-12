"""一条命令重跑评测，产出 results/eval-report.md、results/eval-summary.json、results/eval-items.json。

用法（仓库根目录，.env 已配好 ASR/LLM/TTS，见 README「语音链路」）：
    .venv\\Scripts\\python scripts/eval_run.py                 # 全量 65 题，音频 + 文本两路
    .venv\\Scripts\\python scripts/eval_run.py --limit 5       # 调试：只跑前 5 题（不覆盖正式结果，写到 results/tmp/）

评测走与演示台同一套进程内接口（注册表 invoke），每题新开会话；数据库问答不在本题集范围（DB_ENGINE 强制 off）。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="只跑前 N 题（结果写 results/tmp/）")
    ap.add_argument("--mode", choices=("both", "audio", "text"), default="both")
    ap.add_argument("--env-file", help="代替仓库根目录 .env")
    ap.add_argument("--out-dir", help="正式结果改写到这个目录（相对仓库根，如 results-deploy/onnx-http）；"
                                      "不许指向 results/，部署配置评测用，不覆盖现行成绩单")
    ap.add_argument("--rerender", action="store_true",
                    help="不重跑：读 results/eval-items.json 按当前汇总与报告代码重算并重写三份输出（同一轮数据）")
    args = ap.parse_args()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    logging.disable(logging.WARNING)

    from avatar_agent.config import load_settings
    from avatar_agent.context import build_context
    from avatar_agent.evaluation.report import headline, write_outputs
    from avatar_agent.evaluation.runner import run_eval
    from avatar_agent.interfaces import build_registry

    s = load_settings(dotenv_path=Path(args.env_file) if args.env_file else None, overrides={"DB_ENGINE": "off"})
    out_dir = REPO / "results" / ("tmp" if args.limit else "")
    if args.out_dir:
        if args.rerender:
            print("--rerender 只重写 results/ 下的现行成绩单，不与 --out-dir 同用", file=sys.stderr)
            return 2
        out_dir = (REPO / args.out_dir).resolve()
        for name in ("results", "data"):
            guarded = (REPO / name).resolve()
            if out_dir == guarded or guarded in out_dir.parents:
                print(f"--out-dir 不许落在 {name}/ 里：{out_dir}", file=sys.stderr)
                return 2
        if args.limit:
            out_dir = out_dir / "tmp"
    if args.rerender:
        import json

        from avatar_agent.evaluation.runner import summarize
        from avatar_agent.statemachine import load_state_machine_config

        items = json.loads((REPO / "results/eval-items.json").read_text(encoding="utf-8"))
        old = json.loads((REPO / "results/eval-summary.json").read_text(encoding="utf-8"))
        vad = load_state_machine_config(s.state_machine_config).vad
        summary = summarize(items["items"], s, tuple(old["modes"]), int(vad.get("end_silence_ms", 0)))
        for k in ("run_id", "started_at", "started_at_ny", "elapsed_s", "question_set", "question_file", "hardware",
                  "engines"):
            summary[k] = old[k]
        paths = write_outputs({"run_id": items["run_id"], "summary": summary, "items": items["items"]}, REPO / "results")
        for v in headline(summary).values():
            print(f"{v['label']}：{v['value']}")
        return 0
    missing = [k for k, v in (("ASR_ENGINE", s.asr_engine), ("LLM_PROVIDER", s.llm_provider),
                              ("TTS_PROVIDER", s.tts_provider)) if v == "stub"]
    if missing:
        print(f"评测要求真实引擎，以下仍是桩：{missing}（在 .env 里配好再跑）", file=sys.stderr)
        return 2
    print("加载引擎（ASR 模型、检索索引）…", flush=True)
    ctx = build_context(s)
    reg = build_registry()
    run = run_eval(ctx, reg, input_mode=args.mode, limit=args.limit, progress=lambda m: print(m, flush=True))
    if args.mode != "both":
        print("只跑单路时不出正式报告（语音损失需要两路）", file=sys.stderr)
        return 0
    if args.out_dir:
        rel = out_dir.relative_to(REPO).as_posix() if out_dir.is_relative_to(REPO) else str(out_dir)
        run["summary"]["rerun_cmd"] = (f"`scripts/eval_run.py --out-dir {rel}`（按本次部署配置的环境变量重跑，"
                                       "只覆盖这个目录，不动 results/ 现行成绩单）")
    paths = write_outputs(run, out_dir)
    for k, v in headline(run["summary"]).items():
        print(f"{v['label']}：{v['value']}")
    for k, p in paths.items():
        print(f"{k}: {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
