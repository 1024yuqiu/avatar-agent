"""eval_run：评测模式，按题集逐题走完整链路并汇总（第五期实现，判定口径见任务书第 6 章）。"""

from __future__ import annotations

import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from ..contracts import ErrorCode, ServiceError
from .registry import Field, InterfaceSpec

_SET_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# 逐题结果的字段约定（第五期按此落盘）
ITEM_FIELDS = (
    "qid", "kind(answerable|out_of_scope)", "input_mode(audio|text)", "reference_text", "asr_text", "cer",
    "answer_text", "sources", "refused", "judged_correct", "judge_notes",
    "timings(vad/asr/retrieval/llm_first_token/tts_first_chunk/first_response/total)",
    "usage(prompt_tokens/completion_tokens/tts_chars)", "cost", "state_timeline",
)


def _handler(ctx: Any, p: dict[str, Any]) -> dict[str, Any]:
    set_id = p["question_set"]
    if not _SET_ID.match(set_id):
        raise ServiceError(ErrorCode.INVALID_INPUT, "question_set 只能是小写字母、数字、- 和 _",
                           {"field": "question_set"})
    s = ctx.settings
    qfile = s.data_dir / "eval" / ("questions.json" if set_id == "default" else f"{set_id}.json")
    real = s.asr_engine != "stub" and s.llm_provider != "stub" and s.tts_provider != "stub"
    if real:
        if not qfile.is_file():
            raise ServiceError(ErrorCode.QUESTION_SET_NOT_FOUND, f"题集不存在：{set_id}", {"question_set": set_id})
        from ..evaluation.report import write_outputs
        from ..evaluation.runner import run_eval
        from . import build_registry

        t0 = time.perf_counter()
        run = run_eval(ctx, build_registry(), question_set=set_id, input_mode=p["input_mode"], limit=p.get("limit"),
                       progress=lambda _m: None)
        report_path = None
        if p["input_mode"] == "both":
            # 限题数的调试运行写 results/tmp/，不覆盖正式成绩单
            out_dir = s.repo_root / "results" / ("tmp" if p.get("limit") else "")
            report_path = str(write_outputs(run, out_dir)["report"].relative_to(s.repo_root)).replace("\\", "/")
        return {"run_id": run["run_id"], "started_at": run["summary"]["started_at"], "question_set": set_id,
                "input_mode": p["input_mode"], "limit": p.get("limit"), "items": run["items"],
                "summary": run["summary"], "report_path": report_path,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1), "is_stub": False}
    t0 = time.perf_counter()
    return {
        "run_id": "eval-" + uuid.uuid4().hex[:8],
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question_set": set_id,
        "input_mode": p["input_mode"],
        "limit": p.get("limit"),
        "items": [],
        "summary": {
            "total": 0,
            "answerable": 0,
            "out_of_scope": 0,
            "e2e_accuracy": None,
            "text_accuracy": None,
            "voice_loss": None,
            "asr_cer_mean": None,
            "fallback_accuracy": None,
            "first_response_ms_mean": None,
            "first_response_ms_p95": None,
            "cost_per_question": None,
            "hardware": None,
        },
        "report_path": None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        "is_stub": True,
    }


SPEC = InterfaceSpec(
    name="eval_run",
    summary="评测模式：题集（预录音频）逐题走 ASR→检索→生成→TTS 全链，产出逐题结果与汇总",
    mode="unary",
    inputs=(
        Field("question_set", "string", description="题集 id（data/eval/ 下的题集）", default="default"),
        Field("input_mode", "string", description="audio=音频入；text=文本直入；both=两路都跑（算语音损失）",
              enum=("audio", "text", "both"), default="audio"),
        Field("limit", "integer", description="只跑前 N 题（调试用）", minimum=1, maximum=1000),
    ),
    outputs=(
        Field("run_id", "string", required=True, description="评测运行 id"),
        Field("started_at", "string", required=True, description="开始时间（UTC ISO 8601）"),
        Field("question_set", "string", required=True, description="题集 id"),
        Field("input_mode", "string", required=True, description="输入方式"),
        Field("limit", "integer", required=True, nullable=True, description="限制题数"),
        Field("items", "array", required=True, description="逐题结果；元素字段：" + "、".join(ITEM_FIELDS)),
        Field("summary", "object", required=True,
              description="汇总：答对率、文本答对率、语音损失、CER、兜底正确率、首响均值/P95、每问成本、运行硬件"),
        Field("report_path", "string", required=True, nullable=True, description="results/eval-report-日期.md"),
        Field("elapsed_ms", "number", required=True, description="评测总耗时"),
        Field("is_stub", "boolean", required=True, description="是否桩结果"),
    ),
    errors=(ErrorCode.INVALID_INPUT, ErrorCode.QUESTION_SET_NOT_FOUND, ErrorCode.INTERNAL),
    handler=_handler,
    example_input={"question_set": "default", "input_mode": "both", "limit": 5},
    implementation=("ASR/LLM/TTS 都是真实引擎时：真实评测运行器（avatar_agent/evaluation/runner.py，与 scripts/eval_run.py 同一实现），"
                    "input_mode=both 时落盘 results/eval-report.md；任一引擎是桩时返回空结果与完整汇总结构"),
    notes=("评测每题新开隔离会话，不串上文；汇总数字是成绩单面板与 README 的唯一来源。经 HTTP 调用会清掉演示台当前会话，"
           "并按服务当前配置跑（数据库问答若开着也会参与路由）；正式成绩单用 scripts/eval_run.py（强制 DB_ENGINE=off）。"),
)
