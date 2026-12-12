"""成本记账诊断：一条命令判定 kb_answer 的 token / 成本为什么是 0（voice_check「应记 token 与成本」那一项）。

用法（仓库根目录，与 voice_check 同一份 .env / 环境变量）：
    .venv/bin/python scripts/llm_usage_probe.py
    .venv/bin/python scripts/llm_usage_probe.py --question "会议室单次最长能订多久？"

依次输出：
1. 成本相关配置的取值与来源（环境变量 / .env / 代码默认），凭据只报有没有；
2. 走一遍文档问答（与 voice_check 同一接口 kb_answer，真调 LLM 一次，约 ¥0.0003），
   报流里是否收到 usage 块、token 数、思考模式增量字数、按配置折算的成本；
3. 判定：usage 没收到 / 单价没配 / 思考模式没关 / 正常。
退出码：0=token 与成本都记上了，1=有问题（见判定行）。不需要 ASR、TTS，也不连数据库。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
logging.disable(logging.WARNING)

KEYS = ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_BODY",
        "LLM_PRICE_INPUT_PER_1K_TOKENS", "LLM_PRICE_CACHE_HIT_PER_1K_TOKENS", "LLM_PRICE_OUTPUT_PER_1K_TOKENS",
        "LLM_PRICE_OFFPEAK_FACTOR", "LLM_PRICE_PEAK_HOURS", "KB_EMBED_BACKEND")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default="会议室单次最长能订多久？")
    ap.add_argument("--env-file", help="代替仓库根目录 .env")
    args = ap.parse_args()

    from avatar_agent.config import ConfigError, load_settings, parse_dotenv, secret_option_names
    from avatar_agent.interfaces import build_registry
    from avatar_agent.knowledge.answerer import build_answerer
    from avatar_agent.sessions import SessionStore

    dotenv_path = Path(args.env_file) if args.env_file else REPO / ".env"
    dotenv = parse_dotenv(dotenv_path.read_text(encoding="utf-8")) if dotenv_path.is_file() else {}
    try:
        s = load_settings(dotenv_path=dotenv_path, overrides={"DB_ENGINE": "off"})
    except ConfigError as exc:
        print("配置不合法，先改配置：")
        for p in exc.problems:
            print("  - " + p)
        return 1
    values = {o: getattr(s, o.lower(), None) for o in KEYS}
    print(f"1. 配置取值（.env：{dotenv_path if dotenv_path.is_file() else '没有'}）")
    for key in KEYS:
        src = "环境变量" if key in os.environ else (".env" if key in dotenv else "代码默认")
        value = values[key]
        shown = ("已设置" if value else "未设置") if key in secret_option_names() else repr(value)
        print(f"   {key} = {shown}（来自{src}）")
    if s.llm_provider == "stub" or not s.llm_credentials_present:
        print("判定：LLM 是桩或没配凭据，文档问答不调 LLM，token 与成本恒为 0")
        return 1

    print(f"2. 走一遍文档问答：{args.question}")
    answerer = build_answerer(s)
    captured = []
    stream = answerer.client.stream

    def spy(messages, usage, **kw):  # 只为拿到本次调用的 LlmUsage（含思考模式增量字数）
        captured.append(usage)
        return stream(messages, usage, **kw)

    answerer.client.stream = spy
    ctx = SimpleNamespace(settings=s, sessions=SessionStore(), answerer=answerer, db=None)
    reg = build_registry()
    evs = list(reg.invoke("kb_answer", {"question": args.question}, ctx))
    last = evs[-1]
    text = "".join(e["text"] for e in evs if e["type"] == "sentence")
    usage = last.get("usage") or {}
    cost = last.get("cost") or {}
    print(f"   检索 {answerer.retriever.mode}（KB_EMBED_BACKEND={s.kb_embed_backend}）；终止事件 {last['type']}"
          + (f"（{last.get('reason')}）" if last["type"] == "refusal" else "") + f"；答句「{text}」")
    print(f"   流里收到 usage 块：{usage.get('usage_reported')}；prompt_tokens={usage.get('prompt_tokens')} "
          f"completion_tokens={usage.get('completion_tokens')} 缓存命中={usage.get('prompt_cache_hit_tokens')}")
    reasoning = getattr(captured[-1], "reasoning_chars", 0) if captured else 0
    print(f"   思考模式增量 {reasoning} 字（LLM_EXTRA_BODY={s.llm_extra_body or '空'}）")
    print(f"   成本：yuan={cost.get('yuan')} yuan_peak={cost.get('yuan_peak')} 高峰={cost.get('peak')}")

    problems = []
    if last["type"] == "error":
        problems.append(f"链路出错：{last.get('error')}")
    elif usage.get("usage_reported") is False or (usage.get("usage_reported") is None and not usage.get("prompt_tokens")):
        problems.append("流式应答里没有 usage 块（接口或中间网关没照 stream_options.include_usage 回 usage），"
                        "token 记 0、成本跟着记 0；查 LLM_BASE_URL 是否直连官方接口")
    if usage.get("prompt_tokens") and not cost.get("yuan"):
        zero = [k for k in ("LLM_PRICE_INPUT_PER_1K_TOKENS", "LLM_PRICE_OUTPUT_PER_1K_TOKENS")
                if not values[k]]
        problems.append("token 记上了但成本为 0：单价没配（" + "、".join(zero or ["单价"]) + " 为 0）"
                        if zero else "token 记上了但成本为 0：检查 LLM_PRICE_OFFPEAK_FACTOR")
    if reasoning:
        problems.append("思考模式没关（LLM_EXTRA_BODY 没生效），首字会慢，但不影响记账")
    for p in problems:
        print("判定：" + p)
    if not problems:
        print("判定：正常，token 与成本都记上了")
    return 1 if any(not p.startswith("思考模式") for p in problems) else 0


if __name__ == "__main__":
    sys.exit(main())
