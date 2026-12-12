"""评测结果落盘：results/eval-report.md（给人看）、results/eval-summary.json（成绩单面板读）、
results/eval-items.json（逐题明细，可逐问回放）。

成绩单的数字字符串只在 headline() 里格式化一次，报告、面板、README 都引用这同一份字符串，
voice_check 会逐字核对三处一致。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

HEADLINE_KEYS = ("e2e_accuracy", "asr_cer", "voice_loss", "first_response", "cost_per_question", "fallback_accuracy")


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def headline(summary: dict[str, Any]) -> dict[str, dict[str, str]]:
    a, t, asr, lat, cost = (summary.get("audio", {}), summary.get("text", {}), summary.get("asr", {}),
                            summary.get("latency", {}), summary.get("cost", {}))
    fr = lat.get("first_response_answered", {})
    loss = summary.get("voice_loss")
    return {
        "e2e_accuracy": {"label": "端到端语音答对率",
                         "value": f"{_pct(a.get('accuracy'))}（{a.get('correct')}/{a.get('n')}）"},
        "asr_cer": {"label": "ASR 字错率（CER）",
                    "value": f"{_pct(asr.get('cer_mean'))}（逐题均值，{asr.get('n')} 条）"},
        "voice_loss": {"label": "语音损失（文本答对率 − 语音答对率）",
                       "value": (f"{'—' if loss is None else f'{loss * 100:.1f}'} 个百分点"
                                 f"（文本 {_pct(t.get('accuracy'))} vs 语音 {_pct(a.get('accuracy'))}）")},
        "first_response": {"label": "首响总延迟（提问结束→首句开播，作答题）",
                           "value": f"均值 {(fr.get('mean') or 0) / 1000:.2f} s · P95 {(fr.get('p95') or 0) / 1000:.2f} s"
                                    f"（{fr.get('n')} 题）"},
        "cost_per_question": {"label": "平均每问成本",
                              "value": f"¥{cost.get('per_question_yuan', 0):.5f}（LLM ¥{cost.get('llm_per_question_yuan', 0):.5f}"
                                       f" + TTS ¥{cost.get('tts_per_question_yuan', 0):.5f} + ASR 本地 ¥0；无 GPU 渲染；"
                                       f"不计缓存、全按高峰价的上限 ¥{cost.get('per_question_yuan_cold_peak', 0):.5f}）"},
        "fallback_accuracy": {"label": "兜底正确率（文档外题，语音链）",
                              "value": f"{_pct(a.get('fallback_accuracy'))}（{round((a.get('fallback_accuracy') or 0) * (a.get('n_out_of_scope') or 0))}/{a.get('n_out_of_scope')}）"},
    }


def _ms(x: Any) -> str:
    return "—" if x is None else f"{x:.0f}"


def render_markdown(run: dict[str, Any]) -> str:
    s = run["summary"]
    h = headline(s)
    hw, eng = s["hardware"], s["engines"]
    a, t, asr, lat, cost = s["audio"], s["text"], s["asr"], s["latency"], s["cost"]
    L: list[str] = []
    w = L.append
    w("# 评测报告（avatar-agent：屿杉科技 AI 数字人语音问答）")
    w("")
    w("> **数据均为虚构，仅做演示用途。** 文档集、题目与音频全部合成，挂在虚构公司「屿杉科技」名下。")
    w("")
    w(f"- 运行编号：`{s['run_id']}`；开始时间：{s['started_at_ny']}（纽约时间）/ {s['started_at']}（UTC）；总耗时 {s['elapsed_s']} s")
    w(f"- 题集：`{s['question_file']}`，有答案题 {a['n_answerable']} 道 + 文档外题 {a['n_out_of_scope']} 道；"
      f"音频输入与文本输入各跑一遍（共 {a['n'] + t['n']} 次问答）")
    rerun = s.get("rerun_cmd") or ("`.venv\\Scripts\\python scripts/eval_run.py`（一条命令重跑，覆盖本报告与 "
                                   "results/eval-summary.json、results/eval-items.json）")
    w(f"- 复跑：{rerun}")
    torch_note = (f"torch {hw.get('torch', '?')}，CUDA 可用={hw.get('torch_cuda_available')}"
                  f"{'（推理全程 CPU）' if hw.get('torch_cuda_available') is False else ''}"
                  if hw.get("torch") != "未导入" else "本进程未导入 torch（ONNX＋HTTP 部署配置，纯 CPU 推理）")
    w(f"- 运行硬件：{hw.get('cpu', '?')}（{hw.get('cores', '?')} 核 {hw.get('threads', '?')} 线程），内存 {hw.get('ram_gb', '?')} GB；"
      f"显卡：{hw.get('display_adapters', '?')}；{torch_note}；{hw.get('os', '')}")
    w(f"- 引擎：ASR {eng['asr']['engine']}（{eng['asr'].get('backend', 'torch')} 后端，device={eng['asr']['device']}，{eng['asr']['threads']} 线程，模型 `{eng['asr']['model_dir']}`，"
      f"加载 {eng['asr'].get('load_ms', '—')} ms、预热 {eng['asr'].get('warmup_ms', '—')} ms 不计入逐题耗时）；"
      f"检索 {eng['kb'].get('retriever', '—')}（BM25 字二元组 + {eng['kb'].get('embed_model', '—')} CPU 向量"
      f"{'，经 HTTP 向量服务' if eng['kb'].get('embed_backend') == 'http' else ''}，RRF 融合，"
      f"top_k={eng['kb']['top_k']}，拒答门槛 {eng['kb']['min_score']}，{eng['kb'].get('chunks', '—')} 块）；"
      f"LLM {eng['llm']['model']}（{eng['llm']['base_url']}，{eng['llm']['extra_body'] or '默认参数'}，temperature=0）；"
      f"TTS {eng['tts']['provider']}（{eng['tts']['voice']}）")
    w("")
    w("## 成绩单（README 与演示台成绩单面板引用同一组字符串）")
    w("")
    w("| 指标 | 数值 |")
    w("|---|---|")
    for k in HEADLINE_KEYS:
        w(f"| {h[k]['label']} | {h[k]['value']} |")
    w("")
    w("## 口径")
    w("")
    w("- **答对判定（端到端答对率、文本答对率）**：程序化要点判定，不用 LLM 裁判。有答案题须未拒答、且题集登记的每个要点都出现在答句里"
      "（一个要点可登记多种写法，命中任一即可；比对前两边都做全半角、大小写、中文数字转阿拉伯数字、去标点的归一化）；"
      "文档外题须以拒答（兜底）结束；链路出错算错。代码：`avatar_agent/evaluation/judge.py`。")
    w(f"- **端到端答对率** = 音频输入下判对题数 / 全部题数（{a['n']} 道，含文档外题；文档外题答对即正确兜底）。"
      f"其中有答案题 {_pct(a['answerable_accuracy'])}，文档外题 {_pct(a['fallback_accuracy'])}，有答案题被误兜底 {a['false_refusals']} 道。")
    w(f"- **ASR 字错率**：CER = (S + D + I) / N，S/D/I 为替换、删除、插入字数，N 为参考转写字数；参考转写 = 合成音频的朗读原文。"
      f"两边先做同一归一化（去标点空白、全半角、中文数字转阿拉伯数字）。逐题算 CER 后取均值 = {_pct(asr['cer_mean'])}；"
      f"语料级（总编辑数 {asr['edits']} / 总字数 {asr['ref_chars']}）= {_pct(asr['cer_corpus'])}；样本量 {asr['n']} 条，"
      f"其中 {asr['exact_after_norm']} 条归一化后完全一致。")
    w(f"- **语音损失** = 文本直问答对率 − 语音链答对率 = {_pct(t['accuracy'])} − {_pct(a['accuracy'])}。同一批题、同一配置、每题新开会话。"
      f"文本对而语音错：{', '.join(s['flips']['text_right_audio_wrong']) or '无'}；文本错而语音对：{', '.join(s['flips']['text_wrong_audio_right']) or '无'}。")
    w("- **首响总延迟**：t0 = 提问结束（音频送入 ASR 的时刻）；首响 = 影子状态机给出的「切说话（拒答时切兜底后起播）」生效时刻 − t0。"
      "前端起播受状态机门控，切说话与起播是同一时刻，所以这就是首句开播时刻。首句可播以首句 TTS 累计到达 3072 字节 MP3（约 0.5 s 音频）为准"
      "（前端用 MSE 流式播放，Chrome 攒到约 3 KB 才报 canplay，前端等 canplay 才投递首包起播；该阈值来自 scripts/voice_ui_probe.py 真浏览器实测）。"
      "拒答题的兜底话术在页面加载时预合成缓存，首响 = 拒答判定生效时刻；不在缓存里的话术（如示例库拒答原因）要等合成完再切兜底。"
      f"思考最小驻留未满时按驻留顺延，顺延也计入（本次 {lat['dwell_deferred']} 题出现顺延）。"
      f"文件输入没有 VAD 判停；麦克风实时说话时还要加 VAD 判停静音窗 {lat['vad_end_silence_ms']} ms（配置值 vad.end_silence_ms），未计入上面的数。"
      f"均值为算术平均，P95 用最近秩法（排序后第 ⌈0.95·n⌉ 个）。成绩单只取作答题（n = {lat['first_response_answered']['n']}，"
      f"首句是答案）；兜底题的兜底话术已预合成、起播更快，单列在分段延迟表里，不混进头条。")
    w(f"- **平均每问成本** = 音频输入 {cost['n']} 问的（LLM 成本 + TTS 成本 + ASR 成本）平均。LLM 按接口返回的 token 数 × 单价，"
      "缓存命中与未命中分开计价，并按调用时刻落在高峰还是非高峰时段取价（该时段实付口径）；另给全按高峰价的上限值。"
      "TTS 按合成字符数 × 单价；ASR 本地 CPU 推理、形象层播放本地视频文件，边际云成本记 0。")
    p = eng["llm"]["price_yuan_per_1k"]
    w(f"  - LLM 单价（元/千 token，高峰价）：输入未命中缓存 {p['input_cache_miss']}、命中缓存 {p['input_cache_hit']}、输出 {p['output']}；"
      f"非高峰系数 {eng['llm']['offpeak_factor']}，高峰时段 `{eng['llm']['peak_hours'] or '不分时段'}`。"
      + ("来源：DeepSeek 官方价格页 https://api-docs.deepseek.com/zh-cn/quick_start/pricing（2026-12-11 查阅：deepseek-flash "
         "输入未命中 2 元/百万、命中 0.04 元/百万、输出 8 元/百万，北京时间工作日 9–12、14–18 点为高峰，其余时段半价）。"
         if "deepseek" in eng["llm"]["base_url"] else "单价来源见 .env 注释。"))
    w(f"  - TTS 单价：{eng['tts']['price_yuan_per_1k_chars']} 元/千字符。"
      + ("所用的微软 Edge 在线朗读服务免费、无需账号，如实记 0；它不是对外承诺 SLA 的商用接口，换成商用云 TTS 时按其单价改 "
         "`TTS_PRICE_PER_1K_CHARS` 重跑即可。" if eng["tts"]["provider"] == "edge" else ""))
    w(f"  - 本次合计：LLM 调用 {cost['llm_calls']} 次（音频输入），平均输入 {cost['prompt_tokens_mean']} token（其中缓存命中 {cost['cache_hit_tokens_mean']}）、"
      f"输出 {cost['completion_tokens_mean']} token；平均 TTS {cost['tts_chars_mean']} 字符。每问 LLM ¥{cost['llm_per_question_yuan']:.6f}、TTS ¥{cost['tts_per_question_yuan']:.6f}、"
      f"ASR ¥0、GPU 渲染 ¥0；全按高峰价 ¥{cost['per_question_yuan_peak']:.6f}/问；输入全按未命中缓存且全按高峰价的上限 "
      f"¥{cost.get('per_question_yuan_cold_peak', 0):.6f}/问（DeepSeek 的前缀缓存会跨评测轮次保留，所以实付里命中很多；"
      f"系统提示词与检索片段对同一题是固定的，真实使用中重复问到同类问题也会命中）。音频输入 {cost['n']} 问合计 ¥{cost['total_yuan']:.6f}，"
      f"文本输入另计 ¥{s.get('cost_text_mode_total_yuan', 0):.6f}。")
    w("")
    w("## 分段延迟（音频输入，毫秒）")
    w("")
    w("| 段 | n | 均值 | P95 |")
    w("|---|---|---|---|")
    rows = [("ASR（SenseVoice CPU 推理）", "asr_ms"), ("检索（双路 + 融合）", "retrieval_ms"),
            ("LLM 首字（从 kb_answer 开始计）", "llm_first_token_ms"), ("首句切出（从 kb_answer 开始计）", "first_sentence_ms"),
            ("TTS 首包（单句请求内）", "tts_first_chunk_ms"), ("首句首个分片到达（从 t0 计）", "first_chunk_at_ms"),
            ("首句可起播：累计 ≥ 3 KB（从 t0 计）", "first_playable_at_ms"),
            ("首句音频全部到齐（从 t0 计）", "first_sentence_audio_ready_ms"),
            ("首响总延迟：全部题", "first_response"), ("首响总延迟：作答题", "first_response_answered"),
            ("首响总延迟：兜底题", "first_response_fallback"), ("整问总时长（到最后一句播完）", "total_ms_e2e")]
    for label, key in rows:
        x = lat[key]
        w(f"| {label} | {x['n']} | {_ms(x['mean'])} | {_ms(x['p95'])} |")
    w(f"\n音频平均时长 {asr['audio_ms_mean']:.0f} ms。")
    w("")
    w("## 状态时序核对（影子状态机，与前端读同一份配置）")
    w("")
    w(f"- 进说话只经 `思考 --tts_first_chunk-->`，生效时刻即起播时刻；驻留顺延 {lat['dwell_deferred']} 题；"
      f"句间出现无声间隙（下一句音频没到齐）{lat['audio_gap_items']} 题；无声超时/超长强制回落 {lat['forced_fallback_items']} 题。")
    w("- 音画对齐阈值 150 ms、兜底最小驻留 600 ms 沿用一期定版配置（web/config/avatar-state-machine.json）。"
      "无界面评测里切说话与起播由同一时刻驱动，真实浏览器里的对齐误差见 scripts/voice_ui_probe.py 的实测记录。")
    rnd = random.Random(s["run_id"])
    audio_rows = [r for r in run["items"] if r["input_mode"] == "audio"]
    sample = rnd.sample(audio_rows, min(5, len(audio_rows)))
    w(f"- 随机抽 {len(sample)} 题的状态时间线（随机种子 = 运行编号）：")
    for r in sample:
        tl = " → ".join(f"{x['to']}@{x['at_ms']}({x['event']})" for x in r["state_timeline"])
        w(f"  - {r['qid']}：{tl}")
    w("")
    w("## 逐题结果（音频输入；文本输入一栏为同题文本直问的判定）")
    w("")
    w("| 题 | 类型 | 参考转写 | ASR 转写 | CER | 语音链答句 / 兜底 | 语音判定 | 文本判定 | 首响 ms |")
    w("|---|---|---|---|---|---|---|---|---|")
    text_by = {r["qid"]: r for r in run["items"] if r["input_mode"] == "text"}
    for r in audio_rows:
        tr = text_by.get(r["qid"], {})
        ans = r["answer_text"] or f"（兜底：{r.get('refusal_reason')}）"
        w(f"| {r['qid']} | {'有答案' if r['kind'] == 'answerable' else '文档外'} | {r['reference_text']} | {r['asr_text']} | "
          f"{r['cer']:.3f} | {ans.replace('|', '｜')} | {'对' if r['judged_correct'] else '错：' + r['judge_notes']} | "
          f"{('对' if tr.get('judged_correct') else '错：' + tr.get('judge_notes', '')) if tr else '—'} | "
          f"{_ms(r['timings'].get('first_response_ms'))} |")
    w("")
    w("## 局限")
    w("")
    w("- 评测音频由 TTS 合成（3 个音色 × 3 档语速轮换），比真人现场录音干净，CER 与语音损失偏乐观；真人录音集是后续工作。")
    w("- 题集与文档集都是施工方自造，题目难度与文档措辞同源；要点判定只认登记的写法，可能把措辞不同的正确答案判错（人工抽检见施工报告）。")
    w("- LLM 与 TTS 走公网，延迟随网络波动；不同时段、不同网络下重跑，首响会有出入。")
    w("- 首响里「可起播」按首句累计 3 KB MP3 建模；真浏览器实测 Chrome 报 canplay 前缓冲的数据在 2.9–11.5 KB 之间，个别题要多等几百毫秒，"
      "所以这里的首响偏乐观。浏览器端实测首响用 scripts/voice_ui_probe.py 另测（结果写 var/ui-probe/ui-probe-result.json）。")
    return "\n".join(L) + "\n"


def write_outputs(run: dict[str, Any], results_dir: Path) -> dict[str, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    md = results_dir / "eval-report.md"
    md.write_text(render_markdown(run), encoding="utf-8")
    summary = dict(run["summary"])
    summary["headline"] = headline(run["summary"])
    summary["fictional_notice"] = "数据均为虚构，仅做演示用途"
    sj = results_dir / "eval-summary.json"
    sj.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    ij = results_dir / "eval-items.json"
    ij.write_text(json.dumps({"run_id": run["run_id"], "items": run["items"]}, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    return {"report": md, "summary": sj, "items": ij}
