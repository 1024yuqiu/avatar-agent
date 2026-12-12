# 数据目录（全部合成）

| 目录 | 放什么 | 现状 |
|---|---|---|
| `kb/` | 合成企业文档集 10 篇（Markdown，结构：适用对象 → 规则/步骤 → 例外情况 → 找谁处理） | 已入库 |
| `db/` | 屿杉科技示例库：`demo-data.json`（6 张演示表的虚构数据，`demo_salary` 故意不在白名单）与 `templates.json`（数据库问答模板） | 已入库 |
| `eval/` | 评测题集 `questions.json`：有答案题 50 道（每题标答案要点与应命中文档）+ 文档外题 15 道；`audio/` 下每题一条 TTS 合成的 16 kHz 单声道 WAV（音色、语速登记在 `audio/manifest.json`，生成脚本 `scripts/eval/make_eval_audio.py`） | 已入库 |
| `demo/` | 演示剧情用的预置问题（与评测题不重合） | 后续单 |

- `asr_transcribe` 的 `audio_path` 只许指向 `data/eval/` 下的文件。
- 不许混入任何真实公司文档、真实员工提问或雇主信息。
