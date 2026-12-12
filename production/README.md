# 素材生产（离线，不在运行时架构内）

在 Google Colab 上借免费 GPU 一次性生成五状态视频，成片回传到 `assets/avatar/states/<状态>/`。
运行时只播放成片，不做任何口型推理。

## 目录

| 目录 | 放什么 | 现状 |
|---|---|---|
| `notebooks/` | Colab 笔记本（SadTalker 流水线，支持断点续跑、单段失败不连累整批） | 后续单 |
| `source-images/` | 形象源图：主图 + 聆听/思考/兜底三张表情变体 | 后续单 |
| `driving-audio/` | 驱动音频：说话段朗读句、近静音段、兜底致歉句 | 后续单 |
| `work/` | 中间帧等临时产物（已在 .gitignore 中排除） | — |

## 素材清单

清单只有一份：`assets/avatar/manifest.json`（格式见同目录 `manifest.schema.json`，字段说明见 `docs/architecture.md` 第 7 章）。
放在素材库而不是本目录，是因为运行时播放器要读它取片段列表；本目录的笔记本每生成一段就回填该清单对应条目。
回填后跑 `python -m avatar_agent check-config`：状态标为 generated / accepted 的条目，实测时长、生成耗时、工具版本、循环方式缺一项都会报错。

## 红线

- 形象只许 AI 自生成或明确授权素材，不许用真人照片、明星脸或未授权肖像。
- 驱动音频用 TTS 合成或开发方本人录制，不许用他人声音。
- 笔记本里不许出现真实数据与真实凭据。
- 工具许可证逐项登记：SadTalker 以其仓库 LICENSE 为准；Wav2Lip 权重为非商用许可，未经项目维护方确认不进施工路线。
