# 架构设计

> 适用范围：avatar-agent「AI 数字人语音问答」。本文件由骨架与状态机阶段第 1 单建立，覆盖技术选型、分层、内部接口形态、**状态机时序设计（第 6 章，本单核心）**、素材清单格式与配置约定。开工依据仍是任务书 C；本文与任务书冲突时以任务书为准，并先改本文。

## 1. 一句话架构

浏览器单页（演示台 + 前端状态机 + 状态视频播放器）调用本机 Python 服务（语音链路：ASR → 检索问答 → TTS），形象层只播放 Colab 上预先生成好的五状态视频。运行时不做任何口型推理，机器无独显即可跑。

```
┌──────────────────────── 浏览器（演示台，Web 单页） ────────────────────────┐
│ 数字人画面（状态视频播放器） │ 字幕条 │ 出处栏 │ 成绩单 │ 演示控制台          │
│            ▲ 切换                                                         │
│   前端状态机（读 web/config/avatar-state-machine.json）                    │
│            ▲ 链路事件：VAD / 后端流事件 / 播放器 / 控制台 / 定时器           │
└────────────┼──────────────────────────────────────────────────────────────┘
             │ HTTP：JSON（一次性）/ NDJSON（流式）
┌────────────▼──────────── 语音链路服务（Python，本机） ─────────────────────┐
│ asr_transcribe（SenseVoice CPU） kb_search / kb_answer（双路检索 + LLM 流式） │
│ tts_synthesize（云端流式 TTS 适配层） avatar_set_state（影子状态机）          │
│ session_reset  eval_run（评测）  会话存储  分段日志                          │
└───────────────────────────────────────────────────────────────────────────┘
素材库（静态文件）：assets/avatar/  五状态视频 + 降级静态图 + manifest.json
素材生产（离线）：production/  Colab 笔记本 → 成片回传素材库（不在运行时架构内）
```

## 2. 技术选型与理由

| 层 | 选型 | 理由 | 放弃的备选 |
|---|---|---|---|
| 后端 | Python ≥ 3.11，**只用标准库**（`http.server.ThreadingHTTPServer`、`json`、`wave`、`dataclasses`） | 骨架零安装即可启动；语音链路接入阶段的 SenseVoice（FunASR）本身就是 Python 生态，同语言接入最省事；单机单用户演示用不上异步框架 | FastAPI + uvicorn：多 2 个以上依赖，换来的 ASGI 与 WebSocket 在骨架与状态机阶段用不上；Flask：对流式没有额外帮助 |
| 前端 | 原生 HTML + CSS + ES 模块，无构建链 | 只有一个页面；`<video>` + CSS 透明度做淡入淡出、Web Audio 播放分片音频都是浏览器原生能力；少一条 npm 构建链就少一类环境问题 | React/Vite：引入构建与依赖树，对单页无收益 |
| 传输 | HTTP/1.1；一次性接口回 JSON 信封，流式接口回 **NDJSON 分块流** | `fetch` + `ReadableStream` 能直接逐行读 POST 的响应；轻量打断就是 `AbortController.abort()` 断开连接，服务端据此停止生成 | SSE：`EventSource` 只支持 GET，带不了请求体；WebSocket：双工打断（可选项）才需要，届时再引入 |
| 配置格式 | JSON | 浏览器与 Python 都原生能读，前后端共读同一份状态机配置 | YAML：要装 PyYAML，浏览器还得再带解析库 |
| 素材清单校验 | JSON Schema 文件 + 仓库内极简校验器（`avatar_agent/minischema.py`） | 运行时零依赖；Colab 笔记本那边可以直接用 `jsonschema` 库校验同一份 schema | 引入 `jsonschema` 作为运行依赖 |

**零 GPU 的落实手段**：ASR 配置项 `ASR_DEVICE` 只接受 `cpu`（写错直接启动失败）；TTS 必做实现走云端接口；形象层只播放预生成视频文件；GPU 实时口型只留挂载点（任务书第 1 章），不进运行时依赖。

**依赖演进规则**：每加一个依赖在本章登记理由。若以后做双工打断需要 WebSocket，再评估是否换 ASGI 框架。

**语音链依赖（可选组 `voice`，见 pyproject.toml）**：默认桩模式仍零第三方依赖；`.env` 选真实引擎时才需要。

| 依赖 | 用途 | 理由 |
|---|---|---|
| funasr + torch（CPU）+ torchaudio | SenseVoice-Small 本地识别 | 任务书指定 SenseVoice（FunASR 工具链）；Windows 版 torch 默认就是 CPU 构建，不装 CUDA |
| modelscope | 下载官方模型 | SenseVoice 官方仓库在 ModelScope（iic/SenseVoiceSmall），FunASR 依赖它 |
| transformers | bge-small-zh-v1.5 句向量（检索向量路） | 95 MB 的中文小模型，CPU 编码 110 块约 1 s，单问查询 15 ms 左右 |
| edge-tts + aiohttp | 云端流式 TTS 的协议工具与 WebSocket | 免费、无需账号的流式中文 TTS；连接池自己写（见第 12 章） |
| numpy / soundfile / scipy | 音频数组、评测音频 MP3→WAV 转换 | funasr 已带入，评测音频生成脚本复用 |

## 3. 分层与目录

```
avatar-agent/
├── avatar_agent/                 语音链路服务（后端）
│   ├── __main__.py               命令行：serve / list-interfaces / check-config
│   ├── config.py                 配置加载（环境变量 > .env > 默认值）
│   ├── contracts.py              返回信封、错误码目录、ServiceError
│   ├── server.py                 HTTP 服务：接口路由 + 演示台与素材静态文件
│   ├── context.py                运行期上下文（配置、会话、影子状态机）
│   ├── sessions.py               进程内会话存储
│   ├── audio.py                  WAV 读写小工具（线上音频格式约定）
│   ├── manifest.py               素材清单语义校验
│   ├── minischema.py             极简 JSON Schema 校验器
│   ├── interfaces/               7 个内部接口：契约 + 桩体
│   │   ├── registry.py           InterfaceSpec / Field / 入参校验 / 注册表
│   │   ├── asr.py  kb.py  tts.py  avatar.py  session.py  evaluation.py
│   └── statemachine/             状态机：配置校验（config）、参考实现（engine）、用例回放（cases）
├── web/                          演示台（Web 单页）+ 前端状态机
│   ├── index.html  css/  js/app.js  js/state-machine.js
│   └── config/
│       ├── avatar-state-machine.json         状态机转移配置（前后端共读）
│       └── avatar-state-machine.cases.json   时序场景用例（前后端共同的行为基准）
├── assets/avatar/                素材库（静态文件，以 /assets/ 对外）
│   ├── manifest.json             素材清单（唯一一份）
│   ├── manifest.schema.json      清单格式
│   └── states/{idle,listening,thinking,speaking,fallback}/   成片 + degrade.png
├── production/                   素材生产（离线）：notebooks/ source-images/ driving-audio/
├── data/                         合成文档集 kb/、评测题集 eval/、演示问题 demo/（后续单）
├── docs/                         architecture.md、pitfalls.md（踩坑记录）
├── scripts/smoke_check.py        冒烟自检
└── .env.example                  配置示例（只有假值）
```

## 4. 一问的生命周期与事件来源

下表是语音链路接入、播放器实现两个阶段实现时的事件接线约定，状态机只认这些事件名（定义在 `web/config/avatar-state-machine.json` 的 `events`）。

| 时刻 | 谁发现 | 状态机事件 | 来源 `source` |
|---|---|---|---|
| 浏览器 VAD 连续检测到语音 ≥ `vad.speech_start_min_ms` | 前端 VAD | `user_speech_start` | vad |
| 语音后静音 ≥ `vad.end_silence_ms` | 前端 VAD | `vad_end`；有效语音短于 `vad.min_speech_ms` 时改发 `speech_discarded` | vad |
| `asr_transcribe` 返回非空文本 | 前端编排 | `asr_done`（只更新字幕） | backend |
| `asr_transcribe` 返回空文本 | 前端编排 | `asr_empty` | backend |
| `kb_answer` 流以 `refusal` 事件结束 | 前端编排 | `refusal` | backend |
| 任一接口报错（含流中 `error` 事件） | 前端编排 | `pipeline_error` | backend |
| 首句 TTS 首包到达且状态机准许起播 | 播放器 | `tts_first_chunk` | player |
| 停止出声 / 一句音频真正开始出声（含首句） | 播放器 | `audio_idle` / `audio_resume` | player |
| 答案流结束且队列播空 | 播放器 | `playback_end` | player |
| 点击或按键打断 | 控制台 | `interrupt` | console |
| 一键重置 / 手动切状态 | 控制台 | `session_reset` / `force_state` | console |
| 状态内定时器到点 | 状态机自身 | `listening_timeout` 等 | timer |

**线上音频格式**：WAV 容器、PCM 16 位、单声道、16 kHz（SenseVoice 的输入口径）。浏览器端录音后在前端编码成该格式再上传，后端不做转码。

**编排位置（建议，语音链路接入阶段定）**：前端编排，即浏览器依次调 `asr_transcribe` → `kb_answer`（流）→ 逐句 `tts_synthesize`（流）。理由：状态机与播放器都在前端，事件就地产生；打断就是断开 fetch。`eval_run` 在后端用同一组接口做无界面编排，并用影子状态机记录状态时间线。两条编排路径要防止行为分叉，语音链路接入阶段定稿时在这里补约束。

## 5. 内部接口

### 5.1 形态

- **不做 MCP 服务化**（那是kb-ticket-agent 的卖点）。接口就是进程内函数，经注册表统一校验入参后调用；HTTP 只是同一注册表的一层薄壳。
- 契约写在代码里（`avatar_agent/interfaces/*.py` 的 `InterfaceSpec`），这是唯一来源：`python -m avatar_agent list-interfaces [--json]` 打印契约，`GET /api/interfaces` 返回同一份 JSON。
- HTTP 路由：`POST /api/<接口名>`，请求体是 JSON 对象，`Content-Type` 必须是 `application/json`（跨源网页发这种请求要先预检，本服务不开 CORS，预检必败，别的网页就没法借浏览器调本机接口）；`GET /api/interfaces[/<名>]` 查契约；`GET /healthz` 查健康状态。默认只监听 `127.0.0.1`，同源访问，不开 CORS。

### 5.2 统一返回形态

```jsonc
// 一次性（unary）成功
{"ok": true, "interface": "kb_search", "data": { ... }}
// 出错（unary 与流开始前的错误都用它；HTTP 状态码随错误码）
{"ok": false, "interface": "kb_search",
 "error": {"code": "INVALID_INPUT", "message": "...", "retryable": false, "details": {"field": "query"}}}
// 流式（stream）：Content-Type: application/x-ndjson，逐行一个事件，最后一行是终止事件
{"type": "meta", ...}
{"type": "sentence", "index": 0, "text": "..."}
{"type": "done", ...}        // 或 {"type":"refusal",...} / {"type":"error","error":{...}}
```

错误码目录在 `avatar_agent/contracts.py` 的 `ERROR_CATALOG`（码 → HTTP 状态、是否可重试、含义）。流式接口的前置校验必须在流开始前做完，这样调用方能拿到正常的出错信封；流中途的错误只能用 `error` 终止事件表达。

### 5.3 七个接口

| 接口 | 形态 | 入参 | 出参 | 主要错误码 | 骨架与状态机阶段实现 |
|---|---|---|---|---|---|
| `asr_transcribe` | unary | `audio_b64` 或 `audio_path`（二选一；`audio_path` 只许 `data/eval/` 下）、`format`=wav（只收 PCM16 单声道 16 kHz）、`language` | `text`、`elapsed_ms`、`audio_ms`、`sample_rate`、`engine`、`device`、`is_stub`（真实引擎另有 `raw_text`、`level_dbfs`、`silence_gated`） | INVALID_INPUT、AUDIO_FORMAT_UNSUPPORTED、AUDIO_EMPTY、AUDIO_TOO_LONG、AUDIO_PATH_FORBIDDEN、AUDIO_NOT_FOUND、ENGINE_NOT_IMPLEMENTED、INTERNAL | `ASR_ENGINE=sensevoice`：SenseVoice-Small 本地 CPU（第 12 章）；`stub`：校验 WAV 后返回占位文本 |
| `kb_search` | unary | `query`、`top_k` | `hits[]`（`doc_name`、`doc_title`、`chunk_id`、`snippet`、`score`、`retriever`）、`elapsed_ms` | INVALID_INPUT、INDEX_NOT_READY | 文档问答开启时真检索（BM25 + 向量，RRF）；否则 1 条占位片段 |
| `kb_answer` | stream | `question`、`session_id`（可省） | `meta` → `sources` → `sentence`×N → `done`（含 usage、cost、timings）；或 `refusal`（`reason`、`fallback_kind`、`say`）；或 `error` | INVALID_INPUT、SESSION_NOT_FOUND、CREDENTIALS_MISSING、INDEX_NOT_READY、UPSTREAM_* | `LLM_PROVIDER=openai_compatible`：真实现（第 12 章）；`stub`：两句占位答案 |
| `tts_synthesize` | stream | `text`（单句 ≤ 300 字）、`voice`、`sentence_index` | `audio`×N（`seq`、`format`=wav/mp3、`sample_rate`、`duration_ms`、`audio_b64`）→ `done`（`first_chunk_ms`、`char_count`、`audio_ms`） | INVALID_INPUT、CREDENTIALS_MISSING、ENGINE_NOT_IMPLEMENTED、UPSTREAM_* | `TTS_PROVIDER=edge`：云端流式 MP3（第 12 章）；`stub`：一片 200 ms 静音 WAV |
| `avatar_set_state` | unary | `target_state`、`reason_event` | `outcome`（applied / deferred / handled / ignored / rejected）、`previous_state`、`current_state`、`effective_at_ms`、`transition_id`、`rule`、`effects`、`snapshot` 等 | UNKNOWN_STATE、UNKNOWN_EVENT | **真实逻辑**：按转移表与驻留校验 |
| `session_reset` | unary | 无 | `previous_session_id`、`session_id`、`cleared_turns`、`avatar_state`、`documents_reset` | INTERNAL | 真实逻辑：清会话、状态机回待机 |
| `eval_run` | unary | `question_set`、`input_mode`（audio / text / both）、`limit` | `run_id`、`items[]`、`summary`（答对率、语音损失、CER、兜底正确率、首响均值/P95、每问成本、运行硬件）、`report_path` | INVALID_INPUT、QUESTION_SET_NOT_FOUND | 三个引擎都真实时跑真实评测（与 `scripts/eval_run.py` 同一实现）；否则空结果 |

与任务书接口表的细化之处（名称与含义不变，只把形态定具体）：

- `kb_answer` 的「会话上下文」由 `session_id` 指向的服务端会话提供，前端不回传历史。这样能防止前端篡改上下文或串话，`session_reset` 也只需清一处。
- `asr_transcribe` 的「音频流/音频文件」落成 base64 字节或仓库内文件路径：现阶段是一问一段整段识别，不做流式识别。
- `eval_run` 的「题集（音频文件集）」用题集 id 指向 `data/eval/` 下的题集，题集文件里登记每题的音频路径。
- 「首包到达」与「起播」分开：`tts_synthesize` 只负责交付首包，何时出声由状态机决定（见 6.5）。

## 6. 状态机时序设计（骨架与状态机阶段第 1 单核心）

机器可读的配置：`web/config/avatar-state-machine.json`；行为基准用例：`web/config/avatar-state-machine.cases.json`；参考实现：`avatar_agent/statemachine/engine.py`；校验器：`avatar_agent/statemachine/config.py`。本单只定设计与配置，不写播放器（播放器实现阶段）。

### 6.1 五状态

| 状态 | 键 | 画面 | 进入条件 | 麦克风 | 最小驻留 |
|---|---|---|---|---|---|
| 待机 | `idle` | 呼吸、眨眼循环 | 开场；播报结束；噪声误触发；重置 | 开 | 300 ms |
| 聆听 | `listening` | 侧头专注 | 用户开口；打断 | 开 | 500 ms |
| 思考 | `thinking` | 目光上移 | 判停（或说话超长强制判停） | 闭 | 600 ms |
| 说话 | `speaking` | 3 段说话视频随机轮换，相邻两问不重复 | TTS 首包起播（唯一入口） | 闭 | 300 ms |
| 兜底 | `fallback` | 致歉微表情 | 拒答、没听清、链路出错、思考超时 | 闭 | 600 ms |

### 6.2 转移表

`from="*"` 表示任何状态。表里没有的（状态, 事件）组合一律**忽略**并记日志，不报错，例如待机时收到 `tts_first_chunk`、思考时用户又开口。「清理」列是切换生效时前端要执行的动作，见 6.7。

| 编号 | 起点 | 事件 | 终点 | 依据 | 清理 |
|---|---|---|---|---|---|
| T01 | idle | user_speech_start | listening | H1 用户开口→聆听 | — |
| T02 | listening | vad_end | thinking | H2 判停→思考 | — |
| T03 | listening | listening_timeout | thinking | 说话超长（30 s）强制判停 | — |
| T04 | listening | speech_discarded | idle | 噪声误触发 | — |
| T05 | listening | listening_no_speech | idle | 打断后 8 s 无人开口 | — |
| T06 | thinking | tts_first_chunk | speaking | H3 TTS 首包到达→说话 | — |
| T07 | thinking | refusal | fallback | H5 拒答→兜底（`out_of_scope`） | — |
| T08 | thinking | asr_empty | fallback | 没听清（`not_heard`） | — |
| T09 | thinking | pipeline_error | fallback | 链路出错（`system_error`） | 中止 |
| T10 | thinking | thinking_timeout | fallback | 思考超时 15 s（`system_error`） | 中止 |
| T11 | thinking | interrupt | listening | H6 打断：取消在途请求 | 中止 |
| T12 | speaking | playback_end | idle | H4 播报结束→待机 | — |
| T13 | speaking | playback_stalled | idle | 无声超时强制回落 | 停播、中止、截断 |
| T14 | speaking | playback_overrun | idle | 播报超长强制回落 | 停播、中止、截断 |
| T15 | speaking | pipeline_error | idle | 播到一半 TTS 出错：停播，字幕注明 | 停播、中止、截断 |
| T16 | speaking | interrupt | listening | H6 打断→立即停播回聆听 | 停播、中止、截断 |
| T17 | fallback | playback_end | idle | H5 兜底话术播完→待机 | — |
| T18 | fallback | playback_stalled | idle | 兜底无声超时强制回落 | 停播、中止 |
| T19 | fallback | playback_overrun | idle | 兜底超长强制回落 | 停播、中止 |
| T20 | fallback | pipeline_error | idle | 兜底音频出错 | 停播、中止 |
| T21 | fallback | interrupt | listening | H6 打断→立即停播回聆听 | 停播、中止 |
| T22 | * | session_reset | idle | 一键重置 | 停播、中止 |
| — | * | force_state | 任意 | 控制台强制切换（不进转移表，由引擎统一处理，只供调试与素材检查） | 停播、中止 |

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> listening: user_speech_start
    listening --> thinking: vad_end / listening_timeout
    listening --> idle: speech_discarded / listening_no_speech
    thinking --> speaking: tts_first_chunk
    thinking --> fallback: refusal / asr_empty / pipeline_error / thinking_timeout
    thinking --> listening: interrupt
    speaking --> idle: playback_end / playback_stalled / playback_overrun / pipeline_error
    speaking --> listening: interrupt
    fallback --> idle: playback_end / playback_stalled / playback_overrun / pipeline_error
    fallback --> listening: interrupt
```

### 6.3 时序硬规则怎么落地

任务书第 4 章的硬规则写在校验器代码里（`HARD_RULES` 与 `_check_semantics`），不写在配置里，防止改配置时顺手把规则也改掉。

| 任务书要求 | 配置落点 | 校验器检查 | 用例 |
|---|---|---|---|
| 用户开口→聆听；判停→思考；首包→说话；播完→待机 | T01、T02、T06、T12 | H1–H4 四条边必须存在 | 常规一问 |
| 拒答→兜底，播兜底话术期间保持兜底，播完回待机 | T07、T17；兜底驻留 600 ms | H5a/H5b；兜底只能从思考进；兜底的常规出口只有待机 | 拒答→兜底 |
| 打断→立即停播并回聆听 | T11、T16、T21；`interrupt.bypass_dwell=true`；带停播、中止清理 | H6a–c；interrupt 必须绕过驻留；所有打断边只能去聆听、只能从思考/说话/兜底出发；重置边只能去待机 | 说话中打断；思考中打断 |
| TTS 首包未到不切说话 | 只有 T06 进说话；`alignment.audio_start_gated_by_state=true` | 进说话的边只能是「思考 --tts_first_chunk-->」（不许从待机、聆听跳过思考）；门控必须开 | 越序事件被忽略 |
| 音频播完超时未回落强制回落 | 说话、兜底各有无声超时（2 s）与总长封顶两道定时器；强制回落带停播、中止（说话另加截断标注） | 两个状态都必须有「进入即起算 + audio_idle 重新起算、audio_resume 撤防、到点回待机、≤ 5 s」的无声超时；非正常收尾的切换必须带够清理动作 | TTS 断流；首句起播后一直没出声；思考超时后兜底不出声 |
| 状态最小驻留防抖动 | 每状态 `min_dwell_ms` | 驻留 ≥ 淡入淡出时长、≤ 5000 ms；定时器时长 > 驻留 | 首包太快；聆听驻留；兜底驻留 |
| 思考覆盖检索+生成的等待段 | 判停即进思考（ASR 也在思考里）；思考只靠首包或兜底类事件离开 | 思考只能从聆听进；思考的常规出口只能是说话或兜底；聆听的常规出口只能是思考或待机 | 常规一问；思考超时 |
| 顺序钉死 待机→聆听→思考→说话→待机/兜底 | 转移表 | 常规事件只能从待机进聆听；可达性：五状态从待机都可达、都能不靠重置回到待机；同一（状态, 事件）不得有两条转移 | — |
| 任何状态都不能无限停留 | 聆听、思考、说话、兜底各有一道封顶定时器 | 封顶定时器 `start_on` 只能是 `["@entry"]`、`cancel_on` 为空（不可撤防、不可重布防），时长有上限：聆听 60 s、思考 30 s、说话 300 s、兜底 60 s；任何定时器 ≤ 300 s | 说太久；思考超时 |

「常规事件」指不绕过驻留的事件；打断、重置、强制切换三个控制台事件是例外通道，可以从任意状态切出。

### 6.4 最小驻留与防抖

防抖分两层：

1. **VAD 层**（前端，参数在 `vad`）：连续语音 ≥ 200 ms 才算开口；静音 ≥ 700 ms 才判停；有效语音 < 400 ms 判为噪声，发 `speech_discarded`，不送 ASR。
2. **状态层**（参数在各状态 `min_dwell_ms`）：进入一个状态后，至少停留驻留时长才允许常规事件把它切走。

驻留语义（参考实现与前端实现必须一致）：

- **顺延，不丢弃**：驻留未满时到来的合法常规事件不会丢，而是挂起为「待生效转移」，在 `进入时刻 + 驻留` 那一刻生效。`avatar_set_state` 返回 `outcome=deferred` 和 `effective_at_ms`。
- **单槽、后到覆盖**：只有一个挂起槽。驻留期内又来一个合法常规事件，后者覆盖前者，返回里的 `superseded` 记下被覆盖的事件。
- **例外通道立即生效**：`interrupt`、`session_reset`、`force_state` 无视驻留立即切换，并清掉挂起槽。
- **驻留只管画面**：录音、ASR 请求、TTS 请求都不因驻留而推迟。驻留期间唯一被推迟的是「起播」（见 6.5），而且只发生在链路快于驻留的少数情况。
- **同一毫秒的处理顺序**：先结算到期的挂起转移；外部事件先于恰好同刻到点的定时器（例如 `playback_end` 正好在无声超时那一刻到达，记为正常播完 T12，不记为强制回落）；多个定时器同刻到点按配置里的声明顺序。用例「同一毫秒：播报结束恰好撞上无声超时」钉住这条。

数值与理由（设计初值，播放器实现阶段接上真实播放器后按实测调，改动须过 `check-config`）：

| 参数 | 值 | 理由 |
|---|---|---|
| `presentation.crossfade_ms` | 200 | 状态切换淡入淡出时长；校验器要求每个状态的驻留都不短于它，避免淡到一半又被切走 |
| idle 驻留 | 300 | 刚播完马上开口时，待机画面至少完整淡入一次，不闪 |
| listening 驻留 | 500 | 正常判停最早在进入聆听约 900 ms 后才到（有效语音至少 400 ms，其中 200 ms 已在进入前，再加静音 700 ms），不会被顶；只防异常抖动 |
| thinking 驻留 | 600 | 「思考脸是拿来演等待的」：即使命中缓存，思考脸也要让观众看清；ASR + 检索 + 生成 + 首包实际远超 600 ms，正常不会推迟起播 |
| speaking 驻留 | 300 | 极短回答（< 300 ms 音频）播完后嘴最多再动 300 ms，可接受；取淡入淡出时长再留 100 ms 余量 |
| fallback 驻留 | 600 | 兜底话术极短时致歉表情也要停留到观众能看清。不取更长：兜底片段由致歉语音驱动、画面里嘴在动，驻留越长，话术播完后对着静音动嘴越久 |
| `vad.speech_start_min_ms` / `end_silence_ms` / `min_speech_ms` | 200 / 700 / 400 | 常见 VAD 判停取值；语音链路接入阶段用真实麦克风标定 |

**已裁定：兜底状态最小驻留 `fallback.min_dwell_ms = 600`**（理由：兜底话音短，驻留过长会出现话音已落而嘴还在动）。

### 6.5 音画对齐：起播受状态机门控

「先动嘴后出声」与「先出声后动嘴」都要避免，做法是**状态机掌握起播时钟**（`alignment.audio_start_gated_by_state=true`）：

1. 播放器拿到首句的首包后，不直接播放，而是向状态机投递 `tts_first_chunk`。
2. 状态机返回 `applied`（立即生效）或 `deferred`（带 `effective_at_ms`）。
3. 播放器在生效时刻同时做两件事：开始播放音频、开始淡入说话视频。

所以「切说话」和「出声」是同一时刻。兜底同理：拒答判定后立即切兜底，兜底话术音频在切换生效时刻起播。兜底话术的几个变体在页面加载时预先合成并缓存，起播几乎没有等待。`alignment.max_av_offset_ms=150` 是任务书第 8 章「状态切换时间戳与 TTS 首包/结束时间戳对齐误差在配置阈值内」的阈值：后续阶段抽查日志时，切说话时刻与音频实际起播时刻之差超过它就算不合格。**已裁定：`alignment.max_av_offset_ms = 150`（初值已裁定，素材出来后按实测观感可再调）。**

### 6.6 超时与强制回落：定时器

定时器挂在状态上，声明方式：

```json
{"name": "speaking_silence", "after_ms": 2000, "start_on": ["audio_idle"], "cancel_on": ["audio_resume"], "emit": "playback_stalled"}
```

- `start_on`：`@entry` 表示进入状态即布防；`@entry:<事件>` 表示只有经该事件进入时才布防；普通事件名表示在本状态内收到该事件时（重新）布防。
- `cancel_on`：本状态内收到这些事件就撤防。
- 离开状态时全部撤防；到点时发出 `emit` 事件，按转移表处理。
- 校验器要求：`after_ms` 大于本状态驻留（定时器到点不会被驻留顺延）；`emit` 必须是 `source=timer` 的事件且本状态有对应转移；`start_on`/`cancel_on` 里的普通事件必须列在本状态的 `handles`（状态内事件，不换状态）里。

| 状态 | 定时器 | 时长 | 起算 / 撤防 | 到点 |
|---|---|---|---|---|
| listening | listening_max | 30 s | 进入即起算（经打断进入时，等待开口的时间也计入） | 强制判停→思考 |
| listening | listening_no_speech | 8 s | 只在经打断进入时起算；用户开口撤防 | 回待机 |
| thinking | thinking_max | 15 s | 进入即起算 | 兜底（system_error） |
| speaking | speaking_silence | 2 s | 进入即起算 + 队列播空（audio_idle）重新起算；真正出声（audio_resume）撤防 | 强制回落待机 |
| speaking | speaking_max | 120 s | 进入即起算，不可撤 | 强制回落待机 |
| fallback | fallback_silence | 2 s | 进入即起算 + audio_idle 起算；audio_resume 撤防 | 强制回落待机 |
| fallback | fallback_max | 20 s | 进入即起算，不可撤 | 强制回落待机 |

「播完超时强制回落」靠无声超时实现。播放器约定：每句音频（含首句）真正开始出声时发 `audio_resume`，每次停止出声都发 `audio_idle`。说话、兜底进入时就起算无声超时，所以首句获准起播后迟迟没真正出声（如浏览器 AudioContext 被挂起、解码失败）也会在 2 s 后回落；之后每次播空重新起算，2 s 内既没有新音频也没有 `playback_end`（TTS 断流，或者 `playback_end` 事件丢了），状态机自己回待机，不会对着静音一直动嘴。

### 6.7 麦克风门控与打断（轻量版）

- 待机、聆听开麦；思考、说话、兜底闭麦（`mic=gated`）。闭麦期间 VAD 的开口事件被状态机忽略，避免数字人自己的声音被录进去误触发；任务书必做的是轻量打断（点击或按键），双工打断是可选项。
- 打断（`interrupt`）时前端做三件事：停播并清空待播音频队列；`abort()` 在途的 `kb_answer` / `tts_synthesize` 请求；向状态机投递 `interrupt`，状态机立即回聆听并布防 `listening_no_speech`。
- 服务端收到连接断开即关闭生成器，停止生成，被打断的这一问不写入会话（语音链路接入阶段实现）。
- 不只打断要清理。每条转移带 `effects` 清理动作，切换生效时（顺延的转移在 `effective_at_ms`）由前端执行：`stop_playback`（停播并清空待播队列）、`abort_requests`（中止在途请求）、`mark_truncated`（字幕标注「回答已中断」、日志记为截断）。说话、兜底除正常播完外的所有出口都必须带停播与中止，说话的这类出口（重置除外）还要带截断标注；思考除首包、拒答、没听清外的出口必须带中止。这样强制回落之后迟到的音频不会在待机里播出来（有声无嘴），回答被截断也有字幕提示。校验器逐条检查。

### 6.8 配置结构

| 字段 | 含义 |
|---|---|
| `schema` / `version` | 固定为 `avatar-state-machine`；配置版本号（用例文件的 `config_version` 与之对应） |
| `initial_state` | 必须是 `idle` |
| `states.<键>` | `label`、`min_dwell_ms`、`mic`（open/gated）、`clip_policy`（single_loop / random_no_repeat，说话必须是后者）、`handles`（状态内事件）、`timers` |
| `events.<名>` | `source`（vad / backend / player / timer / console）、`label`、`bypass_dwell`（只有打断、重置、强制切换可为 true）、`requires_target` 与 `effects`（只有 force_state） |
| `transitions[]` | `id`、`from`（状态键或 `*`）、`event`、`to`、`rule`（依据说明）、`fallback_kind`（进兜底的边必填）、`effects`（清理动作） |
| `effects` | 清理动作说明：stop_playback / abort_requests / mark_truncated（名称固定） |
| `fallback_kinds` | 兜底话术类别：out_of_scope / not_heard / system_error（话术变体轮换在日志与兜底完善阶段） |
| `vad` | VAD 层防抖参数 |
| `alignment` | 起播门控开关、对齐误差阈值 |
| `presentation` | 淡入淡出时长、预加载策略、降级方式（静态图 + 呼吸缩放：`scale_max`、`period_ms`） |

### 6.9 参考实现与行为基准

- `avatar_agent/statemachine/engine.py` 是纯逻辑实现，时钟由调用方注入，可以确定性回放。后端 `avatar_set_state` 用它做影子状态机（服务端单调时钟）。
- `web/config/avatar-state-machine.cases.json` 有 19 条时序用例，覆盖全部硬规则、驻留顺延与覆盖、例外通道、各定时器、越序忽略、同毫秒排序与清理动作。用例文件的 `config_version` 必须等于配置的 `version`，否则回放直接失败。**播放器实现阶段的 JS 状态机必须跑通同一份用例**，两边行为以用例为准对齐。改配置数值时同步改用例里的时间点。
- `python -m avatar_agent check-config` 校验配置并回放全部用例；冒烟自检还会对配置做 18 种篡改（其中 9 种来自独立审查找出的反例），确认校验器每种都能拦住。

### 6.10 考虑过但没采用的做法

| 做法 | 没采用的原因 |
|---|---|
| 句间 TTS 断流时从说话退回思考 | 破坏任务书「顺序钉死」；一句话中间换回思考脸会闪。改为短停顿保持说话、2 s 无声强制回落 |
| 驻留未满时丢弃事件 | 会丢掉首包、播完这类一次性事件，状态卡死；改为顺延 |
| 首包「到达」就切说话 | 到达不等于出声，网络抖动时会先动嘴；改为起播门控 |
| 硬规则写进配置 | 配置可改，规则不能跟着改；硬规则留在校验器代码里 |
| 兜底等兜底话术首包到了再切 | 任务书写的是「拒答判定→兜底」；话术预合成缓存后起播几乎无等待，且兜底有 2 s 无声超时回落 |
| 聆听封顶在用户每次开口时重新起算 | 可重布防的封顶就不再封顶（VAD 一直不判停就会永远聆听）；改为进入即起算、不可重布防，代价是打断后等待开口的时间也计入 30 s |

## 7. 素材库与素材清单

### 7.1 目录

`assets/avatar/states/<状态>/`：每个状态一个目录，放该状态的成片（`<状态>-NN.mp4`）和降级静态图 `degrade.png`。现在是空目录加 README（降级图占位说明）。形象源图与驱动音频属于生产资料，放 `production/`。

### 7.2 清单格式

清单只有一份：`assets/avatar/manifest.json`。放在素材库是因为运行时播放器要读它取片段列表，生产侧笔记本回填同一份文件。格式定义在 `assets/avatar/manifest.schema.json`，路径一律相对仓库根、用正斜杠。

| 部分 | 字段 |
|---|---|
| `avatar` | `avatar_id`、`display_name`、`origin`（ai_generated / licensed）、`real_person_photo_used`（恒为 false）、`license_note` |
| `render_spec` | 成片统一规格：`width`、`height`、`fps`、`container`=mp4、`video_codec`、`clip_seconds_min`/`max`（4–8 s） |
| `source_images[]` | `image_id`、`role`、`file`、`origin`（含 derived 派生变体）、`derived_from`、`generator`（工具、版本、提示词文件）、`license_note`、`status` |
| `states.<状态>` | `degrade_image`、`clips`（片段 id 列表，播放器按状态机 `clip_policy` 取用） |
| `clips[]` | `clip_id`、`state`、`file`、`variant`、`status`；实测：`duration_s`、`width`、`height`、`fps`；`source_image`；`driving_audio`（`file`、`kind`：speech / near_silence / apology、`script`、`producer`、`duration_s`）；`generator`（`tool`、`version`、`commit`、`model_tier`：256 / 512、`enhancer`：none / gfpgan、`params`）；`generation`（`elapsed_s` 生成耗时实测、`gpu`、`generated_at`、`notebook`、`attempts`）；`loop`（`method`：natural_loop_point / crossfade、`crossfade_ms`、`loop_in_s`、`loop_out_s`）；`review`（`consistency`：pending / pass / fail、`reviewed_at`、`frames_checked`、`notes`） |

条目状态流转：`planned`（待生成）→ `generated`（已生成待验收）→ `accepted`（抽帧一致性通过）或 `rejected`（漂移，重做后回到 generated）。`avatar_agent/manifest.py` 补充 schema 表达不了的约束：

- 标为 generated / accepted 的条目，实测时长、宽高帧率、工具版本、生成耗时、GPU、生成时间、笔记本、驱动音频来源、循环方式都必须回填，且视频文件必须存在；宽高帧率必须等于 `render_spec`。
- accepted 要求 `review.consistency=pass`，rejected 要求 `fail`。
- 片段必须放在本状态目录、被本状态 `clips` 列出、引用已登记的源图；已生成的片段引用的源图必须是 ready（有文件、有授权说明）；状态一旦有已生成的片段，降级静态图必须存在。
- 与状态机配置交叉核对：五状态一致；`random_no_repeat` 的状态至少 2 段。

模板现有 7 段（待机 1、聆听 1、思考 1、说话 3、兜底 1），全部 planned，实测字段为 null。

### 7.3 规格统一的处理

任务书要求「统一分辨率与帧率」，同时要求「说话段 512 模型 + GFPGAN，其余状态 256 即可」，两者有张力：SadTalker 256 档出片就是 256 分辨率。处理办法：`render_spec`（512×512、25 fps）定义的是**成片**规格，`model_tier` 记录的是生成档位，两者分开登记。256 档片段在循环处理那一步统一缩放到成片规格，校验器只核对成片宽高帧率。

已裁定：状态视频分辨率 512×512、25fps（以 manifest 为准；演示展示位尺寸下 512 足够，不做 720）。

### 7.4 降级

单段视频加载失败时，播放器改显示该状态的 `degrade.png`，叠加呼吸缩放动画（`presentation.degrade`：放大到 1.02 倍、周期 4000 ms），不黑屏。降级图取自同状态视频首帧，保证同人、同背景、同机位。

## 8. 配置约定

- 加载模块：`avatar_agent/config.py`。优先级：进程环境变量 > 仓库根 `.env` > 代码默认值；命令行 `--no-dotenv` 可以不读 `.env`。
- `.env.example` 与配置项一一对应，只有假示例值：地址用 `.example.invalid`，凭据（`LLM_API_KEY`、`TTS_API_KEY`）留空。冒烟自检会核对这三点。`.env` 已列入 `.gitignore`。
- 凭据不进 `repr`、不进日志；`Settings.public_dict()` 只显示「已设置 / 未设置」。
- 非法值启动即失败并一次列出全部问题。`ASR_DEVICE` 只许 `cpu`（零 GPU 卡口）；引擎、提供方只许枚举值；端口、top_k 等有上下限。
- 引擎选了未接入的实现（如 `TTS_PROVIDER=cloud`）时，调用返回 `CREDENTIALS_MISSING`（未配凭据）或 `ENGINE_NOT_IMPLEMENTED`，不会静默退回桩。

## 9. 运行与自检

```powershell
python -m avatar_agent serve                 # 启动，浏览器打开 http://127.0.0.1:8765/
python -m avatar_agent list-interfaces       # 列出 7 个接口契约（--json 输出完整 JSON）
python -m avatar_agent check-config          # 校验配置、状态机（含用例）、素材清单
python scripts/smoke_check.py                # 冒烟自检（起子进程服务，逐项核对，退出码 0 为通过）
```

冒烟自检内容：模块可导入；配置默认值、`.env.example` 一致性、非法值被拒；注册表恰好 7 个接口；状态机配置校验、19 条用例、18 种篡改被拦；素材清单模板校验与 7 种违规被拦；服务子进程启动，HTTP 列出 7 个接口，逐个按示例入参调用并核对返回字段，10 种错误形态（含负 Content-Length、非 JSON Content-Type、非 16 kHz 单声道音频），经 HTTP 的状态机与会话往返，静态文件与目录穿越防护。

## 10. 留给后续单的事项

| 事项 | 归属 |
|---|---|
| 分段日志落盘格式（每问一条：各段耗时、token、TTS 字符、状态时间线）与前端上报方式；评测已逐题落 results/eval-items.json，演示台每问打点在 `window.__voiceLog` | 日志与兜底完善 |
| 静态文件服务支持 HTTP Range（`<video>` 拖动与部分浏览器循环需要） | 播放器实现 |
| JS 状态机实现并跑通同一份时序用例 | 播放器实现 |
| `alignment.max_av_offset_ms` 阈值确认 | 项目维护方 |
| 兜底话术变体与预合成缓存；`session_reset` 同时恢复文档集 | 日志与兜底完善 |

## 11. 数据库语音问答（企业接口预留第 1 项，真实现）

- **挂在哪**：不新增内部接口（七个接口的清单不变）。`kb_answer` 校验完问题与会话后先调 `DbQA.route()`，只看文字、不连库；判为数据库问题就走数据库分支，事件流与文档问答相同（meta → sources → sentence… → done，或 refusal / error），前端照常逐句送 `tts_synthesize`、按事件驱动状态机。meta 与 done 带 `route=database`，sources 的 `retriever=database` 并带 `data_source`（示例库标签、引擎、表名、`fictional=true`）。
- **模块**：`avatar_agent/db/guard.py`（仅 SELECT ＋ 白名单表）、`templates.py`（模板加载校验、整句匹配、参数类型校验与派生）、`connector.py`（PyMySQL / pg8000 按需导入；每问新开连接，会话设只读事务与语句超时，执行后回滚关闭；`privilege_report()` 做只读核查）、`qa.py`（路由、答句渲染、审计日志 `var/logs/db-audit.jsonl`）。
- **路由顺序**：整句命中模板 → 查询（参数不合格则拒 `param_invalid`）；否则句子落在示例库范围内（提到示例库/数据库/某张表，或提到设定集人名）时，带改写意图拒 `write_forbidden`，问白名单外数据拒 `table_forbidden`；像某个模板的问法但没对上拒 `param_invalid`；提到示例库但无模板拒 `no_template`；其余交回文档问答。拒答以 `refusal`（`reason=db_rejected`、`db_rule`、`say`）结束，前端发 `refusal` 进兜底并播报 `say`。
- **为什么不让 LLM 写 SQL**：任务书要求模板问答，不许自然语言直接成 SQL。答句也不经 LLM，数字原样来自查询结果，避免生成环节改数。
- **配置**：`DB_ENGINE`（off / mysql / postgresql）、`DB_HOST`、`DB_PORT`、`DB_NAME`、`DB_USER`、`DB_PASSWORD`（凭据）、`DB_TABLE_ALLOWLIST`、`DB_TEMPLATES`、`DB_TIMEOUT_MS`、`DB_MAX_ROWS`。默认 off，此时整个包仍零第三方依赖。`--env-file` 可指定 env 文件（本地实例用 `var/db/<引擎>/app.env`）。
- **自检**：`scripts/db_check.py`（18 项，需两个本地实例），冒烟自检 `scripts/smoke_check.py` 不依赖数据库。

## 12. 语音链路（真 ASR、真 LLM、云端流式 TTS）

### 12.1 编排（已定：前端编排，评测在后端复用同一组接口）

```
麦克风（浏览器能量 VAD，参数读状态机 vad）/ 上传录音 / 预置语音
  → user_speech_start（聆听）→ vad_end（思考，t0=提问结束）
  → asr_transcribe（SenseVoice CPU）→ 转写上「识别结果」
      空文本 → 兜底「没听清」（asr_empty）
  → kb_answer（流）：先过数据库路由（DB_ENGINE 开时），否则文档问答
      sentence 事件一到就送 tts_synthesize（最多 2 句并行）
  → 首句 MP3 进 MediaSource 缓冲且浏览器报 canplay → 投递 tts_first_chunk
      → 生效时刻（思考驻留 600 ms 未满则顺延）同时「切说话 + audio.play()」
  → <audio> waiting / playing 事件 → audio_idle / audio_resume；ended → playback_end（待机）
  拒答 → 兜底话术（页面加载时预合成缓存）就绪 → 投递 refusal → 切兜底与起播同一时刻 → 播完 playback_end
  打断（按钮 / Esc）→ 停播、清空待播、abort 在途请求 → interrupt（聆听）
```

前端与评测运行器的一致性约束：评测运行器（`avatar_agent/evaluation/runner.py`）走同一个注册表的 `asr_transcribe` / `kb_answer` / `tts_synthesize`，答句一到就提交 TTS（2 路并行），起播时刻用影子状态机按同一份配置裁决；「可起播」用 Chrome 实测的阈值（首句累计 ≥ 3 KB MP3 即 canplay，`CANPLAY_BYTES`）。浏览器里的真实音画对齐由 `scripts/voice_ui_probe.py` 实测。

### 12.2 ASR：SenseVoice-Small（本地 CPU）

- 模型：ModelScope 官方仓库 `iic/SenseVoiceSmall`，`scripts/voice/fetch_models.py` 下载到 `var/models/SenseVoiceSmall` 并记录文件 SHA-256（`var/models/models-record.json`）。
- 推理：`funasr.AutoModel(device="cpu")`，`generate(language="zh", use_itn=True)`，线程数 `ASR_THREADS`（默认 4）。服务启动时加载并预热一次，逐题耗时不含冷启动。
- 判空：最响 20 ms 帧低于 -45 dBFS 不送模型；输出去标签后只剩 1 个字或只有语气词也判空（纯静音会被解码成「我。」，见踩坑记录 #7）。

### 12.3 文档问答：检索 + LLM 流式

- 切块：10 篇合成文档按二级标题分节，节内约 360 字一块，共 110 块；检索文本带「文档标题 + 节标题」前缀。
- 双路检索：BM25（中文字 unigram + bigram）与 bge-small-zh-v1.5 CPU 向量（CLS 池化、查询加 BGE 检索前缀），RRF（k=60）融合，top_k=5。
- 拒答三道判定：①索要密码/验证码/密钥本身的问法检索前直接拒（blocked_topic）；②融合后最高分（向量余弦）低于 `KB_MIN_SCORE`（0.40）不调 LLM（no_hits）；③LLM 按提示词在资料答不了时只输出「【无法回答】」（low_confidence），流开头先攒几个字判断，拒答时仍读完流拿到 token 用量。
- 生成：OpenAI 兼容 `/chat/completions` 流式（标准库 urllib），temperature=0，`LLM_EXTRA_BODY` 可附加参数（DeepSeek 用它关闭思考模式）。提示词要求口语化、一到三句、不超过 90 字、只依据资料。
- 句子切分：句末标点切；首句攒够 10 字可在逗号处提前切，尽早送 TTS；单句超过 120 字强制切。
- 追问：问题以「那/这/它/还有」开头或不超过 8 字时，检索查询拼上最近一次答出来的问题；LLM 消息里带最近 3 轮未拒答的问答。

### 12.4 TTS：云端流式（微软 Edge 在线朗读）

- 选型：任务书只定了「云端流式 TTS」，没写死服务；按「免费或低成本」选了 Edge 在线朗读（WebSocket 流式返回 24 kHz 48 kbps MP3，中文音色 zh-CN-XiaoxiaoNeural），无需账号与凭据，单价记 0。它不是对外承诺 SLA 的商用接口；商用替换走同层备接（讯飞 / 阿里云 / Azure，`TTS_PROVIDER=cloud`），换成后按其单价改 `TTS_PRICE_PER_1K_CHARS` 即可。
- 连接池：2 条热连接、空闲每 15 s 发 `speech.config` 保活、10 分钟换新、失效自动重试一次；打断时那条连接作废（踩坑记录 #8）。
- 分片：首个分片到手即发，之后每攒约 1.5 KB 发一片（太大推迟浏览器 canplay，踩坑记录 #9）。

### 12.5 成本口径

每问成本 = LLM（token × 单价，区分缓存命中/未命中，按调用时刻落在高峰/非高峰取价）+ TTS（字符 × 单价）+ ASR（本地 CPU，0）+ 形象层（本地视频文件，0）。单价全部来自 `.env`，代码不写死；`avatar_agent/pricing.py` 折算，评测报告列出单价与来源。

### 12.6 自检

- `scripts/voice_check.py`：语音链与评测自检（需真实引擎），见 README。
- `scripts/voice_ui_probe.py`：无头 Chrome 真浏览器实测（麦克风〔注入评测 WAV 音频流〕、预置语音、上传录音三条入口、文档外题兜底、静音判空、说话中打断），检查切状态与真实出声的时间差 ≤ `alignment.max_av_offset_ms`。

