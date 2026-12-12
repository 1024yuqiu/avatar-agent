# AI 数字人语音问答（avatar-agent）

> **数据均为虚构，仅做演示用途。**

一个带虚拟形象的企业知识库语音问答数字人：用户开口提问，它用语音回答公司文档里的问题。本作品的演示背景是虚构公司「屿杉科技有限公司」，数字人自我介绍与问答均挂该公司，全部文档、数据均为虚构。形象层不做实时渲染，播放的是预先生成的五段状态视频（待机、聆听、思考、说话、兜底），按对话状态切换循环播放，所以运行的机器不需要独立显卡。文档、问题与形象全部是合成的。

> 当前进度：语音全链路已做实，运行时零 GPU。用户开口（浏览器麦克风 + VAD 判停，或上传录音、播放预置语音）→ **SenseVoice-Small 本地 CPU 识别**（转写文本显示在「识别结果」）→ 进同一个问答路由（**文档问答**：双路检索 + LLM 流式生成；**数据库问答**：屿杉科技示例库只读模板查询）→ 答句逐句送**云端流式 TTS**，首句不等全文 → 数字人按链路事件切 聆听 → 思考 → 说话 → 待机，切说话与真正出声在同一时刻（真浏览器实测误差 < 3 ms，阈值 150 ms）。答不了切兜底并播兜底话术；可随时打断。语音问示例库时，ASR 常把人名写成同音字（实测「唐棠」→「堂堂」），路由前按设定集人名做同音纠正，只在纠正后整句对上查询模板时采用。形象层仍是预生成状态视频，口型不与语音逐字同步（设计取舍）。

**在线演示**：https://avatar.lazysudo.cn

## 成绩单（评测实跑，数据均为虚构）

| 指标 | 数值 |
|---|---|
| 端到端语音答对率 | 95.4%（62/65） |
| ASR 字错率（CER） | 1.4%（逐题均值，65 条） |
| 语音损失（文本答对率 − 语音答对率） | 4.6 个百分点（文本 100.0% vs 语音 95.4%） |
| 首响总延迟（提问结束→首句开播，作答题） | 均值 1.82 s · P95 2.61 s（48 题） |
| 平均每问成本 | ¥0.00025（LLM ¥0.00025 + TTS ¥0.00000 + ASR 本地 ¥0；无 GPU 渲染；不计缓存、全按高峰价的上限 ¥0.00154） |
| 兜底正确率（文档外题，语音链） | 100.0%（15/15） |

- 出处：[results/eval-report.md](results/eval-report.md)（评测运行编号 `eval-20261211-123441-38c4`，2026-12-11T07:34:41-05:00，纽约时间），演示台「成绩单」面板读同一份 `results/eval-summary.json`，三处数字逐字一致（`scripts/voice_check.py` 会核对）。
- 线上演示（avatar.lazysudo.cn）展示的是部署机全量评测 `eval-20261212-013249-adc9`（2 核 2G 云服务器）的成绩单：答对率 95.4%、字错率 1.5%、首响均值 1.19 s、每问 ¥0.00026、兜底 100%，见 [results-deploy/](results-deploy/)。上表是本机研发口径，两轮答对率相同，字错率与时延因机器不同略有差异。
- 评测集：有答案题 50 道（10 篇合成文档各 5 道）+ 文档外题 15 道，题目自造；音频用 TTS 合成（3 个音色 × 3 档语速轮换），比真人录音干净，字错率与语音损失偏乐观。判对用程序化要点匹配（规则见报告）。
- 运行硬件：12th Gen Intel(R) Core(TM) i7-1260P（12 核 16 线程）、内存 15.7 GB、显卡只有 Intel(R) Iris(R) Xe Graphics（无独立显卡），torch 2.15.0+cpu，CUDA 可用=False。ASR、检索向量模型都在 CPU 上跑；每问成本里没有 GPU 渲染这一项，形象层只播本地视频文件。
- 一条命令重跑：`.venv\Scripts\python scripts/eval_run.py`。

## 快速开始

默认桩模式只要 Python ≥ 3.11（标准安装版），没有第三方依赖。在仓库根目录运行：

```powershell
python -m avatar_agent serve            # 启动后浏览器打开 http://127.0.0.1:8765/
python -m avatar_agent list-interfaces  # 列出 7 个内部接口的契约
python -m avatar_agent check-config     # 校验配置、状态机转移配置（含时序用例）与素材清单
python scripts/smoke_check.py           # 冒烟自检（桩模式），退出码 0 为通过
```

真语音链要装语音依赖、下模型、写 `.env`，见下一节。数据库语音问答另有自检 `scripts/db_check.py`，需要先建好本地示例库，见「数据库语音问答」一节。

需要改配置时，把 `.env.example` 复制为 `.env` 再修改（`.env` 不进仓库，凭据只放这里）。

## 语音链路（真 ASR + 真 LLM + 云端流式 TTS）

### 跑起来

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .[voice]          # CPU 版 torch、funasr、transformers、edge-tts 等
.venv\Scripts\python scripts/voice/fetch_models.py       # 从 ModelScope 官方仓库下载两个模型到 var/models/
copy .env.example .env                                   # 再按下表改 .env
.venv\Scripts\python -m avatar_agent serve               # 启动时加载 ASR 模型、建检索索引、预热 TTS 连接（约 30 s）
.venv\Scripts\python scripts/voice_check.py              # 语音链与评测自检
.venv\Scripts\python scripts/eval_run.py                 # 重跑评测，覆盖 results/ 下的报告与成绩单数据
```

`.env` 里要改的项（其余保持默认）：

| 配置 | 值 | 说明 |
|---|---|---|
| `ASR_ENGINE` | `sensevoice` | `ASR_DEVICE` 只许 `cpu`，写别的启动失败 |
| `LLM_PROVIDER` / `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | `openai_compatible` / `https://api.deepseek.com` / `deepseek-flash` / 自己的密钥 | 任何 OpenAI 兼容 `/chat/completions` 流式接口都行；密钥只放 `.env` |
| `LLM_EXTRA_BODY` | `{"thinking": {"type": "disabled"}}` | DeepSeek 关闭思考模式，压首字延迟 |
| `LLM_PRICE_*` | 见下方「成本口径」 | 只用于成本折算，但必填：接真实 LLM 时输入、输出单价都为 0 会启动报错，否则每问成本会静默记 0（见踩坑记录 #17） |
| `TTS_PROVIDER` / `TTS_VOICE` | `edge` / `zh-CN-XiaoxiaoNeural` | 不需要凭据 |

### 各环节选型与版本

| 环节 | 实现 | 版本与来源 |
|---|---|---|
| VAD | 浏览器端能量 VAD（开口 ≥ 200 ms、静音 ≥ 700 ms 判停、有效语音 < 400 ms 判噪声，参数读状态机配置 `vad`） | `web/js/app.js` |
| ASR | SenseVoice-Small，FunASR `AutoModel`，`device=cpu`、4 线程、`use_itn=True`；电平低于 -45 dBFS 直接判空（纯静音会被解码成单字，见踩坑记录 #7） | 模型：ModelScope 官方仓库 [iic/SenseVoiceSmall](https://www.modelscope.cn/models/iic/SenseVoiceSmall)（master，`model.pt` 936,291,369 字节，SHA-256 `833ca2dc…a3ea`）；funasr 1.4.29、torch 2.15.0（CPU 构建） |
| 检索 | BM25（中文字 unigram + bigram）+ bge-small-zh-v1.5 CPU 句向量，RRF 融合，top_k=5，110 块 | 模型：ModelScope 官方仓库 [BAAI/bge-small-zh-v1.5](https://www.modelscope.cn/models/BAAI/bge-small-zh-v1.5)（master，`model.safetensors` SHA-256 `354763b9…a5026`）；transformers 5.27.0 |
| LLM | DeepSeek `deepseek-flash`（非思考模式，temperature=0），OpenAI 兼容流式接口，标准库 urllib 直连 | [DeepSeek API](https://api-docs.deepseek.com/zh-cn/) |
| TTS | 微软 Edge 在线朗读，WebSocket 流式返回 MP3（24 kHz、48 kbps），音色 zh-CN-XiaoxiaoNeural；2 条热连接 + 保活（见踩坑记录 #8） | edge-tts 7.4.2（只用它的协议工具函数，连接池自写） |
| 播放 | 浏览器 MediaSource 流式播放 MP3：首句分片进缓冲、浏览器报 canplay 后投递 `tts_first_chunk`，在状态机给的生效时刻同时切说话与 `play()`；兜底话术页面加载时预合成 | `web/js/app.js` |

完整模型文件清单与哈希由 `fetch_models.py` 写在 `var/models/models-record.json`。

**TTS 选型说明**：任务书只定了「云端流式 TTS」、没写死服务，这里选了免费、无需账号、真流式的 Edge 在线朗读，单价如实记 0。它不是对外承诺 SLA 的商用接口，生产环境应换同层的商用云 TTS（讯飞 / 阿里云 / Azure，企业接口预留第 4 项，备接）；换了以后把 `TTS_PRICE_PER_1K_CHARS` 改成该服务单价、重跑评测即可。参考：DeepSeek 自家语音合成刊例价 3 元 / 万字符（官方价格页），按本评测平均每问 38 字符折算约 ¥0.011 / 问。

### 成本口径

每问成本 = LLM 成本 + TTS 成本 + ASR 成本：

- **LLM**：接口返回的 token 数 × DeepSeek 官方价（[价格页](https://api-docs.deepseek.com/zh-cn/quick_start/pricing)，deepseek-flash 高峰价：输入未命中缓存 2 元 / 百万、命中缓存 0.04 元 / 百万、输出 8 元 / 百万；北京时间工作日 9–12、14–18 点为高峰，其余时段半价）。按每次调用的实际时刻取价，缓存命中按命中价（DeepSeek 的前缀缓存会跨评测轮次保留，本次音频路平均 708 个输入 token 里 535 个命中），另给「不计缓存、全按高峰价」的上限。拒答也照实计费。
- **TTS**：合成字符数 × 0 元（Edge 在线朗读免费）。
- **ASR**：本地 CPU 推理，0 元。**形象层**：播放本地视频文件，0 元；没有 GPU 渲染。

`.env` 对应写法：`LLM_PRICE_INPUT_PER_1K_TOKENS=0.002`、`LLM_PRICE_CACHE_HIT_PER_1K_TOKENS=0.00004`、`LLM_PRICE_OUTPUT_PER_1K_TOKENS=0.008`、`LLM_PRICE_OFFPEAK_FACTOR=0.5`、`LLM_PRICE_PEAK_HOURS=+08:00|1-5|09-12,14-18`、`TTS_PRICE_PER_1K_CHARS=0`。

### 状态时序与音画对齐

状态由链路事件驱动：开口 → 聆听；判停 → 思考（ASR、检索、生成、TTS 首包都在思考里等）；首句音频能播 → 说话（与起播同一时刻）；播完 → 待机；拒答 / 没听清 / 链路出错 → 兜底并播话术；打断 → 立即停播回聆听。数值沿用一期定版：音画对齐阈值 `alignment.max_av_offset_ms = 150`、兜底最短停留 `fallback.min_dwell_ms = 600`。

`scripts/voice_ui_probe.py` 用无头 Chrome（不弹窗）实测：麦克风（页面里把 getUserMedia 换成播放评测 WAV 的音频流，前端 VAD、编码、ASR 都走真代码）、预置语音、上传录音三条入口，文档外题兜底，静音判空，说话中按 Esc 打断。结果写在 `var/ui-probe/`。

### ONNX 后端部署（小内存 Linux 机，ASR_BACKEND=onnx）

PyTorch 版 SenseVoice 进程加载后常驻内存约 2.2 GB，2 核 2 GB 的机器跑不动。部署机把识别换成官方 int8 量化 ONNX 版：同一个 `asr_transcribe` 接口，-45 dBFS 静音门限、语气词/单字判空、标签清洗与 PyTorch 版共用同一份代码（`avatar_agent/voice/asr_sensevoice.py`），只换推理那一段（`avatar_agent/voice/asr_sensevoice_onnx.py`，onnxruntime，不导入 torch / funasr）。默认仍是 PyTorch 版，不设开关时行为不变。

**模型获取**（ModelScope 官方仓库，master）：

| 文件 | 来源 | 字节 | SHA-256 |
|---|---|---|---|
| `model_quant.onnx` | [iic/SenseVoiceSmall-onnx](https://www.modelscope.cn/models/iic/SenseVoiceSmall-onnx) | 241,216,270 | `21dc965f689a78d1604717bf561e40d5a236087c85a95584567835750549e822` |
| `config.yaml` | 同上 | 1,855 | `f71e239ba36705564b5bf2d2ffd07eece07b8e3f2bbf6d2c99d8df856339ac19` |
| `am.mvn` | 同上 | 11,203 | `29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5` |
| `chn_jpn_yue_eng_ko_spectok.bpe.model` | [iic/SenseVoiceSmall](https://www.modelscope.cn/models/iic/SenseVoiceSmall)（ONNX 仓库不带分词模型，取 PyTorch 版同一份） | 377,341 | `aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8` |

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[voice-onnx]'          # onnxruntime、kaldi-native-fbank、sentencepiece 等，不装 torch
.venv/bin/python scripts/voice/fetch_models.py --models SenseVoiceSmall-onnx  # 下到 var/models/SenseVoiceSmall-onnx/，打印并记录 SHA-256
```

不装 modelscope 时也可以直接下载：`https://www.modelscope.cn/models/iic/SenseVoiceSmall-onnx/resolve/master/<文件名>`（分词模型把仓库换成 `iic/SenseVoiceSmall`），放进同一目录后用上表核对 `sha256sum`。Linux 实测机上用 fetch_models.py 下到的四个文件哈希与上表一致。

**开关**（`.env` 或环境变量）：

| 配置 | 值 | 说明 |
|---|---|---|
| `ASR_ENGINE` | `sensevoice` | 不变 |
| `ASR_BACKEND` | `onnx` | 默认 `torch`；只许 `torch` / `onnx` |
| `ASR_MODEL_DIR` | 留空 | 留空时 onnx 取 `var/models/SenseVoiceSmall-onnx`；目录缺文件或缺依赖时启动即失败，并说明缺什么 |
| `ASR_THREADS` | `2` | 线程数不要超过核数：2 核机上开 4 线程，单条耗时从 526 ms 涨到 1,202 ms（见下表） |
| `KB_EMBED_BACKEND` | `http` | 检索向量路改调向量服务，本进程不导入 torch（见下「HTTP 向量后端」）；默认 `local` |
| `KB_EMBED_BASE_URL` / `KB_EMBED_API_KEY` / `KB_EMBED_MODEL` | `http://127.0.0.1:8090/v1` / 向量服务令牌 / `bge-small-zh-v1.5` | 令牌只放 `.env` 或环境变量 |
| `LLM_PRICE_*` | 与本机相同 | 必填；漏了启动即报错。`scripts/llm_usage_probe.py` 可单独查 token 与成本有没有记上 |

**内存与耗时实测**（`scripts/voice/asr_bench.py`，评测集固定 15 条：a01、a06 … a46 与 o01、o04、o07、o10、o13；每个后端单独一个进程；2026-12-12 -05:00）：

| 机器 | 进程 | 加载完 | 连续推理 10 条后 | 峰值 | 单条耗时 |
|---|---|---|---|---|---|
| Linux 2 vCPU（Xeon 2.2 GHz，Ubuntu 24.04，干净虚拟环境，没装 torch） | 只有 ASR，ONNX 版，2 线程 | 526 MB | 536 MB | 538 MB | 526 ms（RTF 0.14） |
| 同上 | 只有 ASR，ONNX 版，4 线程 | 528 MB | 537 MB | 539 MB | 1,202 ms（线程超核数） |
| 本机 Windows（i7-1260P） | 只有 ASR，PyTorch 版，4 线程 | 2,257 MB | 1,387 MB | 2,264 MB | 515–521 ms（两轮） |
| 本机 Windows | 只有 ASR，ONNX 版，4 线程 | 349 MB | 352 MB | 363 MB | 275–326 ms（两轮） |
| 本机 Windows | 整套服务上下文，ONNX + 双路检索（含 bge，会导入 torch） | 741 MB | 742 MB | 846 MB | — |
| 本机 Windows | 整套服务上下文，ONNX + 只走关键词路（不导入 torch） | 373 MB | 377 MB | 388 MB | — |

- Linux 数是 `/proc/self/status` 的 VmRSS / VmHWM；Windows 数是工作集（WorkingSetSize）。同一个 ONNX 进程在 Linux 上 RSS 约 536 MB，比 Windows 工作集多约 180 MB，部署机按 Linux 数估。整套服务上下文只在 Windows 上测了，Linux 上会比表里 Windows 的数更高，部署前在部署机上用 `--full` 再测一次。
- 单条耗时是 15 条各跑 5 遍取中位数再平均。PyTorch 版在 Linux 上没测（2 GB 机本来就装不下）。
- PyTorch 版从加载完到推理 10 条后内存下降，是 Windows 把加载时读过一遍的权重页换出了工作集，按峰值看。

**等价性**：`scripts/voice_check.py` 在 `ASR_BACKEND=onnx` 下 12/12 通过（ASR 与服务子进程两项输出里的模型名为 `SenseVoiceSmall-onnx`）。上面 15 条逐条对比：

- 本机 Windows：ONNX 与 PyTorch 逐字相同 14/15。唯一不同的是 a06，PyTorch 版把「非一线城市」识别成「飞一线城市」，ONNX 版识别对了。字错率逐题均值 PyTorch 1.73%、ONNX 1.33%。
- Linux：ONNX 版比本机多错 1 条，a01 把「旷工」识别成同音的「矿工」，逐题均值 2.00%。同一份模型在不同 CPU 上走的 int8 计算路径不同，结果会有个别字的差别；同一台机器上重复跑结果稳定。
- 15 条样本量小，只能说明这批音频上量化版与 PyTorch 版大体相当，不能说明量化版整体更准或更差。
- 两版前端有一处已知差别：PyTorch 版沿用 FunASR 默认的 fbank dither=1.0（每次识别加极小随机噪声），ONNX 版取 0，同一段音频每次结果相同。

**回滚**：把 `ASR_BACKEND` 改回 `torch`（或删掉这一行），重启服务即回到默认后端。前提是机器装了 `.[voice]` 依赖，并有 `var/models/SenseVoiceSmall/`（`fetch_models.py` 默认就下这份）。两套模型目录互不覆盖，可以并存。

**重测**：在部署机上跑 `asr_bench.py run --backend onnx --threads 2 --out var/asr-bench/onnx.json`（默认每条 5 遍，加 `--full` 测整套服务上下文），内存与耗时以部署机实测为准；`asr_bench.py compare <torch.json> <onnx.json>` 出逐条对比表。

### HTTP 向量后端（KB_EMBED_BACKEND=http）

本进程用 transformers + torch 加载 bge 是这台机器上另一个大头。部署机改调一个 OpenAI 形状的向量服务：`POST {KB_EMBED_BASE_URL}/embeddings`，请求体 `{"model": "bge-small-zh-v1.5", "input": [...]}`，读 `data[].embedding`，带 `Authorization: Bearer <KB_EMBED_API_KEY>`。现成的服务是 kb-ticket-agent 部署件里的 `embed_server`（bge-small-zh-v1.5 ONNX，onnxruntime CPU，只绑 127.0.0.1，峰值约 200 MB）。客户端在 `avatar_agent/knowledge/retriever.py` 的 `HttpEmbedder`，只用标准库。

- **口径不变**：块文本、查询前缀、512 token 截断、CLS 池化加 L2 单位化都与本地版相同，RRF 融合与拒答门槛（向量余弦）照旧。
- **一致性**：`scripts/embed_parity_check.py` 对 175 条文本（110 个文档块加 65 道评测题，题目加查询前缀）比两边向量。逐条余弦最小 0.9999999999993，逐元素最大绝对差 2.96e-7，65 题双路检索 top-5 逐位相同。
- **出错**：启动时向量服务连不上、令牌不对或应答不合契约，服务直接报错退出，不会悄悄退回关键词路。运行中向量服务出错，这一问按上游错误收尾。
- **不设开关时**行为不变：仍按 `KB_EMBED_MODEL_DIR` 本进程加载；目录不存在时只走关键词路。
- **内存**（本机 Windows 工作集，真起 `serve` 后打 11 问「识别 → 问答 → 逐句合成」再读；2026-12-12 -05:00）：服务进程 ONNX + HTTP 向量 峰值 389 MB，没有加载 torch；同口径 ONNX + 本进程 bge 峰值 926 MB，只走关键词路 388 MB。向量服务另占峰值 197 MB，两个进程合计约 586 MB。Linux 上 RSS 比 Windows 工作集高，部署机按估约 0.8 GB 留量，以部署机实测为准。
- **评测**：部署配置全量评测在 `results-deploy/onnx-http/`，与现行成绩单的对照见 `results-deploy/README.md`。答对 96.9%（63/65），字错率 1.4%，兜底 100%。现行成绩单不变。

## 数据库语音问答（示例库，数据均为虚构）

数字人能回答「查数据库」类问题，例如「唐棠的年假还剩几天」「顾行之的报销单到哪一步了」「技术中心运维部有多少人」「能坐 10 人以上的会议室有哪些」「2026 年 11 月报销总额是多少」。示例库 `yushan_demo` 里的员工、假期、报销、会议室数据全部虚构，人物只取自虚构公司设定集，每条播报末尾都会说明「以上数据来自屿杉科技示例库，均为虚构演示数据」，出处栏标「示例库」和来源表名。

一问的路径：提问文本 → `kb_answer` 先判断是不是数据库问题 → 整句匹配 `data/db/templates.json` 里的模板，取出参数并按类型校验 → 执行模板里写死的 SELECT，参数交给驱动绑定 → 把结果填进模板答句 → 逐句走 `tts_synthesize` 和状态机播报。不是数据库问题的交回文档问答。

受控查询三道闸：

1. **仅 SELECT**（`avatar_agent/db/guard.py`）：只许单条 SELECT。分号、注释（含 `/*! */`）、子查询、UNION、字符串字面量、引号标识符一律拒，写操作、DDL、锁、导出文件、`sleep` 一类函数按关键字拒。
2. **白名单表**：表名只认 FROM / JOIN 之后的位置，必须在 `DB_TABLE_ALLOWLIST` 里，不许带库名或模式名；`information_schema`、`mysql.*`、`pg_catalog` 出现在任何位置都拒。模板加载时检查一遍，每次执行前再检查一遍。
3. **模板问答**：问题必须整句对上某个模板才查询，用户的话不会拼进 SQL 文本；参数按类型校验（姓名只许 2–4 个汉字、部门须在词表里、数字有上下限），再以 `%s` 绑定。改写意图（「改成」「删除」「UPDATE」「DROP」）、白名单外的数据（工资、密码、系统表）、参数不合格的问法都直接拒答，进兜底状态播报原因。

数据库账号本身也只读：只授白名单表的 SELECT，会话设只读事务和语句超时。应用闸门被绕过时，数据库也会拒绝写入。

### 本地跑起来（一次性演示实例）

需要 MySQL 8.0 与 PostgreSQL 16 的免安装版 bin 目录（路径里不要有中文，否则两者都起不来，见踩坑记录），以及装了驱动的虚拟环境：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install PyMySQL pg8000         # 或 pip install -e .[db]
.venv\Scripts\python scripts/db/demo_db.py init  --engine mysql      --bin <MySQL bin 目录>
.venv\Scripts\python scripts/db/demo_db.py init  --engine postgresql --bin <PostgreSQL bin 目录>
.venv\Scripts\python scripts/db/demo_db.py start --engine mysql       # 监听 127.0.0.1:33306
.venv\Scripts\python scripts/db/demo_db.py start --engine postgresql  # 监听 127.0.0.1:55432
.venv\Scripts\python scripts/db/demo_db.py seed  --engine mysql       # 建库建表灌数 + 建只读账号
.venv\Scripts\python scripts/db/demo_db.py seed  --engine postgresql
.venv\Scripts\python -m avatar_agent --env-file var/db/mysql/app.env db-check --ask "唐棠的年假还剩几天？"
.venv\Scripts\python -m avatar_agent --env-file var/db/mysql/app.env serve   # 演示台点「示例库查询」里的问题
.venv\Scripts\python scripts/db_check.py                                     # 两个引擎的自检
```

`init` 和 `seed` 会随机生成本机演示实例的管理员口令与只读口令，写在 `var/db/<引擎>/admin.env` 和 `app.env`（`var/` 不进仓库）。停实例用 `demo_db.py stop --engine <引擎>`。

### 接真实库的步骤

1. 由 DBA 在真实库上建只读账号，只授问答要用的表的 SELECT。授权语句可用 `demo_db.py print-grants --engine mysql|postgresql` 打印，例如：
   - MySQL：`CREATE USER 'yushan_ro'@'<应用所在主机>' IDENTIFIED BY '<只读口令>';` 然后每张表一条 `GRANT SELECT ON <库>.<表> TO 'yushan_ro'@'<主机>';`，不授 `*.*`，不授任何其他权限。
   - PostgreSQL：`CREATE ROLE yushan_ro LOGIN PASSWORD '<只读口令>' NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;`、`REVOKE ALL ON DATABASE <库> FROM PUBLIC;`、`REVOKE CREATE ON SCHEMA public FROM PUBLIC;`（PostgreSQL 14 及以下默认允许任何人在 public 模式建表）、`GRANT CONNECT ON DATABASE <库> TO yushan_ro;`、`GRANT USAGE ON SCHEMA public TO yushan_ro;`、每张表 `GRANT SELECT ON public.<表> TO yushan_ro;`，再加 `ALTER ROLE yushan_ro SET default_transaction_read_only = on;`。
2. 在 `.env` 或环境变量里设 `DB_ENGINE`、`DB_HOST`、`DB_PORT`、`DB_NAME`、`DB_USER`、`DB_PASSWORD`（口令只放环境变量或 `.env`，不进仓库），`DB_TABLE_ALLOWLIST` 写要开放的表。
3. 按真实表结构改 `data/db/templates.json`（或用 `DB_TEMPLATES` 指向另一份）：每条模板写问法正则、参数类型、带 `:name` 占位符的 SELECT 与答句格式。模板 SQL 不过闸门、占位符和参数对不上时，服务拒绝启动。
4. 跑 `python -m avatar_agent db-check` 看授权明细，输出 `只读核查：通过` 才算接好。以下情况这一步会失败：账号带非 SELECT 权限；SELECT 授权超出白名单表（如 `SELECT ON <库>.*`）；授权带 `WITH GRANT OPTION`；MySQL 设了全局 `mandatory_roles`；PostgreSQL 经 `PUBLIC` 能读到白名单外的表、能在某个模式建对象、有库级 `CREATE`/`TEMP` 权限，或账号没设 `default_transaction_read_only = on`。

## 文档

- [架构设计](docs/architecture.md)：技术选型、分层、内部接口契约、状态机时序设计、素材清单格式、配置约定
- [评测报告](results/eval-report.md)：成绩单数字的唯一来源（逐题明细在 results/eval-items.json）
- [踩坑记录](docs/pitfalls.md)
