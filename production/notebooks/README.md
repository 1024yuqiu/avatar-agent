# Colab 素材生产笔记本

`avatar_production.ipynb` 在 Google Colab 免费 T4 上，从一张虚构人物源图和 7 段驱动音频生成五状态视频，产出可直接并入仓库 `assets/avatar/` 的素材包。笔记本只在 Colab 上运行，不在本机运行。

依赖版本已适配 Colab 当前 Python 3.13 环境（2026-12-11）。

## 准备（运行者本人操作）

1. 打开 Colab，上传或从 GitHub 打开 `avatar_production.ipynb`。
2. 菜单 代码执行程序 > 更改运行时类型 > 硬件加速器选 **T4 GPU**。
3. 在 Google Drive 新建文件夹 `MyDrive/avatar_production/`，把仓库里的 `assets/avatar/manifest.json` 与 `assets/avatar/manifest.schema.json` 复制进去。笔记本从这里读清单，并把断点续跑的进度写到同一目录。
4. 首次运行时会弹出 Drive 挂载授权，由运行者本人点击完成。不需要任何 API 密钥或账号密码。如果不想挂载 Drive，把第一个代码单元里的 `MOUNT_DRIVE` 设为 `False`，但断线后无法续跑。

## 运行顺序

按单元从上往下依次运行，每个单元都可以重跑。

| 单元 | 作用 |
|---|---|
| 1 | 检测 GPU（要求显存 ≥14GB）、挂载 Drive、建立工作目录 |
| 2 | 安装 ffmpeg 与 Python 依赖（diffusers、transformers、accelerate、tokenizers、huggingface-hub、edge-tts、jsonschema，版本钉住，均为 Python 3.13 有预编译轮子的版本） |
| 3 | 克隆 SadTalker 到钉住的提交 `cd4c0465`，按 Python 3.13 适配安装依赖（不再用仓库 `requirements.txt` 的旧钉版；basicsr 校验 sha256 后打补丁本地安装；torch/numpy 等沿用 Colab 预装版本） |
| 4 | 下载 SadTalker 256/512 权重、映射网络、GFPGAN 增强权重，以及 BFM_Fitting |
| 5 | 用 SDXL base 1.0 按写死的提示词与 seed `20261123` 生成 1024×1024 源图 `source.png` |
| 6 | 用 edge-tts（`zh-CN-XiaoxiaoNeural`）合成 4 段短句，并生成 6 秒近静音音频；每段统一为 16 kHz 单声道 WAV，时长校验 4–8 秒 |
| 7 | 逐段调用 SadTalker 生成 7 段原始视频。已完成的段落跳过，单段失败重试 1 次后记为 failed，不影响其他段 |
| 8 | 转码为 512×512、25 fps、H.264、无音轨，并做首尾 0.5 秒交叉淡化循环；导出每段规格与状态目录的 `degrade.png` 首帧 |
| 9 | 自检：每段时长、分辨率、帧率、帧数、中位帧差、首尾帧差。首尾/中位大于 3 时提示需人工看 |
| 10 | 把视频、源图、驱动音频、降级图整理成 `assets/avatar/` 与 `production/` 结构；把清单回填副本并按 schema 校验；打包 `avatar_assets_bundle.zip` 并提供下载 |

## 预期产出

zip 解压后的结构：

```
assets/avatar/states/idle/idle-01.mp4
assets/avatar/states/listening/listening-01.mp4
assets/avatar/states/thinking/thinking-01.mp4
assets/avatar/states/speaking/speaking-01.mp4 (02, 03)
assets/avatar/states/fallback/fallback-01.mp4
assets/avatar/states/<状态>/degrade.png            (5 个)
assets/avatar/manifest.json                        (回填副本，7 段 status=generated)
assets/avatar/manifest.schema.json
production/source-images/main.png                  (1024×1024)
production/driving-audio/{speaking-01,speaking-02,speaking-03,near-silence-06s,fallback-apology}.wav
```

`progress.json` 留在 Drive 的 `avatar_production/` 目录，记录每段耗时、GPU 型号与生成时间，用于续跑。

## 解压入库后的步骤

1. 在本地仓库根目录解压 zip。覆盖前先看清 zip 内的文件列表，只覆盖上面列出的路径。
2. 抽帧并排检查每段形象一致性（同人、同服装背景、同机位）。一致的段落在 `review.consistency` 填 `pass` 并写 `reviewed_at`、`frames_checked`；漂移的填 `fail`，按 `generation.attempts` 重做。
3. `listening`、`thinking`、`fallback` 三个状态没有单独的源图变体，视频都用主图 `main` 驱动生成，清单里只登记主图一张源图。
4. 运行 `python -m avatar_agent check-config`，确认清单通过。

## 耗时与额度（估）

- 环境与权重下载：约 15–25 分钟（SDXL base 约 7 GB，首次下载最慢）。
- 源图生成：约 1 分钟。
- 7 段 SadTalker 生成：256 档段约 1–2 分钟/段，512 档 + GFPGAN 约 3–5 分钟/段，合计约 20–30 分钟。
- 转码、自检、打包：约 3 分钟。
- 合计约 1–1.5 小时 T4 运行时长。免费额度按 Colab 当期配额计算，额度不足时运行会被断开，断点续跑会接着做。

## 已知限制

- 聆听、思考、待机三段共用同一段近静音音频和同一张源图（主图 main），三段视频会非常接近。
- 说话段的台词是问答口径的短句，口型随这些台词运动。运行时的真实回答由 TTS 另播，口型与真实回答不同步，这是零 GPU 路线已接受的取舍。
- edge-tts 调用的是微软在线语音服务，使用条款需另行核对。如需离线语音，可换成本地 TTS 并在清单 `producer` 字段登记。
- SadTalker 与权重版本已钉住；本笔记本已在 Colab 上实际跑通，七段状态视频就是用它生成的，成品在 `assets/avatar/states/`。
- SadTalker 的 BFM_Fitting 从旧版发布页下载，若链接失效，需要从 SadTalker 仓库另取。

## 版权与红线

- 人物是 SDXL 生成的虚构人物。源图提示词不含任何真人或名人名字。
- 笔记本内无账号、密钥或凭据。Drive 挂载与 Google 登录由运行者本人完成。
- 清单 `avatar.license_note` 与 `source_images[main].license_note` 已写明许可来源。
