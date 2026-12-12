# 聆听状态素材（listening）

本目录是数字人「聆听」状态的素材，文件已全部生成并入库，并在 `assets/avatar/manifest.json` 里登记。

## 文件

| 文件 | 说明 |
|---|---|
| listening-01.mp4 | 状态视频：侧头专注、偶尔点头；源图用主图 main，驱动音频为近静音音频 |
| degrade.png | 降级静态图（见下） |

每段视频 4–8 秒，规格统一按 manifest 的 render_spec（512×512、25 fps、H.264、无音轨）。

## 降级静态图说明

- 用途：本状态视频加载失败或解码出错时，播放器改显示这张静态图，并叠加呼吸缩放动画（参数见 `web/config/avatar-state-machine.json` 的 `presentation.degrade`），保证不黑屏。
- 来源：取本状态视频的首帧导出 PNG，分辨率与 render_spec 一致；不另行生成，保证与视频同人、同服装背景、同机位。
- 现状：视频与 degrade.png 均已生成（见上表）。
- 红线：只许自生成或明确授权的形象，不许用任何真人照片。
