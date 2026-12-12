"""从官方源下载本地 CPU 推理要用的模型到 var/models/（var/ 不进仓库）。

用法（仓库根目录，先装好 pip install -e .[voice] 或 .[voice-onnx]）：
    .venv\\Scripts\\python scripts/voice/fetch_models.py                                  # 默认两个：PyTorch 版 ASR + 检索向量
    .venv\\Scripts\\python scripts/voice/fetch_models.py --models SenseVoiceSmall-onnx     # 只取 ONNX 量化版 ASR（部署机）

- SenseVoiceSmall：ModelScope 官方仓库 iic/SenseVoiceSmall（通义实验室 FunAudioLLM 发布，FunASR 工具链），ASR_BACKEND=torch 用。
- SenseVoiceSmall-onnx：ModelScope 官方仓库 iic/SenseVoiceSmall-onnx（同一发布方，FunASR 导出的 int8 量化 ONNX，
  model_quant.onnx），ASR_BACKEND=onnx 用；该仓库不带分词模型，分词文件 chn_jpn_yue_eng_ko_spectok.bpe.model
  从 iic/SenseVoiceSmall 单取一个文件放进同一目录（与 PyTorch 版用的是同一份）。
- bge-small-zh-v1.5：ModelScope 上 BAAI 官方仓库 BAAI/bge-small-zh-v1.5（检索向量路，CPU 推理）。

下载后打印各文件大小与 SHA-256，并合并写入 var/models/models-record.json；README 登记的就是这份输出，
换版本时以这里的输出为准更新 README。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = {
    "SenseVoiceSmall": {"model_id": "iic/SenseVoiceSmall", "key_files": ["model.pt", "config.yaml"]},
    "SenseVoiceSmall-onnx": {"model_id": "iic/SenseVoiceSmall-onnx",
                             "key_files": ["model_quant.onnx", "config.yaml", "am.mvn",
                                           "chn_jpn_yue_eng_ko_spectok.bpe.model"],
                             "extra": [("iic/SenseVoiceSmall", "chn_jpn_yue_eng_ko_spectok.bpe.model")]},
    "bge-small-zh-v1.5": {"model_id": "BAAI/bge-small-zh-v1.5", "key_files": ["config.json"],
                          "ignore": ["*.onnx", "onnx/*", "*.h5", "*.ot"]},
}
DEFAULT_MODELS = "SenseVoiceSmall,bge-small-zh-v1.5"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(REPO / "var" / "models"))
    ap.add_argument("--revision", default="master", help="ModelScope 版本（分支或标签）")
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help=f"逗号分隔，可选 {','.join(MODELS)}；默认 {DEFAULT_MODELS}")
    args = ap.parse_args()
    names = [x.strip() for x in args.models.split(",") if x.strip()]
    unknown = [x for x in names if x not in MODELS]
    if unknown or not names:
        print(f"--models 只能取 {list(MODELS)}：{unknown or names}", file=sys.stderr)
        return 2
    from modelscope.hub.snapshot_download import snapshot_download

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "models-record.json"
    record = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    for name in names:
        spec = MODELS[name]
        local = dest / name
        path = Path(snapshot_download(spec["model_id"], revision=args.revision, local_dir=str(local),
                                      ignore_file_pattern=spec.get("ignore")))
        sources = {}
        for extra_id, filename in spec.get("extra", []):
            # 附带文件固定取 master：--revision 只对主仓库生效，附带文件靠 SHA-256 核对
            snapshot_download(extra_id, revision="master", local_dir=str(path), allow_file_pattern=[filename])
            sources[filename] = f"https://www.modelscope.cn/models/{extra_id}"
        files = {}
        for p in sorted(path.rglob("*")):
            # 跳过 ModelScope 的下载临时目录与元数据文件（.msc/.mv/.mdl）；按整名比，别误伤 am.mvn
            if p.is_file() and "._____temp" not in str(p) and p.name not in (".msc", ".mv", ".mdl"):
                rel = str(p.relative_to(path)).replace("\\", "/")
                files[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
                if rel in sources:
                    files[rel]["source"] = sources[rel]
        missing = [k for k in spec["key_files"] if k not in files]
        if missing:
            print(f"{name}: 缺少关键文件 {missing}", file=sys.stderr)
            return 1
        record[name] = {"source": f"https://www.modelscope.cn/models/{spec['model_id']}", "revision": args.revision,
                        "local_dir": str(path), "files": files}
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: record[k] for k in names}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
