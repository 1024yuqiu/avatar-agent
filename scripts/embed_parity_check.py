"""HTTP 向量后端与本地版一致性自检：同一批文本，两边向量逐条比余弦与逐元素最大差，再比双路检索排序。

用法（仓库根目录；本地版要 torch + transformers 和 var/models/bge-small-zh-v1.5，所以在装了 .[voice] 的机器上跑）：
    .venv\\Scripts\\python scripts/embed_parity_check.py --base-url http://127.0.0.1:8090/v1
    .venv\\Scripts\\python scripts/embed_parity_check.py --out var/embed-parity.json

向量服务地址、令牌、模型名默认取配置（KB_EMBED_BASE_URL / KB_EMBED_API_KEY / KB_EMBED_MODEL，环境变量 > .env），
命令行 --base-url / --model 可覆盖；令牌只从配置取，不走命令行。
文本：全部文档块的 search_text（与建索引同一口径）+ 评测集 65 题参考转写加查询前缀（与检索同一口径）。
判定：每条余弦 ≥ 0.999 为过（任务口径）；另报逐元素最大绝对差是否 < 1e-4，以及 65 题 top-k 排序是否逐位相同。
全部通过退出码 0，否则 1。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

MIN_COSINE = 0.999
MAX_ABS_DIFF = 1e-4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", help="向量服务地址（到 /v1 为止）；不填取 KB_EMBED_BASE_URL")
    ap.add_argument("--model", help="向量服务模型名；不填取 KB_EMBED_MODEL")
    ap.add_argument("--out", help="把逐条结果写成 JSON（可选）")
    args = ap.parse_args()

    from avatar_agent.config import load_settings
    from avatar_agent.knowledge.corpus import load_corpus
    from avatar_agent.knowledge.retriever import QUERY_PREFIX, Embedder, HttpEmbedder, HybridRetriever

    s = load_settings()
    base_url = args.base_url or s.kb_embed_base_url
    model = args.model or s.kb_embed_model
    model_dir = s.kb_embed_model_dir
    if not (model_dir / "config.json").is_file():
        print(f"本地模型目录没有模型：{model_dir}（本地版要 var/models/bge-small-zh-v1.5，先跑 fetch_models.py）")
        return 1

    chunks = load_corpus(s.data_dir / "kb")
    qs = json.loads((s.data_dir / "eval" / "questions.json").read_text(encoding="utf-8"))["items"]
    texts = [c.search_text for c in chunks] + [QUERY_PREFIX + x["reference_text"] for x in qs]
    labels = [f"块 {c.chunk_id}" for c in chunks] + [f"问 {x['qid']}" for x in qs]

    t0 = time.perf_counter()
    local = Embedder(model_dir).encode(texts)
    t_local = time.perf_counter() - t0
    http = HttpEmbedder(base_url, s.kb_embed_api_key, model)
    t0 = time.perf_counter()
    remote = http.encode(texts)
    t_http = time.perf_counter() - t0

    rows = []
    for label, a, b in zip(labels, local, remote):
        if len(a) != len(b):
            print(f"[失败] {label} 维度不同：本地 {len(a)}，HTTP {len(b)}")
            return 1
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
        rows.append({"text": label, "cosine": cos, "max_abs_diff": max(abs(x - y) for x, y in zip(a, b)),
                     "local_norm": na, "http_norm": nb})
    worst_cos = min(rows, key=lambda r: r["cosine"])
    worst_diff = max(rows, key=lambda r: r["max_abs_diff"])
    cos_ok = worst_cos["cosine"] >= MIN_COSINE
    diff_ok = worst_diff["max_abs_diff"] < MAX_ABS_DIFF
    print(f"文本 {len(texts)} 条（文档块 {len(chunks)} + 评测题 {len(qs)}，题目加查询前缀），维度 {len(local[0])}")
    print(f"本地版（transformers + torch，{model_dir.name}）{t_local:.1f}s；HTTP 版（{http.url}，模型 {model}）{t_http:.1f}s")
    print(f"[{'通过' if cos_ok else '失败'}] 逐条余弦最小 {worst_cos['cosine']:.9f}（{worst_cos['text']}），门槛 ≥ {MIN_COSINE}")
    print(f"[{'通过' if diff_ok else '未达'}] 逐元素最大绝对差 {worst_diff['max_abs_diff']:.3e}（{worst_diff['text']}），"
          f"参考门槛 < {MAX_ABS_DIFF:g}")

    # 双路检索排序：同一份块向量与查询向量口径，两边 top-k 应逐位相同
    t0 = time.perf_counter()
    r_local = HybridRetriever(s.data_dir / "kb", model_dir)
    r_http = HybridRetriever(s.data_dir / "kb", None, embedder=http)
    same, diffs = 0, []
    for x in qs:
        a = [h.chunk.chunk_id for h in r_local.search(x["reference_text"], s.kb_top_k)]
        b = [h.chunk.chunk_id for h in r_http.search(x["reference_text"], s.kb_top_k)]
        if a == b:
            same += 1
        else:
            diffs.append({"qid": x["qid"], "local": a, "http": b})
    rank_ok = not diffs
    print(f"[{'通过' if rank_ok else '失败'}] 双路检索 top-{s.kb_top_k} 排序逐位相同 {same}/{len(qs)} 题"
          f"（两边都是 {r_local.mode} / {r_http.mode}，{time.perf_counter() - t0:.1f}s）")
    for d in diffs:
        print(f"    {d['qid']}：本地 {d['local']} | HTTP {d['http']}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"base_url": http.url, "model": model, "local_model_dir": model_dir.name,
                                   "n": len(texts), "dim": len(local[0]), "min_cosine": worst_cos["cosine"],
                                   "max_abs_diff": worst_diff["max_abs_diff"], "rank_same": same,
                                   "rank_total": len(qs), "rank_diffs": diffs, "rows": rows},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"逐条结果：{out}")
    ok = cos_ok and rank_ok
    print("一致性自检" + ("通过" if ok else "未通过"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
