"""答对判定（程序化、可复跑，不调 LLM 裁判）。

口径：
- 有答案题（answerable）：未拒答，且题目登记的每个要点都命中（要点内多种写法命中任一即可），才算答对。
  比对前答句与要点都过 textnorm.normalize（全半角、大小写、中文数字转阿拉伯数字、去标点）；
  要点以数字开头或结尾时，答句里该处前后不许紧挨别的数字（「3次」不命中「13次」）。
  被拒答（误兜底）算答错。
- 文档外题（out_of_scope）：以拒答结束才算答对（即正确兜底）；给出任何答句都算答错。
- 链路出错（ASR 失败、LLM/TTS 报错）与 ASR 没听清（空文本）一律算答错，单独计数；文档外题没听清也不算正确兜底。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..textnorm import normalize


def _contains(text: str, needle: str) -> bool:
    """子串命中，但数字不许粘连：「3次」不算命中「13次」，「80」不算命中「180」或「800」。"""
    if not needle:
        return False
    pat = re.escape(needle)
    if needle[0].isdigit():
        pat = r"(?<!\d)" + pat
    if needle[-1].isdigit():
        pat += r"(?!\d)"
    return re.search(pat, text) is not None


@dataclass(frozen=True)
class Verdict:
    correct: bool
    reason: str
    hit_points: int
    total_points: int


def judge(item: dict[str, Any], answer_text: str, refused: bool, errored: bool = False) -> Verdict:
    points: list[list[str]] = item.get("key_points") or []
    if errored:
        return Verdict(False, "链路出错", 0, len(points))
    if item["kind"] == "out_of_scope":
        if refused:
            return Verdict(True, "正确兜底", 0, 0)
        return Verdict(False, "文档外题没有兜底，给出了答句", 0, 0)
    if refused:
        return Verdict(False, "有答案题被误兜底", 0, len(points))
    ans = normalize(answer_text)
    missed: list[str] = []
    hit = 0
    for variants in points:
        if any(_contains(ans, normalize(v)) for v in variants):
            hit += 1
        else:
            missed.append("/".join(variants))
    if missed:
        return Verdict(False, "缺要点：" + "；".join(missed), hit, len(points))
    return Verdict(True, "要点全中", hit, len(points))
