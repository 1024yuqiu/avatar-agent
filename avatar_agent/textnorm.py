"""评测与判定共用的中文文本归一化。

CER 与答案要点判定都先过同一套归一化，口径写死在这里：
1. 全角转半角、英文转小写；
2. 中文数字串转阿拉伯数字（「三十」→30、「两次」→2次、「十二小时」→12小时），
   ASR 的逆文本规整（ITN）与参考文本写法不一致时不算错字；
3. 去掉空白与标点（中英文标点、各类引号括号）。
"""

from __future__ import annotations

import re
import unicodedata

_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}
_BIG = {"万": 10_000}
_NUM_RUN = re.compile(r"[零〇一二两三四五六七八九十百千万]+")
# 不当作数字的固定搭配：「一线城市」「统一」「唯一」之类保留原字，避免把词拆坏
_KEEP = ("一线", "统一", "唯一", "一致", "一起", "一下", "一定", "一般", "一律", "一并", "一次性", "一对一", "万一",
         "之一", "一些", "一点", "一旦", "一直", "一样", "进一步", "第一", "百分", "千万")
_PUNCT = re.compile(r"[\s\u3000，。！？；：、,.!?;:'\"“”‘’（）()\[\]【】《》<>{}…—\-_~·`|/\\#*+=&^%$@]+")


def _chinese_to_int(run: str) -> int | None:
    total, section, number = 0, 0, 0
    seen = False
    last_unit = 0  # 上一个单位（十/百/千/万），用于口语省略：「两千五」=2500、「一万二」=12000
    for ch in run:
        if ch in _DIGITS:
            number = _DIGITS[ch]
            seen = True
        elif ch in _UNITS:
            unit = _UNITS[ch]
            section += (number if (number or seen) else 1) * unit
            number, seen, last_unit = 0, False, unit
        elif ch in _BIG:
            section += number
            total += section * _BIG[ch]
            section, number, seen, last_unit = 0, 0, False, _BIG[ch]
        else:
            return None
    if number and last_unit >= 100 and not run[-2:-1] in ("零", "〇"):
        number *= last_unit // 10  # 末位数字直接跟在百/千/万后面，是省略了下一级单位
    return total + section + number


def _convert_run(run: str) -> str:
    # 以百/千/万开头的串前面没有数字（如「3万」里的「万」），不能单独换算，留给后面的「数字+万」规则
    if run[0] in "百千万":
        return run
    # 纯数字字符序列（如「二零二六」）逐位转换；含十百千万的按数值转换
    if all(ch in _DIGITS for ch in run) and len(run) > 1:
        return "".join(str(_DIGITS[ch]) for ch in run)
    value = _chinese_to_int(run)
    return run if value is None else str(value)


def chinese_numerals_to_digits(text: str) -> str:
    protected: list[str] = []

    def protect(m: re.Match[str]) -> str:
        protected.append(m.group(0))
        return f"\x00{len(protected) - 1}\x00"

    text = re.sub("|".join(map(re.escape, sorted(_KEEP, key=len, reverse=True))), protect, text)
    text = _NUM_RUN.sub(lambda m: _convert_run(m.group(0)), text)
    return re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], text)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = chinese_numerals_to_digits(text)
    # 「3万」「1.5万」与「三万」「一万五」统一成阿拉伯数字
    text = re.sub(r"(\d+(?:\.\d+)?)万", lambda m: f"{float(m.group(1)) * 10_000:g}", text)
    # 「9点30分」与「9:30」统一成「9:30」再去标点会丢冒号，这里先统一成「9点30」
    text = re.sub(r"(\d{1,2}):(\d{2})", r"\1点\2", text)
    text = re.sub(r"(\d{1,2})点半", r"\1点30", text)
    text = re.sub(r"(\d{1,2})点(\d{2})分", r"\1点\2", text)
    text = re.sub(r"(?<!\d)0(\d)点", r"\1点", text)
    return _PUNCT.sub("", text)


def edit_distance(ref: str, hyp: str) -> int:
    """字级编辑距离（替换、删除、插入各计 1）。"""
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    """返回 (CER, 编辑数, 参考字数)，两边先归一化。参考为空时 CER 记 0（无字可错）或 1（有插入）。"""
    ref, hyp = normalize(reference), normalize(hypothesis)
    edits = edit_distance(ref, hyp)
    n = len(ref)
    return (edits / n if n else float(bool(hyp))), edits, n
