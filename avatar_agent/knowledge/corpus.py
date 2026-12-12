"""合成文档集的读取与切分。

切分口径：按二级标题（## ）分节，节内按段落累积到约 MAX_CHARS 字一块；文件开头的元信息表单独成块。
每块记 doc_name（文件名）、doc_title（一级标题）、section（节标题）、chunk_id（<文件编号前缀>#<序号>）、
text（原文，出处栏显示）。检索用的文本另加「标题 / 节标题」前缀，让「VPN 锁定」这类问法也能对上节名。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 360


@dataclass(frozen=True)
class Chunk:
    doc_name: str
    doc_title: str
    section: str
    chunk_id: str
    text: str

    @property
    def search_text(self) -> str:
        return f"{self.doc_title} {self.section}\n{self.text}"


def _clean(line: str) -> str:
    line = line.strip()
    if line.startswith("|") and set(line) <= set("|-: "):
        return ""
    if line.startswith("> 数据均为虚构"):
        return ""
    return line


def split_document(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8").splitlines()
    title = next((ln[2:].strip() for ln in raw if ln.startswith("# ")), path.stem)
    prefix = path.name.split("-", 1)[0]
    sections: list[tuple[str, list[str]]] = [("文件信息", [])]
    for line in raw:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
            continue
        cleaned = _clean(line)
        if cleaned:
            sections[-1][1].append(cleaned)
    chunks: list[Chunk] = []
    for section, lines in sections:
        buf: list[str] = []
        size = 0
        for ln in lines:
            if buf and size + len(ln) > MAX_CHARS:
                chunks.append(Chunk(path.name, title, section, f"{prefix}#{len(chunks)}", "\n".join(buf)))
                buf, size = [], 0
            buf.append(ln)
            size += len(ln)
        if buf:
            chunks.append(Chunk(path.name, title, section, f"{prefix}#{len(chunks)}", "\n".join(buf)))
    return chunks


def load_corpus(kb_dir: Path) -> list[Chunk]:
    files = sorted(p for p in kb_dir.glob("*.md") if re.match(r"^\d{2}-", p.name))
    out: list[Chunk] = []
    for p in files:
        out.extend(split_document(p))
    return out
