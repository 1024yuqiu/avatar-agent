"""会话存储（进程内、单会话演示形态）。

会话上下文放服务端，前端只带 session_id：避免前端回传历史被篡改或串话，
也让 session_reset 一处清干净。演示台同一时刻只有一个活动会话。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any


def _new_id() -> str:
    return "s-" + uuid.uuid4().hex[:12]


@dataclass
class Turn:
    turn_id: str
    question: str
    answer: str
    refused: bool


@dataclass
class _Session:
    session_id: str
    turns: list[Turn] = field(default_factory=list)


class SessionStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session = _Session(_new_id())

    @property
    def current_id(self) -> str:
        with self._lock:
            return self._session.session_id

    def resolve(self, session_id: str | None) -> str:
        """不给 session_id 就用当前会话；给了但不是当前会话返回空串，由调用方报 SESSION_NOT_FOUND。"""
        with self._lock:
            if session_id is None or session_id == self._session.session_id:
                return self._session.session_id
            return ""

    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            if session_id != self._session.session_id:
                return []
            return [t.__dict__.copy() for t in self._session.turns]

    def append(self, session_id: str, question: str, answer: str, refused: bool) -> str:
        with self._lock:
            if session_id != self._session.session_id:
                return ""
            turn_id = f"t-{len(self._session.turns) + 1:03d}"
            self._session.turns.append(Turn(turn_id, question, answer, refused))
            return turn_id

    def reset(self) -> tuple[str, str, int]:
        """清空并换新会话，返回 (旧 id, 新 id, 清掉的轮数)。"""
        with self._lock:
            old = self._session
            self._session = _Session(_new_id())
            return old.session_id, self._session.session_id, len(old.turns)
