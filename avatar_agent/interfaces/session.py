"""session_reset：清会话上下文并把状态机拉回待机（演示前一键恢复干净状态）。"""

from __future__ import annotations

from typing import Any

from .registry import Field, InterfaceSpec
from ..contracts import ErrorCode


def _handler(ctx: Any, p: dict[str, Any]) -> dict[str, Any]:
    old_id, new_id, cleared = ctx.sessions.reset()
    ctx.avatar.reset()
    return {
        "previous_session_id": old_id,
        "session_id": new_id,
        "cleared_turns": cleared,
        "avatar_state": ctx.avatar.machine.state,
        "documents_reset": False,
        "is_stub": False,
    }


SPEC = InterfaceSpec(
    name="session_reset",
    summary="清空会话上下文、换新会话 id、状态机回待机",
    mode="unary",
    inputs=(),
    outputs=(
        Field("previous_session_id", "string", required=True, description="被清掉的会话 id"),
        Field("session_id", "string", required=True, description="新会话 id"),
        Field("cleared_turns", "integer", required=True, description="清掉的轮数"),
        Field("avatar_state", "string", required=True, description="重置后状态，恒为 idle"),
        Field("documents_reset", "boolean", required=True,
              description="是否同时把文档集恢复到初始版本（第四期一键重置补上，现为 false）"),
        Field("is_stub", "boolean", required=True, description="是否桩结果"),
    ),
    errors=(ErrorCode.INTERNAL,),
    handler=_handler,
    example_input={},
    implementation="真实逻辑：清进程内会话与影子状态机；文档集重置第四期补",
    notes="任务书表中本接口无入参；单会话演示形态，不需要指定会话。",
)
