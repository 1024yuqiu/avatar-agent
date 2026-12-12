"""接口契约公共件：统一返回信封、错误码目录、业务异常。

所有内部接口（进程内调用与 HTTP 调用）共用同一套形态：
- 一次性返回（unary）：{"ok": true, "interface": 名称, "data": {...}}
- 出错：{"ok": false, "interface": 名称, "error": {"code", "message", "retryable", "details"}}
- 流式返回（stream）：逐行 JSON（NDJSON），每行带 "type"；最后一行是终止事件
  （done / refusal / error 之一）。流开始前就能发现的错误按「出错」信封直接返回。
"""

from __future__ import annotations

from typing import Any


class ErrorCode:
    """错误码常量。新增错误码必须同时登记到 ERROR_CATALOG。"""

    INVALID_INPUT = "INVALID_INPUT"
    UNKNOWN_INTERFACE = "UNKNOWN_INTERFACE"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    AUDIO_FORMAT_UNSUPPORTED = "AUDIO_FORMAT_UNSUPPORTED"
    AUDIO_EMPTY = "AUDIO_EMPTY"
    AUDIO_TOO_LONG = "AUDIO_TOO_LONG"
    AUDIO_PATH_FORBIDDEN = "AUDIO_PATH_FORBIDDEN"
    AUDIO_NOT_FOUND = "AUDIO_NOT_FOUND"
    ENGINE_NOT_IMPLEMENTED = "ENGINE_NOT_IMPLEMENTED"
    CREDENTIALS_MISSING = "CREDENTIALS_MISSING"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    UPSTREAM_TIMEOUT = "UPSTREAM_TIMEOUT"
    INDEX_NOT_READY = "INDEX_NOT_READY"
    UNKNOWN_STATE = "UNKNOWN_STATE"
    UNKNOWN_EVENT = "UNKNOWN_EVENT"
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    QUESTION_SET_NOT_FOUND = "QUESTION_SET_NOT_FOUND"
    DB_UNAVAILABLE = "DB_UNAVAILABLE"
    INTERNAL = "INTERNAL"


# 错误码 → (HTTP 状态码, 是否值得重试, 含义)
ERROR_CATALOG: dict[str, tuple[int, bool, str]] = {
    ErrorCode.INVALID_INPUT: (400, False, "入参缺失、类型不符或取值越界"),
    ErrorCode.UNKNOWN_INTERFACE: (404, False, "接口名不存在"),
    ErrorCode.PAYLOAD_TOO_LARGE: (413, False, "请求体超过上限"),
    ErrorCode.AUDIO_FORMAT_UNSUPPORTED: (400, False, "音频不是约定格式（WAV PCM16）"),
    ErrorCode.AUDIO_EMPTY: (400, False, "音频没有采样"),
    ErrorCode.AUDIO_TOO_LONG: (400, False, "音频超过单问时长上限"),
    ErrorCode.AUDIO_PATH_FORBIDDEN: (403, False, "音频路径不在允许目录内"),
    ErrorCode.AUDIO_NOT_FOUND: (404, False, "音频文件不存在"),
    ErrorCode.ENGINE_NOT_IMPLEMENTED: (501, False, "配置选了尚未接入的引擎（第二期接入）"),
    ErrorCode.CREDENTIALS_MISSING: (503, False, "云端服务凭据未配置"),
    ErrorCode.UPSTREAM_ERROR: (502, True, "上游服务（LLM/TTS）返回错误"),
    ErrorCode.UPSTREAM_TIMEOUT: (504, True, "上游服务超时"),
    ErrorCode.INDEX_NOT_READY: (503, True, "知识库索引未建好"),
    ErrorCode.UNKNOWN_STATE: (400, False, "目标状态不在五状态之内"),
    ErrorCode.UNKNOWN_EVENT: (400, False, "事件名未在状态机配置中声明"),
    ErrorCode.SESSION_NOT_FOUND: (404, False, "会话不存在或已被重置"),
    ErrorCode.QUESTION_SET_NOT_FOUND: (404, False, "评测题集不存在"),
    ErrorCode.DB_UNAVAILABLE: (503, True, "示例库连不上、驱动未装或查询出错"),
    ErrorCode.INTERNAL: (500, False, "服务内部错误"),
}


class ServiceError(Exception):
    """接口层业务异常，携带错误码；由注册表与 HTTP 层统一转成出错信封。"""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        if code not in ERROR_CATALOG:
            raise ValueError(f"未登记的错误码：{code}")
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.http_status, self.retryable, _ = ERROR_CATALOG[code]

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }


def ok_envelope(interface: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "interface": interface, "data": data}


def error_envelope(interface: str, err: ServiceError) -> dict[str, Any]:
    return {"ok": False, "interface": interface, "error": err.to_dict()}
