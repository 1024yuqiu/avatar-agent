"""HTTP 服务（标准库 ThreadingHTTPServer）。

路由：
- GET  /healthz                 健康检查
- GET  /api/interfaces          全部接口契约
- GET  /api/interfaces/<name>   单个接口契约
- GET  /api/demo/states         演示台只读：五状态清单（标签、片段、降级图及其是否存在）
- GET  /api/demo/voice          演示台只读：语音链引擎档位、VAD 参数、对齐阈值、兜底话术、预置语音问题
- GET  /api/demo/scoreboard     演示台只读：成绩单（读 results/eval-summary.json）
- POST /api/<name>              调用接口；unary 返回 JSON 信封，stream 返回 NDJSON（分块传输）
- GET  /assets/...              素材库静态文件
- GET  /...                     演示台静态文件（web/）

只为单机演示设计：默认只监听 127.0.0.1，同源访问，不开 CORS。
"""

from __future__ import annotations

import json
import logging
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote, urlsplit

from . import __version__
from .config import Settings
from .context import ServiceContext, build_context
from .contracts import ErrorCode, ServiceError, error_envelope, ok_envelope
from .demo import build_demo_states, build_demo_voice, build_scoreboard
from .interfaces import InterfaceRegistry, build_registry

log = logging.getLogger("avatar_agent.server")

# 显式声明类型：Windows 上 mimetypes 会读注册表，.js 可能被报成 text/plain，导致 ES 模块加载失败
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
    ".wav": "audio/wav",
    ".ico": "image/x-icon",
}


class AvatarHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], ctx: ServiceContext, registry: InterfaceRegistry):
        super().__init__(addr, _Handler)
        self.ctx = ctx
        self.registry = registry


class _Handler(BaseHTTPRequestHandler):
    server: AvatarHTTPServer
    server_version = f"avatar-agent/{__version__}"
    protocol_version = "HTTP/1.1"  # 分块传输需要 1.1

    # ------------------------------------------------------------ 基础输出

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), fmt % args)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_error_env(self, interface: str, err: ServiceError) -> None:
        self._send_json(err.http_status, error_envelope(interface, err))

    def _send_stream(self, interface: str, events: Iterator[dict[str, Any]]) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Interface", interface)
        self.end_headers()

        def chunk(obj: dict[str, Any]) -> None:
            line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            self.wfile.write(f"{len(line):X}\r\n".encode("ascii") + line + b"\r\n")
            self.wfile.flush()

        try:
            try:
                for event in events:
                    chunk(event)
            except ServiceError as exc:
                chunk({"type": "error", "error": exc.to_dict()})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                raise
            except Exception:  # 流已开始，只能以 error 事件收尾
                log.exception("%s 流式处理出错", interface)
                chunk({"type": "error", "error": ServiceError(ErrorCode.INTERNAL, "服务内部错误").to_dict()})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # 客户端断开 = 打断：关闭生成器，让上游停止生成
            log.info("%s 客户端断开，流已取消", interface)
            self.close_connection = True
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()

    # ------------------------------------------------------------ GET

    def do_GET(self) -> None:  # noqa: N802（标准库命名）
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(200, {"ok": True, "service": "avatar-agent", "version": __version__,
                                  "interfaces": len(self.server.registry.names()),
                                  "avatar_state": self.server.ctx.avatar.machine.state})
            return
        if path == "/api/interfaces":
            specs = self.server.registry.describe()
            self._send_json(200, ok_envelope("list_interfaces", {"count": len(specs), "interfaces": specs}))
            return
        if path == "/api/demo/states":
            try:
                self._send_json(200, ok_envelope("demo_states", build_demo_states(self.server.ctx)))
            except (OSError, ValueError, KeyError):
                log.exception("演示台状态清单读取失败")
                self._send_error_env("demo_states", ServiceError(ErrorCode.INTERNAL, "状态清单读取失败"))
            return
        if path in ("/api/demo/voice", "/api/demo/scoreboard"):
            builder = build_demo_voice if path.endswith("voice") else build_scoreboard
            name = path.rsplit("/", 1)[-1]
            try:
                self._send_json(200, ok_envelope(f"demo_{name}", builder(self.server.ctx)))
            except (OSError, ValueError, KeyError):
                log.exception("演示台 %s 读取失败", name)
                self._send_error_env(f"demo_{name}", ServiceError(ErrorCode.INTERNAL, f"{name} 读取失败"))
            return
        if path.startswith("/api/interfaces/"):
            name = path[len("/api/interfaces/"):]
            try:
                spec = self.server.registry.get(name)
            except ServiceError as exc:
                self._send_error_env(name, exc)
                return
            self._send_json(200, ok_envelope("describe_interface", spec.to_dict()))
            return
        if path.startswith("/api/"):
            self._send_error_env(path[5:], ServiceError(ErrorCode.INVALID_INPUT, "接口调用请用 POST"))
            return
        self._serve_static(path)

    def _serve_static(self, url_path: str) -> None:
        s: Settings = self.server.ctx.settings
        rel = unquote(url_path)
        if rel.startswith("/assets/"):
            root, rel = s.assets_dir, rel[len("/assets/"):]
        else:
            root, rel = s.web_dir, rel.lstrip("/") or "index.html"
        root = root.resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", _CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------ POST

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if not path.startswith("/api/"):
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        name = path[len("/api/"):]
        try:
            if "/" in name:
                raise ServiceError(ErrorCode.UNKNOWN_INTERFACE, f"接口不存在：{name}")
            payload = self._read_json()
            spec = self.server.registry.get(name)
            result = self.server.registry.invoke(name, payload, self.server.ctx)
        except ServiceError as exc:
            self._send_error_env(name, exc)
            return
        except Exception:
            log.exception("%s 处理出错", name)
            self._send_error_env(name, ServiceError(ErrorCode.INTERNAL, "服务内部错误"))
            return
        if spec.mode == "stream":
            self._send_stream(name, result)  # type: ignore[arg-type]
        else:
            self._send_json(200, ok_envelope(name, result))  # type: ignore[arg-type]

    def _read_json(self) -> Any:
        # 只收 application/json：浏览器跨源发这种请求必须先预检，而本服务不开 CORS，预检必败，
        # 这样别的网页没法借用户浏览器调本机接口（如 session_reset）
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self.close_connection = True
            raise ServiceError(ErrorCode.INVALID_INPUT, "Content-Type 必须是 application/json")
        length_raw = self.headers.get("Content-Length")
        if length_raw is None:
            self.close_connection = True
            raise ServiceError(ErrorCode.INVALID_INPUT, "缺少 Content-Length")
        try:
            length = int(length_raw)
        except ValueError:
            self.close_connection = True
            raise ServiceError(ErrorCode.INVALID_INPUT, "Content-Length 不合法") from None
        if length < 0:
            self.close_connection = True  # 负数会让 read(-1) 一直读到断开，绕过体积上限
            raise ServiceError(ErrorCode.INVALID_INPUT, "Content-Length 不能为负")
        limit = self.server.ctx.settings.max_request_bytes
        if length > limit:
            self.close_connection = True  # 请求体没读，连接不能复用
            raise ServiceError(ErrorCode.PAYLOAD_TOO_LARGE, f"请求体超过 {limit} 字节", {"limit": limit})
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServiceError(ErrorCode.INVALID_INPUT, f"请求体不是合法的 UTF-8 JSON：{exc}") from None


def create_server(settings: Settings) -> AvatarHTTPServer:
    ctx = build_context(settings)
    registry = build_registry()
    return AvatarHTTPServer((settings.host, settings.port), ctx, registry)


def serve(settings: Settings) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        stream=sys.stderr)
    httpd = create_server(settings)
    host, port = httpd.server_address[:2]
    # 这一行是冒烟自检识别服务已就绪的标志，格式勿改
    print(f"[avatar-agent] 服务已启动 http://{host}:{port} 接口 {len(httpd.registry.names())} 个",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
