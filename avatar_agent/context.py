"""服务上下文：把配置、会话、影子状态机等运行期对象打包传给接口 handler。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from .config import ConfigError, Settings
from .sessions import SessionStore
from .statemachine import AvatarStateMachine, StateMachineConfig, load_state_machine_config


class AvatarStateService:
    """后端影子状态机：与前端读同一份转移配置，用服务端单调时钟计时，加锁供多线程调用。"""

    def __init__(self, cfg: StateMachineConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.machine = AvatarStateMachine(cfg, start_ms=0)

    def now_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000)

    def reset(self) -> None:
        # 时钟不归零：server_time_ms 在整个服务进程内单调递增，日志时间线不会倒退
        with self._lock:
            self.machine = AvatarStateMachine(self.cfg, start_ms=self.now_ms())

    @property
    def lock(self) -> threading.Lock:
        return self._lock


@dataclass
class ServiceContext:
    settings: Settings
    sessions: SessionStore
    avatar: AvatarStateService
    db: Any = None  # DbQA；DB_ENGINE=off 时为 None
    answerer: Any = None  # knowledge.answerer.DocAnswerer；LLM_PROVIDER=stub 时为 None
    asr: Any = None  # voice.asr_sensevoice.SenseVoiceEngine（ASR_BACKEND=onnx 时为 voice.asr_sensevoice_onnx.SenseVoiceOnnxEngine，接口相同）；ASR_ENGINE=stub 时为 None


def build_context(settings: Settings) -> ServiceContext:
    sm_cfg = load_state_machine_config(settings.state_machine_config)
    db = None
    if settings.db_engine != "off":
        from .db.qa import DbQA
        from .db.templates import TemplateConfigError

        try:
            db = DbQA.from_settings(settings)
        except TemplateConfigError as exc:
            raise ConfigError(exc.problems) from None
    answerer = None
    if settings.llm_provider != "stub" and settings.llm_credentials_present:
        from .contracts import ServiceError
        from .knowledge.answerer import build_answerer

        try:
            answerer = build_answerer(settings)  # 启动时建索引（含向量路模型加载，或 HTTP 向量服务算块向量）
        except ServiceError as exc:  # KB_EMBED_BACKEND=http 时向量服务连不上、令牌不对或应答不合契约
            raise ConfigError([f"检索向量路（KB_EMBED_BACKEND={settings.kb_embed_backend}，"
                               f"{settings.kb_embed_base_url}）：{exc.message}"
                               + (f"（{exc.details}）" if exc.details else "")]) from None
    asr = None
    if settings.tts_provider == "edge":
        from .voice.tts_edge import get_pool

        get_pool().warm()  # 启动时先建好热连接，首问不背 WebSocket 建连开销
    if settings.asr_engine == "sensevoice":
        from .contracts import ServiceError

        if settings.asr_backend == "onnx":
            from .voice.asr_sensevoice_onnx import get_engine
        else:
            from .voice.asr_sensevoice import get_engine

        try:
            asr = get_engine(settings.asr_model_path, settings.asr_threads)  # 启动时加载并预热
        except ServiceError as exc:
            raise ConfigError([exc.message]) from None
    return ServiceContext(settings=settings, sessions=SessionStore(), avatar=AvatarStateService(sm_cfg), db=db,
                          answerer=answerer, asr=asr)
