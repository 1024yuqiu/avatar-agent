"""配置加载：读环境变量，缺省取默认值。

优先级：进程环境变量 > 仓库根目录 .env（可用 use_dotenv=False 关闭）> 代码默认值。
.env 只在本机使用、不进仓库；仓库只提交 .env.example（全是假示例值）。

零 GPU 约束在这里硬卡：ASR_DEVICE 只接受 cpu。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
_TABLE_RE = re.compile(r"^[a-z_][a-z0-9_]{0,63}$")


class ConfigError(Exception):
    """配置不合法。problems 列出全部问题，便于一次改完。"""

    def __init__(self, problems: list[str]):
        super().__init__("配置不合法：" + "；".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Settings:
    # 服务
    host: str
    port: int
    max_request_bytes: int
    # 路径（均已解析为绝对路径）
    repo_root: Path
    web_dir: Path
    assets_dir: Path
    data_dir: Path
    log_dir: Path
    state_machine_config: Path
    state_machine_cases: Path
    asset_manifest: Path
    asset_manifest_schema: Path
    # 语音识别（本地 CPU）
    asr_engine: str
    asr_backend: str
    asr_device: str
    asr_model_dir: str
    asr_threads: int
    # 大模型
    llm_provider: str
    llm_base_url: str
    llm_model: str
    llm_price_input_per_1k_tokens: float
    llm_price_output_per_1k_tokens: float
    llm_price_cache_hit_per_1k_tokens: float
    llm_price_offpeak_factor: float
    llm_price_peak_hours: str
    llm_extra_body: str
    llm_timeout_s: float
    # 语音合成（云端）
    tts_provider: str
    tts_base_url: str
    tts_voice: str
    tts_price_per_1k_chars: float
    tts_rate: str
    # 检索
    kb_top_k: int
    kb_embed_model_dir: Path
    kb_embed_backend: str
    kb_embed_base_url: str
    kb_embed_model: str
    kb_min_score: float
    # 数据库语音问答（只读）
    db_engine: str
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_table_allowlist: str
    db_templates: Path
    db_timeout_ms: int
    db_max_rows: int
    # 凭据：不进 repr，不进日志
    llm_api_key: str = field(default="", repr=False)
    tts_api_key: str = field(default="", repr=False)
    kb_embed_api_key: str = field(default="", repr=False)
    db_password: str = field(default="", repr=False)

    @property
    def llm_credentials_present(self) -> bool:
        return bool(self.llm_api_key)

    @property
    def tts_credentials_present(self) -> bool:
        return bool(self.tts_api_key)

    @property
    def asr_model_path(self) -> Path:
        default = "var/models/SenseVoiceSmall-onnx" if self.asr_backend == "onnx" else "var/models/SenseVoiceSmall"
        p = Path(self.asr_model_dir or default)
        return p if p.is_absolute() else (self.repo_root / p).resolve()

    def public_dict(self) -> dict[str, Any]:
        """可打印的配置视图：路径转字符串，凭据只显示是否已设置。"""
        out: dict[str, Any] = {}
        for opt in _OPTIONS:
            value = getattr(self, opt.attr)
            if opt.secret:
                out[opt.env] = "已设置（已隐藏）" if value else "未设置"
            elif isinstance(value, Path):
                out[opt.env] = str(value)
            else:
                out[opt.env] = value
        return out


@dataclass(frozen=True)
class _Opt:
    env: str
    attr: str
    default: str
    kind: str  # str / int / float / path
    description: str
    choices: tuple[str, ...] | None = None
    secret: bool = False
    minimum: float | None = None
    maximum: float | None = None


# 全部可配置项。.env.example 与这里一一对应（冒烟自检会核对）。
_OPTIONS: tuple[_Opt, ...] = (
    _Opt("AVATAR_HOST", "host", "127.0.0.1", "str", "服务监听地址；默认只听本机"),
    _Opt("AVATAR_PORT", "port", "8765", "int", "服务端口；0 表示随机空闲端口", minimum=0, maximum=65535),
    _Opt("AVATAR_MAX_REQUEST_BYTES", "max_request_bytes", str(20 * 1024 * 1024), "int",
         "单个请求体上限（字节）", minimum=1024, maximum=200 * 1024 * 1024),
    _Opt("AVATAR_WEB_DIR", "web_dir", "web", "path", "演示台静态文件目录"),
    _Opt("AVATAR_ASSETS_DIR", "assets_dir", "assets", "path", "素材库目录（对外以 /assets/ 提供）"),
    _Opt("AVATAR_DATA_DIR", "data_dir", "data", "path", "合成文档集与评测题集目录"),
    _Opt("AVATAR_LOG_DIR", "log_dir", "var/logs", "path", "分段日志落盘目录（不进仓库）"),
    _Opt("AVATAR_STATE_MACHINE_CONFIG", "state_machine_config", "web/config/avatar-state-machine.json",
         "path", "前端状态机转移配置"),
    _Opt("AVATAR_STATE_MACHINE_CASES", "state_machine_cases", "web/config/avatar-state-machine.cases.json",
         "path", "状态机时序场景用例"),
    _Opt("AVATAR_ASSET_MANIFEST", "asset_manifest", "assets/avatar/manifest.json", "path", "素材清单"),
    _Opt("AVATAR_ASSET_MANIFEST_SCHEMA", "asset_manifest_schema", "assets/avatar/manifest.schema.json",
         "path", "素材清单 schema"),
    _Opt("ASR_ENGINE", "asr_engine", "stub", "str",
         "语音识别引擎；stub=桩，sensevoice=SenseVoice-Small 本地 CPU 推理", choices=("stub", "sensevoice")),
    _Opt("ASR_BACKEND", "asr_backend", "torch", "str",
         "SenseVoice 推理后端；torch=FunASR + PyTorch（默认），onnx=官方 int8 量化 ONNX（onnxruntime，不装 torch，"
         "小内存部署机用）；只在 ASR_ENGINE=sensevoice 时生效", choices=("torch", "onnx")),
    _Opt("ASR_DEVICE", "asr_device", "cpu", "str", "推理设备；运行时零 GPU，只许 cpu", choices=("cpu",)),
    _Opt("ASR_MODEL_DIR", "asr_model_dir", "", "str",
         "SenseVoice 模型本地目录；留空时 torch 后端取 var/models/SenseVoiceSmall、onnx 后端取 "
         "var/models/SenseVoiceSmall-onnx（scripts/voice/fetch_models.py 下载）"),
    _Opt("ASR_THREADS", "asr_threads", "4", "int", "ASR 推理用的 CPU 线程数", minimum=1, maximum=64),
    _Opt("LLM_PROVIDER", "llm_provider", "stub", "str",
         "大模型接口；stub=桩，openai_compatible=OpenAI 兼容 /chat/completions 流式接口",
         choices=("stub", "openai_compatible")),
    _Opt("LLM_BASE_URL", "llm_base_url", "https://llm.example.invalid/v1", "str", "大模型接口地址"),
    _Opt("LLM_MODEL", "llm_model", "example-chat-model", "str", "大模型名称"),
    _Opt("LLM_API_KEY", "llm_api_key", "", "str", "大模型凭据；只走环境变量", secret=True),
    _Opt("LLM_PRICE_INPUT_PER_1K_TOKENS", "llm_price_input_per_1k_tokens", "0", "float",
         "输入 token 单价（元/千 token），用于每问成本折算；LLM_PROVIDER≠stub 时与输出单价不许都为 0", minimum=0),
    _Opt("LLM_PRICE_OUTPUT_PER_1K_TOKENS", "llm_price_output_per_1k_tokens", "0", "float",
         "输出 token 单价（元/千 token）", minimum=0),
    _Opt("LLM_PRICE_CACHE_HIT_PER_1K_TOKENS", "llm_price_cache_hit_per_1k_tokens", "0", "float",
         "输入 token 缓存命中单价（元/千 token）；接口不报缓存命中时全部按 LLM_PRICE_INPUT 计", minimum=0),
    _Opt("LLM_PRICE_OFFPEAK_FACTOR", "llm_price_offpeak_factor", "1", "float",
         "非高峰时段价格系数（0.5=半价）；LLM_PRICE_PEAK_HOURS 为空时不分时段", minimum=0, maximum=1),
    _Opt("LLM_PRICE_PEAK_HOURS", "llm_price_peak_hours", "", "str",
         "高峰时段，格式「UTC偏移|星期|时段」，如 +08:00|1-5|09-12,14-18；空=全天同价"),
    _Opt("LLM_EXTRA_BODY", "llm_extra_body", "", "str", "附加到请求体的 JSON 对象（如关闭思考模式）；空=不加"),
    _Opt("LLM_TIMEOUT_S", "llm_timeout_s", "30", "float", "LLM 连接与流式读取超时（秒）", minimum=1, maximum=300),
    _Opt("TTS_PROVIDER", "tts_provider", "stub", "str",
         "语音合成接口；stub=桩，edge=微软 Edge 在线朗读（云端流式、免费），cloud=需凭据的商用云 TTS（备接，未实现）",
         choices=("stub", "edge", "cloud")),
    _Opt("TTS_BASE_URL", "tts_base_url", "https://tts.example.invalid", "str", "云端 TTS 接口地址"),
    _Opt("TTS_VOICE", "tts_voice", "example-voice", "str", "TTS 音色名"),
    _Opt("TTS_API_KEY", "tts_api_key", "", "str", "云端 TTS 凭据；只走环境变量", secret=True),
    _Opt("TTS_PRICE_PER_1K_CHARS", "tts_price_per_1k_chars", "0", "float",
         "TTS 单价（元/千字符），用于每问成本折算", minimum=0),
    _Opt("TTS_RATE", "tts_rate", "+0%", "str", "TTS 语速（edge 格式，如 +10%）"),
    _Opt("KB_TOP_K", "kb_top_k", "5", "int", "检索默认返回片段数", minimum=1, maximum=20),
    _Opt("KB_EMBED_MODEL_DIR", "kb_embed_model_dir", "var/models/bge-small-zh-v1.5", "path",
         "检索向量路的句向量模型目录（CPU 推理）；目录不存在时只走关键词路。只在 KB_EMBED_BACKEND=local 时用"),
    _Opt("KB_EMBED_BACKEND", "kb_embed_backend", "local", "str",
         "检索向量路后端；local=本进程用 transformers + torch 加载 KB_EMBED_MODEL_DIR（默认）；"
         "http=调 OpenAI 形状的向量服务 POST {KB_EMBED_BASE_URL}/embeddings（同一 bge-small-zh-v1.5 权重），"
         "本进程不导入 torch，小内存部署机用", choices=("local", "http")),
    _Opt("KB_EMBED_BASE_URL", "kb_embed_base_url", "https://embed.example.invalid/v1", "str",
         "向量服务地址（到 /v1 为止，请求发到其下 /embeddings）；只在 KB_EMBED_BACKEND=http 时用"),
    _Opt("KB_EMBED_API_KEY", "kb_embed_api_key", "", "str",
         "向量服务 Bearer 令牌；服务不校验令牌时留空。只走环境变量或 .env", secret=True),
    _Opt("KB_EMBED_MODEL", "kb_embed_model", "bge-small-zh-v1.5", "str",
         "向量服务的模型名（请求体 model 字段）；须与本地版同一份 bge-small-zh-v1.5 权重，向量才与本地版一致"),
    _Opt("KB_MIN_SCORE", "kb_min_score", "0", "float",
         "拒答门槛：检索最高分（向量余弦或归一化 BM25）低于它直接兜底、不调 LLM", minimum=0, maximum=1),
    _Opt("DB_ENGINE", "db_engine", "off", "str", "数据库问答引擎；off=不开，mysql / postgresql=只读连接示例库",
         choices=("off", "mysql", "postgresql")),
    _Opt("DB_HOST", "db_host", "127.0.0.1", "str", "数据库地址"),
    _Opt("DB_PORT", "db_port", "0", "int", "数据库端口；0=引擎默认（MySQL 3306 / PostgreSQL 5432）",
         minimum=0, maximum=65535),
    _Opt("DB_NAME", "db_name", "yushan_demo", "str", "示例库库名"),
    _Opt("DB_USER", "db_user", "yushan_ro", "str", "只读账号（只授白名单表的 SELECT）"),
    _Opt("DB_PASSWORD", "db_password", "", "str", "只读账号口令；只走环境变量或 .env", secret=True),
    _Opt("DB_TABLE_ALLOWLIST", "db_table_allowlist",
         "demo_department,demo_employee,demo_leave_balance,demo_expense_claim,demo_meeting_room", "str",
         "白名单表（逗号分隔）；模板 SQL 只许查这些表"),
    _Opt("DB_TEMPLATES", "db_templates", "data/db/templates.json", "path", "问答模板文件"),
    _Opt("DB_TIMEOUT_MS", "db_timeout_ms", "3000", "int", "连接与单条查询超时（毫秒）", minimum=200, maximum=30000),
    _Opt("DB_MAX_ROWS", "db_max_rows", "20", "int", "单次查询最多取回行数", minimum=1, maximum=200),
)


def option_names() -> list[str]:
    return [opt.env for opt in _OPTIONS]


def secret_option_names() -> list[str]:
    return [opt.env for opt in _OPTIONS if opt.secret]


def parse_dotenv(text: str) -> dict[str, str]:
    """解析 .env：KEY=VALUE，# 开头为注释，值两侧的成对引号会去掉。"""
    result: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            raise ConfigError([f".env 第 {lineno} 行缺少等号：{raw!r}"])
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result[key] = value
    return result


def _convert(opt: _Opt, raw: str, repo_root: Path, problems: list[str]) -> Any:
    try:
        if opt.kind == "int":
            value: Any = int(raw)
        elif opt.kind == "float":
            value = float(raw)
        elif opt.kind == "path":
            p = Path(raw)
            return p if p.is_absolute() else (repo_root / p).resolve()
        else:
            value = raw
    except ValueError:
        problems.append(f"{opt.env}={raw!r} 不是合法的 {opt.kind}")
        return None
    if opt.choices is not None and value not in opt.choices:
        problems.append(f"{opt.env}={raw!r} 不在可选值 {list(opt.choices)} 内")
    if opt.minimum is not None and value < opt.minimum:
        problems.append(f"{opt.env}={raw!r} 小于下限 {opt.minimum}")
    if opt.maximum is not None and value > opt.maximum:
        problems.append(f"{opt.env}={raw!r} 大于上限 {opt.maximum}")
    return value


def load_settings(
    environ: Mapping[str, str] | None = None,
    *,
    use_dotenv: bool = True,
    dotenv_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    overrides: Mapping[str, str] | None = None,
) -> Settings:
    """组装配置。overrides 优先级最高（命令行参数用）。"""
    env = dict(os.environ if environ is None else environ)
    merged: dict[str, str] = {}
    if use_dotenv:
        path = dotenv_path or (repo_root / ".env")
        if path.is_file():
            merged.update(parse_dotenv(path.read_text(encoding="utf-8")))
    merged.update({k: v for k, v in env.items() if k in option_names()})
    if overrides:
        merged.update(overrides)

    problems: list[str] = []
    values: dict[str, Any] = {}
    for opt in _OPTIONS:
        raw = merged.get(opt.env, opt.default)
        values[opt.attr] = _convert(opt, raw, repo_root, problems)
    allow = [x.strip() for x in str(values.get("db_table_allowlist") or "").split(",")]
    if not all(_TABLE_RE.match(x) for x in allow):
        problems.append(f"DB_TABLE_ALLOWLIST 只许小写表名（字母、数字、下划线），逗号分隔：{values.get('db_table_allowlist')!r}")
    if values.get("tts_provider") == "edge" and not re.match(r"^[a-z]{2,3}-[A-Z]{2}(-[A-Za-z]+)?-[A-Za-z]+Neural$",
                                                              str(values.get("tts_voice") or "")):
        problems.append(f"TTS_PROVIDER=edge 时 TTS_VOICE 要写 Edge 音色名（如 zh-CN-XiaoxiaoNeural）：{values.get('tts_voice')!r}")
    if values.get("llm_provider") == "openai_compatible" and values.get("llm_api_key") \
            and values.get("llm_price_input_per_1k_tokens") == 0 and values.get("llm_price_output_per_1k_tokens") == 0:
        # 单价默认 0，.env.example 里也是 0：接了真实 LLM 却没填单价时，每问成本会静默记 0（踩坑流水 #17）。
        # 只在配了凭据（真会调用）时卡；没凭据时照旧由 kb_answer 报 CREDENTIALS_MISSING
        problems.append("LLM_PROVIDER 接了真实大模型，但 LLM_PRICE_INPUT_PER_1K_TOKENS 与 LLM_PRICE_OUTPUT_PER_1K_TOKENS 都是 0："
                        "每问成本会全记 0。按所用模型官方价填写（README「成本口径」）")
    url = str(values.get("kb_embed_base_url") or "")
    m = re.match(r"^(https?)://([^/\s:]+|\[[^\]]+\])", url)
    if values.get("kb_embed_backend") == "http":
        host = m.group(2).strip("[]").lower() if m else ""
        if not m:
            problems.append(f"KB_EMBED_BACKEND=http 时 KB_EMBED_BASE_URL 要写 http(s):// 地址：{url!r}")
        elif m.group(1) == "http" and not (host in ("localhost", "::1") or host.startswith("127.")):
            problems.append(f"KB_EMBED_BASE_URL 不是本机地址时要用 https://（令牌与检索文本不走明文）：{url!r}")
    extra = str(values.get("llm_extra_body") or "").strip()
    if extra:
        try:
            if not isinstance(json.loads(extra), dict):
                raise ValueError
        except ValueError:
            problems.append(f"LLM_EXTRA_BODY 必须是 JSON 对象：{extra!r}")
    peak = str(values.get("llm_price_peak_hours") or "").strip()
    if peak:
        from .pricing import PeakHoursError, parse_peak_hours

        try:
            parse_peak_hours(peak)
        except PeakHoursError as exc:
            problems.append(f"LLM_PRICE_PEAK_HOURS 格式不对：{exc}")
    if problems:
        raise ConfigError(problems)
    return Settings(repo_root=repo_root, **values)
