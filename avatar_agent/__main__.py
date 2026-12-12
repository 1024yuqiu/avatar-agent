"""命令行入口：python -m avatar_agent <命令>

  serve            启动服务（演示台 + 内部接口）
  list-interfaces  列出 7 个内部接口及其契约（不启动服务）
  check-config     校验运行配置、状态机转移配置（含时序用例）与素材清单
  db-check         连示例库做只读核查（数据库语音问答，需 DB_ENGINE=mysql/postgresql）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError, load_settings


def _settings(args: argparse.Namespace):
    overrides = {}
    if getattr(args, "host", None):
        overrides["AVATAR_HOST"] = args.host
    if getattr(args, "port", None) is not None:
        overrides["AVATAR_PORT"] = str(args.port)
    env_file = Path(args.env_file).resolve() if getattr(args, "env_file", None) else None
    if env_file is not None and not env_file.is_file():
        raise ConfigError([f"--env-file 指向的文件不存在：{env_file}"])
    return load_settings(use_dotenv=not args.no_dotenv or env_file is not None, dotenv_path=env_file,
                         overrides=overrides)


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    serve(_settings(args))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from .interfaces import build_registry

    specs = build_registry().describe()
    if args.json:
        print(json.dumps(specs, ensure_ascii=False, indent=2))
        return 0
    print(f"内部接口 {len(specs)} 个：")
    for s in specs:
        ins = ", ".join(f"{f['name']}{'' if f['required'] else '?'}:{f['type']}" for f in s["inputs"]) or "—"
        if s["mode"] == "unary":
            outs = ", ".join(f["name"] for f in s["outputs"])
        else:
            outs = " | ".join(e["type"] + ("(终止)" if e["terminal"] else "") for e in s["stream_events"])
        errs = ", ".join(e["code"] for e in s["errors"])
        print(f"- {s['name']} [{s['mode']}] {s['summary']}")
        print(f"    入参：{ins}")
        print(f"    出参：{outs}")
        print(f"    错误：{errs}")
        print(f"    实现：{s['implementation']}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from .manifest import ManifestError, load_manifest, manifest_summary
    from .statemachine import StateMachineConfigError, load_cases, load_state_machine_config, run_cases

    settings = _settings(args)
    print("运行配置：通过")
    try:
        sm = load_state_machine_config(settings.state_machine_config)
    except StateMachineConfigError as exc:
        print(exc)
        return 1
    print(f"状态机转移配置：通过 {sm.summary()}")
    results = run_cases(sm, load_cases(settings.state_machine_cases))
    failed = [r for r in results if not r.passed]
    print(f"时序场景用例：{len(results) - len(failed)}/{len(results)} 通过")
    for r in failed:
        print(f"  [失败] {r.name}：{r.detail}")
    try:
        manifest = load_manifest(settings.asset_manifest, settings.asset_manifest_schema, settings.repo_root, sm)
    except ManifestError as exc:
        print(exc)
        return 1
    print(f"素材清单：通过 {manifest_summary(manifest)}")
    return 1 if failed else 0


def cmd_db_check(args: argparse.Namespace) -> int:
    """连示例库做只读核查，并可选问一句。"""
    from .db.connector import DbUnavailable, privilege_report
    from .db.qa import DbQA
    from .db.templates import TemplateConfigError

    settings = _settings(args)
    if settings.db_engine == "off":
        print("DB_ENGINE=off：数据库问答未开启（用 --env-file var/db/<引擎>/app.env 或设 DB_* 环境变量）")
        return 1
    try:
        qa = DbQA.from_settings(settings)
    except TemplateConfigError as exc:
        print(exc)
        return 1
    assert qa is not None
    print(f"模板：通过，{len(qa.tset.templates)} 条（{', '.join(t.id for t in qa.tset.templates)}）")
    print(f"白名单表：{', '.join(sorted(qa.cfg.allowlist))}")
    try:
        rep = privilege_report(qa.cfg)
    except DbUnavailable as exc:
        print(f"连接失败：{exc}")
        return 1
    print(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
    if not rep["read_only"]:
        print("只读核查不通过：账号带非 SELECT 权限或会话不是只读")
        return 1
    print(f"只读核查：通过（{qa.cfg.label} {qa.cfg.user}@{qa.cfg.host}:{qa.cfg.port}/{qa.cfg.database}）")
    for q in args.ask or ():
        route = qa.route(q)
        if route is None:
            print(f"问：{q}\n  → 不是数据库问题，交回文档问答")
        elif route.kind == "refuse":
            print(f"问：{q}\n  → 拒答（{route.reason}）：{route.say}")
        else:
            ans = qa.answer(route)
            print(f"问：{q}\n  → 模板 {ans.template_id}，表 {', '.join(ans.tables)}，{ans.row_count} 行，"
                  f"{ans.elapsed_ms} ms\n  答：{''.join(ans.sentences)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m avatar_agent", description="AI 数字人语音问答（作品 C）")
    parser.add_argument("--no-dotenv", action="store_true", help="不读仓库根目录的 .env")
    parser.add_argument("--env-file", help="改读指定的 env 文件（代替仓库根目录的 .env），如 var/db/mysql/app.env")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_serve = sub.add_parser("serve", help="启动服务")
    p_serve.add_argument("--host", help="覆盖 AVATAR_HOST")
    p_serve.add_argument("--port", type=int, help="覆盖 AVATAR_PORT；0=随机空闲端口")
    p_serve.set_defaults(func=cmd_serve)
    p_list = sub.add_parser("list-interfaces", help="列出内部接口契约")
    p_list.add_argument("--json", action="store_true", help="输出完整 JSON 契约")
    p_list.set_defaults(func=cmd_list)
    p_check = sub.add_parser("check-config", help="校验配置、状态机与素材清单")
    p_check.set_defaults(func=cmd_check)
    p_db = sub.add_parser("db-check", help="连示例库做只读核查（可附 --ask 问题）")
    p_db.add_argument("--ask", action="append", help="顺带问一句（可重复）")
    p_db.set_defaults(func=cmd_db_check)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
