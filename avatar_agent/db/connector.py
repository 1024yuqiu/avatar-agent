"""MySQL / PostgreSQL 只读连接。

驱动按需导入（PyMySQL、pg8000，均为纯 Python），没开数据库问答时整个包零第三方依赖。
每次查询新开连接、会话级设只读与语句超时、执行一条已过闸门的模板 SQL、回滚、关闭：
- 只读靠三层：数据库账号只授了白名单表的 SELECT（见 scripts/db/demo_db.py 的 readonly_sql）；
  会话设 READ ONLY 事务；应用层闸门只放行单条 SELECT。
- 参数一律交给驱动绑定（DB-API format 风格 %s），SQL 文本里不拼任何用户输入。
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .guard import GuardedSql

log = logging.getLogger("avatar_agent.db")
_MYSQL_GRANT_RE = re.compile(r"^GRANT (.+?) ON (\S+) TO ", re.I)

DEFAULT_PORTS = {"mysql": 3306, "postgresql": 5432, "sqlite": 0}
ENGINE_LABELS = {"mysql": "MySQL", "postgresql": "PostgreSQL", "sqlite": "SQLite"}


class DbUnavailable(Exception):
    """驱动没装、连不上或执行出错。message 给日志看，不含凭据。"""


@dataclass(frozen=True)
class DbConfig:
    engine: str
    host: str
    port: int
    database: str
    user: str
    allowlist: frozenset[str]
    timeout_ms: int
    max_rows: int
    password: str = field(default="", repr=False)

    @property
    def label(self) -> str:
        return ENGINE_LABELS[self.engine]


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    truncated: bool
    elapsed_ms: float


def to_driver_sql(guarded: GuardedSql) -> str:
    """:name 占位符按出现顺序换成驱动的 %s。闸门已保证 SQL 里没有 % 与引号。"""
    out, i, sql = [], 0, guarded.sql
    while i < len(sql):
        if sql[i] == ":":
            j = i + 1
            while j < len(sql) and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            out.append("%s")
            i = j
            continue
        out.append(sql[i])
        i += 1
    return "".join(out)


def connect(cfg: DbConfig) -> Any:
    timeout_s = max(1, round(cfg.timeout_ms / 1000))
    conn = None
    try:
        if cfg.engine == "sqlite":
            import sqlite3  # 标准库驱动

            conn = sqlite3.connect(f"file:{cfg.database}?mode=ro", uri=True,
                                   timeout=timeout_s + 2)
            conn.execute("PRAGMA query_only = ON")
            return conn
        if cfg.engine == "mysql":
            import pymysql  # 按需导入

            conn = pymysql.connect(host=cfg.host, port=cfg.port, user=cfg.user, password=cfg.password,
                                   database=cfg.database, charset="utf8mb4", autocommit=False,
                                   connect_timeout=timeout_s, read_timeout=timeout_s + 2,
                                   write_timeout=timeout_s + 2)
            with conn.cursor() as cur:
                cur.execute("SET SESSION TRANSACTION READ ONLY")
                cur.execute(f"SET SESSION max_execution_time = {int(cfg.timeout_ms)}")
            return conn
        if cfg.engine == "postgresql":
            import pg8000.dbapi  # 按需导入

            conn = pg8000.dbapi.connect(user=cfg.user, password=cfg.password, host=cfg.host, port=cfg.port,
                                        database=cfg.database, timeout=timeout_s + 2,
                                        application_name="avatar-agent-readonly")
            cur = conn.cursor()
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            cur.execute(f"SET statement_timeout = {int(cfg.timeout_ms)}")
            conn.commit()
            return conn
    except ImportError as exc:
        raise DbUnavailable(f"{ENGINE_LABELS.get(cfg.engine, cfg.engine)} 驱动未安装：{exc.name}") from None
    except Exception as exc:
        if conn is not None:  # 连上了但会话设置失败：先关连接再报错
            try:
                conn.close()
            except Exception as close_exc:
                log.warning("关闭数据库连接失败：%s", close_exc)
        raise DbUnavailable(f"连不上 {ENGINE_LABELS.get(cfg.engine, cfg.engine)} "
                            f"{cfg.host}:{cfg.port}/{cfg.database}：{type(exc).__name__}: {_first_line(exc)}") from None
    raise DbUnavailable(f"不支持的数据库引擎：{cfg.engine}")


def _first_line(exc: BaseException) -> str:
    return str(exc).splitlines()[0][:300] if str(exc) else ""


def run_select(cfg: DbConfig, guarded: GuardedSql, args: tuple[Any, ...]) -> QueryResult:
    if len(args) != len(guarded.placeholders):
        raise ValueError("绑定参数个数与占位符不符")
    sql = guarded.sql if cfg.engine == "sqlite" else to_driver_sql(guarded)
    t0 = time.perf_counter()
    conn = connect(cfg)
    try:
        cur = conn.cursor()
        try:
            if cfg.engine == "sqlite":
                cur.execute(sql, dict(zip(guarded.placeholders, args)))
            else:
                cur.execute(sql, args)
            columns = tuple(d[0] for d in cur.description or ())
            fetched = cur.fetchmany(cfg.max_rows + 1)
        except Exception as exc:
            raise DbUnavailable(f"查询执行出错：{type(exc).__name__}: {_first_line(exc)}") from None
        finally:
            try:
                conn.rollback()
            except Exception as exc:  # 回滚失败不影响已取到的结果，连接随即关闭
                log.warning("只读查询回滚失败：%s", exc)
    finally:
        try:
            conn.close()
        except Exception as exc:
            log.warning("关闭数据库连接失败：%s", exc)
    truncated = len(fetched) > cfg.max_rows
    rows = tuple(dict(zip(columns, r)) for r in fetched[: cfg.max_rows])
    return QueryResult(columns, rows, truncated, round((time.perf_counter() - t0) * 1000, 3))


def _sqlite_privilege_report(cfg: DbConfig, cur: Any) -> dict[str, Any]:
    """SQLite 只读核查：连接以 mode=ro 打开、会话 query_only 已开；写探针必须被拒。

    文件级只读（mode=ro＋文件权限）替代账号授权层；白名单由应用层闸门保证
    （模板 SQL 只许引用白名单表），库内白名单外表（如 demo_salary）仅作信息列出。
    """
    cur.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    tables = [r[0] for r in cur.fetchall()]
    cur.execute("PRAGMA query_only")
    query_only = bool(cur.fetchone()[0])
    write_blocked = False
    try:
        cur.execute("CREATE TABLE __ro_probe__ (x INTEGER)")
    except Exception:
        write_blocked = True
    bad = []
    if not query_only:
        bad.append("会话 query_only 未开启")
    if not write_blocked:
        bad.append("写探针未被拒绝")
    return {"engine": "sqlite", "user": "(文件只读)", "grants": [f"SELECT ON {t}" for t in tables if t in cfg.allowlist],
            "session_read_only": query_only, "write_probe_blocked": write_blocked,
            "non_allowlist_tables": [t for t in tables if t not in cfg.allowlist],
            "non_select_grants": bad, "read_only": not bad and query_only and write_blocked}


def privilege_report(cfg: DbConfig) -> dict[str, Any]:
    """只读核查：列出当前账号的授权，并断言只有白名单表的 SELECT。供 db-check 命令与自检使用。

    MySQL 逐条核对 SHOW GRANTS（带 WITH GRANT OPTION、角色授予、全局强制角色都判不合格）；
    PostgreSQL 除直接授权外，还按实际权限核对经 PUBLIC 授出的读写、模式 CREATE、库级 CREATE/TEMP，
    以及账号在库端是否设了默认只读。
    """
    conn = connect(cfg)
    try:
        cur = conn.cursor()
        if cfg.engine == "sqlite":
            return _sqlite_privilege_report(cfg, cur)
        if cfg.engine == "mysql":
            cur.execute("SHOW GRANTS FOR CURRENT_USER()")
            grants = [r[0] for r in cur.fetchall()]
            cur.execute("SELECT @@session.transaction_read_only, @@global.mandatory_roles")
            ro_flag, mandatory_roles = cur.fetchone()
            session_ro = bool(ro_flag)
            bad = []
            for g in grants:
                m = _MYSQL_GRANT_RE.match(g)
                if not m:
                    bad.append(g)  # 角色授予（GRANT `r` TO ...）等无法逐表核对的一律算不合格
                    continue
                if "WITH GRANT OPTION" in g.upper():
                    bad.append(g)  # 能把权限转授他人，不算只读账号
                    continue
                privs = {p.strip().upper() for p in m.group(1).split(",")}
                target = m.group(2).replace("`", "")
                if privs == {"USAGE"} and target == "*.*":
                    continue
                db_name, _, table = target.partition(".")
                if privs != {"SELECT"} or db_name != cfg.database or table not in cfg.allowlist:
                    bad.append(g)
            if mandatory_roles:  # 强制角色的权限不出现在 SHOW GRANTS 里，无法逐表核对
                bad.append(f"全局强制角色 mandatory_roles={mandatory_roles}")
            return {"engine": "mysql", "user": cfg.user, "grants": grants, "session_read_only": session_ro,
                    "mandatory_roles": mandatory_roles or "",
                    "non_select_grants": bad, "read_only": not bad and session_ro}
        cur.execute("SELECT rolsuper, rolcreaterole, rolcreatedb, rolbypassrls, rolreplication FROM pg_roles "
                    "WHERE rolname = current_user")
        sup, createrole, createdb, bypass, replication = cur.fetchone()
        # 表级写类权限；PostgreSQL 17 起多了 MAINTAIN（16 及以下写上会报错）
        cur.execute("SELECT current_setting('server_version_num')")
        table_write = "INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER" + (
            ",MAINTAIN" if int(cur.fetchone()[0]) >= 170000 else "")
        cur.execute(
            "SELECT table_schema, table_name, privilege_type FROM information_schema.role_table_grants "
            "WHERE grantee = current_user ORDER BY table_name, privilege_type")
        rows = cur.fetchall()
        grants = [f"{r[2]} ON {r[0]}.{r[1]}" for r in rows]
        cur.execute("SHOW transaction_read_only")
        session_ro = cur.fetchone()[0] == "on"
        bad = [f"{r[2]} ON {r[0]}.{r[1]}" for r in rows
               if r[2] != "SELECT" or r[0] != "public" or r[1] not in cfg.allowlist]
        write_privs = {}
        for t in sorted(cfg.allowlist):
            cur.execute(f"SELECT has_table_privilege(current_user, %s, '{table_write}') "
                        "OR has_any_column_privilege(current_user, %s, 'INSERT,UPDATE,REFERENCES')", (t, t))
            write_privs[t] = bool(cur.fetchone()[0])
        bad += [f"{t} 有写权限" for t, v in write_privs.items() if v]
        flags = {"superuser": sup, "createrole": createrole, "createdb": createdb, "bypassrls": bypass,
                 "replication": replication}
        bad += [f"角色属性 {k}" for k, v in flags.items() if v]
        cur.execute("SELECT r.rolname FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.roleid "
                    "JOIN pg_roles u ON u.oid = m.member WHERE u.rolname = current_user")
        memberships = [r[0] for r in cur.fetchall()]
        bad += [f"继承角色 {r}" for r in memberships]
        # role_table_grants 只列直接授给本角色的权限；经 PUBLIC 授出的、列级授权、建表/建模式/临时表权限
        # 都要按「实际有没有这个权限」再核一遍（has_*_privilege 会把 PUBLIC 一并算进去）
        user_rels = ("FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                     "WHERE c.relkind IN ('r', 'v', 'm', 'p', 'f') "
                     "AND n.nspname <> 'information_schema' AND left(n.nspname, 3) <> 'pg_'")
        cur.execute(f"SELECT n.nspname, c.relname {user_rels} "
                    "AND has_any_column_privilege(current_user, c.oid, 'SELECT') ORDER BY 1, 2")
        readable = [f"{r[0]}.{r[1]}" for r in cur.fetchall()]
        bad += [f"可读白名单外的表 {r}" for r in readable
                if not (r.startswith("public.") and r.partition(".")[2] in cfg.allowlist)]
        cur.execute(f"SELECT n.nspname, c.relname {user_rels} "
                    f"AND (has_table_privilege(current_user, c.oid, '{table_write}') "
                    "OR has_any_column_privilege(current_user, c.oid, 'INSERT,UPDATE,REFERENCES')) ORDER BY 1, 2")
        bad += [f"{r[0]}.{r[1]} 有写权限" for r in cur.fetchall()
                if not (r[0] == "public" and write_privs.get(r[1]))]  # 白名单表有写权限的已在上面报过
        cur.execute("SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE c.relkind = 'S' AND n.nspname <> 'information_schema' AND left(n.nspname, 3) <> 'pg_' "
                    "AND has_sequence_privilege(current_user, c.oid, 'USAGE,SELECT,UPDATE') ORDER BY 1, 2")
        bad += [f"序列 {r[0]}.{r[1]} 可读或可改（nextval/setval）" for r in cur.fetchall()]
        cur.execute("SELECT nspname FROM pg_namespace WHERE nspname <> 'information_schema' "
                    "AND left(nspname, 3) <> 'pg_' AND has_schema_privilege(current_user, oid, 'CREATE') ORDER BY 1")
        bad += [f"模式 {r[0]} 可建对象（CREATE）" for r in cur.fetchall()]
        cur.execute("SELECT has_database_privilege(current_user, current_database(), 'CREATE'), "
                    "has_database_privilege(current_user, current_database(), 'TEMP')")
        db_create, db_temp = cur.fetchone()
        bad += [f"库级 {k} 权限" for k, v in (("CREATE", db_create), ("TEMP", db_temp)) if v]
        # 会话只读是 connect() 里自己设的；账号在库端有没有默认只读，看本会话开局时的取值（reset_val）
        cur.execute("SELECT reset_val FROM pg_settings WHERE name = 'default_transaction_read_only'")
        account_ro = cur.fetchone()[0] == "on"
        if not account_ro:
            bad.append("账号未设默认只读（ALTER ROLE ... SET default_transaction_read_only = on）")
        return {"engine": "postgresql", "user": cfg.user, "grants": grants, "role_flags": flags,
                "memberships": memberships, "has_write_privilege": write_privs, "readable_tables": readable,
                "account_default_read_only": account_ro,
                "session_read_only": session_ro, "non_select_grants": bad, "read_only": not bad and session_ro}
    finally:
        try:
            conn.rollback()
            conn.close()
        except Exception as exc:
            log.warning("只读核查收尾失败：%s", exc)
