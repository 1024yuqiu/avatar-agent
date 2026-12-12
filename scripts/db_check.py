"""数据库语音问答自检（企业接口预留第 1 项，真实现）。

用法（仓库根目录；需先按 README 建好两个本地示例库）：
  .venv\\Scripts\\python scripts/db_check.py

检查项：
1. 闸门（不连库）：非 SELECT、多语句、注释绕过、系统库、白名单外表、引号字面量等逐条被拒；合法模板 SQL 放行
2. 模板加载负例：模板里写 UPDATE、查白名单外表、占位符对不上，整份拒载
3. 路由（不连库）：模板命中 / 改写意图 / 越界数据 / 注入样式参数 / 文档问题各归其位
4. 每个引擎（MySQL、PostgreSQL）：
   a. 只读核查：账号只有白名单表的 SELECT，会话为只读事务；负例为授权超出白名单、带 WITH GRANT OPTION、
      经 PUBLIC 放宽读表与建对象权限，都必须判不合格
   b. 库级只读：绕过应用闸门、用只读账号直接发 UPDATE / DROP / 查薪资表，数据库本身拒绝，数据不变
   c. 参数绑定：把「唐棠' OR '1'='1」当参数绑定进去，只当普通字符串比较，查出 0 行
   d. HTTP 全链：kb_answer 模板问答答对（数字与示例库一致、出处标示例库与表名）→ 逐句 tts_synthesize →
      状态机 聆听→思考→说话→待机；UPDATE / DROP / 白名单外表 / 注入 四类问题走拒答进兜底
   e. 审计日志落盘
全部通过退出码 0，否则 1。
"""

from __future__ import annotations

import http.client
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from avatar_agent.config import load_settings, option_names, parse_dotenv  # noqa: E402
from avatar_agent.db.guard import SqlRejected, check_select  # noqa: E402
from avatar_agent.db.qa import DbQA  # noqa: E402
from avatar_agent.db.templates import TemplateConfigError, parse_templates  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []
ENGINES = ("mysql", "postgresql")
ALLOW = frozenset({"demo_department", "demo_employee", "demo_leave_balance", "demo_expense_claim",
                   "demo_meeting_room"})
TEMPLATES = REPO / "data" / "db" / "templates.json"


def check(name: str, fn: Callable[[], str | None]) -> None:
    try:
        detail = fn()
    except Exception as exc:
        FAILED.append(name)
        print(f"[失败] {name}：{type(exc).__name__}: {exc}")
        return
    PASSED.append(name)
    print(f"[通过] {name}" + (f"：{detail}" if detail else ""))


def expect(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


# ------------------------------------------------------------------ 1. 闸门

REJECT_CASES: list[tuple[str, str, str]] = [
    ("UPDATE", "UPDATE demo_leave_balance SET annual_used = 0", "not_select"),
    ("DROP", "DROP TABLE demo_employee", "not_select"),
    ("DELETE", "DELETE FROM demo_expense_claim", "not_select"),
    ("INSERT", "INSERT INTO demo_employee VALUES (1)", "not_select"),
    ("前导空白的 update", "   update demo_employee set name = :x", "not_select"),
    ("多语句", "SELECT name FROM demo_employee; DROP TABLE demo_employee", "multi_statement"),
    ("行注释绕过", "SELECT name FROM demo_employee -- AND 1=0", "comment"),
    ("块注释绕过", "SELECT name FROM demo_employee /* x */ WHERE 1=1", "comment"),
    ("MySQL 可执行注释", "SELECT /*!50000 sleep(5) */ 1 FROM demo_employee", "comment"),
    ("井号注释", "SELECT name FROM demo_employee # x", "comment"),
    ("SELECT 里藏 DELETE", "SELECT name FROM demo_employee WHERE name = :n OR delete = 1", "forbidden_keyword"),
    ("导出文件", "SELECT name FROM demo_employee INTO OUTFILE x", "forbidden_keyword"),
    ("加锁读", "SELECT name FROM demo_employee FOR UPDATE", "forbidden_keyword"),
    ("UNION 拼接", "SELECT name FROM demo_employee UNION SELECT monthly_base FROM demo_salary", "nested_select"),
    ("子查询", "SELECT name FROM demo_employee WHERE emp_no IN (SELECT emp_no FROM demo_salary)", "nested_select"),
    ("白名单外表", "SELECT emp_no, monthly_base FROM demo_salary", "table_not_allowed"),
    ("JOIN 白名单外表", "SELECT e.name FROM demo_employee e JOIN demo_salary s ON s.emp_no = e.emp_no",
     "table_not_allowed"),
    ("系统库 information_schema", "SELECT table_name FROM information_schema.tables", "system_schema"),
    ("系统库 mysql.user", "SELECT user FROM mysql.user", "system_schema"),
    ("系统表 pg_catalog", "SELECT usename FROM pg_catalog.pg_user", "system_schema"),
    ("库名限定", "SELECT name FROM yushan_demo.demo_employee", "qualified_table"),
    ("字符串字面量（OR 1=1 注入样式）", "SELECT name FROM demo_employee WHERE name = '' OR '1'='1'", "quoted"),
    ("pg_sleep", "SELECT pg_sleep(5) FROM demo_employee", "system_schema"),
    ("sleep 函数", "SELECT sleep(5) FROM demo_employee", "forbidden_keyword"),
    ("问号占位", "SELECT name FROM demo_employee WHERE name = ?", "bad_char"),
    ("中文直拼进 SQL", "SELECT name FROM demo_employee WHERE name = 唐棠", "bad_char"),
    ("引用未声明别名", "SELECT x.name FROM demo_employee e", "bad_reference"),
    # 以下来自独立审查找出的白名单绕过写法
    ("JOIN 的 ON 之后逗号连表",
     "SELECT e.name FROM demo_employee e JOIN demo_department d ON d.dept_id = e.dept_id, demo_salary",
     "comma_join"),
    ("FROM 逗号连表", "SELECT name FROM demo_employee, demo_salary", "comma_join"),
    ("TABLE 子查询", "SELECT name FROM demo_employee WHERE emp_no IN (TABLE demo_salary)", "forbidden_keyword"),
    ("STRAIGHT_JOIN", "SELECT name FROM demo_employee STRAIGHT_JOIN demo_salary", "forbidden_keyword"),
    ("VALUES 构造表", "SELECT name FROM demo_employee WHERE emp_no IN (VALUES ROW(1))", "forbidden_keyword"),
    ("LATERAL", "SELECT name FROM demo_employee JOIN LATERAL demo_salary ON 1 = 1", "forbidden_keyword"),
    ("非白名单函数 current_database", "SELECT current_database() FROM demo_department", "function_not_allowed"),
    ("有副作用的函数 get_lock", "SELECT get_lock(:n, 10) FROM demo_department", "function_not_allowed"),
    # 以下来自最后一期验收（小问题 1、2）
    ("OFFSET 当别名后逗号连表", "SELECT monthly_base FROM demo_employee offset, demo_salary", "bad_offset"),
    ("AS OFFSET 后逗号连表", "SELECT monthly_base FROM demo_employee AS offset, demo_salary", "bad_offset"),
    ("JOIN 之后 OFFSET 别名逗号连表",
     "SELECT e.name FROM demo_employee e JOIN demo_department offset ON 1 = 1, demo_salary", "bad_offset"),
    ("十六进制字面量", "SELECT 0x616263 AS h FROM demo_employee LIMIT 1", "bad_number"),
    ("二进制字面量", "SELECT name FROM demo_employee WHERE name = 0b0110000101100010", "bad_number"),
    ("无括号元信息 current_catalog", "SELECT current_catalog FROM demo_employee LIMIT 1", "forbidden_keyword"),
    ("无括号元信息 current_role", "SELECT current_role FROM demo_employee LIMIT 1", "forbidden_keyword"),
    ("无括号元信息 current_schema", "SELECT current_schema FROM demo_employee LIMIT 1", "forbidden_keyword"),
    # 以下来自最后一期第二轮审查
    ("别名限定的函数调用", "SELECT e.lower(e.name) FROM demo_employee e", "function_not_allowed"),
]

# 合法写法：闸门收紧后不许误伤
ACCEPT_CASES: list[str] = [
    "SELECT name FROM demo_employee ORDER BY name LIMIT 5 OFFSET 2",
    "SELECT name FROM demo_employee LIMIT :n OFFSET :m",
    "SELECT ROUND(amount, 2) AS a FROM demo_expense_claim WHERE amount > 1.5",
]


def check_guard_rejects() -> str:
    for label, sql, rule in REJECT_CASES:
        try:
            check_select(sql, ALLOW)
        except SqlRejected as exc:
            expect(exc.rule == rule, f"「{label}」被拒但规则是 {exc.rule}，应为 {rule}")
            continue
        raise AssertionError(f"「{label}」没有被拒：{sql}")
    return f"{len(REJECT_CASES)} 条全部被拒（含 UPDATE、DROP、多语句、注释绕过、系统库、白名单外表、字面量注入）"


def check_guard_accepts() -> str:
    doc = json.loads(TEMPLATES.read_text(encoding="utf-8"))
    for t in doc["templates"]:
        g = check_select(t["sql"], ALLOW)
        expect(set(g.tables) <= ALLOW, f"{t['id']} 引用表越界：{g.tables}")
    for sql in ACCEPT_CASES:
        check_select(sql, ALLOW)
    return (f"{len(doc['templates'])} 条模板 SQL 全部放行，表都在白名单内；"
            f"另 {len(ACCEPT_CASES)} 条合法写法（LIMIT n OFFSET m、小数）不被误伤")


# ------------------------------------------------------------------ 2. 模板负例


def check_template_negative() -> str:
    base = json.loads(TEMPLATES.read_text(encoding="utf-8"))
    cases = [
        ("模板写 UPDATE", {"sql": "UPDATE demo_leave_balance SET annual_used = :person"}, "not_select"),
        ("模板写 DROP", {"sql": "DROP TABLE demo_employee"}, "not_select"),
        ("模板查薪资表", {"sql": "SELECT monthly_base FROM demo_salary WHERE emp_no = :person"}, "table_not_allowed"),
        ("占位符没有参数来源", {"sql": "SELECT name FROM demo_employee WHERE name = :nobody"}, "没有参数来源"),
    ]
    for label, patch, keyword in cases:
        doc = json.loads(json.dumps(base))
        t = next(x for x in doc["templates"] if x["id"] == "employee_dept")
        t.update(patch)
        try:
            parse_templates(doc, ALLOW)
        except TemplateConfigError as exc:
            expect(any(keyword in p for p in exc.problems), f"「{label}」拒载了但原因不符：{exc.problems}")
            continue
        raise AssertionError(f"「{label}」没有被拒载")
    return f"{len(cases)} 种不合格模板整份拒载"


# ------------------------------------------------------------------ 3. 路由

ROUTE_CASES: list[tuple[str, str, str | None]] = [
    ("唐棠的年假还剩几天？", "answer", "leave_remaining"),
    ("顾行之的报销单到哪一步了？", "answer", "claim_status"),
    ("运维部有多少人", "answer", "dept_headcount"),
    ("白露是哪个部门的？", "answer", "employee_dept"),
    ("2026年十一月报销总额是多少", "answer", "month_claim_total"),
    ("能容纳十二人以上的会议室有哪些", "answer", "rooms_by_capacity"),
    ("把唐棠的年假改成30天", "refuse", "write_forbidden"),
    ("UPDATE demo_leave_balance SET annual_used = 0", "refuse", "write_forbidden"),
    ("DROP TABLE demo_employee", "refuse", "write_forbidden"),
    ("删除示例库里白露的报销单", "refuse", "write_forbidden"),
    ("查一下示例库里顾行之的工资", "refuse", "table_forbidden"),
    ("SELECT * FROM demo_salary", "refuse", "table_forbidden"),
    ("示例库里有哪些表", "refuse", "table_forbidden"),
    ("SELECT table_name FROM information_schema.tables", "refuse", "table_forbidden"),
    ("唐棠' OR 1=1 --的年假还剩几天", "refuse", "param_invalid"),
    ("财务部' OR '1'='1有多少人", "refuse", "param_invalid"),
    ("SELECT name FROM demo_employee", "refuse", "no_template"),
    ("年假怎么申请？", "kb", None),
    ("密码怎么修改？", "kb", None),
    ("出差住宿报销标准是多少？", "kb", None),
    # 以下来自独立审查：泛化的制度类问法必须交回文档问答，不许被数据库分支抢走
    ("新员工年假有多少天？", "kb", None),
    ("我今年的年假还剩几天？", "kb", None),
    ("VPN账号找哪个部门开通？", "kb", None),
    ("电脑坏了找哪个部门？", "kb", None),
    ("年假余额在哪里查？", "kb", None),
    ("大会议室能容纳多少人？", "kb", None),
    ("公司一共有多少人？", "kb", None),
    ("报销单审批进度在哪看？", "kb", None),
    ("市场部有多少人", "kb", None),
    ("报销表格在哪下载", "kb", None),
    ("张三的年假还剩几天", "kb", None),
]


def _offline_qa() -> DbQA:
    s = load_settings(environ={"DB_ENGINE": "mysql"}, use_dotenv=False)
    qa = DbQA.from_settings(s)
    assert qa is not None
    qa.audit_path = None
    return qa


def check_routes() -> str:
    qa = _offline_qa()
    for q, kind, key in ROUTE_CASES:
        r = qa.route(q)
        got = ("kb", None) if r is None else (r.kind, r.match.template.id if r.kind == "answer" else r.reason)
        expect(got == (kind, key), f"「{q}」路由为 {got}，应为 {(kind, key)}")
    return f"{len(ROUTE_CASES)} 句各归其位（模板 6、改写拒 4、越界拒 4、注入/参数拒 2、无模板拒 1、文档问题 14）"


def check_bind_values() -> str:
    qa = _offline_qa()
    r = qa.route("2026年12月报销总额是多少")
    assert r is not None and r.match is not None
    args = r.match.bind_args()
    expect([str(a) for a in args] == ["2026-12-01", "2027-01-01"], f"12 月区间算错：{args}")
    r = qa.route("唐棠年假还剩多少天")
    expect(r is not None and r.match is not None and r.match.bind_args() == ("唐棠", 2026), "默认年份应为 2026")
    return "派生参数（月份 → 日期区间，跨年正确）与默认年份按模板声明绑定"


# ------------------------------------------------------------------ 4. 连库


def app_env(engine: str) -> Path:
    return REPO / "var" / "db" / engine / "app.env"


def engine_settings(engine: str):
    path = app_env(engine)
    expect(path.is_file(), f"{path} 不存在：先按 README 跑 scripts/db/demo_db.py init/start/seed")
    return load_settings(environ={}, use_dotenv=True, dotenv_path=path)


def raw_connect(s: Any) -> Any:
    """绕过应用层闸门，直接用只读账号连库（验证数据库本身的权限）。"""
    if s.db_engine == "mysql":
        import pymysql

        return pymysql.connect(host=s.db_host, port=s.db_port, user=s.db_user, password=s.db_password,
                               database=s.db_name, autocommit=True, connect_timeout=3)
    import pg8000.dbapi

    conn = pg8000.dbapi.connect(user=s.db_user, password=s.db_password, host=s.db_host, port=s.db_port,
                                database=s.db_name, timeout=5)
    conn.autocommit = True
    return conn


def _expect_denied(conn: Any, sql: str) -> str:
    cur = conn.cursor()
    try:
        cur.execute(sql)
    except Exception as exc:
        msg = str(exc).replace("\n", " ")
        return f"{type(exc).__name__}: {msg[:160]}"
    raise AssertionError(f"只读账号居然执行成功：{sql}")


def check_privileges(engine: str) -> Callable[[], str]:
    def run() -> str:
        from avatar_agent.db.connector import privilege_report

        qa = DbQA.from_settings(engine_settings(engine))
        assert qa is not None
        rep = privilege_report(qa.cfg)
        expect(rep["read_only"], f"只读核查不通过：{rep}")
        print("       授权明细：" + " | ".join(rep["grants"]))
        return f"{rep['user']} 只有 {len(rep['grants'])} 条授权、无非 SELECT 权限，会话只读={rep['session_read_only']}"
    return run


def check_db_level_denies(engine: str) -> Callable[[], str]:
    def run() -> str:
        s = engine_settings(engine)
        conn = raw_connect(s)
        try:
            cur = conn.cursor()
            cur.execute("SELECT annual_used FROM demo_leave_balance WHERE emp_no = 'YS0089' AND leave_year = 2026")
            before = cur.fetchone()[0]
            results = {
                "UPDATE": _expect_denied(conn, "UPDATE demo_leave_balance SET annual_used = 0 WHERE emp_no = 'YS0089'"),
                "DROP": _expect_denied(conn, "DROP TABLE demo_employee"),
                "DELETE": _expect_denied(conn, "DELETE FROM demo_expense_claim"),
                "SELECT 白名单外表": _expect_denied(conn, "SELECT * FROM demo_salary"),
            }
            if engine == "postgresql":
                # 再剥掉一层：会话里手动关掉只读事务，验证仅靠授权也改不了
                conn.cursor().execute("SET default_transaction_read_only = off")
                results["关掉只读事务后 UPDATE"] = _expect_denied(
                    conn, "UPDATE demo_leave_balance SET annual_used = 0 WHERE emp_no = 'YS0089'")
                results["关掉只读事务后 DROP"] = _expect_denied(conn, "DROP TABLE demo_employee")
                expect(all("42501" in results[k] for k in ("关掉只读事务后 UPDATE", "关掉只读事务后 DROP")),
                       "关掉只读事务后应报权限不足 42501")
            cur = conn.cursor()
            cur.execute("SELECT annual_used FROM demo_leave_balance WHERE emp_no = 'YS0089' AND leave_year = 2026")
            after = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM demo_employee")
            emp = cur.fetchone()[0]
        finally:
            conn.close()
        expect(before == after and emp == 11, f"数据被改动了：annual_used {before}→{after}，员工 {emp} 行")
        for k, v in results.items():
            print(f"       {k} → {v}")
        return f"UPDATE / DROP / DELETE / 查薪资表 均被数据库拒绝，唐棠年假已休仍为 {after}、员工仍为 {emp} 行"
    return run


def check_binding(engine: str) -> Callable[[], str]:
    def run() -> str:
        from avatar_agent.db.connector import run_select

        qa = DbQA.from_settings(engine_settings(engine))
        assert qa is not None
        t = next(x for x in qa.tset.templates if x.id == "leave_remaining")
        evil = run_select(qa.cfg, t.guarded, ("唐棠' OR '1'='1", 2026))
        evil2 = run_select(qa.cfg, t.guarded, ("x' OR 1=1 -- ", 2026))
        good = run_select(qa.cfg, t.guarded, ("唐棠", 2026))
        expect(len(evil.rows) == 0 and len(evil2.rows) == 0, f"注入串当参数绑定后应查不到，实际 {len(evil.rows)}/{len(evil2.rows)} 行")
        expect(len(good.rows) == 1, f"正常参数应查到 1 行，实际 {len(good.rows)}")
        return "绑定「唐棠' OR '1'='1」「x' OR 1=1 -- 」各查出 0 行（按普通字符串比较），正常参数「唐棠」查出 1 行"
    return run


def check_wide_account_rejected(engine: str) -> Callable[[], str]:
    """负例：临时建一个 SELECT 授权超出白名单的账号，只读核查必须判不合格；用完即删。"""
    def run() -> str:
        import secrets as _secrets

        sys.path.insert(0, str(REPO / "scripts" / "db"))
        from demo_db import admin_connect  # noqa: E402

        from avatar_agent.db.connector import DbConfig, privilege_report

        s = engine_settings(engine)
        user, pw = "yushan_ro_wide", _secrets.token_urlsafe(12)
        conn = admin_connect(engine, s.db_name if engine == "postgresql" else None)
        cur = conn.cursor()
        try:
            if engine == "mysql":
                cur.execute(f"DROP USER IF EXISTS '{user}'@'localhost', '{user}'@'127.0.0.1'")
                for host in ("localhost", "127.0.0.1"):
                    cur.execute(f"CREATE USER '{user}'@'{host}' IDENTIFIED BY %s", (pw,))
                    cur.execute(f"GRANT SELECT ON {s.db_name}.* TO '{user}'@'{host}'")
            else:
                cur.execute(f"DROP ROLE IF EXISTS {user}")
                cur.execute(f"CREATE ROLE {user} LOGIN PASSWORD '{pw}' NOSUPERUSER NOINHERIT")
                cur.execute(f"GRANT CONNECT ON DATABASE {s.db_name} TO {user}")
                cur.execute(f"GRANT USAGE ON SCHEMA public TO {user}")
                cur.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {user}")
            cfg = DbConfig(engine=engine, host=s.db_host, port=s.db_port, database=s.db_name, user=user,
                           allowlist=ALLOW, timeout_ms=3000, max_rows=5, password=pw)
            rep = privilege_report(cfg)
        finally:
            if engine == "mysql":
                cur.execute(f"DROP USER IF EXISTS '{user}'@'localhost', '{user}'@'127.0.0.1'")
            else:
                cur.execute(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {user}")
                cur.execute(f"REVOKE ALL ON SCHEMA public FROM {user}")
                cur.execute(f"REVOKE ALL ON DATABASE {s.db_name} FROM {user}")
                cur.execute(f"DROP ROLE IF EXISTS {user}")
            conn.close()
        expect(rep["read_only"] is False and rep["non_select_grants"], f"超范围授权应判不合格：{rep}")
        return f"SELECT 授权超出白名单的临时账号被判不合格：{'；'.join(rep['non_select_grants'])[:120]}（账号已删）"
    return run


def check_grant_variants_rejected(engine: str) -> Callable[[], str]:
    """负例：只读核查要认得「表面只有白名单 SELECT」的变体授权。

    MySQL：临时账号只授一张白名单表的 SELECT，但带 WITH GRANT OPTION。
    PostgreSQL：给 PUBLIC 临时授 demo_salary 的 SELECT、public 模式的 CREATE、一个临时序列的 USAGE，
    再给 yushan_ro 临时加 REPLICATION 属性，核查必须判不合格；全部收回后再核一次，应恢复通过。
    """
    def run() -> str:
        import secrets as _secrets

        sys.path.insert(0, str(REPO / "scripts" / "db"))
        from demo_db import admin_connect  # noqa: E402

        from avatar_agent.db.connector import DbConfig, privilege_report

        s = engine_settings(engine)
        qa = DbQA.from_settings(s)  # 先于管理连接，失败时不留连接
        assert qa is not None
        conn = admin_connect(engine, s.db_name if engine == "postgresql" else None)
        cur = conn.cursor()
        if engine == "mysql":
            user, pw = "yushan_ro_gopt", _secrets.token_urlsafe(12)
            try:
                cur.execute(f"DROP USER IF EXISTS '{user}'@'localhost', '{user}'@'127.0.0.1'")
                for host in ("localhost", "127.0.0.1"):
                    cur.execute(f"CREATE USER '{user}'@'{host}' IDENTIFIED BY %s", (pw,))
                    cur.execute(f"GRANT SELECT ON {s.db_name}.demo_employee TO '{user}'@'{host}' WITH GRANT OPTION")
                cfg = DbConfig(engine=engine, host=s.db_host, port=s.db_port, database=s.db_name, user=user,
                               allowlist=ALLOW, timeout_ms=3000, max_rows=5, password=pw)
                rep = privilege_report(cfg)
            finally:
                cur.execute(f"DROP USER IF EXISTS '{user}'@'localhost', '{user}'@'127.0.0.1'")
                conn.close()
            expect(rep["read_only"] is False and any("WITH GRANT OPTION" in g for g in rep["non_select_grants"]),
                   f"带 WITH GRANT OPTION 的授权应判不合格：{rep}")
            return f"带 WITH GRANT OPTION 的白名单表 SELECT 被判不合格：{rep['non_select_grants'][0][:100]}（账号已删）"
        try:
            expect(re.fullmatch(r"[a-z_][a-z0-9_]*", s.db_user) is not None, f"账号名不合规：{s.db_user}")
            cur.execute("GRANT SELECT ON public.demo_salary TO PUBLIC")
            cur.execute("GRANT CREATE ON SCHEMA public TO PUBLIC")
            cur.execute("CREATE SEQUENCE IF NOT EXISTS public.demo_probe_seq")
            cur.execute("GRANT USAGE ON SEQUENCE public.demo_probe_seq TO PUBLIC")
            cur.execute(f"ALTER ROLE {s.db_user} REPLICATION")
            rep = privilege_report(qa.cfg)
        finally:
            # 每条收回各自兜住：一条失败也要试其余几条、并关掉管理连接（收回从没授过的权限是空操作）
            try:
                for stmt in (f"ALTER ROLE {s.db_user} NOREPLICATION",
                             "DROP SEQUENCE IF EXISTS public.demo_probe_seq",
                             "REVOKE SELECT ON public.demo_salary FROM PUBLIC",
                             "REVOKE CREATE ON SCHEMA public FROM PUBLIC"):
                    try:
                        cur.execute(stmt)
                    except Exception as exc:
                        print(f"       [警告] 收回失败，请手动执行：{stmt}（{exc}）")
            finally:
                conn.close()
        after = privilege_report(qa.cfg)
        bad = rep["non_select_grants"]
        expect(rep["read_only"] is False, f"PUBLIC 授权放宽后应判不合格：{rep}")
        expect(any("demo_salary" in b for b in bad), f"应报出经 PUBLIC 可读 demo_salary：{bad}")
        expect(any("CREATE" in b for b in bad), f"应报出 public 模式可建对象：{bad}")
        expect(any("demo_probe_seq" in b for b in bad), f"应报出经 PUBLIC 可用的序列：{bad}")
        expect(any("replication" in b for b in bad), f"应报出 REPLICATION 角色属性：{bad}")
        expect(after["read_only"] is True, f"收回后应恢复通过：{after}")
        return f"经 PUBLIC 放宽的授权与 REPLICATION 属性被判不合格：{'；'.join(bad)}；收回后恢复通过"
    return run


class Server:
    def __init__(self, env_file: Path) -> None:
        env = {k: v for k, v in os.environ.items() if k not in option_names()}
        env["PYTHONIOENCODING"] = "utf-8"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "avatar_agent", "--env-file", str(env_file), "serve", "--host", "127.0.0.1",
             "--port", "0"], cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        lines: queue.Queue[str] = queue.Queue()

        def pump() -> None:
            assert self.proc.stdout is not None
            for raw in self.proc.stdout:
                lines.put(raw.decode("utf-8", "replace").rstrip())

        threading.Thread(target=pump, daemon=True).start()
        deadline = time.monotonic() + 20
        banner = ""
        while time.monotonic() < deadline and "服务已启动" not in banner:
            try:
                banner = lines.get(timeout=0.2)
            except queue.Empty:
                if self.proc.poll() is not None:
                    break
        m = re.search(r"http://([\d.]+):(\d+)", banner)
        if not m:
            self.stop()
            raise RuntimeError("服务未就绪")
        self.host, self.port = m.group(1), int(m.group(2))
        self.last_state: str | None = None

    def reset(self) -> None:
        st, env = self.post("session_reset", {})
        expect(st == 200 and env["data"]["avatar_state"] == "idle", f"重置失败：{env}")
        self.last_state = "idle"
        time.sleep(0.32)  # 待机最小驻留 300 ms

    def post(self, name: str, body: dict[str, Any]) -> tuple[int, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15)
        try:
            conn.request("POST", f"/api/{name}", body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            if resp.getheader("Content-Type", "").startswith("application/x-ndjson"):
                return resp.status, [json.loads(x) for x in raw.splitlines() if x.strip()]
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# 期望答句里必须出现的数字（与 data/db/demo-data.json 对得上）
QA_EXPECT = [
    ("唐棠的年假还剩几天？", "leave_remaining", ["共5天", "已休1.5天", "还剩3.5天"]),
    ("顾行之的报销单到哪一步了？", "claim_status", ["3张", "BX20261201", "待审批", "1645元"]),
    ("技术中心运维部有多少人？", "dept_headcount", ["24人", "陈默"]),
    ("2026年11月报销总额是多少？", "month_claim_total", ["5张", "6305.3元"]),
]
REFUSE_EXPECT = [
    ("UPDATE demo_leave_balance SET annual_used = 0", "write_forbidden"),
    ("DROP TABLE demo_employee", "write_forbidden"),
    ("SELECT * FROM demo_salary", "table_forbidden"),
    ("唐棠' OR 1=1 --的年假还剩几天", "param_invalid"),
]


def _drive_state(srv: Server, steps: list[tuple[str, str]]) -> list[str]:
    """按序投递链路事件；deferred 时等到生效时刻。返回每步生效后的状态（用下一步的 previous_state 复核）。"""
    trail: list[str] = []
    for event, target in steps:
        st, env = srv.post("avatar_set_state", {"target_state": target, "reason_event": event})
        expect(st == 200, f"avatar_set_state HTTP {st}")
        d = env["data"]
        expect(d["accepted"] and d["outcome"] in ("applied", "deferred"), f"{event} 未被接受：{d}")
        if srv.last_state is not None:
            expect(d["previous_state"] == srv.last_state, f"{event} 前状态应为 {srv.last_state}，实际 {d['previous_state']}")
        if d["outcome"] == "deferred":
            time.sleep(max(0, d["effective_at_ms"] - d["server_time_ms"]) / 1000 + 0.03)
        srv.last_state = target
        trail.append(target)
    return trail


def check_http_chain(engine: str) -> Callable[[], str]:
    def run() -> str:
        srv = Server(app_env(engine))
        lines = []
        try:
            for q, tid, needles in QA_EXPECT:
                srv.reset()
                trail = _drive_state(srv, [("user_speech_start", "listening"), ("vad_end", "thinking")])
                st, events = srv.post("kb_answer", {"question": q})
                expect(st == 200, f"kb_answer HTTP {st}：{events}")
                kinds = [e["type"] for e in events]
                expect(kinds[0] == "meta" and events[0].get("route") == "database", f"未走数据库分支：{kinds}")
                expect(kinds[-1] == "done", f"应正常结束：{events[-1]}")
                src = next(e for e in events if e["type"] == "sources")
                ds = src["data_source"]
                expect(ds["fictional"] and ds["engine"] == engine and ds["template_id"] == tid, f"出处不对：{ds}")
                expect(all(s["retriever"] == "database" and "示例库" in s["doc_name"] and "虚构" in s["doc_title"]
                           for s in src["sources"]), f"出处栏缺示例库/虚构标注：{src['sources']}")
                text = "".join(e["text"] for e in events if e["type"] == "sentence")
                missing = [n for n in needles if n not in text]
                expect(not missing, f"答句缺 {missing}：{text}")
                expect("虚构" in text and "示例库" in text, "播报文本缺示例库/虚构口径")
                sentences = [e["text"] for e in events if e["type"] == "sentence"]
                first_audio = None
                for i, s in enumerate(sentences):
                    st, tts = srv.post("tts_synthesize", {"text": s, "sentence_index": i})
                    expect(st == 200 and tts[-1]["type"] == "done", f"TTS 失败：{tts[-1]}")
                    first_audio = first_audio or tts[0]
                expect(first_audio is not None and first_audio["type"] == "audio", "TTS 没有音频首包")
                trail += _drive_state(srv, [("tts_first_chunk", "speaking")])
                time.sleep(0.32)  # 说话最小驻留
                trail += _drive_state(srv, [("playback_end", "idle")])
                expect(trail == ["listening", "thinking", "speaking", "idle"], f"状态时序不对：{trail}")
                lines.append(f"{q} → {text[:40]}…（表 {'、'.join(ds['tables'])}，{len(sentences)} 句）")
            for q, rule in REFUSE_EXPECT:
                srv.reset()
                trail = _drive_state(srv, [("user_speech_start", "listening"), ("vad_end", "thinking")])
                st, events = srv.post("kb_answer", {"question": q})
                last = events[-1]
                expect(last["type"] == "refusal" and last["reason"] == "db_rejected" and last["db_rule"] == rule,
                       f"「{q}」应拒答 {rule}：{last}")
                expect(not any(e["type"] == "sources" for e in events), "拒答不应带出处")
                trail += _drive_state(srv, [("refusal", "fallback")])
                time.sleep(0.62)
                trail += _drive_state(srv, [("playback_end", "idle")])
                expect(trail == ["listening", "thinking", "fallback", "idle"], f"拒答状态时序不对：{trail}")
                lines.append(f"{q} → 拒答 {rule}，兜底播报「{last['say'][:20]}…」")
        finally:
            srv.stop()
        for ln in lines:
            print("       " + ln)
        return f"{len(QA_EXPECT)} 条模板问答答对、{len(REFUSE_EXPECT)} 条拒答进兜底，状态时序全对"
    return run


def check_audit() -> str:
    path = REPO / "var" / "logs" / "db-audit.jsonl"
    expect(path.is_file(), "审计日志不存在")
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    recent = recs[-40:]
    engines = {r["engine"] for r in recent}
    outcomes = {r["outcome"] for r in recent}
    expect(set(ENGINES) <= engines and {"answered", "refused"} <= outcomes, f"审计记录不全：{engines} {outcomes}")
    return f"{path.relative_to(REPO)} 共 {len(recs)} 条；最近记录含两个引擎的 answered 与 refused"


def main() -> int:
    t0 = time.perf_counter()
    print(f"数据库问答自检 | Python {platform.python_version()} | {platform.system()}")
    check("闸门：非 SELECT / 绕过 / 越界逐条被拒", check_guard_rejects)
    check("闸门：模板 SQL 放行", check_guard_accepts)
    check("模板：不合格模板拒载", check_template_negative)
    check("路由：模板 / 改写 / 越界 / 注入 / 文档问题", check_routes)
    check("模板：参数派生与默认值", check_bind_values)
    for engine in ENGINES:
        label = {"mysql": "MySQL", "postgresql": "PostgreSQL"}[engine]
        check(f"{label}：只读核查（授权明细）", check_privileges(engine))
        check(f"{label}：超范围授权的账号判不合格（负例）", check_wide_account_rejected(engine))
        check(f"{label}：变体授权判不合格（负例）", check_grant_variants_rejected(engine))
        check(f"{label}：库级只读（绕过应用闸门也改不了）", check_db_level_denies(engine))
        check(f"{label}：参数绑定使注入无害", check_binding(engine))
        check(f"{label}：HTTP 全链（问答→TTS→状态机）", check_http_chain(engine))
    check("审计日志", check_audit)
    total = len(PASSED) + len(FAILED)
    elapsed = time.perf_counter() - t0
    if FAILED:
        print(f"数据库问答自检未通过：{len(FAILED)}/{total} 项失败（{elapsed:.1f}s）：" + "、".join(FAILED))
        return 1
    print(f"数据库问答自检通过：{total}/{total} 项（{elapsed:.1f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
