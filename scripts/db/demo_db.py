"""屿杉科技示例库：本地一次性实例的建库、起停、灌数与只读账号。

全部数据虚构；实例只监听 127.0.0.1，数据目录在 var/db/<引擎>/（不进仓库）。

用法（仓库根目录，需 .venv 里装好 PyMySQL、pg8000）：
  .venv\\Scripts\\python scripts/db/demo_db.py init  --engine mysql      --bin <MySQL bin 目录，路径不许含中文>
  .venv\\Scripts\\python scripts/db/demo_db.py init  --engine postgresql --bin <PostgreSQL bin 目录，路径不许含中文>
  .venv\\Scripts\\python scripts/db/demo_db.py start --engine mysql
  .venv\\Scripts\\python scripts/db/demo_db.py seed  --engine mysql      # 建库建表灌数 + 建只读账号
  .venv\\Scripts\\python scripts/db/demo_db.py stop  --engine mysql

init 会随机生成本地管理员口令写到 var/db/<引擎>/admin.env；seed 随机生成只读账号口令，
连同 DB_ENGINE 等配置写到 var/db/<引擎>/app.env，供 `python -m avatar_agent --env-file ...` 使用。
这两份文件只属于这台机器上的一次性演示实例，不是任何真实系统的凭据。

接真实库时不要用本脚本的 init/start；只参考 readonly_sql() 打印的授权语句，由 DBA 在真实库上建只读账号。
"""

from __future__ import annotations

import argparse
import datetime as dt
import decimal
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from avatar_agent.config import load_settings, parse_dotenv  # noqa: E402

PORTS = {"mysql": 33306, "postgresql": 55432}
DB_NAME = "yushan_demo"
RO_USER = "yushan_ro"
DATA = REPO / "data" / "db" / "demo-data.json"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# 列类型：两个引擎共用的标准写法
COLUMN_TYPES = {
    "demo_department": [("dept_id", "INT NOT NULL"), ("dept_name", "VARCHAR(32) NOT NULL"),
                        ("headcount", "INT NOT NULL"), ("head_name", "VARCHAR(16) NULL")],
    "demo_employee": [("emp_no", "VARCHAR(8) NOT NULL"), ("name", "VARCHAR(16) NOT NULL"),
                      ("dept_id", "INT NOT NULL"), ("title", "VARCHAR(32) NOT NULL"),
                      ("hire_date", "DATE NOT NULL"), ("office", "VARCHAR(16) NOT NULL")],
    "demo_leave_balance": [("emp_no", "VARCHAR(8) NOT NULL"), ("leave_year", "INT NOT NULL"),
                           ("annual_total", "DECIMAL(4,1) NOT NULL"), ("annual_used", "DECIMAL(4,1) NOT NULL")],
    "demo_expense_claim": [("claim_no", "VARCHAR(16) NOT NULL"), ("emp_no", "VARCHAR(8) NOT NULL"),
                           ("category", "VARCHAR(16) NOT NULL"), ("amount", "DECIMAL(10,2) NOT NULL"),
                           ("submit_date", "DATE NOT NULL"), ("status", "VARCHAR(8) NOT NULL"),
                           ("approver_name", "VARCHAR(16) NOT NULL")],
    "demo_meeting_room": [("room_code", "VARCHAR(8) NOT NULL"), ("room_name", "VARCHAR(16) NOT NULL"),
                          ("capacity", "INT NOT NULL"), ("equipment", "VARCHAR(64) NOT NULL")],
    "demo_salary": [("emp_no", "VARCHAR(8) NOT NULL"), ("monthly_base", "DECIMAL(10,2) NOT NULL")],
}
PRIMARY_KEYS = {
    "demo_department": "dept_id", "demo_employee": "emp_no", "demo_leave_balance": "emp_no, leave_year",
    "demo_expense_claim": "claim_no", "demo_meeting_room": "room_code", "demo_salary": "emp_no",
}


def base(engine: str) -> Path:
    return REPO / "var" / "db" / engine


def read_env(path: Path) -> dict[str, str]:
    return parse_dotenv(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_env(path: Path, values: dict[str, str], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {header}", "# 本机一次性演示实例的随机口令，不是任何真实系统的凭据；var/ 不进仓库。"]
    lines += [f"{k}={v}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def allowlist() -> list[str]:
    s = load_settings(environ={}, use_dotenv=False)
    return [x.strip() for x in s.db_table_allowlist.split(",") if x.strip()]


# ------------------------------------------------------------------ 实例起停


def cmd_init(a: argparse.Namespace) -> int:
    b = base(a.engine)
    data = b / "data"
    if data.exists():
        print(f"数据目录已存在，跳过初始化：{data}")
        return 0
    bindir = Path(a.bin).resolve()
    b.mkdir(parents=True, exist_ok=True)
    admin_pw = secrets.token_urlsafe(18)
    if a.engine == "mysql":
        ini = b / "my.ini"
        ini.write_text("\n".join([
            "[mysqld]",
            f"basedir={bindir.parent.as_posix()}",
            f"datadir={data.as_posix()}",
            f"port={PORTS['mysql']}",
            "bind-address=127.0.0.1",
            "mysqlx=OFF",
            "character-set-server=utf8mb4",
            "collation-server=utf8mb4_0900_ai_ci",
            "default-time-zone=+00:00",
            f"log-error={(b / 'server.log').as_posix()}",
            "",
        ]), encoding="utf-8")
        subprocess.run([str(bindir / "mysqld.exe"), f"--defaults-file={ini}", "--initialize-insecure"],
                       check=True, creationflags=NO_WINDOW)
        write_env(b / "admin.env", {"ADMIN_BIN": str(bindir), "ADMIN_USER": "root", "ADMIN_PASSWORD": admin_pw,
                                    "ADMIN_PASSWORD_SET": "0"}, "MySQL 本地实例管理员")
    else:
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", suffix=".pw") as fh:
            fh.write(admin_pw)
            pwfile = fh.name
        try:
            subprocess.run([str(bindir / "initdb.exe"), "-D", str(data), "-U", "postgres", f"--pwfile={pwfile}",
                            "-E", "UTF8", "--no-locale", "--auth=scram-sha-256"], check=True,
                           creationflags=NO_WINDOW, stdout=subprocess.DEVNULL)
        finally:
            os.unlink(pwfile)
        write_env(b / "admin.env", {"ADMIN_BIN": str(bindir), "ADMIN_USER": "postgres", "ADMIN_PASSWORD": admin_pw,
                                    "ADMIN_PASSWORD_SET": "1"}, "PostgreSQL 本地实例管理员")
    print(f"已初始化 {a.engine} 数据目录：{data}")
    return 0


def cmd_start(a: argparse.Namespace) -> int:
    b = base(a.engine)
    env = read_env(b / "admin.env")
    bindir = Path(env["ADMIN_BIN"])
    if a.engine == "mysql":
        log = (b / "stdout.log").open("ab")
        subprocess.Popen([str(bindir / "mysqld.exe"), f"--defaults-file={b / 'my.ini'}"], stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=NO_WINDOW | 0x00000200)  # CREATE_NEW_PROCESS_GROUP
    else:
        subprocess.run([str(bindir / "pg_ctl.exe"), "-D", str(b / "data"), "-l", str(b / "server.log"),
                        "-o", f"-p {PORTS['postgresql']} -c listen_addresses=127.0.0.1", "-w", "start"],
                       check=True, creationflags=NO_WINDOW, stdout=subprocess.DEVNULL)
    for _ in range(60):
        try:
            admin_connect(a.engine).close()
            print(f"{a.engine} 已就绪：127.0.0.1:{PORTS[a.engine]}")
            return 0
        except Exception:
            time.sleep(1)
    print(f"{a.engine} 60 秒内没起来，看日志 {b / 'server.log'}", file=sys.stderr)
    return 1


def cmd_stop(a: argparse.Namespace) -> int:
    b = base(a.engine)
    env = read_env(b / "admin.env")
    if a.engine == "mysql":
        conn = admin_connect("mysql")
        with conn.cursor() as cur:
            cur.execute("SHUTDOWN")
        conn.close()
    else:
        subprocess.run([str(Path(env["ADMIN_BIN"]) / "pg_ctl.exe"), "-D", str(b / "data"), "-m", "fast", "stop"],
                       check=True, creationflags=NO_WINDOW, stdout=subprocess.DEVNULL)
    print(f"{a.engine} 已停止")
    return 0


def admin_connect(engine: str, database: str | None = None) -> Any:
    env = read_env(base(engine) / "admin.env")
    if engine == "mysql":
        import pymysql

        pw = env["ADMIN_PASSWORD"] if env.get("ADMIN_PASSWORD_SET") == "1" else ""
        conn = pymysql.connect(host="127.0.0.1", port=PORTS["mysql"], user="root", password=pw,
                               database=database, charset="utf8mb4", autocommit=True, connect_timeout=3)
        if env.get("ADMIN_PASSWORD_SET") != "1":
            with conn.cursor() as cur:
                cur.execute("ALTER USER 'root'@'localhost' IDENTIFIED BY %s", (env["ADMIN_PASSWORD"],))
            env["ADMIN_PASSWORD_SET"] = "1"
            write_env(base(engine) / "admin.env", env, "MySQL 本地实例管理员")
        return conn
    import pg8000.dbapi

    conn = pg8000.dbapi.connect(user="postgres", password=env["ADMIN_PASSWORD"], host="127.0.0.1",
                                port=PORTS["postgresql"], database=database or "postgres", timeout=3)
    conn.autocommit = True
    return conn


# ------------------------------------------------------------------ 建库灌数与只读账号


def readonly_sql(engine: str, tables: list[str], password_placeholder: str = "<只读口令>") -> list[str]:
    """只读账号的授权语句：只授白名单表的 SELECT。README 引用同一份。"""
    if engine == "mysql":
        out = [f"CREATE USER '{RO_USER}'@'localhost' IDENTIFIED BY '{password_placeholder}'",
               f"CREATE USER '{RO_USER}'@'127.0.0.1' IDENTIFIED BY '{password_placeholder}'"]
        for host in ("localhost", "127.0.0.1"):
            out += [f"GRANT SELECT ON {DB_NAME}.{t} TO '{RO_USER}'@'{host}'" for t in tables]
        return out
    return [
        f"CREATE ROLE {RO_USER} LOGIN PASSWORD '{password_placeholder}' NOSUPERUSER NOCREATEDB NOCREATEROLE "
        f"NOINHERIT NOREPLICATION NOBYPASSRLS",
        f"REVOKE ALL ON DATABASE {DB_NAME} FROM PUBLIC",
        f"REVOKE CREATE ON SCHEMA public FROM PUBLIC",
        f"GRANT CONNECT ON DATABASE {DB_NAME} TO {RO_USER}",
        f"GRANT USAGE ON SCHEMA public TO {RO_USER}",
        *[f"GRANT SELECT ON public.{t} TO {RO_USER}" for t in tables],
        f"ALTER ROLE {RO_USER} SET default_transaction_read_only = on",
    ]


def _py(v: Any, coltype: str) -> Any:
    if v is None:
        return None
    if coltype.startswith("DATE"):
        return dt.date.fromisoformat(v)
    if coltype.startswith("DECIMAL"):
        return decimal.Decimal(str(v))
    return v


def cmd_seed(a: argparse.Namespace) -> int:
    engine = a.engine
    tables = allowlist()
    doc = json.loads(DATA.read_text(encoding="utf-8"))
    ro_pw = secrets.token_urlsafe(18)
    if engine == "mysql":
        conn = admin_connect("mysql")
        cur = conn.cursor()
        cur.execute(f"DROP DATABASE IF EXISTS {DB_NAME}")
        cur.execute(f"CREATE DATABASE {DB_NAME} CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci")
        cur.execute(f"USE {DB_NAME}")
        for host in ("localhost", "127.0.0.1"):
            cur.execute(f"DROP USER IF EXISTS '{RO_USER}'@'{host}'")
    else:
        conn = admin_connect("postgresql")
        cur = conn.cursor()
        cur.execute(f"DROP DATABASE IF EXISTS {DB_NAME}")
        cur.execute(f"DROP ROLE IF EXISTS {RO_USER}")
        cur.execute(f"CREATE DATABASE {DB_NAME} ENCODING 'UTF8' TEMPLATE template0")
        conn.close()
        conn = admin_connect("postgresql", DB_NAME)
        cur = conn.cursor()

    for table, spec in doc["tables"].items():
        cols = COLUMN_TYPES[table]
        ddl = ", ".join(f"{c} {t}" for c, t in cols) + f", PRIMARY KEY ({PRIMARY_KEYS[table]})"
        comment = spec["comment"]
        if engine == "mysql":
            cur.execute(f"CREATE TABLE {table} ({ddl}) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT=%s", (comment,))
        else:
            cur.execute(f"CREATE TABLE {table} ({ddl})")
            cur.execute(f"COMMENT ON TABLE {table} IS '{comment.replace(chr(39), '')}'")
        types = dict(cols)
        names = spec["columns"]
        sql = f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join(['%s'] * len(names))})"
        for row in spec["rows"]:
            cur.execute(sql, tuple(_py(v, types[c]) for c, v in zip(names, row)))
        print(f"  {table}：{len(spec['rows'])} 行（{comment}）")

    for stmt in readonly_sql(engine, tables, ro_pw):
        cur.execute(stmt)
    if engine == "mysql":
        cur.execute("FLUSH PRIVILEGES")
    conn.close()

    write_env(base(engine) / "app.env", {
        "DB_ENGINE": engine, "DB_HOST": "127.0.0.1", "DB_PORT": str(PORTS[engine]), "DB_NAME": DB_NAME,
        "DB_USER": RO_USER, "DB_PASSWORD": ro_pw,
    }, f"{engine} 示例库只读账号（avatar_agent --env-file 用）")
    print(f"已建 {engine} 示例库 {DB_NAME}，只读账号 {RO_USER} 只授以下表的 SELECT：{', '.join(tables)}")
    print(f"连接配置已写到 {base(engine) / 'app.env'}")
    return 0


def cmd_print_grants(a: argparse.Namespace) -> int:
    for stmt in readonly_sql(a.engine, allowlist()):
        print(stmt + ";")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="屿杉科技示例库（虚构数据）本地实例工具")
    p.add_argument("cmd", choices=("init", "start", "stop", "seed", "print-grants"))
    p.add_argument("--engine", required=True, choices=("mysql", "postgresql"))
    p.add_argument("--bin", help="init 用：数据库 bin 目录")
    a = p.parse_args()
    if a.cmd == "init" and not a.bin:
        p.error("init 需要 --bin")
    return {"init": cmd_init, "start": cmd_start, "stop": cmd_stop, "seed": cmd_seed,
            "print-grants": cmd_print_grants}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
