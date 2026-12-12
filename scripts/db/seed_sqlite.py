#!/usr/bin/env python3
"""SQLite 示例库建库灌数（部署端脚本）。

列定义复用仓库 scripts/db/demo_db.py 的 COLUMN_TYPES / PRIMARY_KEYS，
数据读仓库 data/db/demo-data.json，与 MySQL/PostgreSQL 版示例库同一份数据。
产物：var/db/yushan_demo.db，建完置 0444 只读。
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "db"))

from demo_db import COLUMN_TYPES, PRIMARY_KEYS  # noqa: E402

DATA = json.loads((REPO / "data" / "db" / "demo-data.json").read_text(encoding="utf-8"))
OUT = REPO / "var" / "db" / "yushan_demo.db"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.chmod(0o644)
        OUT.unlink()
    conn = sqlite3.connect(OUT)
    try:
        for table, tbl in DATA["tables"].items():
            cols = tbl["columns"]
            defs = [f"{name} {ctype}" for name, ctype in COLUMN_TYPES[table]]
            pk = PRIMARY_KEYS[table]
            conn.execute(f"CREATE TABLE {table} ({', '.join(defs)}, PRIMARY KEY ({pk}))")
            ph = ", ".join("?" for _ in cols)
            conn.executemany(
                f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph})", tbl["rows"])
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"{table}: {n} rows")
        conn.commit()
    finally:
        conn.close()
    os.chmod(OUT, 0o444)
    print("written:", OUT, OUT.stat().st_size, "bytes, mode 0444")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
