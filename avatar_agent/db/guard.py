"""受控查询第一、二道闸：仅 SELECT ＋ 白名单表。

只放行形状极窄的 SQL，宁可误拒不可误放：
- 只许单条 SELECT：不许分号（多语句）、不许任何注释（含 MySQL 的 /*! */ 可执行注释）、
  不许第二个 SELECT（子查询、UNION 一并拒）。
- 不许出现字符串字面量、反引号或双引号标识符：值一律走参数绑定（:name 占位符），
  从形状上杜绝引号逃逸；数字只许十进制，0x / 0b 这类能写出字符串的字面量一并拒。
- 关键字黑名单兜底：写操作、DDL、权限、锁、导出文件、睡眠/读文件类函数，以及 TABLE / VALUES /
  LATERAL / STRAIGHT_JOIN 这类能在 FROM、JOIN 之外引出表的写法一律拒；函数只许白名单内的聚合与少量标量函数。
- 表名只认 FROM / JOIN 之后的位置，必须在白名单里，且不许带库名或模式名
  （information_schema.tables、mysql.user、pg_catalog.pg_user 都在这一步被拒）；FROM 子句里不许逗号连表；
  OFFSET 只许紧跟 LIMIT n（MySQL 里它能当别名，曾被用来提前结束 FROM、绕过逗号连表检查）；
  语句里任何 a.b 形式的引用，a 必须是本句声明的表或别名。

本模块只做静态检查，不连库。模板加载时检查一遍，每次执行前再检查一遍。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_SQL_CHARS = 4000

# 写操作、DDL、权限、事务与会话控制、锁、导出、信息探测与危险函数
FORBIDDEN_WORDS = frozenset("""
insert update delete replace merge upsert drop create alter truncate rename comment
grant revoke call exec execute prepare deallocate do handler load copy import
set reset lock unlock into outfile dumpfile for share nowait skip
vacuum analyze explain show describe use begin commit rollback savepoint release start transaction
kill shutdown install uninstall flush purge restart notify listen
union intersect except
sleep benchmark pg_sleep pg_read_file pg_read_binary_file pg_ls_dir pg_stat_file lo_import lo_export
load_file dblink current_setting set_config version user current_user session_user system_user database schema
current_catalog current_role current_schema
table values row lateral straight_join
""".split())

# 允许调用的函数（模板只需要聚合与少量标量函数）；其余函数一律拒，防 get_lock、current_database 之类
ALLOWED_FUNCTIONS = frozenset({"count", "sum", "avg", "min", "max", "coalesce", "round", "abs", "lower", "upper"})
# 后面可以直接跟左括号的关键字（不是函数调用）
_WORDS_BEFORE_PAREN = frozenset({"in", "and", "or", "not", "on", "where", "having", "select", "when", "then",
                                 "else", "by", "as"})
# 结束 FROM 子句的关键字。不含 OFFSET：它在 MySQL 是非保留字，可以当表别名，
# 若用它结束 FROM，「FROM t offset, 其他表」就能绕过逗号连表检查。OFFSET 只许紧跟在 LIMIT n 之后。
_FROM_END = frozenset({"where", "group", "order", "having", "limit"})

# 系统库/模式名：出现在语句任何位置都拒
SYSTEM_SCHEMAS = frozenset({
    "information_schema", "mysql", "performance_schema", "sys", "pg_catalog", "pg_toast",
})

_CLAUSE_END = frozenset({
    "where", "group", "order", "having", "limit", "offset", "on", "join", "inner", "left", "right",
    "full", "cross", "natural", "using", "window", "fetch",
})
_JOIN_WORDS = frozenset({"join"})
_ALIAS_STOP = _CLAUSE_END | {"as"}

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TABLE_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,63}$")


class SqlRejected(Exception):
    """SQL 未通过闸门。rule 是机器可读的规则名，供审计日志与自检断言。"""

    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule
        self.message = message


@dataclass(frozen=True)
class Token:
    kind: str  # word / number / param / punct
    text: str
    pos: int


@dataclass(frozen=True)
class GuardedSql:
    """通过闸门的 SQL：placeholders 按出现顺序，tables 为引用到的白名单表。"""

    sql: str
    placeholders: tuple[str, ...]
    tables: tuple[str, ...]


def valid_table_name(name: str) -> bool:
    return bool(_TABLE_NAME_RE.match(name))


def tokenize(sql: str) -> list[Token]:
    """极简词法：只认得通过闸门所需的几类记号，其余字符一律当违规。"""
    tokens: list[Token] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c.isspace():
            i += 1
            continue
        two = sql[i:i + 2]
        if two == "--" or c == "#" or two == "/*" or two == "*/":
            raise SqlRejected("comment", f"不许出现注释（位置 {i}）")
        if c == ";":
            raise SqlRejected("multi_statement", f"不许出现分号，只许单条语句（位置 {i}）")
        if c in ("'", '"', "`"):
            raise SqlRejected("quoted", f"不许出现引号（字面量或引号标识符），值必须走参数绑定（位置 {i}）")
        if c == "\\":
            raise SqlRejected("bad_char", f"不许出现反斜杠（位置 {i}）")
        if c == "%":
            raise SqlRejected("bad_char", f"不许出现 %（会干扰参数占位）（位置 {i}）")
        if c == "?":
            raise SqlRejected("bad_char", f"占位符只许用 :name 形式（位置 {i}）")
        if c == "$":
            raise SqlRejected("bad_char", f"不许出现 $（PostgreSQL 美元引号）（位置 {i}）")
        if c == ":":
            if two == "::":
                raise SqlRejected("bad_char", f"不许用 :: 类型转换（位置 {i}）")
            m = _IDENT_RE.match(sql, i + 1)
            if not m:
                raise SqlRejected("bad_param", f"占位符格式应为 :name（位置 {i}）")
            tokens.append(Token("param", m.group(0), i))
            i = m.end()
            continue
        m = _IDENT_RE.match(sql, i)
        if m:
            tokens.append(Token("word", m.group(0), i))
            i = m.end()
            continue
        if c.isdigit():
            j = i
            while j < n and sql[j].isdigit():
                j += 1
            if j < n and sql[j] == "." and j + 1 < n and sql[j + 1].isdigit():
                j += 1
                while j < n and sql[j].isdigit():
                    j += 1
            # 数字后紧跟字母、下划线或第二个小数点：0x616263、0b101、1e5 这类写法能绕过「不许字符串字面量」
            if j < n and (sql[j].isalpha() or sql[j] in "_."):
                raise SqlRejected("bad_number", f"数字只许十进制整数或小数，不许 0x / 0b / 科学计数法（位置 {i}）")
            tokens.append(Token("number", sql[i:j], i))
            i = j
            continue
        if two in ("<=", ">=", "<>", "!="):
            tokens.append(Token("punct", two, i))
            i += 2
            continue
        if c in "(),.*=<>+-/":
            tokens.append(Token("punct", c, i))
            i += 1
            continue
        raise SqlRejected("bad_char", f"不认识的字符 {c!r}（位置 {i}）")
    return tokens


def check_select(sql: str, allowlist: frozenset[str] | set[str]) -> GuardedSql:
    """两道闸：仅 SELECT、白名单表。不通过抛 SqlRejected。"""
    if not isinstance(sql, str) or not sql.strip():
        raise SqlRejected("empty", "SQL 为空")
    if len(sql) > MAX_SQL_CHARS:
        raise SqlRejected("too_long", f"SQL 超过 {MAX_SQL_CHARS} 字符")
    if any(ord(ch) > 127 for ch in sql):
        raise SqlRejected("bad_char", "SQL 只许 ASCII 字符（中文等内容必须走参数绑定）")
    tokens = tokenize(sql)
    words = [t for t in tokens if t.kind == "word"]
    if not words or words[0].text.lower() != "select" or tokens[0].kind != "word":
        raise SqlRejected("not_select", "只许 SELECT 语句")
    selects = sum(1 for t in words if t.text.lower() == "select")
    if selects != 1:
        raise SqlRejected("nested_select", "只许一个 SELECT（子查询、UNION 一律不许）")
    for t in words:
        low = t.text.lower()
        if low in SYSTEM_SCHEMAS or low.startswith("pg_"):
            raise SqlRejected("system_schema", f"不许引用系统库/系统表：{t.text}")
    for t in words:
        low = t.text.lower()
        if low in FORBIDDEN_WORDS:
            raise SqlRejected("forbidden_keyword", f"不许出现关键字 {t.text.upper()}")
    _check_calls_and_from_commas(tokens)

    tables, aliases = _collect_tables(tokens)
    if not tables:
        raise SqlRejected("no_table", "SELECT 必须查白名单里的表")
    allowed = {a.lower() for a in allowlist}
    outside = sorted({t for t in tables if t not in allowed})
    if outside:
        raise SqlRejected("table_not_allowed", f"表不在白名单内：{', '.join(outside)}")

    known = set(tables) | aliases
    for i, t in enumerate(tokens):
        if t.kind == "punct" and t.text == ".":
            left = tokens[i - 1] if i > 0 else None
            right = tokens[i + 1] if i + 1 < len(tokens) else None
            if left is None or left.kind != "word" or right is None or right.kind not in ("word", "punct"):
                raise SqlRejected("bad_reference", f"限定名格式不对（位置 {t.pos}）")
            if right.kind == "punct" and right.text != "*":
                raise SqlRejected("bad_reference", f"限定名格式不对（位置 {t.pos}）")
            if left.text.lower() not in known:
                raise SqlRejected("bad_reference", f"{left.text}.{right.text} 引用的不是本句声明的表或别名")

    placeholders = tuple(t.text for t in tokens if t.kind == "param")
    return GuardedSql(sql=sql, placeholders=placeholders, tables=tuple(dict.fromkeys(tables)))


def _check_calls_and_from_commas(tokens: list[Token]) -> None:
    """函数只许白名单内的聚合/字符串函数；FROM 子句里不许逗号连表（连表只许显式 JOIN）。"""
    depth, in_from = 0, False
    for i, t in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if t.kind == "word":
            low = t.text.lower()
            prev = tokens[i - 1] if i > 0 else None
            if nxt is not None and nxt.kind == "punct" and nxt.text == "(" and prev is not None \
                    and prev.kind == "punct" and prev.text == ".":
                # e.lower(...) 在库里会被当成「模式/库 e 下的函数」，绕过函数白名单
                raise SqlRejected("function_not_allowed", f"不许调用带限定名的函数 {prev.text}{t.text}()")
            if nxt is not None and nxt.kind == "punct" and nxt.text == "(" \
                    and low not in ALLOWED_FUNCTIONS and low not in _WORDS_BEFORE_PAREN:
                raise SqlRejected("function_not_allowed", f"不许调用函数 {t.text}()（只许 "
                                  + "、".join(sorted(ALLOWED_FUNCTIONS)) + "）")
            if low == "from" and depth == 0:
                in_from = True
            elif low in _FROM_END and depth == 0:
                in_from = False
            elif low == "offset":
                prev2 = tokens[i - 2] if i >= 2 else None
                prev1 = tokens[i - 1] if i >= 1 else None
                if depth != 0 or prev2 is None or prev2.kind != "word" or prev2.text.lower() != "limit" \
                        or prev1 is None or prev1.kind not in ("number", "param"):
                    raise SqlRejected("bad_offset", "OFFSET 只许紧跟在 LIMIT n 之后（也不许拿来当别名）")
        elif t.kind == "punct":
            if t.text == "(":
                depth += 1
            elif t.text == ")":
                depth -= 1
                if depth < 0:
                    raise SqlRejected("bad_paren", "括号不配对")
            elif t.text == "," and in_from and depth == 0:
                raise SqlRejected("comma_join", "FROM 子句里不许用逗号连表，只许显式 JOIN")
    if depth != 0:
        raise SqlRejected("bad_paren", "括号不配对")


def _collect_tables(tokens: list[Token]) -> tuple[list[str], set[str]]:
    """取 FROM / JOIN 之后的表名与别名。表名后紧跟 '.' 视为带库名/模式名，直接拒。"""
    tables: list[str] = []
    aliases: set[str] = set()
    i, n = 0, len(tokens)
    while i < n:
        t = tokens[i]
        low = t.text.lower() if t.kind == "word" else ""
        if low == "from" or low in _JOIN_WORDS:
            i = _read_table_list(tokens, i + 1, tables, aliases, allow_comma=False)
            continue
        i += 1
    return tables, aliases


def _read_table_list(tokens: list[Token], i: int, tables: list[str], aliases: set[str],
                     allow_comma: bool) -> int:
    n = len(tokens)
    while True:
        if i >= n or tokens[i].kind != "word":
            raise SqlRejected("bad_from", "FROM / JOIN 之后必须直接跟表名（不许子查询或表函数）")
        name = tokens[i].text
        if i + 1 < n and tokens[i + 1].kind == "punct" and tokens[i + 1].text == ".":
            raise SqlRejected("qualified_table", f"表名不许带库名或模式名：{name}.{tokens[i + 2].text if i + 2 < n else ''}")
        if i + 1 < n and tokens[i + 1].kind == "punct" and tokens[i + 1].text == "(":
            raise SqlRejected("bad_from", f"FROM / JOIN 之后不许跟函数调用：{name}(")
        tables.append(name.lower())
        i += 1
        if i < n and tokens[i].kind == "word" and tokens[i].text.lower() == "as":
            i += 1
            if i >= n or tokens[i].kind != "word" or tokens[i].text.lower() in _ALIAS_STOP:
                raise SqlRejected("bad_alias", f"AS 之后必须是普通别名，不许是子句关键字（{name}）")
        if i < n and tokens[i].kind == "word" and tokens[i].text.lower() not in _ALIAS_STOP:
            aliases.add(tokens[i].text.lower())
            i += 1
        if allow_comma and i < n and tokens[i].kind == "punct" and tokens[i].text == ",":
            i += 1
            continue
        return i
