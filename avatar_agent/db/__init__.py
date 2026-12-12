"""数据库语音问答（企业接口预留第 1 项，真实现）：MySQL / PostgreSQL 只读连接 + 受控查询。

三道闸：guard.py（仅 SELECT、白名单表）→ templates.py（模板问答、参数绑定）→ connector.py（只读账号、
只读事务、语句超时）。qa.py 把三者串成「问题 → 播报文本 + 出处」。驱动按需导入，DB_ENGINE=off 时不碰。
"""

from .guard import GuardedSql, SqlRejected, check_select
from .templates import TemplateConfigError

__all__ = ["GuardedSql", "SqlRejected", "TemplateConfigError", "check_select"]
