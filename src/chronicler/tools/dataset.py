"""The dataset tool of the chat: read-only SQL on the DuckDB marts.

The numbers of an answer come from here and not from the memory of the model, so the
model gets SQL - but SQL written by a model is untrusted input. The chat opens a private
copy of the marts with the narrative and geometry tables dropped; that copy is read-only,
external access (files, HTTP, extensions) is off, the configuration is locked, only one
parsed ``SELECT``/``WITH`` statement passes, and results are fetched under a row limit and
a timer.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import duckdb
from pydantic import BaseModel, ConfigDict

# The chat reads a copy of the marts with these tables removed before any model SQL runs.
# The lexical check in ``check_sql`` is only a second line of defence; query_table() and
# query() can otherwise reach a table without writing its name in the statement.
HIDDEN_TABLES = ("narrative", "regions_geometry", "empire_border_geometry")
QUERY_START = re.compile(r"(?is)^(?:select|with)\b")
LEADING_COMMENT = re.compile(r"(?:--[^\n]*(?:\n|$)|/\*.*?\*/)", re.DOTALL)
CELL_CHARS = 400


class DatasetError(ValueError):
    """A query the dataset tool refuses or DuckDB rejects; the model sees the message."""


class QueryResult(BaseModel):
    """Rows of one query, as the model and the citation of a row read them."""

    model_config = ConfigDict(extra="forbid")

    sql: str
    columns: list[str]
    rows: list[list[str]]
    truncated: bool

    def row_texts(self) -> list[str]:
        """One line per row, ``column = value``, so that a cited row reads on its own."""
        return ["; ".join(f"{name} = {value}" for name, value in zip(self.columns, row))
                for row in self.rows]


_CONNECTIONS: dict[Path, duckdb.DuckDBPyConnection] = {}
_TEMP_DIRS: dict[Path, tempfile.TemporaryDirectory] = {}
_CONNECTING = threading.Lock()


def _drop_unreachable_views(connection: duckdb.DuckDBPyConnection) -> None:
    """Drop views whose binding stopped working after the hidden tables were removed."""
    views = connection.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'"
    ).fetchall()
    for (name,) in views:
        quoted = name.replace('"', '""')
        try:
            connection.execute(f'SELECT * FROM "{quoted}" LIMIT 0').fetchall()
        except duckdb.Error:
            connection.execute(f'DROP VIEW "{quoted}"')


def _sanitized_copy(path: Path) -> duckdb.DuckDBPyConnection:
    """Copy the marts, drop hidden tables, then reopen the copy read-only."""
    directory = tempfile.TemporaryDirectory(prefix="chronicler-marts-")
    copy = Path(directory.name) / "marts.duckdb"
    shutil.copyfile(path, copy)
    writable = duckdb.connect(str(copy))
    try:
        for table in HIDDEN_TABLES:
            writable.execute(f'DROP TABLE IF EXISTS "{table}"')
        _drop_unreachable_views(writable)
    finally:
        writable.close()
    connection = duckdb.connect(str(copy), read_only=True,
                                config={"enable_external_access": False, "threads": 1})
    connection.execute("SET lock_configuration = true")
    _TEMP_DIRS[path] = directory
    return connection


def connect(path: Path) -> duckdb.DuckDBPyConnection:
    """The read-only sanitized connection of the process.

    The chat never opens the source marts. A private copy has the hidden tables dropped
    before the model can issue SQL, so query_table('narr' || 'ative') has nothing to
    read. One connection per source file is kept open for the parallel queries of a
    turn; each query uses a cursor that can be interrupted alone.
    """
    with _CONNECTING:
        if path not in _CONNECTIONS:
            _CONNECTIONS[path] = _sanitized_copy(path)
        return _CONNECTIONS[path]


def _starts_with_query(sql: str) -> bool:
    """True after optional leading comments if the text starts with SELECT or WITH."""
    rest = sql
    while (match := LEADING_COMMENT.match(rest)) is not None:
        rest = rest[match.end():]
    return bool(QUERY_START.match(rest.lstrip()))


def check_sql(sql: str) -> str:
    """One parsed SELECT/WITH query, or the reason it is refused."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as error:
        raise DatasetError(f"invalid SQL: {error}") from error
    if len(statements) != 1:
        raise DatasetError("one statement only")
    if not _starts_with_query(sql):
        raise DatasetError("only one SELECT or WITH statement is allowed")
    statement = statements[0]
    if statement.type != duckdb.StatementType.SELECT:
        raise DatasetError("only one SELECT or WITH statement is allowed")
    query = statement.query.strip()
    named = {word.lower() for word in re.findall(r"[A-Za-z_]+", query)}
    hidden = sorted(named.intersection(HIDDEN_TABLES))
    if hidden:
        raise DatasetError(f"these tables are not open to the chat: {', '.join(hidden)}")
    return query


def run_query(sql: str, path: Path, max_rows: int, timeout_s: float) -> QueryResult:
    """Rows of one checked query, at most ``max_rows``, interrupted after ``timeout_s``."""
    statement = check_sql(sql)
    connection = connect(path).cursor()
    timer = threading.Timer(timeout_s, connection.interrupt)
    timer.start()
    try:
        cursor = connection.execute(statement)
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchmany(max_rows + 1)
    except duckdb.InterruptException as error:
        raise DatasetError(f"the query ran longer than {timeout_s:g} s") from error
    except duckdb.Error as error:
        raise DatasetError(f"DuckDB: {error}") from error
    finally:
        timer.cancel()
        connection.close()
    return QueryResult(sql=statement, columns=columns,
                       rows=[[_cell(value) for value in row] for row in rows[:max_rows]],
                       truncated=len(rows) > max_rows)


def _cell(value: object) -> str:
    """A value as text; long notes are cut, the model needs their start, not all of them."""
    text = "NULL" if value is None else str(value)
    return text if len(text) <= CELL_CHARS else text[:CELL_CHARS] + "..."


@lru_cache(maxsize=4)
def describe(path: Path) -> str:
    """The tables and columns the chat may query, sorted, for the tool description.

    The text goes into the cached prefix of every request, so it is built from the
    catalogue in a fixed order and changes only when the marts do.
    """
    connection = connect(path).cursor()
    try:
        columns = connection.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position").fetchall()
    finally:
        connection.close()
    tables: dict[str, list[str]] = {}
    for table, column, data_type in columns:
        if table not in HIDDEN_TABLES:
            tables.setdefault(table, []).append(f"{column} {data_type}")
    return "\n".join(f"{table}({', '.join(names)})" for table, names in tables.items())
