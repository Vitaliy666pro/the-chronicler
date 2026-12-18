"""The dataset tool of the chat: read-only SQL on the DuckDB marts.

The numbers of an answer come from here and not from the memory of the model, so the
model gets SQL - but SQL written by a model is untrusted input. Four walls stand between
it and anything but reading: the database is opened read-only, external access (files,
HTTP, extensions) is off and the configuration locked, only one ``SELECT``/``WITH``
statement passes, and every query runs under a row limit and a timer.
"""

from __future__ import annotations

import re
import threading
from functools import lru_cache
from pathlib import Path

import duckdb
from pydantic import BaseModel, ConfigDict

# The board's own retelling is not a source of the board, and geometry is WKT the model
# cannot read: neither is described to the model, and a query naming them is refused.
HIDDEN_TABLES = ("narrative", "regions_geometry", "empire_border_geometry")
STATEMENT_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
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
_CONNECTING = threading.Lock()


def connect(path: Path) -> duckdb.DuckDBPyConnection:
    """The read-only connection of the process, which can reach nothing outside the file.

    One per database file, kept open: DuckDB shares one database between the connections
    a process opens to the same file, so a second connection could not lock the already
    locked configuration again, and the parallel queries of one turn failed. Each query
    runs on a cursor of this connection instead - a connection of its own to the same
    database, which can be interrupted alone. The lock keeps the parallel first calls
    from opening it twice.
    """
    with _CONNECTING:
        if path not in _CONNECTIONS:
            connection = duckdb.connect(str(path), read_only=True,
                                        config={"enable_external_access": False, "threads": 1})
            connection.execute("SET lock_configuration = true")
            _CONNECTIONS[path] = connection
        return _CONNECTIONS[path]


def check_sql(sql: str) -> str:
    """The query without a trailing semicolon, or the reason it is refused."""
    statement = sql.strip().rstrip(";").strip()
    if not STATEMENT_START.match(statement):
        raise DatasetError("only one SELECT or WITH statement is allowed")
    if ";" in statement:
        raise DatasetError("one statement only: remove the semicolons")
    named = {word.lower() for word in re.findall(r"[A-Za-z_]+", statement)}
    hidden = sorted(named.intersection(HIDDEN_TABLES))
    if hidden:
        raise DatasetError(f"these tables are not open to the chat: {', '.join(hidden)}")
    return statement


def run_query(sql: str, path: Path, max_rows: int, timeout_s: float) -> QueryResult:
    """Rows of one checked query, at most ``max_rows``, interrupted after ``timeout_s``."""
    statement = check_sql(sql)
    connection = connect(path).cursor()
    timer = threading.Timer(timeout_s, connection.interrupt)
    timer.start()
    try:
        cursor = connection.execute(f"SELECT * FROM ({statement}) AS answer LIMIT {max_rows + 1}")
        rows = cursor.fetchall()
        columns = [column[0] for column in cursor.description]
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
