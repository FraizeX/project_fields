"""
Log parser for Loghub HDFS_v1 (and similar text logs).

EDUCATIONAL NOTE
----------------
A raw log line is unstructured text, but it usually has a hidden grammar:
    <timestamp> <pid> <level> <source>: <message>
Parsing turns each line into a record we can reason about. Only `message`
goes to the ML model; the other fields drive filtering, evidence, and onset
timestamps in the UI.
"""
import re
from dataclasses import dataclass
from typing import Iterator, Optional
from ..config import HDFS_LINE_RE

_LINE_RE = re.compile(HDFS_LINE_RE)


@dataclass
class LogRecord:
    line_no: int
    raw: str
    timestamp: Optional[str]
    pid: Optional[str]
    level: Optional[str]
    source: Optional[str]
    message: Optional[str]

    @property
    def is_parsed(self) -> bool:
        return self.message is not None


def parse_line(line: str, line_no: int = 0) -> LogRecord:
    """Parse a single line. Lines that don't match the regex are kept raw
    so the user can still see them in the UI (e.g., stack-trace continuations)."""
    m = _LINE_RE.match(line.rstrip("\n"))
    if not m:
        return LogRecord(line_no, line, None, None, None, None, None)
    g = m.groupdict()
    return LogRecord(line_no, line, g["ts"], g["pid"], g["level"], g["source"], g["msg"])


def parse_file(path: str) -> Iterator[LogRecord]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            yield parse_line(line, i)


def anatomy_of(record: LogRecord) -> list[tuple[str, str]]:
    """(field_name, value) pairs feeding the educational breakdown widget."""
    return [
        ("Timestamp", record.timestamp or "(unparsed)"),
        ("Level",     record.level or "(unparsed)"),
        ("Source",    record.source or "(unparsed)"),
        ("Message",   record.message or record.raw.strip()),
    ]
