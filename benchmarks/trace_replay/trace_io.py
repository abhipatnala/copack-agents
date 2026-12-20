"""Read the public trace shards and turn one session into timed events.

Dataset: GitHub Copilot Coding Agent Traces 2026 (see ATTRIBUTION.md).

How `timestamp` is read. The dataset's schema does not say whether an
event's `timestamp` is its start or its end. This module reads it as the
END of the event, so an event covers [timestamp - duration_ms, timestamp].
Measured on the sessions of 2026-06-01 (`stats.py` prints the counts):
with the end reading, an LLM call almost never overlaps the next call of
its turn, and a tool batch almost never overlaps an LLM call. With the
start reading, about one call in three overlaps the next one. An agent
loop runs one step at a time, so the end reading is the one that fits.
`reading="start"` is kept so that the comparison can be made again.
"""

from __future__ import annotations

import calendar
import datetime
import gzip
import json
import math
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

READINGS = ("end", "start")


class TraceError(ValueError):
    """A session that cannot be replayed (for example, missing timing)."""


# All times in this package are milliseconds since the start of the dataset's
# week. Small numbers keep sub-millisecond durations exact in a float.
T0_UTC = "2026-06-01T00:00:00Z"
_T0_S = calendar.timegm((2026, 6, 1, 0, 0, 0))


_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?Z$", re.ASCII)
# A session id goes into the fleet file as `session_ref`, so it is held to a
# safe form. The dataset's ids are 32 hex characters.
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
SESSION_ID_RULE = "1 to 64 characters of letters, digits, `_`, `.` and `-`"


def parse_ts_ms(text: str) -> float:
    """'2026-06-01T05:21:39.829000000Z' -> milliseconds since T0_UTC.

    Only this form is taken, and only a real date and time: June 31, hour
    25, minute 61 and second 60 are refused.
    """
    m = _TS_RE.fullmatch(text) if isinstance(text, str) else None  # fullmatch: no newline at the end
    if m is None:
        raise TraceError(f"timestamp not understood: {text!r}")
    try:
        y, mo, d, h, mi, s = (int(g) for g in m.groups()[:6])
        datetime.datetime(y, mo, d, h, mi, s)  # refuses what is not a real date and time
        frac_ms = int(m.group(7).ljust(9, "0")[:9]) / 1e6 if m.group(7) else 0.0
        seconds = calendar.timegm((y, mo, d, h, mi, s))
    except (ValueError, OverflowError) as exc:
        raise TraceError(f"timestamp not understood: {text!r}") from exc
    return (seconds - _T0_S) * 1000.0 + frac_ms


def format_ts(ms: float) -> str:
    """Milliseconds since T0_UTC -> '2026-06-01T05:21:39Z' (whole seconds)."""
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_T0_S + int(ms // 1000)))
    except (ValueError, OverflowError, OSError) as exc:  # NaN, infinity, or past the platform's range
        raise TraceError(f"a time is out of range: {ms!r} ms") from exc


def cli_error_text(exc: BaseException) -> str:
    """One line for a command's error message, with no path of the host.

    A message of the operating system names the file by its last part only.
    """
    if isinstance(exc, OSError) and exc.filename is not None:
        return f"{exc.strerror or type(exc).__name__}: '{Path(str(exc.filename)).name}'"
    return " ".join(str(exc).split()) or type(exc).__name__


# What a command of this package turns into one line and exit code 2.
CLI_ERRORS = (TraceError, ValueError, OSError, OverflowError, RecursionError)


@dataclass(frozen=True)
class Event:
    """One LLM call or one tool batch. Times are ms since T0_UTC."""

    kind: str  # "llm" or "tool"
    start_ms: float
    end_ms: float
    turn: int  # index of the user turn in the session
    # LLM call
    initiator: str = ""  # "user" or "agent"
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    usable: bool = True  # False: no prompt token count, cannot be replayed
    # tool batch
    names: tuple[str, ...] = ()
    call_ms: tuple[float, ...] = ()

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


def _interval(record: dict, reading: str, what: str) -> tuple[float, float]:
    ts, dur = record.get("timestamp"), record.get("duration_ms")
    if ts is None or dur is None or isinstance(dur, bool) or not isinstance(dur, (int, float)):
        raise TraceError(f"{what} has no timestamp or no duration")
    if not math.isfinite(dur):
        raise TraceError(f"{what} has a duration that is not a finite number")
    if dur < 0:
        raise TraceError(f"{what} has a negative duration")
    t = parse_ts_ms(ts)
    return (t - dur, t) if reading == "end" else (t, t + dur)


def session_events(session: dict, reading: str = "end") -> list[Event]:
    """All events of a session, in start order.

    Rules:
    - A tool batch with no function call is left out (the publisher's own
      loader does the same). Its time counts as idle.
    - An LLM call with no prompt token count, or a count of 0, is kept as
      an event with `usable=False`. It is not idle time and it is not
      replayed.
    - A session with a call or batch that has no timestamp or duration
      raises TraceError. So does every other record that cannot be read
      (a month 13, a duration that is not a number, a token count that is
      text), so that one bad record never ends a run with a traceback.
    """
    if reading not in READINGS:
        raise ValueError(f"reading must be one of {READINGS}")
    try:
        return _session_events(session, reading)
    except TraceError:
        raise
    except (TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise TraceError(f"record not understood: {type(exc).__name__}: {exc}") from exc


def _count(tokens: dict, key: str) -> int:
    """A token count of the record. Missing or null is 0."""
    value = tokens.get(key)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TraceError(f"an LLM call has a `{key}` token count that is not a number")
    return int(value)


def _session_events(session: dict, reading: str) -> list[Event]:
    events: list[Event] = []
    for turn_idx, turn in enumerate(session.get("turns") or []):
        for call in turn.get("llm_calls") or []:
            start, end = _interval(call, reading, "an LLM call")
            tok = call.get("tokens") or {}
            prompt = _count(tok, "prompt")
            events.append(
                Event(
                    kind="llm",
                    start_ms=start,
                    end_ms=end,
                    turn=turn_idx,
                    initiator="user" if call.get("initiator_type") == "user" else "agent",
                    prompt=prompt,
                    completion=_count(tok, "completion"),
                    cached=_count(tok, "cached"),
                    usable=prompt > 0,
                )
            )
        for batch in turn.get("tool_batches") or []:
            calls = batch.get("function_calls") or []
            if not calls:
                continue
            start, end = _interval(batch, reading, "a tool batch")
            events.append(
                Event(
                    kind="tool",
                    start_ms=start,
                    end_ms=end,
                    turn=turn_idx,
                    names=tuple(str(c.get("name") or "unknown") for c in calls),
                    call_ms=tuple(float(c.get("duration_ms") or 0.0) for c in calls),
                )
            )
    # Start order. On a tie the shorter event first, then tools before calls.
    events.sort(key=lambda e: (e.start_ms, e.end_ms, e.kind == "llm"))
    return events


def shard_paths(data_dir: Path, dates: Iterable[str] | None = None) -> list[Path]:
    """Sorted shard files under data_dir/date=YYYY-MM-DD/."""
    days = sorted(p for p in Path(data_dir).glob("date=*") if p.is_dir())
    if dates is not None:
        wanted = set(dates)
        days = [p for p in days if p.name[len("date="):] in wanted]
    paths: list[Path] = []
    for day in days:
        paths.extend(sorted(day.glob("shard-*.jsonl.gz")))
    return paths


def iter_file(path: Path, keep_metadata: bool = False) -> Iterator[dict]:
    """Sessions of one .jsonl or .jsonl.gz file, in file order."""
    path = Path(path)
    where = f"{path.parent.name}/{path.name}"  # the shard, without the data folder
    opener = gzip.open if path.suffix == ".gz" else open
    number = 0
    with opener(path, "rb") as fh:
        while True:
            try:
                raw = fh.readline()
            except (OSError, EOFError, zlib.error) as exc:
                raise TraceError(f"{where}: cannot read after line {number}: {exc}") from exc
            if not raw:
                break
            number += 1
            if not raw.strip():
                continue
            try:
                session = json.loads(raw.decode("utf-8"))
            except ValueError as exc:  # not UTF-8, or not JSON
                raise TraceError(f"{where} line {number}: broken line: {exc}") from exc
            except RecursionError as exc:  # brackets nested too deep for the JSON reader
                raise TraceError(f"{where} line {number}: broken line: nested too deep") from exc
            if not isinstance(session, dict) or not isinstance(session.get("session_id"), str):
                raise TraceError(f"{where} line {number}: not a session record with a `session_id`")
            if not SESSION_ID_RE.fullmatch(session["session_id"]):
                raise TraceError(f"{where} line {number}: the `session_id` is not {SESSION_ID_RULE}")
            if not keep_metadata:
                try:
                    for turn in session.get("turns") or []:
                        for call in turn.get("llm_calls") or []:
                            call.pop("message_metadata", None)
                except (TypeError, AttributeError):
                    pass  # session_events refuses this record with a TraceError
            yield session


class DuplicateSessionError(TraceError):
    """The input holds two records with one session id."""


def unique_sessions(sessions: Iterable[dict]) -> Iterator[dict]:
    """Pass sessions on, and refuse a session id that comes twice.

    Two records with one id would make the output depend on the order of
    the input, so the run stops.
    """
    seen: set[str] = set()
    for session in sessions:
        sid = session["session_id"]
        if sid in seen:
            raise DuplicateSessionError(f"session id {sid} comes twice in the input")
        seen.add(sid)
        yield session


def iter_sessions(data_dir: Path, dates: Iterable[str] | None = None) -> Iterator[dict]:
    """Sessions of every shard under data_dir, in sorted shard order."""
    paths = shard_paths(data_dir, dates)
    if not paths:
        # The message names the folder by its last part only, not by the host's path.
        raise FileNotFoundError(
            f"no shards under the data folder '{Path(data_dir).name}' for the dates asked; "
            "run scripts/fetch_copilot_traces.sh first"
        )
    for path in paths:
        yield from iter_file(path)
