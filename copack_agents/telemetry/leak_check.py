"""The leak rule for every file that a benchmark writer makes.

No results file may hold a host name, an instance or account id, a user name,
an address or a path of the host that ran the benchmark. This module is the
one place that says what such a value looks like. Result rows, plan files,
side files, a saved config copy and the saved diff of a dirty tree all go
through it.

Two sources of deny patterns:

- ``GENERIC_LEAK_PATTERNS``, tracked here. They describe forms (a path, a
  cloud resource id, an account number), never one site.
- Extra patterns from the file that ``COPACK_LEAK_PATTERNS_FILE`` names: one
  regular expression per line, lines that start with ``#`` ignored. That file
  is never tracked, so the markers of one site stay out of the repository.
  An error names such a pattern by its number among the file's pattern
  lines, never by its text. A file that is set and cannot be read is an
  error: the check never passes for lack of its patterns.

The rules:

- Values. A value of a row is a string, a number or null. Every value is
  checked as the text that the file holds, so a number is checked too.
- Paths. A value that starts with ``/``, ``~/``, ``./`` or ``../``, or holds
  one of them after white space, ``=``, ``:`` or a quote (straight, backtick
  or curly), is refused. A model id such as ``Org/Name`` passes, because its
  ``/`` follows a letter.
- Account numbers. A run of exactly 12 digits that stands alone is refused:
  not part of a longer run of digits or letters, and not the digits after a
  decimal point. Three groups of four digits with a hyphen or a space
  between them are refused too.
- Addresses. Four numbers of 1 to 3 digits with dots between them are an
  IPv4 address and are refused, except ``127.0.0.1`` and ``0.0.0.0``. A
  full stop or a fifth number after them changes nothing. An IPv6 address
  is refused, except ``::`` and ``::1``. A version of four numbers with dots
  looks like an address, so a writer spells it with ``spell_version``.
- Numbers. A decimal has at most 6 places (``trim_numbers``), in a number
  and in a string. A size is a
  whole number of KiB, or MiB or GiB as a decimal, and a time is in seconds
  or milliseconds. Then no honest number has 12 digits before its decimal
  point, and a hit of the account rule on a number is a true finding.
- Free text. A message that the harness did not write itself goes through
  ``free_text``: a path becomes ``<path>``, an address ``<ip>``, and text
  that still matches becomes one fixed token, so the row is kept. A label,
  an id or a model name is never replaced: a match refuses the row.
- A planned experiment id needs ``COPACK_LEAK_PATTERNS_FILE`` (an empty file
  is valid). ``DRY`` and ``OLD`` go on without it, with one warning line.
- An on-off variable of the environment holds ``0`` or ``1``.
"""

from __future__ import annotations

import os
import re
import sys
from decimal import Decimal
from typing import Any, Iterable

LEAK_PATTERNS_FILE_ENV = "COPACK_LEAK_PATTERNS_FILE"
REDACTED = "<redacted>"
MAX_DECIMALS = 6
MAX_FREE_TEXT = 160

# The free-text fields of the result files. The list is closed: every other value that matches a
# pattern refuses its row. `keep_free_text` applies `free_text` to exactly these fields.
FREE_TEXT_FIELDS = ("first_error", "error", "reason", "end_detail")

# A path at the start of a value, or after white space, =, : or a quote (straight, backtick or curly).
PATH_RULE = r"""(?:^|[\s=:'"`\u2018\u2019\u201c\u201d])(?:/|~/|\./|\.\./)"""
ACCOUNT_RULE = r"(?<![0-9A-Za-z])(?<![0-9]\.)[0-9]{12}(?![0-9A-Za-z])"
GROUPED_ACCOUNT_RULE = r"(?<![0-9A-Za-z])[0-9]{4}[- ][0-9]{4}[- ][0-9]{4}(?![0-9A-Za-z])"
# A decimal with more than 6 places, in a string as in a number. So 12 digits after a decimal
# point are no account number, and they are still not written.
DECIMAL_RULE = r"[0-9]\.[0-9]{7,}"

GENERIC_LEAK_PATTERNS: tuple[str, ...] = (
    r"\bi-[0-9a-f]{8,17}\b",
    r"\b(vpc|sg|subnet|ami|vol|eni)-[0-9a-f]{8,17}\b",
    ACCOUNT_RULE,
    GROUPED_ACCOUNT_RULE,
    DECIMAL_RULE,
    r"\bip-[0-9]+-[0-9]+-[0-9]+-[0-9]+\b",
    r"/home/",
    r"/local/",
    r"/Users/",
    r"/mnt/",
    r"/tmp/",
    r"@",
    r"\.internal\b",
    PATH_RULE,
)

# Four numbers of 1 to 3 digits with dots, with no digit directly before or after. A full stop
# or a fifth number may follow: "refused by 10.1.2.3." and "1.2.3.4.5" both hold an address.
_IPV4 = re.compile(r"(?<![0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9])")
_IPV4_ALLOWED = ("127.0.0.1", "0.0.0.0")
# Eight groups of hex digits with colons, or fewer groups around one "::".
_H16 = r"[0-9A-Fa-f]{1,4}"
_IPV6 = re.compile(
    r"(?<![0-9A-Za-z:.])(?:"
    rf"(?:{_H16}:){{7}}{_H16}"
    rf"|(?:{_H16}(?::{_H16}){{0,6}})?::(?:{_H16}(?::{_H16}){{0,6}})?"
    r")(?![0-9A-Za-z:])"
)
_IPV6_ALLOWED = ("::", "::1")
# A version from end to end: four numbers, then an optional tag that starts with a letter.
_FOUR_PART_VERSION = re.compile(r"([0-9]+\.[0-9]+\.[0-9]+)\.([0-9]+)((?:[-+_.]?[A-Za-z][0-9A-Za-z+_.-]*)?)")
_PATH_IN_TEXT = re.compile(r"(?<![A-Za-z0-9<])(?:~|\.{1,2})?/\S*")
_LONG_DECIMAL = re.compile(r"([0-9]\.[0-9]{6})[0-9]+")
# Characters that end or bend a line of a results file: C0 and C1 controls, DEL, U+2028, U+2029.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_PLANNED_ID = re.compile(r"E[0-9][0-9][a-z]?")
_warned_no_patterns_file = False


class LeakRuleError(ValueError):
    """A value that the leak rule refuses, or a pattern file that cannot be used."""


class LeakPattern:
    """A compiled deny pattern and the name that an error may print for it."""

    __slots__ = ("_re", "pattern")

    def __init__(self, regex: str, label: str | None = None) -> None:
        self._re = re.compile(regex)
        self.pattern = regex if label is None else label

    def search(self, value: str) -> Any:
        return self._re.search(value)


def load_leak_patterns(extra_file: str | None = None) -> list[LeakPattern]:
    """The generic patterns, then the patterns of the run-time file."""
    pats = [LeakPattern(p) for p in GENERIC_LEAK_PATTERNS]
    path = extra_file if extra_file is not None else os.environ.get(LEAK_PATTERNS_FILE_ENV, "")
    if not path:
        return pats
    # The cause is not chained: its text holds the path of the file, or a piece of a pattern,
    # and a traceback would print it. A byte-order mark at the start of the file is not a pattern.
    try:
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError):
        raise LeakRuleError(
            f"{LEAK_PATTERNS_FILE_ENV} names a file that cannot be read as UTF-8 text; nothing was written"
        ) from None
    n = 0
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n += 1
        try:
            pats.append(LeakPattern(line, f"run-time pattern {n}"))
        except re.error:
            raise LeakRuleError(
                f"run-time pattern {n} is not a regular expression; nothing was written"
            ) from None
    return pats


def _ipv4_refused(m: re.Match[str]) -> bool:
    """True unless the match is a local address that stands alone (no fifth number after it)."""
    return m.group(0) not in _IPV4_ALLOWED or bool(re.match(r"\.[0-9]", m.string[m.end():]))


def find_ipv4(value: str) -> str | None:
    """Return "an IPv4 address" if `value` holds one that is not allowed."""
    for m in _IPV4.finditer(value):
        if _ipv4_refused(m):
            return "an IPv4 address"
    return None


def find_ipv6(value: str) -> str | None:
    """Return "an IPv6 address" if `value` holds one other than ``::`` and ``::1``."""
    for m in _IPV6.finditer(value):
        if m.group(0) not in _IPV6_ALLOWED:
            return "an IPv6 address"
    return None


def find_leak(value: str, patterns: Iterable[Any]) -> str | None:
    """Return the name of the first rule that `value` breaks, or None."""
    for pat in patterns:
        if pat.search(value):
            return pat.pattern
    return find_ipv4(value) or find_ipv6(value)


def number_text(value: int | float) -> str:
    """The text that a CSV or JSON file holds for a number."""
    return repr(value)


def _decimals(value: float) -> int:
    if value != value or value in (float("inf"), float("-inf")):
        return 0
    return max(0, -int(Decimal(repr(value)).as_tuple().exponent))


def _check_one(where: str, value: Any, pats: list[Any], what: str) -> None:
    if value is None:
        return
    if isinstance(value, str):
        text = value
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LeakRuleError(
            f"{what} {where} is a {type(value).__name__}: a value is a string, a number or null; "
            "nothing was written"
        )
    else:
        if isinstance(value, float) and _decimals(value) > MAX_DECIMALS:
            raise LeakRuleError(
                f"{what} {where} has more than {MAX_DECIMALS} decimal places; nothing was written"
            )
        text = number_text(value)
    hit = find_leak(text, pats)
    if hit is not None:
        raise LeakRuleError(f"{what} {where} matches the leak pattern {hit}; nothing was written")


def check_row(row: dict[str, Any], patterns: Iterable[Any] | None = None) -> None:
    """Raise if a value of a results row breaks the leak rule. A row is flat.

    A value of a row is one line: a new line, a NUL or any other control
    character in it is refused. Free text loses them in ``free_text``.
    """
    pats = list(patterns) if patterns is not None else load_leak_patterns()
    for name, value in row.items():
        if isinstance(value, str) and _CONTROL.search(value):
            raise LeakRuleError(f"column {name} holds a control character or a new line; nothing was written")
        _check_one(str(name), value, pats, "column")


def keep_free_text(row: dict[str, Any], patterns: Iterable[Any] | None = None) -> dict[str, Any]:
    """A copy of the row with ``free_text`` applied to the fields of ``FREE_TEXT_FIELDS``, and to no other."""
    pats = list(patterns) if patterns is not None else load_leak_patterns()
    return {
        key: free_text(val, pats) if key in FREE_TEXT_FIELDS and isinstance(val, str) else val
        for key, val in row.items()
    }


def check_tree(obj: Any, patterns: Iterable[Any] | None = None, where: str = "file") -> None:
    """Raise if a key or a value of a nested file breaks the leak rule.

    For a plan file, a side file or a saved config copy, which may hold lists
    and objects. A flag (true or false) is allowed here.
    """
    pats = list(patterns) if patterns is not None else load_leak_patterns()
    if isinstance(obj, dict):
        for key, val in obj.items():
            _check_one(f"{where} (a key)", str(key), pats, "field")
            check_tree(val, pats, f"{where}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, val in enumerate(obj):
            check_tree(val, pats, f"{where}[{i}]")
    elif not isinstance(obj, bool):
        _check_one(where, obj, pats, "field")


def check_diff(diff: str, patterns: Iterable[Any] | None = None) -> None:
    """Raise if a line that a dirty tree adds breaks the leak rule.

    The new text of a diff is checked: each added line, and the name of each
    file that the change adds or edits. The other lines are in the commit
    already, and the hunk marks of every diff hold an ``@``. An added line is
    a line that starts with ``+`` inside a hunk, so an added line whose own
    text starts with ``++`` is one. A name is the text of a ``+++`` line
    outside a hunk, or of a ``Binary files`` line.

    The diff is split at the line feed only. ``str.splitlines`` also splits
    at a form feed, a carriage return and other marks, and the text after
    such a mark would then not be an added line.

    A diff that is not empty and has no hunk header is refused: it is in a
    form that this check cannot read, and it would be saved unchecked.
    """
    pats = list(patterns) if patterns is not None else load_leak_patterns()
    in_hunk = False
    hunks = 0
    for n, line in enumerate(diff.split("\n"), start=1):
        if line.startswith("diff --git "):
            in_hunk = False  # the header lines of the next file follow
            continue
        if line.startswith("@@"):
            in_hunk = True
            hunks += 1
            continue
        if in_hunk and line.startswith("+"):
            text = line[1:]
        elif not in_hunk and line.startswith("+++ ") and line[4:].strip() != "/dev/null":
            text = line[4:]
        elif not in_hunk and line.startswith("Binary files "):
            text = line[len("Binary files "):]
        else:
            continue
        hit = find_leak(text, pats)
        if hit is not None:
            raise LeakRuleError(
                f"line {n} of the dirty tree's diff matches the leak pattern {hit}. The diff is "
                "saved beside the rows, so commit the change or take it out; nothing was written"
            )
    if diff.strip() and hunks == 0:
        raise LeakRuleError(
            "the dirty tree's diff is not empty and has no hunk header, so its added lines cannot be "
            "checked. This is so when the only change is a file mode, a rename, an empty file or a "
            "binary file. Commit the change or take it out; nothing was written"
        )


def sanitize_error(text: str) -> str:
    """For free text: a path becomes <path>, an address <ip>, at most 160 characters.

    A path starts with a slash (after an optional ~, . or ..) that does not
    follow a letter or a digit, so the count in "CAP_OK:100/100" stays. A
    path with a space in it ends at the space for this rule, so when a later
    piece of the text still holds a slash, the whole text becomes one fixed
    token: the piece can be the rest of that path. A control character
    becomes a space, and a decimal is cut to 6 places.
    """
    out = _PATH_IN_TEXT.sub("<path>", _CONTROL.sub(" ", text))
    first = out.find("<path>")
    if first >= 0 and "/" in out[first:].replace("<path>", ""):
        return REDACTED
    return _LONG_DECIMAL.sub(r"\1", mask_addresses(out))[:MAX_FREE_TEXT]


def mask_addresses(text: str) -> str:
    """The text with each address that the rule refuses replaced by <ip>. The local ones stay."""
    def ip4(match: re.Match[str]) -> str:
        return "<ip>" if _ipv4_refused(match) else match.group(0)

    def ip6(match: re.Match[str]) -> str:
        return match.group(0) if match.group(0) in _IPV6_ALLOWED else "<ip>"

    return _IPV6.sub(ip6, _IPV4.sub(ip4, text))


def free_text(text: str, patterns: Iterable[Any] | None = None) -> str:
    """Free text made fit for a results file.

    It is sanitized. If it still matches a deny pattern it is replaced whole
    by one fixed token, so that the row is kept and the text is not written.
    """
    out = sanitize_error(text)
    pats = list(patterns) if patterns is not None else load_leak_patterns()
    return REDACTED if find_leak(out, pats) is not None else out


def trim_numbers(obj: Any) -> Any:
    """A copy of `obj` in which every decimal has at most 6 places."""
    if isinstance(obj, float):
        return round(obj, MAX_DECIMALS)
    if isinstance(obj, dict):
        return {key: trim_numbers(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [trim_numbers(val) for val in obj]
    return obj


def spell_version(text: str) -> str:
    """A version of four numbers with dots, spelled so that it is no IPv4 address.

    ``1.2.3.4`` becomes ``1.2.3-4``, and ``1.2.3.4rc1`` becomes ``1.2.3-4rc1``.
    Only a text that is such a version from end to end is changed. Any other
    text comes back as it is, so an address inside a longer text stays an
    address and the row check refuses it.
    """
    m = _FOUR_PART_VERSION.fullmatch(text)
    return f"{m.group(1)}-{m.group(2)}{m.group(3)}" if m else text


def on_off(name: str, default: str = "0") -> bool:
    """An on-off variable of the environment. Only 0 and 1 are values.

    Unset or empty means the default. Any other value is an error.
    """
    val = os.environ.get(name, "") or default
    if val not in ("0", "1"):
        raise LeakRuleError(f"{name} must be 0 or 1; nothing was written")
    return val == "1"


def is_planned_id(experiment_id: str) -> bool:
    return bool(_PLANNED_ID.fullmatch(experiment_id))


def require_patterns_file(experiment_id: str) -> None:
    """A planned experiment id needs the run-time pattern file (it may be empty).

    Only ``DRY`` and ``OLD`` go on without it, with one warning line per
    process. Every other id stops, also one that is not well formed.
    """
    global _warned_no_patterns_file
    if os.environ.get(LEAK_PATTERNS_FILE_ENV, ""):
        return
    if experiment_id not in ("DRY", "OLD"):
        raise LeakRuleError(
            f"an experiment id other than DRY and OLD needs {LEAK_PATTERNS_FILE_ENV} "
            "(an empty file is valid); nothing was written"
        )
    if not _warned_no_patterns_file:
        _warned_no_patterns_file = True
        # A terminal that has gone (a closed pipe, a hang-up) must not stop the run for a warning.
        try:
            print(f"warning: {LEAK_PATTERNS_FILE_ENV} is not set; only the tracked leak patterns are checked",
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass
