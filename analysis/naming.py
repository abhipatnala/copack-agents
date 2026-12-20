"""Names and printed values of number macros (interface contract 5).

A name is ``Num`` + area + cell tokens + metric + statistic + ``Old``. TeX
allows letters only, so each digit is spelled and a decimal point is ``Dot``.
A value is printed with digits, sign, decimal point and comma only.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

AREAS = {"Den", "Mic", "Cliff", "Sweep", "Fc", "Fleet", "Sim", "Min"}
HARNESS_AREA = {"density": "Den", "fc_micro": "Mic", "vllm_bench": "Sweep", "real_agent": "Fc", "messy": "Fleet",
                "kv_sim": "Sim", "fc_e2e": "Sim"}
STATISTICS = {"", "Lo", "Hi", "Gain", "GainLo", "GainHi", "Ratio", "RatioLo", "RatioHi", "Count", "Diff",
              "DiffLo", "DiffHi", "Seeds", "Failed", "Blocks", "Runs", "LeftOut", "Min", "Max"}

# What a column measures, where its name could be read as something else. A figure prints this
# text in the place of the column name. gate_closed_share_pct: the gate is closed while at least
# one LLM request waits for its first token. It is not the time in which sandbox I/O stood still.
COLUMN_MEANING = {"gate_closed_share_pct": "time with an LLM request waiting for its first token (%)"}

_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
# Unit suffixes of result columns. A name carries the metric, the paper's text carries the unit.
_UNITS = {"s", "ms", "mb", "gb", "gib", "pct", "x", "w", "c", "m"}
_NAME_RE = re.compile(r"^Num[A-Za-z]+$")

# Values of a common column that get no token (the default that a name leaves out).
NO_TOKEN = {("evict", "none"), ("sched", "none"), ("admit_order", "none"), ("sandbox_runtime", "none"),
            ("offload", "1")}


def spell(text: str) -> str:
    """Letters stay, digits are spelled one by one, a point is ``Dot``, the rest is dropped."""
    out = []
    for ch in text:
        if ch.isdigit():
            out.append(_DIGITS[int(ch)])
        elif ch == ".":
            out.append("Dot")
        elif ch.isalpha() and ch.isascii():
            out.append(ch)
    return "".join(out)


def camel(text: str) -> str:
    """``ttft_p50`` gives ``TtftPFiveZero``. Words split at anything that is not a letter or digit."""
    words = [w for w in re.split(r"[^A-Za-z0-9.]+", text) if w]
    return "".join(spell(w[:1].upper() + w[1:]) for w in words)


def metric_token(column: str) -> str:
    """The results column in CamelCase without its unit: ``makespan_s`` gives ``Makespan``.

    A unit after ``per`` is part of the metric and stays (``gen_toks_per_s``).
    ``n_ok`` is the count of intact VMs and is published as ``Vms``.
    """
    if column == "n_ok":
        return "Vms"
    parts = column.split("_")
    if len(parts) > 1 and parts[-1] in _UNITS and parts[-2] != "per":
        parts = parts[:-1]
    return camel("_".join(parts))


UNITS = ("Ms", "Sec")
_UNIT_PER_SECOND = {"Ms": 1000.0, "Sec": 1.0}


def time_unit(column: str) -> str | None:
    """The unit of a time column by its name: ``Ms``, ``Sec``, or None if the column is not a time."""
    if column.endswith("_ms"):
        return "Ms"
    if column.endswith("_s") and not column.endswith("_per_s"):
        return "Sec"
    return None


def value_token(column: str, unit: str | None = None) -> str:
    """The metric token of a value macro. A time carries its unit token: ``Ms`` or ``Sec``.

    ``unit`` is the unit the value is printed in. Without it a time keeps the
    unit of its column. ``Gain`` and ``Ratio`` have no unit and use
    ``metric_token``.
    """
    native = time_unit(column)
    if native is None:
        if unit is not None:
            raise ValueError(f"{column} is not a time, so it takes no unit token")
        return metric_token(column)
    if (unit or native) not in UNITS:
        raise ValueError(f"the unit of a time is one of {UNITS}, got {unit!r}")
    return metric_token(column) + (unit or native)


def unit_factor(column: str, unit: str | None) -> float:
    """What to multiply a time column's value by to print it in ``unit``."""
    native = time_unit(column)
    if native is None or unit is None:
        return 1.0
    return _UNIT_PER_SECOND[unit] / _UNIT_PER_SECOND[native]


# Every cell token with a fixed spelling, in one table. Contract 5 copies it. Other cell
# tokens are made by a rule: N and the fleet size, Ctx and a prompt length, Buf and a size
# and G, a model size and B, Vs and the baseline's tokens, and the CamelCase of a new
# policy token or of a cell_extra key and value.
CELL_TOKENS = {
    # eviction (common column evict)
    "Lru": "evict=lru", "Arc": "evict=arc", "Ab": "evict=auto_belady", "Hiq": "evict=high_queue",
    "Loq": "evict=low_queue",
    # scheduler (sched)
    "Fcfs": "sched=fcfs", "Srpf": "sched=srpf", "Vft": "sched=vft",
    "Aging": "sched=aging", "Attained": "sched=attained", "Vtc": "sched=vtc",
    # the other common columns
    "Gate": "io_gate=1", "NoGate": "io_gate=0", "Fifo": "admit_order=fifo", "Warm": "admit_order=warm",
    "Proc": "sandbox_runtime=process", "Vm": "sandbox_runtime=firecracker", "Mock": "sandbox_runtime=mock",
    "NoOff": "offload=0", "Eager": "enforce_eager=1", "Graphs": "enforce_eager=0",
    # cells of the old results (df43d56)
    "NoSwapUniq": "density mode S0_noswap_unique", "NoSwapGold": "density mode S0_noswap_golden",
    "SwapEightG": "density mode S1_swap_8g_golden", "SwapThreeTwoG": "density mode S2_swap_32g_golden",
    "Base": "density mode V2_uffd_noswap (CoPack base)", "Clus": "clustered userfaultfd mode (CoPack clustered)",
    "C": "density workload calib_c", "Py": "density workload py314",
    "File": "micro-benchmark backend file", "Uffd": "micro-benchmark backend uffd",
    "UffdClus": "micro-benchmark backend uffd, clustered",
    "Unsched": "mode unscheduled (no scheduler, no freeze)", "Coloc": "mode coloc_v22 in the two-turn ramp",
    "FourTurn": "four turns per agent", "VTwoTwo": "mode coloc_v22 (full dump)", "VTwoFour": "mode coloc_v24",
    "TThree": "simulated trace T3", "TFive": "simulated trace T5", "Swap": "simulated mode B0_swap_golden",
}
_SPELLED = "(?:" + "|".join(_DIGITS) + ")"
_MADE_TOKEN_RE = re.compile(rf"^(?:N{_SPELLED}+|Ctx{_SPELLED}+|Buf(?:{_SPELLED}|Dot)+G|(?:{_SPELLED}|Dot)+B)$")


def is_cell_token(token: str) -> bool:
    """True for a token of ``CELL_TOKENS`` or one made by a rule (see the table's comment)."""
    if token in CELL_TOKENS or _MADE_TOKEN_RE.match(token):
        return True
    if token.startswith("Vs") and len(token) > 2:
        rest = token[2:]
        return any(rest == t or (rest.startswith(t) and is_cell_token("Vs" + rest[len(t):]))
                   for t in list(CELL_TOKENS) + [m.group(0) for m in [_MADE_PREFIX_RE.match(rest)] if m])
    return False


_MADE_PREFIX_RE = re.compile(rf"^(?:N{_SPELLED}+|(?:{_SPELLED}|Dot)+B)")


# (factor, value) -> token, read from the table. A new eviction or scheduler token (a new
# policy) gets its CamelCase. The flag and enum columns take their tokens from the table only.
_FACTOR_TOKEN = {tuple(meaning.split("=", 1)): tok for tok, meaning in CELL_TOKENS.items()
                 if re.fullmatch(r"[a-z_]+=[a-z0-9_]+", meaning)}
_TABLE_ONLY = {"io_gate", "admit_order", "sandbox_runtime", "offload", "enforce_eager"}


def evict_token(value: str) -> str:
    return factor_token("evict", value)


def model_token(model: str) -> str:
    """``.../Qwen2.5-Coder-14B-Instruct-AWQ`` gives ``OneFourB``. Without a size, the whole name."""
    m = re.search(r"(\d+(?:\.\d+)?)[Bb]\b", model)
    return spell(m.group(1)) + "B" if m else camel(model.rsplit("/", 1)[-1])


def factor_token(factor: str, value: str) -> str:
    """The name token for one factor of a cell."""
    if (factor, value) in NO_TOKEN:
        return ""
    if (factor, value) in _FACTOR_TOKEN:  # the table
        return _FACTOR_TOKEN[(factor, value)]
    if factor in _TABLE_ONLY:
        raise ValueError(f"no cell token for {factor}={value}")
    if factor == "fleet_n":
        return "N" + spell(value)
    if factor == "model":
        return model_token(value)
    if factor.startswith("x_"):
        return camel(factor[2:]) + spell(value) if re.fullmatch(r"[0-9.]+", value) else camel(factor[2:]) + camel(value)
    return camel(value)


def macro_name(area: str, cell: list[str], metric: str, statistic: str = "", *, old: bool = False) -> str:
    """Build a macro name. ``cell`` holds ready tokens, eviction first, then scheduler, then the rest."""
    if area not in AREAS:
        raise ValueError(f"unknown area {area!r}")
    if statistic not in STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}")
    name = "Num" + area + "".join(cell) + metric + statistic + ("Old" if old else "")
    if not _NAME_RE.match(name):
        raise ValueError(f"a macro name has letters only: {name!r}")
    if not old and name.endswith("Old"):
        raise ValueError(f"only OLD numbers end in Old: {name!r}")
    return name


def fmt_value(x: float, decimals: int) -> str:
    """Print a number for the paper: fixed decimals, a comma between thousands, no negative zero.

    Rounding is half away from zero on the shortest decimal form of the
    float, so a cell written as 345.45 prints as 345.5 (binary rounding of
    the float would give 345.4).
    """
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    text = f"{d:,.{decimals}f}"
    if text.startswith("-") and not any(ch in "123456789" for ch in text):
        text = text[1:]
    return text


def default_decimals(column: str) -> int:
    """Decimals for a raw results column, by its unit."""
    parts = column.split("_")
    unit = parts[-1]
    if column in ("speedup_vs_cold",) or unit == "x":
        return 2
    if unit in ("gb", "gib", "m"):
        return 2
    if unit in ("s", "pct", "w") or column.endswith("_per_min"):
        return 1
    if unit == "ms":
        return 1
    if column in ("avg_freeze_mb", "avg_diff_mb", "sb_kernel_peak_mb", "sb_kernel_mb", "coord_rss_mb"):
        return 1
    return 0
