"""Score the runs of experiment E2 against their predictions (files A and B of ``analysis.floor_predict``).

    python3 -m analysis.floor_score --file-a results/e2/prediction-a.json --file-a-sha256 <hash> \\
        --file-b f1=results/e2/prediction-b-f1.json ... --cells results/e2/cells.csv \\
        [--launch <name> ...] --out results/e2/score.csv

``--cells`` is a table with one row for each run, in the columns of ``results/aws-pilots/kvm_cells.csv``
(``cell``, ``status``, ``samples``, ``live_vms_at_stop``, ``swap_full_at_stop``, ``kernel_per_vm_mb``,
``swap_used_mb``, ``swap_peak_mb``) and a column ``launch``. A launch runs a cell once, so two rows
for one cell of one launch stop the score. So do a table with no ``launch`` column, rows of an
F launch that has no file B, and a row of a K launch for a cell that is not one of the control's.

Which file was read: the summary and the column ``prediction_sha256`` of the score give the
SHA-256 of file A and of each file B. ``--file-a-sha256`` is required: it is the hash of file A in
the pushed commit, and another file A stops the score. The score never runs without it.

Which launches are in the score: every launch that file A plans, every launch with a row or a
file B, and every launch that ``--launch`` names (one that started and that file A does not
plan). A cell with no row is ``not_run``. A K launch has lines for the control's cells only.
File A plans no cells for a launch that it does not name, so every cell of file A can have a
row there, and the summary names that launch.

The score has one line for each launch, cell and file. A prediction and its bands are read from
the file, never computed again here: the file is the rule. A cell misses when

  count  its stop is outside the band of the count,
  kind   the other thing stopped it (swap full, or not),
  k      the kernel memory for each VM in the stop sample is outside its band,
  swap   a floor cell: the swap in use is outside its band;
         a swap-full cell: the swap's peak (``swap_peak_mb``) is under its least value. The last
         sample before the kill can be a second old, so the swap in use is not read here. A row
         with no peak is read by the kernel's line on whether swap was full (``swap_full_at_stop``).

A run that ended with no OOM kill and with more live VMs than the upper end of the band of the
count is a miss on the count and on the kind: nothing stopped it where the prediction says.

A verdict is hit, miss, no_stop (the run has no stop to score: its own verdict beside the misses,
never a hit), not_run (no row), gated (file B kept the cell from running) or not_scored (file B
has no prediction for the cell, or the launch is the smoke launch, whose rows are never scored).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

from analysis.floor_predict import MIN_SAMPLES, SMOKE, FloorError

COLUMNS = ["launch", "cell", "counted", "file", "predicted_vms", "predicted_kind", "band_low_vms", "band_high_vms",
           "predicted_k_mb", "predicted_swap_gib", "stop_vms", "stop_kind", "k_mb", "swap_gib", "swap_peak_gib",
           "count", "kind", "k", "swap", "verdict", "why", "prediction_sha256"]
VERDICTS = ("hit", "miss", "no_stop", "not_run", "gated", "not_scored")
SMOKE_WHY = "the smoke launch's rows are never scored"


def _killed(row: dict[str, str]) -> bool:
    return row.get("status", "").startswith("DONE:OOM")


def _short(row: dict[str, str]) -> bool:
    return bool(row.get("samples")) and float(row["samples"]) < MIN_SAMPLES


def seen_of(row: dict[str, str]) -> tuple[dict[str, float | bool | None] | None, str]:
    """What a run's row says about its stop, or why it has none."""
    if not _killed(row):
        return None, f"the run did not end at an OOM kill: {row.get('status', '')[:60]}"
    if _short(row):
        return None, f"fewer than {MIN_SAMPLES} one-second samples"
    try:
        return {"vms": float(row["live_vms_at_stop"]), "swap_full": row["swap_full_at_stop"] == "1",
                "k_mb": float(row["kernel_per_vm_mb"]), "swap_gib": float(row["swap_used_mb"]) / 1024,
                "swap_peak_gib": float(row["swap_peak_mb"]) / 1024 if row.get("swap_peak_mb") else None}, ""
    except (KeyError, ValueError):
        return None, "the row has no stop: a number is missing"


def live_without_kill(row: dict[str, str]) -> float | None:
    """The live VMs at the end of a run that no OOM kill ended. None: the run was killed, is too short, or has no count."""
    if _killed(row) or _short(row):
        return None
    try:
        return float(row["live_vms_at_stop"])
    except (KeyError, ValueError):
        return None


def judge(pred: dict[str, object], seen: dict[str, float | bool | None]) -> dict[str, str]:
    """The four parts of the miss rule for one prediction and one stop, the verdict, and why."""
    low, high = pred["band_vms"]  # type: ignore[misc]
    k_low, k_high = pred["band_k_mb"]  # type: ignore[misc]
    parts, why = {}, []
    parts["count"] = "hit" if low <= seen["vms"] <= high else "miss"
    if parts["count"] == "miss":
        why.append(f"the stop of {seen['vms']:g} VMs is outside {low:g} to {high:g}")
    parts["kind"] = "hit" if (pred["kind"] == "swap_full") == seen["swap_full"] else "miss"
    if parts["kind"] == "miss":
        why.append(f"swap was {'full' if seen['swap_full'] else 'not full'} at the stop, and the prediction is {pred['kind']}")
    parts["k"] = "hit" if k_low <= seen["k_mb"] <= k_high else "miss"
    if parts["k"] == "miss":
        why.append(f"k of {seen['k_mb']:g} MiB is outside {k_low:g} to {k_high:g}")
    if pred["kind"] == "floor":
        s_low, s_high = pred["band_swap_gib"]  # type: ignore[misc]
        parts["swap"] = "hit" if s_low <= seen["swap_gib"] <= s_high else "miss"
        if parts["swap"] == "miss":
            why.append(f"swap in use of {seen['swap_gib']:.2f} GiB is outside {s_low:g} to {s_high:g}")
    elif seen["swap_peak_gib"] is None:
        parts["swap"] = "hit" if seen["swap_full"] else "miss"
        if parts["swap"] == "miss":
            why.append("the row has no swap peak, and the kernel's line says that swap was not full")
    else:
        parts["swap"] = "hit" if seen["swap_peak_gib"] >= pred["swap_min_gib"] else "miss"  # type: ignore[operator]
        if parts["swap"] == "miss":
            why.append(f"the swap's peak of {seen['swap_peak_gib']:.2f} GiB is under {pred['swap_min_gib']:g}")
    return {**parts, "verdict": "miss" if why else "hit", "why": "; ".join(why)}


def planned(file_a: dict[str, object]) -> dict[str, str]:
    """The launches that file A plans: the name of each, and its kind (smoke, F or K)."""
    plan = file_a.get("launches") or {}
    return {name: kind for kind, v in plan.items() if isinstance(v, dict) for name in v.get("names", [])}  # type: ignore[union-attr]


def score(file_a: dict[str, object], a_sha: str, files_b: dict[str, dict[str, object]], b_shas: dict[str, str],
          runs: list[dict[str, str]], started: tuple[str, ...] = ()) -> list[dict[str, object]]:
    """One line for each launch, cell and file, in the order of the launches and of file A's cells.

    `a_sha` is the SHA-256 of file A, and `b_shas` has the SHA-256 of each file B. `started` names
    launches that started and that file A does not plan. Every check on the inputs is made here.
    """
    plan = planned(file_a)
    if not a_sha:
        raise FloorError("the score needs the SHA-256 of file A")
    if set(b_shas) != set(files_b):
        raise FloorError("each file B needs its SHA-256, and no other launch has one")
    for launch, b in files_b.items():
        if b.get("launch") != launch:
            raise FloorError(f"the file B given for the launch {launch!r} is file B of the launch {b.get('launch')!r}")
        if b.get("file_a_sha256") != a_sha:
            raise FloorError(f"file B of the launch {launch!r} was made from another file A")
    by_key: dict[tuple[str, str], dict[str, str]] = {}
    for r in runs:
        if "launch" not in r:
            raise FloorError("the table of runs has no launch column")
        if not r["launch"]:
            raise FloorError(f"a row of the cell {r.get('cell', '')} has no launch")
        key = (r["launch"], r["cell"])
        if key in by_key:
            raise FloorError(f"two rows for the cell {key[1]} of the launch {key[0]!r}: a launch runs a cell once")
        by_key[key] = r
    known = {c["cell"] for c in file_a["cells"]}  # type: ignore[union-attr]
    unknown = sorted({cell for _, cell in by_key} - known)
    if unknown:
        raise FloorError(f"rows of cells that file A does not have: {', '.join(unknown)}")
    no_b = sorted({launch for launch, _ in by_key if plan.get(launch) == "F"} - set(files_b))
    if no_b:
        raise FloorError(f"rows of an F launch and no file B for it: {', '.join(no_b)}")
    control = {c["cell"] for c in (file_a.get("control") or {}).get("cells", [])}  # type: ignore[union-attr]
    # A K launch runs the control's cells only: a row of another cell there is a run that file A does not plan.
    stray = sorted((launch, cell) for launch, cell in by_key if plan.get(launch) == "K" and cell not in control)
    if stray:
        raise FloorError("rows of cells that file A does not plan for their launch: "
                         + ", ".join(f"{cell} in the K launch {launch}" for launch, cell in stray))
    launches = sorted({launch for launch, _ in by_key} | set(files_b) | set(started) | set(plan))
    out: list[dict[str, object]] = []
    for launch in launches:
        sources = [("A", file_a, a_sha)] + ([("B", files_b[launch], b_shas[launch])] if launch in files_b else [])
        for name, source, sha in sources:
            for pred in source["cells"]:  # type: ignore[union-attr]
                row = by_key.get((launch, pred["cell"]))
                if plan.get(launch) == "K" and pred["cell"] not in control:
                    continue  # a K launch runs the control's cells only
                line: dict[str, object] = {"launch": launch, "cell": pred["cell"], "counted": pred["counted"], "file": name,
                                           "prediction_sha256": sha}
                gate = str(pred.get("gate", "run"))
                if "vms" in pred:
                    line.update({"predicted_vms": pred["vms"], "predicted_kind": pred["kind"], "band_low_vms": pred["band_vms"][0],
                                 "band_high_vms": pred["band_vms"][1], "predicted_k_mb": pred["k_mb"],
                                 "predicted_swap_gib": pred["swap_in_use_gib"]})
                seen, reason = seen_of(row) if row else (None, "")
                if seen:
                    peak = seen["swap_peak_gib"]
                    line.update({"stop_vms": seen["vms"], "stop_kind": "swap_full" if seen["swap_full"] else "swap_not_full",
                                 "k_mb": seen["k_mb"], "swap_gib": round(float(seen["swap_gib"]), 2),
                                 "swap_peak_gib": "" if peak is None else round(float(peak), 2)})
                live = live_without_kill(row) if row else None
                if live is not None:
                    line.update({"stop_vms": live, "stop_kind": "no_kill"})
                if launch == SMOKE or plan.get(launch) == "smoke":
                    line.update({"verdict": "not_scored", "why": SMOKE_WHY})
                elif "vms" not in pred:
                    line.update({"verdict": "not_scored", "why": gate})
                elif row is None:
                    line.update({"verdict": "gated" if gate != "run" else "not_run", "why": "" if gate == "run" else gate})
                elif seen is not None:
                    line.update(judge(pred, seen))
                elif live is not None and live > pred["band_vms"][1]:
                    line.update({"count": "miss", "kind": "miss", "verdict": "miss",
                                 "why": f"the run ended with no OOM kill at {live:g} live VMs, above the band's upper end of "
                                        f"{pred['band_vms'][1]:g}"})
                else:
                    line.update({"verdict": "no_stop", "why": reason})
                out.append(line)
    return out


def to_csv(lines: list[dict[str, object]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for line in lines:
        w.writerow({c: line.get(c, "") for c in COLUMNS})
    return buf.getvalue()


def summary(lines: list[dict[str, object]], file_a: dict[str, object], a_sha: str, b_shas: dict[str, str]) -> str:
    """The hash of each prediction file, the verdicts for each file and each way that a cell counts,
    and the launches that file A does not plan."""
    out = [f"file A: sha256 {a_sha}"] + [f"file B of {launch}: sha256 {sha}" for launch, sha in sorted(b_shas.items())]
    plan = planned(file_a)
    for name in ("A", "B"):
        for counted in ("yes", "stop", "coarse", "no"):
            mine = [x for x in lines if x["file"] == name and x["counted"] == counted
                    and x["launch"] != SMOKE and plan.get(str(x["launch"])) != "smoke"]
            n = {v: sum(1 for x in mine if x["verdict"] == v) for v in VERDICTS}
            if mine:
                out.append(f"file {name}, counted {counted}: " + ", ".join(f"{v} {c}" for v, c in n.items() if c))
    extra = sorted({str(x["launch"]) for x in lines} - set(plan))
    if plan and extra:
        out.append(f"launches that file A does not plan: {', '.join(repr(x) for x in extra)}")
    return "\n".join(out) + "\n"


def _read(path: str) -> tuple[dict[str, object], str]:
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file-a", required=True)
    ap.add_argument("--file-a-sha256", required=True,
                    help="the SHA-256 of file A in the pushed commit; another file A stops the score")
    ap.add_argument("--file-b", action="append", default=[], metavar="LAUNCH=JSON", help="file B of one launch; once for each launch")
    ap.add_argument("--cells", required=True, help="one row for each run (see the module's text)")
    ap.add_argument("--launch", action="append", default=[], help="a launch that started and that file A does not plan")
    ap.add_argument("--out", required=True, help="the score, as CSV")
    args = ap.parse_args(argv)
    try:
        a, a_sha = _read(args.file_a)
        if args.file_a_sha256 != a_sha:
            raise FloorError(f"{args.file_a} has the SHA-256 {a_sha}, not the one that --file-a-sha256 gives")
        files_b, b_shas = {}, {}
        for item in args.file_b:
            launch, _, path = item.partition("=")
            if launch in files_b:
                raise FloorError(f"two files B for the launch {launch!r}")
            files_b[launch], b_shas[launch] = _read(path)
        with open(args.cells, newline="", encoding="utf-8") as f:
            runs = list(csv.DictReader(f))
        lines = score(a, a_sha, files_b, b_shas, runs, tuple(args.launch))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(to_csv(lines), encoding="utf-8")
        sys.stdout.write(summary(lines, a, a_sha, b_shas))
    except (FloorError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"floor_score: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
