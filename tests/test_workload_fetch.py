"""Checks of scripts/fetch_copilot_traces.sh that need no network."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "fetch_copilot_traces.sh"
ATTRIBUTION = REPO / "benchmarks" / "trace_replay" / "ATTRIBUTION.md"
ASSET_RE = re.compile(r"^(2026-06-0[1-7]) (\d+) ([0-9a-f]{64})$", re.M)


STAND_IN_MARK = "# stand-in for curl"
# The stand-in that every run gets unless the test brings its own: it writes
# the call to a log and fails. So no test here can reach the network,
# whatever the script under test does.
FAILING_CURL = f"""#!/usr/bin/env bash
{STAND_IN_MARK}: it fails
echo "$*" >> "$STUB_LOG"
exit 7
"""


def run(*args: str, env: dict[str, str] | None = None, script: Path = SCRIPT) -> subprocess.CompletedProcess:
    """Run the fetch script with a stand-in `curl` first on the path.

    A test that serves files brings its own stand-in in `env` (PATH and
    STUB_LOG). Every other run gets the failing one. The run does not
    start unless the `curl` that the script would find is a stand-in. The
    result has `curl_calls`, the calls that reached the stand-in.
    """
    with tempfile.TemporaryDirectory() as stub_root:
        full_env = dict(os.environ)
        if env is None or "STUB_LOG" not in env:
            stub = Path(stub_root) / "curl"
            stub.write_text(FAILING_CURL, encoding="utf-8")
            stub.chmod(0o755)
            full_env["PATH"] = f"{stub_root}{os.pathsep}{os.environ['PATH']}"
            full_env["STUB_LOG"] = str(Path(stub_root) / "curl.log")
        full_env.update(env or {})
        found = shutil.which("curl", path=full_env["PATH"])
        first = full_env["PATH"].split(os.pathsep)[0]
        if found is None or Path(found).parent != Path(first) or STAND_IN_MARK.encode() not in Path(found).read_bytes():
            raise AssertionError(f"the curl on the path is not the stand-in: {found}")
        r = subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=full_env, timeout=60)
        log = Path(full_env["STUB_LOG"])
        r.curl_calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return r


class TestFetchScript(unittest.TestCase):
    def test_no_run_starts_without_a_stand_in_first_on_the_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # A caller that brings an env with no stand-in in front is stopped.
            with self.assertRaisesRegex(AssertionError, "not the stand-in"):
                run(tmp, "2026-06-09", env={"PATH": os.environ["PATH"], "STUB_LOG": str(Path(tmp) / "log")})
            self.assertEqual(os.listdir(tmp), [])

    def test_planted_higher_limit_meets_only_the_failing_stand_in(self) -> None:
        # The script with one planted change: the default limit is 9 GB, so a
        # request for the whole release passes the size check and asks curl.
        text = SCRIPT.read_text(encoding="utf-8")
        old = 'MAX_BYTES="${COPACK_TRACE_MAX_BYTES:-2000000000}"'
        self.assertEqual(text.count(old), 1)
        dates = [f"2026-06-0{d}" for d in range(1, 8)]
        with tempfile.TemporaryDirectory() as tmp:
            mutant = Path(tmp) / "mutant" / "scripts" / "fetch_copilot_traces.sh"
            mutant.parent.mkdir(parents=True)
            mutant.write_text(text.replace(old, old.replace("2000000000", "9000000000")), encoding="utf-8")
            dest = Path(tmp) / "dest"
            r = run(str(dest), *dates, script=mutant)
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("over the limit", r.stderr)
            # The one call went to the stand-in, which failed. Nothing was fetched.
            self.assertEqual(len(r.curl_calls), 1)
            self.assertIn("date.2026-06-01.tar.gz", r.curl_calls[0])
            self.assertEqual(os.listdir(dest), [])

    def test_script_parses(self) -> None:
        r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_asset_table_matches_the_attribution_note(self) -> None:
        assets = ASSET_RE.findall(SCRIPT.read_text(encoding="utf-8"))
        self.assertEqual(len(assets), 7)
        self.assertEqual(sum(int(b) for _, b, _ in assets), 3_218_886_136)
        note = ATTRIBUTION.read_text(encoding="utf-8")
        for date, size, sha in assets:
            self.assertIn(f"date.{date}.tar.gz", note)
            self.assertIn(f"{int(size):,}", note)
            self.assertIn(sha, note)

    def test_refuses_a_destination_inside_the_repository(self) -> None:
        inside = REPO / "benchmarks" / "never-made-by-the-fetch-test"
        r = run(str(inside))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("inside the repository", r.stderr)
        self.assertFalse(inside.exists())
        self.assertEqual(r.curl_calls, [])

    def test_refuses_a_request_over_the_size_limit(self) -> None:
        # The size check runs before any network call.
        with tempfile.TemporaryDirectory() as tmp:
            r = run(tmp, env={"COPACK_TRACE_MAX_BYTES": "1000"})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("over the limit", r.stderr)
            self.assertEqual(os.listdir(tmp), [])
            self.assertEqual(r.curl_calls, [])

    def test_whole_release_is_over_the_default_limit(self) -> None:
        dates = [f"2026-06-0{d}" for d in range(1, 8)]
        with tempfile.TemporaryDirectory() as tmp:
            r = run(tmp, *dates, env={"COPACK_TRACE_MAX_BYTES": ""})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("3218886136 bytes", r.stdout)
            self.assertIn("over the limit", r.stderr)
            self.assertEqual(r.curl_calls, [])

    def test_refuses_an_unknown_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r = run(tmp, "2026-06-09")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no archive for date", r.stderr)
            self.assertEqual(r.curl_calls, [])


# A stand-in for `curl`. It serves local files and writes each call to a log,
# so these tests make no network call.
STUB_CURL = r"""#!/usr/bin/env bash
# stand-in for curl: it serves local files
echo "$*" >> "$STUB_LOG"
out=""; head=0; url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -sSIL) head=1; shift ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
case "$url" in
  */LICENSE) src="$STUB_LICENCE" ;;
  *) src="$STUB_ARCHIVE" ;;
esac
if [ "$head" = 1 ]; then
  printf 'HTTP/2 200\r\ncontent-length: %s\r\n\r\n' "$STUB_SIZE"
else
  cp "$src" "$out"
fi
"""
LICENCE_COPY = REPO / "tests" / "data" / "workload" / "LICENSE.CC-BY-4.0.txt"
DAY1_BYTES = "594479134"


class TestFetchRefusals(unittest.TestCase):
    """Wrong bytes from the download are refused, and no wrong file stays."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.dest = root / "dest"
        self.dest.mkdir()
        stub_dir = root / "stub"
        stub_dir.mkdir()
        self.stub = stub_dir / "curl"
        self.stub.write_text(STUB_CURL, encoding="utf-8")
        self.stub.chmod(0o755)
        self.log = root / "curl.log"
        self.wrong = root / "wrong-bytes"
        self.wrong.write_bytes(b"these are not the published bytes\n")
        self.env = {
            "PATH": f"{stub_dir}{os.pathsep}{os.environ['PATH']}",
            "STUB_LOG": str(self.log),
            "STUB_LICENCE": str(LICENCE_COPY),
            "STUB_ARCHIVE": str(self.wrong),
            "STUB_SIZE": DAY1_BYTES,
        }
        # The stand-in must be the `curl` that the script finds, or the test stops here.
        self.assertTrue(os.access(self.stub, os.X_OK))
        self.assertEqual(shutil.which("curl", path=self.env["PATH"]), str(self.stub))

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def test_tracked_licence_text_has_the_pinned_checksum(self) -> None:
        pinned = re.search(r'^LICENCE_SHA256="([0-9a-f]{64})"$', SCRIPT.read_text(encoding="utf-8"), re.M).group(1)
        self.assertEqual(hashlib.sha256(LICENCE_COPY.read_bytes()).hexdigest(), pinned)

    def test_default_is_two_days_under_the_limit(self) -> None:
        # A limit of one byte under the two days stops the run at the size
        # line, before any call of curl. The stand-in is on the path all the
        # same, so that this test can never reach the network.
        two_days = 594_479_134 + 621_345_734
        self.assertLess(two_days, 2_000_000_000)
        r = run(str(self.dest), env=dict(self.env, COPACK_TRACE_MAX_BYTES=str(two_days - 1)))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(f"requested: 2 archive(s), {two_days} bytes", r.stdout)
        self.assertIn("over the limit", r.stderr)
        self.assertEqual(os.listdir(self.dest), [])
        self.assertEqual(self.calls(), [])

    def test_wrong_size_is_refused_before_any_download(self) -> None:
        r = run(str(self.dest), "2026-06-01", env=dict(self.env, STUB_SIZE="123"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the server reports 123 bytes", r.stderr)
        self.assertEqual(os.listdir(self.dest), [])
        self.assertEqual(len(self.calls()), 1)  # the size question only
        self.assertNotIn("-o ", self.calls()[0])

    def test_wrong_licence_text_is_refused_and_does_not_stay(self) -> None:
        r = run(str(self.dest), "2026-06-01", env=dict(self.env, STUB_LICENCE=str(self.wrong)))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("licence text does not match its checksum", r.stderr)
        self.assertEqual(os.listdir(self.dest), [])  # no wrong file under the licence's name
        self.assertFalse(any("tar.gz" in c and "-o " in c for c in self.calls()))  # no archive was asked for

    def test_wrong_checksum_is_refused_and_nothing_is_unpacked(self) -> None:
        r = run(str(self.dest), "2026-06-01", env=self.env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("date 2026-06-01: checksum mismatch", r.stderr)
        self.assertNotIn("unpacked", r.stdout)
        # Only the licence text, which passed its check, is there: no archive,
        # no .part file, no shard folder and no FETCHED.txt.
        self.assertEqual(os.listdir(self.dest), ["LICENSE.CC-BY-4.0.txt"])
        self.assertTrue(any("date.2026-06-01.tar.gz" in c and "-o " in c for c in self.calls()))

    def test_wrong_file_under_the_archive_name_does_not_stay(self) -> None:
        (self.dest / "date.2026-06-01.tar.gz").write_bytes(b"left by an earlier run that broke\n")
        r = run(str(self.dest), "2026-06-01", env=self.env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("checksum mismatch", r.stderr)
        self.assertEqual(os.listdir(self.dest), ["LICENSE.CC-BY-4.0.txt"])


if __name__ == "__main__":
    unittest.main()
