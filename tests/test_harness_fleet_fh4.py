"""The salt scope, the trace seed, and COPACK_ENFORCE_EAGER (contract 4c)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import (
    harness_signature,
    parse_dry,
    prompts_by_agent,
    read_csv_rows,
    run_main,
    run_script_on_stubs,
    script_text_at,
)

BASE = "df43d56833c6888fa08ed88415686c9242996a54"
# The dry run lets the harness read the fleet file, so it must be a real one.
FLEET_FILE = str(Path(__file__).resolve().parent / "data" / "fleet-example.json")
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]


def script(*args: str, **env: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="hf_fh4_") as d:
        return run_script_on_stubs(script_text_at(), Path(d), args=args, env=env)


def harness(argv: list[str], **env: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="hf_fh4_") as d:
        r = run_main(messy, Path(d), argv, env)
        r["rows"] = read_csv_rows(r["out_csv"]) if r["rc"] == 0 and not argv.count("--dry-run") else []
        return r


class TestEnforceEager(unittest.TestCase):
    def test_default_keeps_the_flag_of_the_base_commit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_fh4_") as d:
            base = run_script_on_stubs(script_text_at(BASE), Path(d))
        head = script()
        self.assertEqual([c["argv"] for c in head["servers"]], [c["argv"] for c in base["servers"]])
        for c in head["servers"]:
            self.assertIn("--enforce-eager", c["argv"])
            self.assertEqual(c["env"]["COPACK_ENFORCE_EAGER"], "1")

    def test_zero_drops_only_the_flag(self) -> None:
        on = script()
        off = script(COPACK_ENFORCE_EAGER="0")
        self.assertEqual(off["rc"], 0, off["stderr"])
        for a, b in zip(on["servers"], off["servers"]):
            self.assertNotIn("--enforce-eager", b["argv"])
            self.assertEqual([x for x in a["argv"] if x != "--enforce-eager"], b["argv"])
        for c in off["harness"]:
            self.assertIn("COPACK_ENFORCE_EAGER=0", c["argv"][: c["argv"].index("-u")])

    def test_zero_in_cells_and_dry_run(self) -> None:
        r = script("--dry-run", "--cells", "default,none.fcfs.gate.warm", "--n-list", "48", COPACK_ENFORCE_EAGER="0")
        for entry in parse_dry(r["stdout"]).values():
            self.assertNotIn("--enforce-eager", entry["server_argv"])
            self.assertEqual(entry["server_env"]["COPACK_ENFORCE_EAGER"], "0")

    def test_bad_value_stops_the_script(self) -> None:
        r = script("--dry-run", COPACK_ENFORCE_EAGER="yes")
        self.assertEqual(r["rc"], 2)
        self.assertEqual(r["calls"], [])

    def test_row_column_follows_the_variable(self) -> None:
        for value, want in (("1", "1"), ("0", "0")):
            r = harness(DELTA + ["--n-list", "2"], COPACK_ENFORCE_EAGER=value)
            self.assertEqual(r["rows"][0]["enforce_eager"], want)
        r = harness(DELTA + ["--n-list", "2"])
        self.assertEqual(r["rows"][0]["enforce_eager"], "1", "unset means 1, as every script did")


class TestSaltScope(unittest.TestCase):
    def salts(self, scope: str) -> dict[str, set]:
        r = harness(DELTA + ["--n-list", "8", "--salt-scope", scope])
        self.assertEqual(r["rc"], 0, r["error"])
        out: dict[str, set] = {}
        for e in r["rec"].events:
            if e["kind"] == "llm_call":
                out.setdefault(e["agent"], set()).add(e["cache_salt"])
        r["salts"] = out
        return r

    def test_agent_scope_gives_each_agent_its_own_salt(self) -> None:
        r = self.salts("agent")
        salts = [next(iter(s)) for s in r["salts"].values()]
        self.assertEqual(len(set(salts)), 8)
        self.assertIn("salt_scope=agent", r["rows"][0]["cell_extra"])

    def test_repo_scope_shares_a_salt_per_repo(self) -> None:
        r = self.salts("repo")
        repo_of = {p.agent_id: p.repo_idx for p in messy.sample_messy_fleet(8, 4, 42)}
        by_repo: dict[int, set] = {}
        for aid, s in r["salts"].items():
            by_repo.setdefault(repo_of[aid], set()).update(s)
        self.assertTrue(all(len(s) == 1 for s in by_repo.values()))
        self.assertEqual(len({next(iter(s)) for s in by_repo.values()}), len(by_repo))

    def test_none_sends_no_salt(self) -> None:
        r = self.salts("none")
        self.assertEqual({x for s in r["salts"].values() for x in s}, {None})
        self.assertIn("salt_scope=none", r["rows"][0]["cell_extra"])

    def test_unknown_scope_is_refused(self) -> None:
        self.assertEqual(harness(DELTA + ["--dry-run", "--salt-scope", "tenant"])["rc"], 2)


class TestTraceSeed(unittest.TestCase):
    def test_trace_seed_fixes_the_workload_across_run_seeds(self) -> None:
        a = harness(DELTA + ["--n-list", "4", "--seed", "42", "--trace-seed", "7"])
        b = harness(DELTA + ["--n-list", "4", "--seed", "43", "--trace-seed", "7"])
        self.assertEqual(prompts_by_agent(a["rec"]), prompts_by_agent(b["rec"]))
        self.assertEqual((a["rows"][0]["seed"], b["rows"][0]["seed"]), ("42", "43"))
        for r in (a, b):
            self.assertEqual(r["rows"][0]["workload_id"], "messy-n4-s7")
            self.assertIn("trace_seed=7", r["rows"][0]["cell_extra"].split(";"))

    def test_without_trace_seed_the_run_seed_draws_the_workload(self) -> None:
        a = harness(DELTA + ["--n-list", "4", "--seed", "7"])
        b = harness(DELTA + ["--n-list", "4", "--seed", "42", "--trace-seed", "7"])
        self.assertEqual(prompts_by_agent(a["rec"]), prompts_by_agent(b["rec"]))
        self.assertNotIn("trace_seed", a["rows"][0]["cell_extra"])
        c = harness(DELTA + ["--n-list", "4", "--seed", "42"])
        self.assertNotEqual(prompts_by_agent(a["rec"]), prompts_by_agent(c["rec"]))

    def test_trace_seed_zero(self) -> None:
        r = harness(DELTA + ["--n-list", "2", "--trace-seed", "0"])
        self.assertEqual(r["rc"], 0, r["error"])
        self.assertEqual(r["rows"][0]["workload_id"], "messy-n2-s0")


class TestScriptOptions(unittest.TestCase):
    def test_cells_pass_salt_scope_trace_seed_and_fleet_file(self) -> None:
        r = script("--dry-run", "--cells", "default", "--n-list", "48,96", "--seeds", "42,43",
                   "--salt-scope", "none", "--trace-seed", "7", "--fleet-file", FLEET_FILE)
        self.assertEqual(r["rc"], 0, r["stderr"])
        dry = parse_dry(r["stdout"])
        # A run's label holds the fleet file's name, so two fleet files never share a label.
        name = FLEET_FILE.rsplit("/", 1)[-1][: -len(".json")]
        self.assertEqual(sorted(dry), [f"auto_belady.vft.gate.warm_{name}_s42", f"auto_belady.vft.gate.warm_{name}_s43"])
        for entry in dry.values():
            sig = harness_signature(entry["harness_argv"])
            self.assertEqual(sig["harness.salt-scope"], "none")
            self.assertEqual(sig["harness.trace-seed"], "7")
            self.assertEqual(sig["harness.fleet-file"], FLEET_FILE)
            self.assertNotIn("harness.n-list", sig)

    def test_default_options_add_no_argument(self) -> None:
        r = script("--dry-run", "--cells", "default", "--n-list", "48")
        sig = harness_signature(parse_dry(r["stdout"])["auto_belady.vft.gate.warm_n48_s42"]["harness_argv"])
        self.assertEqual(sig["harness.salt-scope"], "agent")
        self.assertNotIn("harness.trace-seed", sig)
        self.assertNotIn("harness.fleet-file", sig)

    def test_bad_values_stop_the_script(self) -> None:
        for args in (("--salt-scope", "tenant"), ("--trace-seed", "x7")):
            r = script("--dry-run", "--cells", "default", *args)
            self.assertEqual(r["rc"], 2, args)


if __name__ == "__main__":
    unittest.main()
