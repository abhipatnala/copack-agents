"""The hold's block cost from the server's environment.

`ttl_hold`'s constant `hold_reload_s_per_block` is a class default (1.44 s).
A run script can give another value in COPACK_HOLD_RELOAD_S_PER_BLOCK. These
tests build the plugin as vLLM 0.35.0 builds it (against the stand-in base;
vLLM is not run): with no variable the default holds, a good value reaches
the rule, and a bad value stops the start with a line that names the variable.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.vllm_standin import StandInChunk, StandInReq, load_plugin_module
from copack_agents.access_log import ACCESS_LOG_ENV
from copack_agents.vllm_phase_policy import HOLD_RELOAD_ENV, RuleParams, hold_reload_s_from_env

# The variables that the plugin reads at its start. A test sets what it needs and
# takes the others out, so that the host's environment cannot reach a test.
PLUGIN_ENV = (
    "COPACK_PHASE_MAP_PATH", "COLOC_PHASE_MAP_PATH", "COPACK_PHASE_SHM_PATH", "COLOC_PHASE_SHM_PATH",
    "COPACK_POLICY_MODE", "COLOC_POLICY_MODE", "COPACK_POLICY_STATS_OUT", "COLOC_POLICY_STATS_OUT",
    ACCESS_LOG_ENV, "COPACK_KV_CHUNK_BYTES", HOLD_RELOAD_ENV,
)


def start_plugin(td: str, mode: str, capacity: int = 64, **env: str) -> Any:
    """The plugin on the stand-in base, started with `mode` and the given
    variables only. `td` holds the (absent) JSON phase map."""
    mod = load_plugin_module()
    full = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": mode, **env}
    with mock.patch.dict(os.environ, full):
        for name in PLUGIN_ENV:
            if name not in full:
                os.environ.pop(name, None)
        return mod.VLLMPhaseAwareCachePolicy(cache_capacity=capacity)


class TestHoldReloadFromEnv(unittest.TestCase):
    def test_unset_or_empty_gives_none(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop(HOLD_RELOAD_ENV, None)
            self.assertIsNone(hold_reload_s_from_env())
            os.environ[HOLD_RELOAD_ENV] = "  "
            self.assertIsNone(hold_reload_s_from_env())

    def test_a_number_above_zero_is_taken(self) -> None:
        for raw, want in (("0.0225", 0.0225), (" 1.44 ", 1.44), ("2", 2.0), ("1e-3", 0.001)):
            with mock.patch.dict(os.environ, {HOLD_RELOAD_ENV: raw}):
                self.assertEqual(hold_reload_s_from_env(), want, raw)

    def test_a_bad_value_is_an_error_that_names_the_variable(self) -> None:
        for raw in ("abc", "0", "0.0", "-0.5", "nan", "inf", "-inf", "1e999", "1,44", "0.0225s"):
            with mock.patch.dict(os.environ, {HOLD_RELOAD_ENV: raw}):
                with self.assertRaises(ValueError, msg=raw) as ctx:
                    hold_reload_s_from_env()
            text = str(ctx.exception)
            self.assertIn("COPACK_HOLD_RELOAD_S_PER_BLOCK", text)
            self.assertIn(repr(raw), text)
            self.assertNotIn("\n", text)  # one clear line


class TestThePluginsStart(unittest.TestCase):
    def test_no_variable_keeps_the_class_default(self) -> None:
        self.assertEqual(RuleParams().hold_reload_s_per_block, 1.44)
        with tempfile.TemporaryDirectory() as td:
            for mode in ("ttl_hold", "phase_eta_v1", "lru_logged"):
                pol = start_plugin(td, mode)
                # (The plugin's module is a second copy, so its class is another object: compare the fields.)
                self.assertEqual(asdict(pol._core.rules), asdict(RuleParams()), mode)

    def test_the_value_reaches_the_rule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol = start_plugin(td, "ttl_hold", **{HOLD_RELOAD_ENV: "0.0225"})
            # Only the block cost differs from the defaults.
            self.assertEqual(asdict(pol._core.rules), asdict(RuleParams(hold_reload_s_per_block=0.0225)))
            # A level that does not use the constant starts with it too.
            other = start_plugin(td, "phase_eta_v1", **{HOLD_RELOAD_ENV: "0.0225"})
            self.assertEqual(other._core.mode, "phase_eta_v1")

    def test_the_hold_uses_the_value(self) -> None:
        """Queue wait 0.5 s, three blocks of the agent in the tier, few
        records: the time-to-live is ln(0.5 + cost x 3) when that is above 0.
        With 1.44 it is ln 4.82; with 1.0, ln 3.5; with 0.0225 the benefit is
        0.5675, below 1, so there is no hold."""
        mod = load_plugin_module()
        with tempfile.TemporaryDirectory() as td:
            for raw, want in ((None, math.log(4.82)), ("1.0", math.log(3.5)), ("0.0225", 0.0)):
                env = {} if raw is None else {HOLD_RELOAD_ENV: raw}
                core = start_plugin(td, "ttl_hold", **env)._core
                core._meta_queue_wait_s = 0.5
                self.assertAlmostEqual(core._hold_ttl(mod._CycleState(), 3), want, msg=str(raw))

    def test_a_bad_value_stops_the_start(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in ("ttl_hold", "phase_eta_v1"):
                for raw in ("fast", "0", "-1", "nan"):
                    with self.assertRaises(ValueError, msg=f"{mode} {raw}") as ctx:
                        start_plugin(td, mode, **{HOLD_RELOAD_ENV: raw})
                    self.assertIn("COPACK_HOLD_RELOAD_S_PER_BLOCK takes a number of seconds above 0", str(ctx.exception))

    def test_the_stats_file_names_the_constant_for_ttl_hold_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode, env, want in (
                ("ttl_hold", {HOLD_RELOAD_ENV: "0.0225"}, 0.0225),
                ("ttl_hold", {}, 1.44),
                ("phase_eta_v1", {HOLD_RELOAD_ENV: "0.0225"}, None),
            ):
                out = Path(td) / f"stats-{mode}-{len(env)}.json"
                pol = start_plugin(td, mode, COPACK_POLICY_STATS_OUT=str(out), **env)
                req = StandInReq("a0", "r")
                for i in range(25):  # the file is written at every 25th eviction call
                    pol.insert(b"k%d" % i, StandInChunk(i), req)
                    self.assertEqual(len(pol.evict(1, set())), 1)
                stats = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(stats["mode"], mode)
                self.assertEqual(stats["evictions"], 25)
                self.assertEqual(stats.get("hold_reload_s_per_block"), want, f"{mode} {env}")


if __name__ == "__main__":
    unittest.main()
