"""The padding modes of the guest daemon's INIT, without a microVM.

INIT pads the memory of the daemon with chunks of 1 MiB until its resident
size reaches the target. Here a state counts its own resident size: one MiB
for each chunk it holds. So the target is the count of chunks, and a result
does not depend on the size of the test process.

`tests/data/base_real_coding_sandbox_daemon.py` is the daemon as it was before
the modes. A request with no `pad_mode` must give that file's answers and its
bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
import zlib
from pathlib import Path
from typing import Any

import benchmarks.real_coding_sandbox_daemon as daemon

from test_harness_fc_support import fake_pytest, make_repos, short_tmpdir

BASE_COMMIT = "37ce9b9b1c72e328625ba04b70dc8bbd22444113"
BASE_DAEMON = Path(__file__).resolve().parent / "data" / "base_real_coding_sandbox_daemon.py"
# The SHA-256 of `git show <BASE_COMMIT>:benchmarks/real_coding_sandbox_daemon.py`.
BASE_SHA256 = "d123cb8c07e3b925e98b853835614384b0e62e4a1702d80b0d9baed9e7583f40"
MIB = 1024 * 1024
PAGE = 4096


def load_base() -> Any:
    spec = importlib.util.spec_from_file_location("base_real_coding_sandbox_daemon", BASE_DAEMON)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counted(state: Any, start_mib: float = 0.0, per_chunk_mib: float = 1.0) -> Any:
    """Give `state` a resident size of `start_mib` plus `per_chunk_mib` for each chunk."""

    def rss_mib() -> float:
        return start_mib + per_chunk_mib * sum(1 for k in state.context_blobs if k.startswith("lsp_cache:"))

    state.rss_mib = rss_mib
    return state


def pads(state: Any) -> list[bytes]:
    """The padding chunks of a state, in the order of their index."""
    n = sum(1 for k in state.context_blobs if k.startswith("lsp_cache:"))
    return [state.context_blobs[f"lsp_cache:{i}"] for i in range(n)]


def init(
    mod: Any, repo: Path, agent_id: str = "a01", target: float = 3.0, state: Any = None, **more: Any
) -> tuple[Any, dict[str, Any]]:
    """One INIT through handle_request. Returns the state and the answer without its time."""
    state = counted(mod.RealCodingAgentState()) if state is None else state
    req = {"op": "INIT", "agent_id": agent_id, "repo_dir": str(repo), "target_rss_mb": target, **more}
    ans = mod.handle_request(state, req, "pytest")
    ans.pop("elapsed_ms", None)
    return state, ans


def make_big_repo(root: Path) -> Path:
    """A repository whose AST text is longer than one chunk, so a shared chunk is cut, not repeated."""
    repo = root / "big"
    repo.mkdir(parents=True)
    (repo / "wide.py").write_text("value = 1\n" * 20000, encoding="utf-8")
    return repo


class TestNoFieldIsTheBase(unittest.TestCase):
    """With no `pad_mode` in the request, the answers and the bytes are the base's."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = load_base()

    def test_the_fixture_is_the_file_of_the_base_commit(self) -> None:
        self.assertEqual(hashlib.sha256(BASE_DAEMON.read_bytes()).hexdigest(), BASE_SHA256)
        self.assertFalse(hasattr(self.base, "PAD_MODES"))

    def test_answers_and_every_byte_are_the_bases(self) -> None:
        with short_tmpdir() as td:
            small = make_repos(td / "image")[0]
            big = make_big_repo(td / "image")
            for repo, target in ((small, 0.0), (small, 4.0), (big, 3.0)):
                with self.subTest(repo=repo.name, target=target):
                    old_state, old = init(self.base, repo, target=target)
                    new_state, new = init(daemon, repo, target=target)
                    self.assertEqual(new, old)
                    self.assertEqual(list(new), list(old))  # the keys in their order
                    self.assertNotIn("pad_mode", new)
                    self.assertEqual(len(pads(new_state)), int(target))
                    self.assertEqual(list(new_state.context_blobs), list(old_state.context_blobs))
                    self.assertEqual(new_state.context_blobs, old_state.context_blobs)
                    self.assertEqual(new_state.digests, old_state.digests)
            # The big repository's chunk was cut from its AST text, not repeated.
            self.assertGreater(len(new_state.context_blobs["wide.py"]), MIB)

    def test_shared_by_name_is_the_base_plus_the_key(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            old_state, old = init(self.base, repo, target=4.0)
            new_state, new = init(daemon, repo, target=4.0, pad_mode="shared")
            self.assertEqual(new, dict(old, pad_mode="shared"))
            self.assertEqual(new_state.context_blobs, old_state.context_blobs)
            self.assertEqual(new_state.digests, old_state.digests)

    def test_the_golden_base_file_is_the_bases(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            old_file, new_file = td / "old.base", td / "new.base"
            _, old = init(self.base, repo, target=2.0, golden_base_path=str(old_file))
            _, new = init(daemon, repo, target=2.0, golden_base_path=str(new_file))
            self.assertEqual(new, old)
            self.assertEqual(new_file.read_bytes(), old_file.read_bytes())

    def test_the_guest_line_is_the_bases(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            pt = fake_pytest(td)
            line = json.dumps({"op": "INIT", "agent_id": "a01", "repo_dir": str(repo), "target_rss_mb": 3})
            replies = []
            for mod, name in ((self.base, "old"), (daemon, "new")):
                ws = td / name
                ws.mkdir()
                state = counted(mod.RealCodingAgentState())
                reply = json.loads(mod.guest_reply(state, line, pt, str(ws)))
                reply.pop("elapsed_ms")
                replies.append((reply, [hashlib.sha256(c).hexdigest() for c in pads(state)]))
            self.assertEqual(replies[1], replies[0])
            self.assertEqual(len(replies[1][1]), 3)


class TestUniquePadding(unittest.TestCase):
    def test_two_agents_share_no_chunk_and_one_agent_gets_the_same_twice(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            first, ans = init(daemon, repo, "a01", pad_mode="unique")
            again, _ = init(daemon, repo, "a01", pad_mode="unique")
            other, _ = init(daemon, repo, "a02", pad_mode="unique")
            self.assertEqual((ans["ok"], ans["pad_mode"]), (True, "unique"))
            self.assertEqual([len(c) for c in pads(first)], [MIB] * 3)
            self.assertEqual(pads(again), pads(first))
            self.assertFalse(set(pads(first)) & set(pads(other)))
            # No page of 4 KiB is there twice, in one agent or across the two:
            # a page is what a host merges.
            pages = [c[i : i + PAGE] for c in pads(first) + pads(other) for i in range(0, MIB, PAGE)]
            self.assertEqual(len(set(pages)), len(pages))
            # The same two agents with the shared padding hold equal chunks.
            self.assertEqual(pads(init(daemon, repo, "a01")[0]), pads(init(daemon, repo, "a02")[0]))
            # The digests are those of the chunks, so VERIFY passes.
            self.assertTrue(daemon.handle_request(first, {"op": "VERIFY", "agent_id": "a01"}, "pytest")["ok"])

    def test_the_bytes_do_not_depend_on_the_repository_or_the_process(self) -> None:
        with short_tmpdir() as td:
            alpha, beta = make_repos(td / "image")
            self.assertEqual(
                pads(init(daemon, alpha, "a01", pad_mode="unique")[0]),
                pads(init(daemon, beta, "a01", pad_mode="unique")[0]),
            )
            chunk = pads(init(daemon, alpha, "a01", target=1.0, pad_mode="unique")[0])[0]
        # A fixed value, so a change of the bytes between two runs or two hosts is seen.
        self.assertEqual(chunk, hashlib.shake_256(b"PAD=unique:AGENT=a01:IDX=0:").digest(MIB))

    def test_a_unique_chunk_does_not_compress(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            for chunk in pads(init(daemon, repo, pad_mode="unique")[0]):
                self.assertGreaterEqual(len(zlib.compress(chunk, 6)), 0.99 * len(chunk))
            for chunk in pads(init(daemon, repo)[0]):
                self.assertLess(len(zlib.compress(chunk, 6)), 0.5 * len(chunk))

    def test_an_empty_agent_id_still_gets_its_own_bytes(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            empty = pads(init(daemon, repo, "", pad_mode="unique")[0])
            self.assertEqual(len(empty), 3)
            self.assertEqual(empty, pads(init(daemon, repo, "", pad_mode="unique")[0]))
            self.assertFalse(set(empty) & set(pads(init(daemon, repo, "a01", pad_mode="unique")[0])))
            for chunk in empty:
                self.assertGreaterEqual(len(zlib.compress(chunk, 6)), 0.99 * len(chunk))


class TestCountAndStopRule(unittest.TestCase):
    """The count of chunks and the rule that stops the padding are the base's in both modes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = load_base()

    def chunks(self, mod: Any, repo: Path, target: float, start_mib: float, per_chunk_mib: float, **more: Any) -> int:
        state = counted(mod.RealCodingAgentState(), start_mib, per_chunk_mib)
        _, ans = init(mod, repo, target=target, state=state, **more)
        self.assertTrue(ans["ok"], ans)
        got = pads(state)
        self.assertEqual(len({hashlib.sha256(c).digest() for c in got}), len(got))
        return len(got)

    def test_a_target_below_the_resident_size_makes_no_chunk(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            for target, start in ((0.0, 0.0), (5.0, 5.0), (5.0, 9.5), (-1.0, 0.0)):
                with self.subTest(target=target, start=start):
                    self.assertEqual(self.chunks(self.base, repo, target, start, 1.0), 0)
                    self.assertEqual(self.chunks(daemon, repo, target, start, 1.0), 0)
                    self.assertEqual(self.chunks(daemon, repo, target, start, 1.0, pad_mode="unique"), 0)

    def test_the_padding_stops_when_the_resident_size_reaches_the_target(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            # 2.5 MiB at the start and 0.75 MiB a chunk: 6 chunks give 7.0 MiB.
            self.assertEqual(self.chunks(self.base, repo, 7.0, 2.5, 0.75), 6)
            self.assertEqual(self.chunks(daemon, repo, 7.0, 2.5, 0.75), 6)
            self.assertEqual(self.chunks(daemon, repo, 7.0, 2.5, 0.75, pad_mode="unique"), 6)

    def test_a_resident_size_that_never_grows_ends_at_the_cap(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            # The cap is max(140, target + 64) chunks: 140 for a target of 1, 141 for 77.
            for target, cap in ((1.0, 140), (77.0, 141)):
                with self.subTest(target=target):
                    self.assertEqual(self.chunks(self.base, repo, target, 0.0, 0.0), cap)
                    self.assertEqual(self.chunks(daemon, repo, target, 0.0, 0.0, pad_mode="unique"), cap)


class TestTheFieldAndTheKey(unittest.TestCase):
    def test_an_unknown_mode_is_refused_and_changes_nothing(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            pt = fake_pytest(td)
            ws = td / "ws"
            ws.mkdir()
            state, _ = init(daemon, repo, "a01", pad_mode="unique")
            before = (state.agent_id, dict(state.context_blobs), dict(state.digests))
            for bad in ("random", "", "UNIQUE", "unique ", None, 1, True, ["unique"], {"mode": "unique"}):
                with self.subTest(bad=bad):
                    _, ans = init(daemon, repo, "a02", state=state, pad_mode=bad)
                    self.assertEqual(ans["ok"], False)
                    self.assertIn("unknown pad_mode", ans["error"])
                    self.assertNotIn("pad_mode", ans)
                    self.assertEqual((state.agent_id, state.context_blobs, state.digests), before)
                    line = json.dumps({"op": "INIT", "agent_id": "a02", "repo_dir": str(repo), "pad_mode": bad})
                    reply = daemon.guest_reply(daemon.RealCodingAgentState(), line, pt, str(ws))
                    self.assertNotIn("\n", reply)
                    self.assertEqual(json.loads(reply)["ok"], False)
                    self.assertIn("unknown pad_mode", json.loads(reply)["error"])
            # A caller of the method itself is refused too: no mode runs in place of another.
            with self.assertRaises(ValueError):
                state.init_repo("a02", str(repo), 3.0, pad_mode="random")
            self.assertEqual((state.agent_id, state.context_blobs, state.digests), before)

    def test_the_answer_names_the_mode_only_when_the_request_did(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            pt = fake_pytest(td)
            self.assertNotIn("pad_mode", init(daemon, repo)[1])
            for mode in daemon.PAD_MODES:
                with self.subTest(mode=mode):
                    self.assertEqual(init(daemon, repo, pad_mode=mode)[1]["pad_mode"], mode)
                    # Also when no chunk was made.
                    self.assertEqual(init(daemon, repo, target=0.0, pad_mode=mode)[1]["pad_mode"], mode)
                    ws = td / f"ws-{mode}"
                    ws.mkdir()
                    line = json.dumps(
                        {"op": "INIT", "agent_id": "a01", "repo_dir": str(repo), "target_rss_mb": 0, "pad_mode": mode}
                    )
                    reply = json.loads(daemon.guest_reply(daemon.RealCodingAgentState(), line, pt, str(ws)))
                    self.assertEqual((reply["ok"], reply["pad_mode"]), (True, mode))
            self.assertEqual(daemon.PAD_MODES, ("shared", "unique"))

    def test_unique_with_a_golden_base_file_is_refused(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            golden = td / "repo.base"
            state, ans = init(daemon, repo, pad_mode="unique", golden_base_path=str(golden))
            self.assertEqual(ans["ok"], False)
            self.assertIn("golden_base_path", ans["error"])
            self.assertFalse(golden.exists())
            self.assertEqual((state.agent_id, state.context_blobs), ("", {}))
            # The shared padding with the same file runs.
            self.assertEqual(init(daemon, repo, pad_mode="shared", golden_base_path=str(golden))[1]["ok"], True)
            self.assertTrue(golden.exists())


if __name__ == "__main__":
    unittest.main()
