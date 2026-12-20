"""copack_agents/leak_check.py: the leak rule for every file a benchmark writer makes.

Digit runs that the rule must refuse are built here from short parts, so that
this file holds no value that looks like a real account number.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from copack_agents import leak_check as lc

D12 = "".join(str(i % 10) for i in range(1, 13))  # twelve digits
GROUPED = "-".join((D12[0:4], D12[4:8], D12[8:12]))
DATA_PATH = "/mnt/nvme/run1"
DOC_ADDRESS = "192.0.2.7"  # from the address block that is kept for documentation


def no_extra_file():
    return mock.patch.dict(os.environ, {lc.LEAK_PATTERNS_FILE_ENV: ""})


class RowCase(unittest.TestCase):
    def refused(self, value: object) -> str:
        with no_extra_file(), self.assertRaises(lc.LeakRuleError) as ctx:
            lc.check_row({"col": value})
        self.assertIn("column col", str(ctx.exception))
        self.assertIn("nothing was written", str(ctx.exception))
        return str(ctx.exception)

    def passes(self, value: object) -> None:
        with no_extra_file():
            lc.check_row({"col": value})


class RowRuleTest(RowCase):
    def test_path_rule(self) -> None:
        for value in (DATA_PATH, "~/runs/a", "./rel/run", "../up/one", f"kv_root={DATA_PATH}",
                      f"dir:{DATA_PATH}", f"say '{DATA_PATH}'", f"label {DATA_PATH}", "/"):
            with self.subTest(value=value):
                self.refused(value)
        for value in ("Qwen/Qwen2.5-Coder-7B-Instruct", "CAP_OK:100/100", "1/2", "n/a", "<path>",
                      "2026-12-19T00:00:00Z", "cpu_kv_gb=3.0;mock_io=1", ""):
            with self.subTest(value=value):
                self.passes(value)

    def test_account_rule_on_strings(self) -> None:
        for value in (D12, f"{D12}.0", f"id_{D12}", f"owner {D12}", f"{D12}-x", GROUPED,
                      GROUPED.replace("-", " ")):
            with self.subTest(value=value):
                self.refused(value)
        # Part of a longer run of digits or letters.
        for value in (f"{D12}3", f"7{D12}", f"a{D12}", f"{D12}a", D12[:11], f"1.5.{D12[:4]}"):
            with self.subTest(value=value):
                self.passes(value)

    def test_numbers_are_checked_as_the_text_the_file_holds(self) -> None:
        self.assertIn("leak pattern", self.refused(int(D12)))
        self.assertIn("leak pattern", self.refused(float(D12)))  # the file would hold <12 digits>.0
        swap_limit_bytes = 96 * 2**30
        self.assertEqual(len(str(swap_limit_bytes)), 12)
        self.refused(swap_limit_bytes)
        self.passes(swap_limit_bytes // 1024)  # the same size in KiB
        self.passes(96.0)  # and in GiB
        for value in (0, 42, -7, 1.5, 0.123456, 1e9, int(D12 + "3"), None):
            with self.subTest(value=value):
                self.passes(value)

    def test_a_decimal_has_at_most_six_places(self) -> None:
        self.assertIn("decimal places", self.refused(0.1234567))
        self.assertIn("decimal places", self.refused(1e-07))
        self.assertIn("decimal places", self.refused(0.1 + 0.2))
        self.passes(lc.trim_numbers(0.1 + 0.2))
        self.assertEqual(lc.trim_numbers({"a": [0.1234567, 2, "x"], "b": 1e-07}), {"a": [0.123457, 2, "x"], "b": 0.0})

    def test_a_value_is_a_string_a_number_or_null(self) -> None:
        for value in ([1, 2], {"a": 1}, (1,), True, False, b"x"):
            with self.subTest(value=value):
                self.assertIn("a string, a number or null", self.refused(value))

    def test_addresses(self) -> None:
        for value in (DOC_ADDRESS, f"up at {DOC_ADDRESS}:8000", "1.2.3.4"):
            with self.subTest(value=value):
                self.assertIn("an IPv4 address", self.refused(value))
        for value in ("127.0.0.1", "0.0.0.0", "1.2.3", "1234.1.2.3", "10.1.2.3456"):
            with self.subTest(value=value):
                self.passes(value)

    def test_a_version_of_four_numbers_is_spelled_with_a_hyphen(self) -> None:
        self.assertEqual(lc.spell_version("1.2.3.4"), "1.2.3-4")
        self.assertEqual(lc.spell_version("0.35.0.1"), "0.35.0-1")
        self.assertEqual(lc.spell_version("0.35.0"), "0.35.0")
        self.passes(lc.spell_version("1.2.3.4"))

    def test_other_generic_patterns(self) -> None:
        for value in ("a@b", "x/home/someone", "x/tmp/y"):
            with self.subTest(value=value):
                self.refused(value)


class NestedFileTest(unittest.TestCase):
    def test_every_key_and_value_at_any_depth(self) -> None:
        with no_extra_file():
            lc.check_tree({"schema": "s/1", "cells": [{"n": 1, "ok": True, "label": "a"}], "none": None})
            for bad in ({"a": {"b": [{"c": DATA_PATH}]}}, {"a": [int(D12)]}, {DATA_PATH: 1}, {"a": [0.1234567]}):
                with self.subTest(bad=bad), self.assertRaises(lc.LeakRuleError):
                    lc.check_tree(bad)

    def test_a_saved_diff_is_checked_on_its_added_lines_only(self) -> None:
        clean = "\n".join(("--- a/x.sh", "+++ b/x.sh", "@@ -1,2 +1,2 @@", f" OUT={DATA_PATH}", "-OLD=1", "+NEW=2"))
        with no_extra_file():
            lc.check_diff(clean)
            with self.assertRaises(lc.LeakRuleError) as ctx:
                lc.check_diff(clean + f"\n+OUT2={DATA_PATH}")
        self.assertIn("line 7 of the dirty tree's diff", str(ctx.exception))

    def test_an_added_line_is_a_plus_line_inside_a_hunk(self) -> None:
        two_files = "\n".join((
            "diff --git a/x.sh b/x.sh", "--- a/x.sh", "+++ b/x.sh", "@@ -1 +1 @@", "-OLD=1", "+NEW=2",
            "diff --git a/y.sh b/y.sh", "deleted file mode 100644", "--- a/y.sh", "+++ /dev/null",
            "@@ -1 +0,0 @@", "-GONE=1",
        ))
        with no_extra_file():
            lc.check_diff(two_files)  # the header of a deleted file is not an added line
            # An added line whose own text starts with ++ is an added line, not a header.
            with self.assertRaises(lc.LeakRuleError) as ctx:
                lc.check_diff(two_files + f"\n+++OUT={DATA_PATH}")
        self.assertIn("line 13 of the dirty tree's diff", str(ctx.exception))

    def test_a_diff_with_no_hunk_header_is_refused(self) -> None:
        coloured = "\n".join(("\x1b[1mdiff --git a/x.sh b/x.sh\x1b[m", "\x1b[36m@@ -1 +1 @@\x1b[m",
                              f"\x1b[32m+\x1b[m\x1b[32mOUT={DATA_PATH}\x1b[m"))
        with no_extra_file():
            for diff in (coloured, "Binary files a/x.bin and b/x.bin differ", "+NEW=2", "some other format"):
                with self.subTest(diff=diff[:20]), self.assertRaises(lc.LeakRuleError) as ctx:
                    lc.check_diff(diff)
                self.assertIn("no hunk header", str(ctx.exception))
            for empty in ("", "\n", "  \n"):
                lc.check_diff(empty)


class FreeTextTest(unittest.TestCase):
    def test_paths_and_addresses_are_replaced(self) -> None:
        text = f"100/100 ok, then open {DATA_PATH}/a failed: ~/b ./c ../d at {DOC_ADDRESS}, on 127.0.0.1"
        self.assertEqual(lc.sanitize_error(text),
                         "100/100 ok, then open <path> failed: <path> <path> <path> at <ip>, on 127.0.0.1")
        self.assertEqual(len(lc.sanitize_error("x" * 500)), 160)

    def test_text_that_still_matches_becomes_one_token(self) -> None:
        with no_extra_file():
            self.assertEqual(lc.free_text(f"open {DATA_PATH} failed"), "open <path> failed")
            self.assertEqual(lc.free_text("mail a@b about it"), lc.REDACTED)
            self.assertEqual(lc.free_text(f"owner {D12}"), lc.REDACTED)
            lc.check_row({"first_error": lc.free_text(f"owner {D12} at {DOC_ADDRESS}")})
        self.assertEqual(lc.REDACTED, "<redacted>")


class PatternFileCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.file = Path(self._tmp.name) / "patterns.txt"

    def env(self, value: str):
        return mock.patch.dict(os.environ, {lc.LEAK_PATTERNS_FILE_ENV: value})


class PatternFileTest(PatternFileCase):
    def test_extra_patterns_are_named_by_number_never_by_text(self) -> None:
        self.file.write_text("# a comment\n\nzzmarker[0-9]+\nother-site-word\n", encoding="utf-8")
        with self.env(str(self.file)):
            lc.check_row({"kernel": "6.8.0-generic"})
            with self.assertRaises(lc.LeakRuleError) as ctx:
                lc.check_row({"kernel": "6.8.0-zzmarker7"})
            self.assertEqual(lc.free_text("built on other-site-word"), lc.REDACTED)
        self.assertIn("run-time pattern 1", str(ctx.exception))
        self.assertNotIn("zzmarker", str(ctx.exception))
        with no_extra_file():
            lc.check_row({"kernel": "6.8.0-zzmarker7"})

    def test_a_file_that_cannot_be_used_stops_the_check(self) -> None:
        with self.env(str(self.file)), self.assertRaises(lc.LeakRuleError):
            lc.check_row({"a": "b"})  # the file does not exist
        self.file.write_bytes(b"\xff\xfe\x00")
        with self.env(str(self.file)), self.assertRaises(lc.LeakRuleError):
            lc.check_row({"a": "b"})
        self.file.write_text("fine\n(unclosed\n", encoding="utf-8")
        with self.env(str(self.file)), self.assertRaises(lc.LeakRuleError) as ctx:
            lc.check_row({"a": "b"})
        self.assertIn("run-time pattern 2", str(ctx.exception))
        self.assertNotIn("unclosed", str(ctx.exception))

    def test_a_planned_id_needs_the_file_and_an_empty_file_is_valid(self) -> None:
        with no_extra_file():
            for exp in ("E01", "E11a"):
                with self.subTest(exp=exp), self.assertRaises(lc.LeakRuleError):
                    lc.require_patterns_file(exp)
        self.file.write_text("", encoding="utf-8")
        with self.env(str(self.file)):
            lc.require_patterns_file("E01")
            lc.check_row({"a": "b"})

    def test_dry_and_old_go_on_with_one_warning_line(self) -> None:
        err = io.StringIO()
        with no_extra_file(), mock.patch.object(lc, "_warned_no_patterns_file", False), \
                contextlib.redirect_stderr(err):
            lc.require_patterns_file("DRY")
            lc.require_patterns_file("OLD")
            lc.require_patterns_file("DRY")
        self.assertEqual(err.getvalue().count("\n"), 1)
        self.assertIn(lc.LEAK_PATTERNS_FILE_ENV, err.getvalue())
        self.assertTrue(lc.is_planned_id("E03c"))
        for exp in ("DRY", "OLD", "E1", "E001", "E01\n", "e01"):
            self.assertFalse(lc.is_planned_id(exp), exp)


class SwitchTest(unittest.TestCase):
    def test_only_0_and_1_and_empty_is_the_default(self) -> None:
        name = "COPACK_TEST_SWITCH"
        cases = {"0": False, "1": True}
        for value, want in cases.items():
            with mock.patch.dict(os.environ, {name: value}):
                self.assertIs(lc.on_off(name, "1" if not want else "0"), want)
        with mock.patch.dict(os.environ, {name: ""}):
            self.assertIs(lc.on_off(name, "1"), True)
            self.assertIs(lc.on_off(name), False)
        for bad in ("yes", "true", "2", " 1", "on"):
            with self.subTest(bad=bad), mock.patch.dict(os.environ, {name: bad}), \
                    self.assertRaises(lc.LeakRuleError):
                lc.on_off(name, "1")


class NoSiteInTheTrackedListTest(unittest.TestCase):
    def test_the_tracked_list_holds_forms_only(self) -> None:
        # No company and no site is in the tracked list: a public host name of any domain passes.
        # A site adds its own markers through the run-time file.
        with no_extra_file():
            for value in ("www.example.com", "docs.example.org", "registry.example.net"):
                with self.subTest(value=value):
                    lc.check_row({"col": value})
        self.assertEqual(len(lc.GENERIC_LEAK_PATTERNS), 14)


class DiffTextTest(unittest.TestCase):
    """Every piece of new text in a saved diff is read: after any line mark, and in a file name."""

    HEAD = ("diff --git a/x.sh b/x.sh", "--- a/x.sh", "+++ b/x.sh", "@@ -1 +1,2 @@", " OLD=1")

    def refused(self, diff: str) -> str:
        with no_extra_file(), self.assertRaises(lc.LeakRuleError) as ctx:
            lc.check_diff(diff)
        return str(ctx.exception)

    def test_text_after_a_line_mark_other_than_the_line_feed_is_still_an_added_line(self) -> None:
        for name, mark in (("form feed", "\f"), ("carriage return", "\r"), ("vertical tab", "\v"),
                           ("U+2028", "\u2028"), ("U+0085", "\x85"), ("file separator", "\x1c")):
            with self.subTest(mark=name):
                message = self.refused("\n".join((*self.HEAD, f"+NEW=2{mark}/opt/site/secret")))
                self.assertIn("line 6 of the dirty tree's diff", message)
        with no_extra_file():
            lc.check_diff("\n".join((*self.HEAD, "+NEW=2\fMORE=3")))

    def test_the_name_of_a_file_that_the_change_adds_is_checked(self) -> None:
        name = "/".join(("copy", "home", "someone", "n.py"))  # a home folder in the name, built from parts
        new_file = (f"diff --git a/{name} b/{name}", "new file mode 100644",
                    "--- /dev/null", f"+++ b/{name}", "@@ -0,0 +1 @@", "+x = 1")
        self.assertIn("line 4 of the dirty tree's diff", self.refused("\n".join(new_file)))
        binary = (*self.HEAD, "+NEW=2", "diff --git a/b.bin b/b.bin", "new file mode 100644",
                  "Binary files /dev/null and b/site@host/b.bin differ")
        self.assertIn("line 9 of the dirty tree's diff", self.refused("\n".join(binary)))
        with no_extra_file():
            lc.check_diff("\n".join((*self.HEAD, "+NEW=2", "diff --git a/y.sh b/y.sh", "deleted file mode 100644",
                                     "--- a/y.sh", "+++ /dev/null", "@@ -1 +0,0 @@", "-GONE=1")))

    def test_the_stop_for_a_change_with_no_text_says_what_such_a_change_is(self) -> None:
        message = self.refused("diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n")
        self.assertIn("no hunk header", message)
        for word in ("file mode", "rename", "empty file", "binary file"):
            self.assertIn(word, message)


class AddressAndNumberTest(RowCase):
    def test_an_address_before_a_full_stop_or_inside_five_numbers_is_refused(self) -> None:
        for value in (f"refused by {DOC_ADDRESS}.", f"connect to {DOC_ADDRESS}. Retry", "1.2.3.4.5",
                      f"{DOC_ADDRESS}.10.9.8.7", "999.1.1.1", "v.10.1.2.3", "010.001.002.003", "127.0.0.1.5"):
            with self.subTest(value=value):
                self.assertIn("an IPv4 address", self.refused(value))
        for value in ("127.0.0.1.", "listen on 0.0.0.0.", "0.0.0.0/0", "0.35.0-1", "1.2.3."):
            with self.subTest(value=value):
                self.passes(value)
        with no_extra_file():
            self.assertEqual(lc.free_text(f"peer {DOC_ADDRESS}, then {DOC_ADDRESS}."), "peer <ip>, then <ip>.")
            self.assertEqual(lc.free_text("up on 127.0.0.1."), "up on 127.0.0.1.")

    def test_the_grouped_account_form_is_refused(self) -> None:
        # This held before the address change. It is here because the two rules are stated together.
        for value in (GROUPED, GROUPED.replace("-", " "), f"owner {GROUPED}.", f"{GROUPED}-{D12[:4]}"):
            with self.subTest(value=value):
                self.refused(value)

    def test_an_ipv6_address_is_refused(self) -> None:
        for value in ("fe80::1ff:fe23:4567:890a", "2001:db8::1", "[2001:db8::1]:8000", "2001:db8:0:0:0:0:0:1",
                      "::ffff:c000:207", "peer fe80::1%eth0 is down", "FE80::1"):
            with self.subTest(value=value):
                self.assertIn("an IPv6 address", self.refused(value))
        for value in ("::1", "::", "12:34:56", "2026-12-19T00:00:00Z", "std::vector", "Foo::bar", "a:b:c",
                      "aa:bb:cc:dd:ee:ff", "cell::extra", "1:2:3:4:5:6:7"):
            with self.subTest(value=value):
                self.passes(value)
        with no_extra_file():
            self.assertEqual(lc.free_text("connect to [2001:db8::1]:8000 refused"), "connect to [<ip>]:8000 refused")
            self.assertEqual(lc.free_text("up on ::1"), "up on ::1")

    def test_a_decimal_in_a_string_has_at_most_six_places_too(self) -> None:
        for value in (f"0.{D12}", f"took 0.{D12} s", "0.1234567", f"1.{D12}"):
            with self.subTest(value=value):
                self.refused(value)
        for value in ("0.123456", "took 1.5 s", "1.2.3", "v0.35.0"):
            with self.subTest(value=value):
                self.passes(value)
        with no_extra_file():
            self.assertEqual(lc.free_text(f"took 0.{D12} s"), f"took 0.{D12[:6]} s")

    def test_only_a_whole_version_is_spelled(self) -> None:
        self.assertEqual(lc.spell_version("0.35.0.1rc1"), "0.35.0-1rc1")
        self.assertEqual(lc.spell_version("0.35.0.1+cu121"), "0.35.0-1+cu121")
        for text in (f"connect to {DOC_ADDRESS} refused", f"0.35.0+{DOC_ADDRESS}", f"vLLM {DOC_ADDRESS}",
                     f"{DOC_ADDRESS}.5", f"{DOC_ADDRESS} "):
            with self.subTest(text=text):
                self.assertEqual(lc.spell_version(text), text)
                self.assertIn("an IPv4 address", self.refused(lc.spell_version(text)))

    def test_a_path_after_a_backtick_or_a_curly_quote_is_refused(self) -> None:
        for value in ("see `/opt/x`", "see \u2018/opt/x\u2019", "see \u201c~/x\u201d", "\u2019./x", "\u201d../x"):
            with self.subTest(value=value):
                self.refused(value)
        self.passes("it\u2019s n/a")

    def test_a_value_of_a_row_is_one_line(self) -> None:
        for name, mark in (("new line", "\n"), ("NUL", "\x00"), ("escape", "\x1b"), ("carriage return", "\r"),
                           ("tab", "\t"), ("U+2028", "\u2028"), ("U+0085", "\x85")):
            with self.subTest(mark=name):
                self.assertIn("control character", self.refused(f"lru{mark}x"))
        with no_extra_file():
            self.assertEqual(lc.free_text("line one\nline two\x1b[0m"), "line one line two [0m")
            lc.check_tree({"note": "a\nb"})  # a nested file may hold text of more than one line


class FreeTextListTest(unittest.TestCase):
    def test_the_rest_of_a_path_with_spaces_is_not_kept(self) -> None:
        with no_extra_file():
            self.assertEqual(lc.free_text("open /opt/jane doe/secret project/run.log failed"), lc.REDACTED)
            self.assertEqual(lc.sanitize_error("open /opt/jane doe/secret project/run.log failed"), lc.REDACTED)
            self.assertEqual(lc.free_text("open /opt/x failed"), "open <path> failed")
            self.assertEqual(lc.free_text("CAP_OK:100/100 on Org/Name"), "CAP_OK:100/100 on Org/Name")

    def test_the_list_of_free_text_fields_is_closed(self) -> None:
        self.assertEqual(lc.FREE_TEXT_FIELDS, ("first_error", "error", "reason", "end_detail"))
        row = {"first_error": "mail a@b", "error": "open /opt/x", "reason": None, "end_detail": "ok",
               "policy": "a@b", "server_version": "open /opt/x", "n": 1}
        with no_extra_file():
            kept = lc.keep_free_text(row)
            self.assertEqual(kept, {**row, "first_error": lc.REDACTED, "error": "open <path>"})
            with self.assertRaises(lc.LeakRuleError) as ctx:
                lc.check_row(kept)  # a label is never replaced: the match refuses the row
            self.assertIn("column policy", str(ctx.exception))
            lc.check_row({k: v for k, v in kept.items() if k not in ("policy", "server_version")})


class PatternFileFindingsTest(PatternFileCase):
    def test_a_byte_order_mark_does_not_hide_the_first_pattern(self) -> None:
        self.file.write_bytes(b"\xef\xbb\xbfzzmarker[0-9]+\n")
        with self.env(str(self.file)), self.assertRaises(lc.LeakRuleError) as ctx:
            lc.check_row({"kernel": "6.8.0-zzmarker7"})
        self.assertIn("run-time pattern 1", str(ctx.exception))

    def test_the_cause_of_a_file_error_is_not_chained(self) -> None:
        self.file.write_text("(?P<zebrasite>a)(?P<zebrasite>b)\n", encoding="utf-8")
        for value in (str(self.file), str(self.file) + ".missing"):
            with self.subTest(missing=value.endswith(".missing")), self.env(value), \
                    self.assertRaises(lc.LeakRuleError) as ctx:
                lc.check_row({"a": "b"})
            self.assertIsNone(ctx.exception.__cause__)
            self.assertTrue(ctx.exception.__suppress_context__)
            self.assertNotIn("zebrasite", str(ctx.exception))

    def test_an_id_that_is_not_well_formed_needs_the_file_too(self) -> None:
        with no_extra_file():
            for exp in ("E1", "e01", "E001", "E01\n", "X99", "", "DRY ", "E01"):
                with self.subTest(exp=exp), self.assertRaises(lc.LeakRuleError) as ctx:
                    lc.require_patterns_file(exp)
                self.assertNotIn("\n", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
