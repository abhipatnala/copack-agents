"""More of the lane's cell of test C: lists in another order than the index, values that cannot run, a cell of
24 sessions a server, and the live lines of a cell from the first group to the exit code.

The live lines run cut from the script's text in one bash frame. Stand-ins take the place of sudo, of the vLLM
servers, of the harness, of the probe, of the host guard and of the gate sampler. Each stand-in writes what it
was called with, and a stand-in server ends by itself after 40 s. No GPU, no vLLM, no cgroup and no VM is used.
"""
from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from test_c8_lane import (CODE, CONDITIONS, FUNCS, G3, G16, TAG, TEXT, c_env, cut, free_ports, harness_commands,
                          lane, opt, printed, server_commands, tree)

GPUS = [7, 5, 3, 1, 6, 4, 2, 0]
PORTS = [8105, 8003, 9000, 8007, 8001, 8100, 8050, 8002]
RULES = ("phase_eta_v1", "lru_logged", "ttl_hold", "think_as_acting")
G8 = 8589934592


def lists(gpus: list, ports: list) -> dict:
    return {"COPACK_C_GPUS": ",".join(map(str, gpus)), "COPACK_C_PORTS": ",".join(map(str, ports))}


class TestListsInAnotherOrder(unittest.TestCase):
    """Each server's GPU and port are its entries of the lists, not its index."""

    def test_each_server_gets_its_own_entry_of_the_gpu_list_and_of_the_port_list(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = lane({**c_env(), **lists(GPUS, PORTS)}, Path(d))
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = server_commands(res.stdout)
        self.assertEqual(len(cmds), 8)
        for i, cmd in enumerate(cmds):
            with self.subTest(server=i):
                self.assertIn(f"CUDA_VISIBLE_DEVICES={GPUS[i]}", cmd[:cmd.index("vllm")])
                self.assertEqual(opt(cmd, "--port"), str(PORTS[i]))
                # The index still names the server's files, folder and group.
                self.assertIn(f"COPACK_PHASE_SHM_PATH=/dev/shm/coloc_phase_table_s{i}.shm", cmd)
                self.assertIn(f"--- server s{i}: GPU {GPUS[i]}, port {PORTS[i]}, ", res.stdout)
        self.assertIn("DRY   the ports " + " ".join(map(str, PORTS)) + "\n", res.stdout)

    def test_fewer_servers_take_the_first_entries(self) -> None:
        env = {**c_env(3), **lists(GPUS[:3], PORTS[:3]), "COPACK_REAL_AGENTS": "384"}
        with tempfile.TemporaryDirectory() as d:
            res = lane(env, Path(d))
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = server_commands(res.stdout)
        self.assertEqual([opt(c, "--port") for c in cmds], [str(p) for p in PORTS[:3]])
        self.assertEqual([next(w for w in c if w.startswith("CUDA_"))[len("CUDA_VISIBLE_DEVICES="):] for c in cmds],
                         [str(g) for g in GPUS[:3]])


def nine() -> dict:
    """Nine servers, with nine entries in every list."""
    conds = [CONDITIONS[i % 8] for i in range(9)]
    return {**c_env(), "COPACK_C_GPUS": "0,1,2,3,4,5,6,7,8",
            "COPACK_C_PORTS": ",".join(str(8000 + i) for i in range(9)),
            "COPACK_C_RULES": ",".join(c[0] for c in conds),
            "COPACK_C_TIER_BYTES": ",".join(str(c[1]) for c in conds),
            "COPACK_C_FILE_TIER": ",".join(str(c[2]) for c in conds),
            "COPACK_C_KV_DIRS": ",".join(f"/mnt/nvme/coloc/kvcache/s{i}" for i in range(9)),
            "COPACK_C_PHASE_SHMS": ",".join(f"/dev/shm/coloc_phase_table_s{i}.shm" for i in range(9))}


def one_changed(name: str, place: int, value: str) -> dict:
    """The switches of a full cell with one entry of one list changed."""
    env = c_env()
    entries = env[name].split(",")
    entries[place] = value
    return {**env, name: ",".join(entries)}


class TestValuesThatCannotRun(unittest.TestCase):
    """A ninth server, a GPU that the host does not have, a port that needs root and a level that the plugin does
    not have end the lane with exit code 2 before any step. Without the refusal each ends a cell after its start."""

    def refused(self, env: dict, message: str) -> None:
        with tempfile.TemporaryDirectory() as d:
            for print_only in ("1", "0"):
                res = lane(env, Path(d), print_only=print_only)
                self.assertEqual((res.returncode, res.stdout), (2, ""), res.stderr)
                self.assertEqual(res.stderr.strip(), message)
            self.assertEqual(tree(Path(d)), [])

    def test_nine_servers_in_every_list(self) -> None:
        self.refused(nine(), "A C cell has 1 to 8 servers, got 9")

    def test_a_gpu_above_7(self) -> None:
        # The last value is 2 to the power 64, which the shell's arithmetic reads as 0: only its length refuses it.
        for place, value in ((7, "8"), (0, "8"), (3, "4096"), (5, "18446744073709551616")):
            with self.subTest(place=place, value=value):
                self.refused(one_changed("COPACK_C_GPUS", place, value),
                             f"The GPU {value} of server s{place} is above 7: the host of a C cell has the GPUs 0 to 7")

    def test_a_port_below_1024(self) -> None:
        for place, value in ((0, "1"), (7, "1023"), (4, "80")):
            with self.subTest(place=place, value=value):
                self.refused(one_changed("COPACK_C_PORTS", place, value),
                             f"The port {value} of server s{place} is below 1024")

    def test_a_rule_that_the_plugin_does_not_have(self) -> None:
        for place, value in ((0, "lru2"), (7, "lru_logged_x"), (2, "phase"), (4, "auto_belady"), (6, "per_server")):
            with self.subTest(place=place, value=value):
                self.refused(one_changed("COPACK_C_RULES", place, value),
                             f"Server s{place} has the rule {value}: a C cell runs phase_eta_v1, lru_logged, "
                             "ttl_hold or think_as_acting")

    def test_the_edge_values_run(self) -> None:
        for rule in RULES:
            env = {**c_env(1, [(rule, G16, 0)]), **lists([7], [1024])}
            with self.subTest(rule=rule), tempfile.TemporaryDirectory() as d:
                res = lane(env, Path(d))
                self.assertEqual(res.returncode, 0, res.stderr)
                (cmd,) = server_commands(res.stdout)
                self.assertEqual(opt(cmd, "--port"), "1024")
                self.assertIn("CUDA_VISIBLE_DEVICES=7", cmd)
                self.assertIn(f"COPACK_POLICY_MODE={rule}", cmd)
        with tempfile.TemporaryDirectory() as d:
            res = lane(one_changed("COPACK_C_PORTS", 7, "65535"), Path(d))
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_the_refusals_stand_with_the_other_switch_checks(self) -> None:
        first_step = CODE.index('[[ "$PRINT" == "1" ]] || source ')
        for word in ("is above 7: the host", "is below 1024", "a C cell runs phase_eta_v1, lru_logged"):
            self.assertLess(CODE.index(word), first_step, word)


class TestTwentyFourSessionsAServer(unittest.TestCase):
    """A cell after a cut to 24 sessions a server, with a large CPU tier of 8 GiB: the lane has no rule on the
    sessions of a server or on the size of a tier, so the cell prints as a full cell does."""

    def conditions(self) -> list:
        return [(rule, G3 if tier == G3 else G8, file_tier) for rule, tier, file_tier in CONDITIONS]

    def test_a_cell_of_192_sessions_with_a_large_tier_of_8_gib(self) -> None:
        env = {**c_env(8, self.conditions()), "COPACK_REAL_AGENTS": "192"}
        with tempfile.TemporaryDirectory() as d:
            res = lane(env, Path(d), n="192")
            self.assertEqual(tree(Path(d)), [])
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        cmds = server_commands(res.stdout)
        self.assertEqual(len(cmds), 8)
        tiers = [json.loads(opt(c, "--kv-transfer-config"))["kv_connector_extra_config"]["cpu_bytes_to_use"] for c in cmds]
        self.assertEqual(tiers, [G3, G3, G8, G8, G8, G8, G8, G8])
        pre, run = harness_commands(res.stdout)
        self.assertEqual(pre[-3:], ["--n-list", "192", "--preflight"])
        self.assertEqual(run[-2:], ["--n-list", "192"])
        self.assertIn(f"kv_memory_{TAG}_n192_s7.txt", res.stdout)
        self.assertIn(f"c8_times_{TAG}_n192.json", res.stdout)

    def test_the_busy_probe_of_168_sessions_on_seven_of_eight_servers(self) -> None:
        env = {**c_env(8, self.conditions()), "COPACK_REAL_AGENTS": "168", "COPACK_C_PROBE": "x/probe.json"}
        with tempfile.TemporaryDirectory() as d:
            res = lane(env, Path(d), n="168")
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        self.assertEqual(len(server_commands(res.stdout)), 8)
        self.assertEqual(harness_commands(res.stdout)[-1][-2:], ["--n-list", "168"])
        probe = [c for c in printed(res.stdout) if "benchmarks.c8_probe" in c]
        self.assertEqual(len(probe), 1)
        self.assertTrue(probe[0][-1].endswith(f"c8_probe_{TAG}_n168.csv"), probe[0])

    def test_fewer_real_sessions_than_the_fleet_are_refused_at_192_too(self) -> None:
        env = {**c_env(8, self.conditions()), "COPACK_REAL_AGENTS": "191"}
        with tempfile.TemporaryDirectory() as d:
            res = lane(env, Path(d), n="192")
        self.assertEqual(res.returncode, 2)
        self.assertIn("A C cell starts no stand-in", res.stderr)


class TestTimeLimitOfTheHealthReads(unittest.TestCase):
    def test_the_two_reads_of_a_c_cell_have_a_limit_and_the_others_are_as_they_were(self) -> None:
        self.assertEqual(CODE.count("--max-time"), 2)
        self.assertIn('if curl -sf --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then', CODE)
        self.assertIn('if curl -sf --max-time 5 "http://127.0.0.1:${C8_PORTS[$i]}/health" >/dev/null 2>&1; then', CODE)
        # The reads of a cell with one server, and of the stand-in.
        self.assertEqual(CODE.count("if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then"), 2)
        self.assertEqual(CODE.count('curl -sf "http://127.0.0.1:$STANDIN_PORT/health" >/dev/null 2>&1'), 2)


# One program for every stand-in of the frame. Its first word says which one it is. Each writes one line into
# calls.log; a server also writes its words and its environment into server_<port>.json.
STANDIN = r'''
import json, os, signal, socket, sys, threading, time
import http.server
role, args, td = sys.argv[1], sys.argv[2:], os.environ["TD"]
how = json.load(open(td + "/behave.json"))


def log(line):
    with open(td + "/calls.log", "a") as f:
        f.write(line + "\n")


if role == "harness":
    log("harness " + " ".join(args))
    if how.get("harness_kills"):
        os.kill(int(open(how["harness_kills"]).read()), signal.SIGTERM)
        time.sleep(0.5)
    sys.exit(how.get("harness_rc", 0))
if role == "py":
    log("py " + " ".join(args))
    sys.exit(how.get("probe_rc", 0))
port = args[args.index("--port") + 1]
mine = how.get("servers", {}).get(port, {})
threading.Timer(40, lambda: os._exit(9)).start()
env = {k: v for k, v in os.environ.items() if k.startswith(("COPACK_", "COLOC_", "CUDA_"))}
with open(td + "/server_" + port + ".json", "w") as f:
    json.dump({"pid": os.getpid(), "args": args, "env": env}, f)
# A server of test C runs with --kv-cache-memory: vLLM 0.35.0 then prints this line (gpu_worker.py:767-779).
print("INFO Initial free memory 14.58 GiB, reserved " + mine.get("kv_gib", "4.01") + " GiB memory for KV Cache as "
      "specified by kv_cache_memory_bytes config and skipped memory profiling.", flush=True)
if mine.get("answers", True):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
        def log_message(self, *a):
            pass
    http.server.HTTPServer(("127.0.0.1", int(port)), H).serve_forever()
# A port that takes the connection and does not answer.
sock = socket.socket()
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind(("127.0.0.1", int(port)))
sock.listen(8)
held = []
while True:
    held.append(sock.accept())
'''

FRAME_HEAD = r'''
[[ "$(command -v vllm)" == "$TD/bin/vllm" && "$(command -v harness)" == "$TD/bin/harness" ]] || exit 97
sudo() {
  if [[ "$1" == mkdir ]]; then
    mkdir "$2"
    # What the kernel shows in a server's group: its memory now, and its shared memory. Other for each server.
    case "$2" in
      "$CG/server/s"[0-9])
        echo $(( (${2##*/s} + 1) * 2097152 )) > "$2/memory.current"
        printf 'anon 4096\nshmem %s\n' $(( (${2##*/s} + 1) * 1048576 )) > "$2/memory.stat" ;;
    esac
    return
  fi
  if [[ "$1" != tee ]]; then "$@"; return; fi
  case "$2" in
    "$TD"/*/cgroup.procs) echo "join ${2#"$CG"/} $(cat)" >> "$TD/calls.log" ;;
    "$TD"/*) cat > "$2" ;;
    *) echo "tee $2 $(cat)" >> "$TD/calls.log" ;;
  esac
}
fstrim() { echo "fstrim $*" >> "$TD/calls.log"; }
guard() { echo "guard $*" >> "$TD/calls.log"; }
guard_e1() {
  # The real removal of the group `server` ends every process in it.
  echo "guard_e1 $*" >> "$TD/calls.log"
  for p in ${C8_PIDS[@]+"${C8_PIDS[@]}"}; do kill "$p" 2>/dev/null || true; done
}
sampler() { echo "sampler $*" >> "$TD/calls.log"; }
show() { :; }
PRINT=0; E1=1; C8=1; RUNTIME=mock; STAMP=t; N_LIST=4; MODEL=Org/Model; SEED=42; MODE=delta; EVICT=per_server; SCHED=fcfs
RAW_DIR="$TD/raw"; CG="$TD/cg"; KV_DIR="$TD/kv"; OUT_CSV="$TD/rows.csv"; VM_PROCS="$RAW_DIR/procs.txt"
COPACK_ENV=("A=b"); COPACK_PARENT_CGROUP=copack_colo; SB_PARENT=copack_colo/sandboxes; SERVER_CHILD=server
SERVER_MAX_BYTES=9663676416; SB_CAP_MB=393216; DISCARD=1; DROP_FILES=""; E1_NOFILE=65536
NOFILE_WRAP=(prlimit --nofile=65536:65536 --); RUN_RECORD="$TD/record.txt"; WORK_DIR="$TD/work"; PY=py
KV_MEM=4305704714; KV_CHUNK=14680064; EAGER_FLAG=--enforce-eager; C8_HOLD=0.0225; C8_OOM=-900
C8_K=3; C8_GPUS=(5 0 3); C8_RULES=(phase_eta_v1 lru_logged ttl_hold); C8_TIERS=(3221225472 17179869184 17179869184)
C8_FILE_TIERS=(0 0 1); C8_KV_DIRS=("$KV_DIR/s0" "$KV_DIR/s1" "$KV_DIR/s2"); C8_SERVERS_FILE=servers.json
C8_SHMS=("$TD/shm/coloc_phase_table_s0.shm" "$TD/shm/coloc_phase_table_s1.shm" "$TD/shm/coloc_phase_table_s2.shm")
mkdir -p "$RAW_DIR" "$KV_DIR" "$TD/shm"
'''
FRAME_MID = r'''
GUARD=(guard); GUARD_E1=(guard_e1); GATE_SAMPLER=(sampler); HARNESS_BASE=(harness --evict per_server)
GATE_PID=""; FLEET_STOP=""; SAMPLER_PID=""; HARNESS_PID=""; HARNESS_RC=0; PARENT_MADE=0; SERVER_STARTED_UTC=""
trap cleanup EXIT
'''
E1_STEPS = TEXT[TEXT.index("# --- The steps of an E1 cell (COPACK_E1=1)."):TEXT.index("# The gate's numbers: read-only samples")]
CLEAN_UP = TEXT[TEXT.index("remove_this_size() {"):TEXT.index("on_signal() {")]
C_START = 'if [[ "$C8" == "1" ]]; then\n  N="$N_LIST"'
C_CELL = TEXT[TEXT.index(C_START):TEXT.index("# --- 2. One fleet size at a time")]


class Frame:
    """One run of the cell's real lines in a new folder, with the stand-ins. `how` says what each stand-in does."""

    def __init__(self, how: dict | None = None, probe: str = "", probe_only: int = 0, ready_wait_s: int | None = None,
                 answers: dict | None = None, kv_gib: dict | None = None, kill_in_fleet: int | None = None) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="c8cell_")
        self.td = Path(self.tmp.name).resolve()
        self.ports = free_ports(3)
        servers = {str(p): {"kv_gib": (kv_gib or {}).get(i, ("4.01", "4.00", "4.02")[i]),
                            "answers": (answers or {}).get(i, True)} for i, p in enumerate(self.ports)}
        behave = {"servers": servers, **(how or {})}
        if kill_in_fleet is not None:
            behave["harness_kills"] = str(self.td / "raw" / f"server_pid_t_n4_s{kill_in_fleet}.txt")
        (self.td / "behave.json").write_text(json.dumps(behave), encoding="utf-8")
        (self.td / "standin.py").write_text(STANDIN, encoding="utf-8")
        (self.td / "bin").mkdir()
        for role in ("vllm", "harness", "py"):
            self.program(role, f'exec "{sys.executable}" "{self.td}/standin.py" {role} "$@"')
        self.program("prlimit", 'while [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"')
        cell = C_CELL
        if ready_wait_s is not None:
            assert cell.count("deadline=$((SECONDS + 900))") == 1
            cell = cell.replace("deadline=$((SECONDS + 900))", f"deadline=$((SECONDS + {ready_wait_s}))")
        head = FRAME_HEAD + f'C8_PORTS=({" ".join(map(str, self.ports))})\nC8_PROBE="{probe}"\nC8_PROBE_ONLY={probe_only}\n'
        script = "\n".join(["set -euo pipefail", head, E1_STEPS, CLEAN_UP, FUNCS, FRAME_MID, cell])
        script = script.replace("/dev/shm/", f"{self.td}/shm/")
        t0 = time.monotonic()
        self.res = subprocess.run(["bash", "-c", script], cwd=self.td, capture_output=True, text=True, timeout=120,
                                  env={"PATH": f"{self.td}/bin:/usr/bin:/bin", "TD": str(self.td)})
        self.seconds = time.monotonic() - t0
        log = self.td / "calls.log"
        self.calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def program(self, name: str, body: str) -> None:
        path = self.td / "bin" / name
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def of(self, word: str) -> list:
        return [ln for ln in self.calls if ln.startswith(word + " ")]

    def raw(self, name: str) -> str:
        return (self.td / "raw" / name).read_text(encoding="utf-8")

    def server(self, i: int) -> dict:
        return json.loads((self.td / f"server_{self.ports[i]}.json").read_text(encoding="utf-8"))

    def close(self) -> None:
        self.tmp.cleanup()


class TestLiveCell(unittest.TestCase):
    """The cell's live lines, from the first group to the exit code."""

    def frame(self, **how) -> Frame:
        fr = Frame(**how)
        self.addCleanup(fr.close)
        return fr

    def cleaned_once(self, fr: Frame) -> None:
        """The clean-up removed the groups by the guard and discarded the drive, each once, and left no file."""
        self.assertEqual(fr.of("guard cleanup"), [f"guard cleanup --record {fr.td}/record.txt --parent "
                                                  f"copack_colo/sandboxes --work-root {fr.td}/work"])
        self.assertEqual(fr.of("guard_e1"), ["guard_e1 copack_colo"])
        self.assertEqual(fr.of("fstrim"), ["fstrim " + "/mnt/nvme"])
        self.assertEqual(tree(fr.td / "shm"), [])
        self.assertEqual(tree(fr.td / "kv"), [])

    def test_a_good_cell_with_the_harness_and_the_probe(self) -> None:
        fr = self.frame(probe="probe.json")
        self.assertEqual(fr.res.returncode, 0, fr.res.stderr + fr.res.stdout)
        self.assertTrue(fr.res.stdout.rstrip().endswith("No verdict in a C cell. Exit code of the harness: 0"))
        # The limits of the groups, as the live lines write them: the server group's, and none for the sandboxes.
        self.assertEqual((fr.td / "cg" / "server" / "memory.max").read_text(), "9663676416\n")
        self.assertEqual((fr.td / "cg" / "sandboxes" / "memory.max").read_text(), "max\n")
        self.assertEqual((fr.td / "cg" / "server" / "cgroup.subtree_control").read_text(), "+memory\n")
        pids = [fr.raw(f"server_pid_t_n4_s{i}.txt").strip() for i in range(3)]
        for i, gpu in enumerate((5, 0, 3)):
            with self.subTest(server=i):
                srv = fr.server(i)
                # The shell that joined the group and set its oom_score_adj became this server.
                self.assertEqual(str(srv["pid"]), pids[i])
                self.assertIn(f"join server/s{i}/cgroup.procs {pids[i]}", fr.calls)
                self.assertIn("tee " + f"/proc/{pids[i]}/oom_score_adj -900", fr.calls)
                self.assertEqual(srv["env"]["CUDA_VISIBLE_DEVICES"], str(gpu))
                self.assertEqual(srv["env"]["COPACK_POLICY_MODE"], ("phase_eta_v1", "lru_logged", "ttl_hold")[i])
                self.assertEqual(srv["env"]["COPACK_POLICY_STATS_OUT"], f"{fr.td}/raw/stats_fc_pathfinder_mock_t_s{i}.json")
                self.assertEqual(opt(srv["args"], "--port"), str(fr.ports[i]))
                # Each server's own log line, not the first server's.
                self.assertEqual(fr.raw(f"kv_memory_t_n4_s{i}.txt"), ("4.01", "4.00", "4.02")[i] + "\n")
                # The memory of the server's own group, in KiB.
                self.assertEqual(fr.raw(f"server_memory_t_n4_s{i}.txt"), f"{(i + 1) * 2048} {(i + 1) * 1024}\n")
        self.assertEqual(fr.of("guard server-check"),
                         [f"guard server-check --pid {pids[i]} --cgroup copack_colo/server/s{i}" for i in range(3)])
        (harness,) = fr.of("harness")
        words = harness.split()
        self.assertEqual(words[:3], ["harness", "--evict", "per_server"])
        self.assertRegex(opt(words, "--server-started-utc"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(words[-4:], ["--kv-cache-memory", "4305704714", "--n-list", "4"])
        self.assertNotIn("--server-log", words)
        self.assertIn("join driver/cgroup.procs", " ".join(fr.of("join")))
        self.assertEqual(fr.of("py"), [f"py -m benchmarks.c8_probe --servers servers.json --prompts probe.json "
                                       f"--out {fr.td}/raw/c8_probe_t_n4.csv"])
        times = json.loads(fr.raw("c8_times_t_n4.json"))
        self.assertEqual(list(times), ["start_s", "ready_s", "stop_s", "empty_s"])
        self.assertEqual(len(times["ready_s"]), 3)
        self.assertTrue(all(isinstance(v, float) for v in (times["start_s"], times["stop_s"], times["empty_s"])), times)
        self.cleaned_once(fr)

    def test_the_cell_ends_with_the_harness_s_exit_code(self) -> None:
        fr = self.frame(how={"harness_rc": 3})
        self.assertEqual(fr.res.returncode, 3, fr.res.stderr)
        self.assertIn("Exit code of the harness: 3", fr.res.stdout)
        self.cleaned_once(fr)

    def test_a_probe_that_fails_ends_the_cell_with_exit_1(self) -> None:
        fr = self.frame(how={"probe_rc": 5}, probe="probe.json")
        self.assertEqual(fr.res.returncode, 1, fr.res.stderr)
        self.assertIn("The probe ended with exit code 5.", fr.res.stderr)
        self.assertEqual(len(fr.of("harness")), 1)
        self.cleaned_once(fr)

    def test_a_probe_step_runs_the_probe_and_no_harness(self) -> None:
        fr = self.frame(probe="probe.json", probe_only=1)
        self.assertEqual(fr.res.returncode, 0, fr.res.stderr)
        self.assertEqual(fr.of("harness"), [])
        self.assertEqual(len(fr.of("py")), 1)
        self.cleaned_once(fr)
        # The check of the harness before the servers: the live line runs it in a cell and not in a probe step.
        lines = cut("# A probe step of a C cell runs no harness", "--preflight\nfi")

        def check(probe_only: str, harness: str) -> subprocess.CompletedProcess:
            script = (f"set -euo pipefail\nHARNESS=({harness}); N_LIST=4\nC8_PROBE_ONLY={probe_only}\n" + lines
                      + "echo the lane goes on\n")
            return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)

        for probe_only, want in (("1", "the lane goes on\n"), ("0", "harness --n-list 4 --preflight\nthe lane goes on\n")):
            res = check(probe_only, "echo harness")
            self.assertEqual((res.returncode, res.stdout), (0, want), res.stderr)
        # A check that fails ends the lane with the harness's own exit code, and a probe step does not run it.
        res = check("0", "bash -c 'exit 7' harness")
        self.assertEqual((res.returncode, res.stdout), (7, ""), res.stderr)
        res = check("1", "bash -c 'exit 7' harness")
        self.assertEqual((res.returncode, res.stdout), (0, "the lane goes on\n"), res.stderr)
        # The line of the check stands alone at the start of a line, once, for both harnesses.
        self.assertEqual(CODE.count('\n"${HARNESS[@]}" --n-list "$N_LIST" --preflight\n'), 1)
        self.assertEqual(CODE.count('\n  show "${HARNESS[@]}" --n-list "$N_LIST" --preflight\n'), 1)

    def test_a_server_that_ended_in_the_fleet_ends_the_cell_and_the_clean_up_removes_and_discards(self) -> None:
        fr = self.frame(kill_in_fleet=1)
        self.assertEqual(fr.res.returncode, 1, fr.res.stdout)
        pid = fr.raw("server_pid_t_n4_s1.txt").strip()
        self.assertIn(f"This run's own server s1 (pid {pid}) is not alive after the fleet.", fr.res.stderr)
        self.assertNotIn("Exit code of the harness", fr.res.stdout)
        # The cell ended before its own stop: the clean-up removed the groups and discarded the drive.
        self.assertEqual(json.loads(fr.raw("c8_times_t_n4.json"))["stop_s"], None)
        self.cleaned_once(fr)

    def test_a_kv_line_that_is_off_in_one_server_s_own_log_ends_the_cell(self) -> None:
        fr = self.frame(kv_gib={2: "2.00"})
        self.assertEqual(fr.res.returncode, 1, fr.res.stdout)
        self.assertIn("The log line of server s2 gives 2.00 GiB of KV cache memory", fr.res.stderr)
        self.assertIn(f"{fr.td}/raw/vllm_fc_pathfinder_t_n4_s2.log", fr.res.stderr)
        self.assertEqual(fr.of("harness"), [])
        self.assertEqual(len(fr.of("guard server-check")), 2)  # servers s0 and s1 passed before s2 was read
        self.cleaned_once(fr)

    def test_the_ready_wait_ends_also_when_a_port_takes_the_connection_and_does_not_answer(self) -> None:
        fr = self.frame(ready_wait_s=2, answers={1: False})
        self.assertEqual(fr.res.returncode, 1, fr.res.stdout)
        self.assertIn("1 of the 3 servers did not get ready within 900 s. Stopping.", fr.res.stderr)
        self.assertIn("Server s0 is ready", fr.res.stdout)
        self.assertNotIn("Server s1 is ready", fr.res.stdout)
        # One read of at most 5 s, then the end of the wait: not the 40 s that the stand-in holds the connection.
        self.assertLess(fr.seconds, 25, fr.seconds)
        self.assertEqual(fr.of("harness"), [])
        self.cleaned_once(fr)


if __name__ == "__main__":
    unittest.main()
