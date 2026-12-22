# Data files of the tests

No file here is a result. Each line says what a file is and where it comes from.

| File | What it is | Where it comes from |
|---|---|---|
| `fleet-example.json` | A fleet file of 3 agents (schema `copack-fleet/1`) | Invented values. The file says so itself: its source is named "contract example, invented values", with the licence "none" |
| `one_host_made_up_rows.csv` | 28 rows in the form of the one-host script's rows file | Made up, for the dry run of `scripts/run_one_host.py` |
| `base_messy_real_world_stress.py` | A byte copy of `benchmarks/messy_real_world_stress.py` at the commit `df43d56` | This repository. `tests/harness_fleet_stubs.py` holds its SHA-256 |
| `base_run_messy_real_world_gpu.sh` | A byte copy of `scripts/run_messy_real_world_gpu.sh` at the commit `df43d56` | This repository. `tests/harness_fleet_stubs.py` holds its SHA-256 |
| `base_real_coding_sandbox_daemon.py` | A byte copy of `benchmarks/real_coding_sandbox_daemon.py` at the commit `37ce9b9` | This repository. `tests/test_harness_fc_guest_pad.py` holds its SHA-256 |
| `memtouch_base_replies.tsv` | 66 commands of the C guest and the reply of each, one tab between them | The guest's code at the commit `37ce9b9`, run through `tests/memtouch_host_test.c` of that commit. `tests/test_e3_guest.py` sends the same commands to the guest of this tree |
| `workload/sessions-sample.jsonl` | 13 sessions of one day of a public trace data set | See `workload/NOTICE.md` (CC BY 4.0) |
| `workload/fleet-ghcp-sample-n8-s7.json` | A fleet file made from 8 of those sessions | See `workload/NOTICE.md` (CC BY 4.0) |
| `workload/LICENSE.CC-BY-4.0.txt` | The licence text of the two files above | Creative Commons |
| `c8_plugin/think_as_acting_stream.jsonl` and its sidecar `.aux.jsonl` | A block access log (schema `copack-access-log/1`) of one LRU run of a KV simulator whose CPU tier keeps a copy on a hit, as vLLM's does: 4 made-up agents of 5 calls each (seed 7, no trace session), a GPU tier of 20 blocks and a CPU tier of 16. The `start_utc` of both first lines is set to the epoch; nothing reads it | The KV simulator of the study of corrected eviction orders, which is not in this repository. `tests/test_policy_think_as_acting.py` reads it |
| `c8_plugin/think_as_acting_victims.json` | The victims, in order, and the misses of `think_as_acting` (the simulator's own rule of that name) and of `lru`, `closed_only`, `phase_eta_v1` and `ttl_hold`, each replayed on that log | The same run. `tests/test_policy_think_as_acting.py` reads it |
| `c8_lane/print_*.txt` (six files) | The standard output of `scripts/run_fc_colo_pathfinder.sh` in its print mode (`COPACK_PRINT_ONLY=1`) for six calls with no cell of the eight-server experiment. `c8_lane/README.md` names each call | The lane script of this repository before it had that cell. The model name, the run tags and the fleet file are made up. `tests/test_c8_lane.py` reads them |

One more data file is outside this folder: `tests/test_policy_golden_df43d56.jsonl` holds 10 summary rows of the policy simulator, from a run of the driver at the commit `df43d56` with seed 7 (`tests/test_policy_access_log.py` reads it).
