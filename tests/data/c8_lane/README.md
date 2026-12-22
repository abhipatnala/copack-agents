# Stored prints of the lane with no C cell

No file here is a result. `tests/test_c8_lane.py` (`TestE1Unchanged`) reads them.

Each `print_<case>.txt` is the standard output of `scripts/run_fc_colo_pathfinder.sh mock <fleet sizes> Org/Model`
with `COPACK_PRINT_ONLY=1`, which prints every command of a cell and starts nothing. The cases, with their switches
and fleet sizes, are `NO_C_CASES` in the test. The prints come from a lane that has no cell of test C. The test
checks that the lane of this tree prints the same when `COPACK_C` is unset or 0, also when the other switches of
a C cell are set.

The folder that the lane was called in is written as `FOLDER_OF_THE_CALL`. Every other value is made up: the model name, the
run tags, and the fleet file `x/f.json`, which does not exist.

| File | The call |
|---|---|
| `print_pathfinder_two_sizes.txt` | the pathfinder's own cell, fleet sizes 8 and 32 |
| `print_pathfinder_one_size.txt` | the pathfinder's own cell, fleet size 2 |
| `print_e1_lru.txt` | an E1 cell with the server's own LRU, 672 sessions, 48 of them on the real server |
| `print_e1_phase.txt` | an E1 cell with the policy level `phase`, 64 sessions |
| `print_e1_no_real_session.txt` | an E1 cell of 16 sessions in which the stand-in answers every session |
| `print_e1_checks_only.txt` | an E1 cell with `COPACK_CHECKS_ONLY=1`, which ends after the checks |
