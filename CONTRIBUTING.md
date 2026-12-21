# Contributing to `copack-agents`

Thank you for your interest in contributing to `copack-agents`!

## Engineering Principles

1. **Zero benchmark gaming / zero oracles:** Every scheduler signal must be genuinely observable in production (e.g., cgroup v2 counters, Linux PSI, observed `VmRSS`, vLLM `/metrics`, prompt token length, explicit `SANDBOX DESTROY`). Never add future-knowledge oracles (`remaining_turns`, hardcoded tier hints, or artificial admission caps that defeat concurrent density).
2. **Zero external runtime dependencies in `copack_agents/`:** The core Python library uses the Python 3.11+ standard library only, keeping coordinator overhead minimal (`~28–32 MiB` RSS) and avoiding dependency conflicts inside `vLLM` virtual environments.
3. **Strict C hygiene:** All C helpers in `csrc/` must compile cleanly on Linux with `gcc -O2 -Wall -Wextra -Werror -std=c11`.
4. **Honest telemetry:** Report peak mid-run metrics (e.g., `sb_kernel_peak_mb`) rather than post-teardown residuals, and compare scheduler policies against identical-runtime controls (`delta_lru_fcfs`).

## Development Workflow

```bash
# Run Python syntax checks and the full unit test suite
make check

# On Linux: compile all 4 C helpers with -Werror
make build

# Regenerate the five vector figures of paper-v0.0.1/ from the recorded CSV/JSON results
make figures
```

Notes on the tests:

- Run one test file as `PYTHONPATH=tests python3 -m unittest test_x`. Some test files import their helpers by bare name, so `python3 -m unittest tests/test_x.py` from the repository root fails for them.
- The freeze and crash-safety tests need the three built helpers and `userfaultfd`. `make check` builds the helpers, and `make bin/merge_diff bin/uffd_daemon bin/pagemap_trim` builds them alone. For `userfaultfd`, set `vm.unprivileged_userfaultfd=1` or run as root. Without them these tests fail, by design, and do not skip.
- The figure tests need the DejaVu fonts. The CI installs the package `fonts-dejavu-core`.
- Three tests run only when `COPACK_BUILT_FLEETS` names a folder of built fleet files. Without it the suite skips them.

## Submitting Pull Requests

- Include unit tests in `tests/test_scheduler.py` covering new scheduling invariants (e.g., anti-starvation, admission bounds, phase transitions).
- Ensure CI (`build-c-helpers` and `python-tests`) passes cleanly.
- If modifying the recorded benchmark results of `paper-v0.0.1/`, commit the raw CSV/JSON outputs and regenerate figures via `make figures`.
- Rows of a new run go under `results/runs/<experiment id>/`. The analysis build makes their numbers and figures (see "The analysis build" in [README.md](README.md)).
- Keep credentials, account and resource ids, host names and home paths out of commits and result files.
