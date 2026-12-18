# Contributing to `coloc-agent-sandbox`

Thank you for your interest in contributing to `coloc-agent-sandbox`!

## Engineering Principles

1. **Zero benchmark gaming / zero oracles:** Every scheduler signal must be genuinely observable in production (e.g., cgroup v2 counters, Linux PSI, observed `VmRSS`, vLLM `/metrics`, prompt token length, explicit `SANDBOX DESTROY`). Never add future-knowledge oracles (`remaining_turns`, hardcoded tier hints, or artificial admission caps that defeat concurrent density).
2. **Zero external runtime dependencies in `coloc_sandbox/`:** The core Python library uses the Python 3.11+ standard library only, keeping coordinator overhead minimal (`~28–32 MiB` RSS) and avoiding dependency conflicts inside `vLLM` virtual environments.
3. **Strict C hygiene:** All C helpers in `csrc/` must compile cleanly on Linux with `gcc -O2 -Wall -Wextra -Werror -std=c11`.
4. **Honest telemetry:** Report peak mid-run metrics (e.g., `sb_kernel_peak_mb`) rather than post-teardown residuals, and compare scheduler policies against identical-runtime controls (`delta_lru_fcfs`).

## Development Workflow

```bash
# Run Python syntax checks and full unit test suite (21 tests)
make check

# On Linux: compile all 4 C helpers with -Werror
make build

# Regenerate vector figures from raw CSV/JSON results
make figures
```

## Submitting Pull Requests

- Include unit tests in `tests/test_coloc_sandbox.py` covering new scheduling invariants (e.g., anti-starvation, admission bounds, phase transitions).
- Ensure CI (`build-c-helpers` and `python-tests`) passes cleanly.
- If modifying benchmark results, commit the raw CSV/JSON outputs and regenerate figures via `make figures`.
