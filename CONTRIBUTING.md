# Contributing to CoPack-Agents

Thanks for your interest in contributing to `copack-agents`!

## Ground Rules

1. **Zero external runtime dependencies in core library:** Everything under `copack_agents/` must run on Python 3.11+ standard library alone (optional integration hooks such as `vLLM 0.35.0` must degrade cleanly when `vLLM` is not installed).
2. **Strict C11 builds:** Any change under `csrc/` must compile cleanly with `make build` (`gcc -O2 -Wall -Wextra -Werror` on Linux).
3. **Preserve reproducibility & honest reporting:**
   - Do not modify existing frozen paper baselines (`mode="auto_belady"` `df43d56` behavior, `tests/test_policy_golden_df43d56.jsonl`, or tracked paper datasets under `results/`) without explicit justification and updated provenance.
   - Any performance claim in docs or PRs must cite the exact benchmark script, hardware, matched memory budget, and both wins and trade-offs.
4. **No secrets, private hostnames, or local paths:** Never commit API keys, SSH keys, cloud credentials, private instance hostnames, or `/Users/...` paths.

## Development Workflow

```bash
# 1. Fork and clone
git clone https://github.com/<your-handle>/copack-agents.git
cd copack-agents
git checkout -b feat/your-change

# 2. Editable install (no external deps)
pip install --no-deps -e .

# 3. Run the 60-second laptop demo
python3 -m copack_agents.demo --fast

# 4. Compile-check and run tests
python3 -m compileall -q copack_agents benchmarks analysis tests
python3 -m unittest discover -s tests

# On Linux, also compile the C11 helpers:
make build
```

## Pull Request Expectations

- Target `main` with a focused, well-scoped diff.
- Add unit tests under `tests/` for new behavior or bug fixes (pure stdlib tests that pass on both Linux and macOS without a GPU).
- Ensure all GitHub Actions CI checks pass (`Build C helpers`, `Python 3.11`, `Python 3.12`).
- By submitting a pull request, you agree that your contributions are licensed under the repository's [Apache-2.0 License](LICENSE).
