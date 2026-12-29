## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change
- [ ] Bug fix
- [ ] Feature / adapter / scheduling enhancement
- [ ] Benchmark / evaluation / paper reproducibility
- [ ] Documentation / CI

## Verification
- [ ] `python3 -m compileall -q copack_agents benchmarks analysis tests` passes
- [ ] Unit tests added/updated and passing (`python3 -m unittest ...`)
- [ ] `copack_agents/` core remains Python stdlib-only
- [ ] If `csrc/` changed: `make build` compiles cleanly with `-Werror` on Linux
- [ ] No secrets, tokens, private hostnames, or hardcoded local paths introduced
- [ ] Any reported benchmark numbers disclose hardware, matched memory budget, and trade-offs
