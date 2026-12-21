# Archived Intermediate Experiment Results

These files are kept for full provenance and are excluded from the primary tables and figures in `README.md` and `paper-v0.0.1/main.tex`.

During early prototyping of Coloco (`v0.0.1`), we ran intermediate experiments with shared repo-scoped `cache_salt`, turn-count hints (`remaining_turns`), speculative idle prefetching, and a fixed concurrency cap (`ActiveWorkingSetGate`). Because those mechanisms artificially improved benchmark scores or serialized concurrent load, we removed all of them before finalizing `v0.0.1` and archived the intermediate logs here.

All primary results in `results/` (`density_*.csv`, `e2e_*.csv`, `vllm_*.csv`, `real_agent_stress.csv`, `real_agent_stress_4turn_v22.csv`, `real_agent_stress_v24_true_concurrent.csv`, and `messy_real_world_stress.csv`) were collected without turn-count oracles, without concurrency caps, and with per-agent cryptographic `cache_salt` isolation.
