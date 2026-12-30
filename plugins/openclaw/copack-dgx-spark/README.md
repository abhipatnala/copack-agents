# CoPack OpenClaw Plugin — DGX Spark & Linux Unified-Memory (`copack-dgx-spark`)

Designed for **NVIDIA DGX Spark (`GB10`, 121 GiB)** and **AMD Strix Halo** Linux workstations running **`vLLM 0.35.0+`** alongside OpenClaw's **Linux Docker sandboxes** on one unified DRAM pool.

## What It Solves on DGX Spark

1. **Bidirectional `mmap`/`munmap` RAM breathing with OpenClaw Docker sandboxes:** Placing OpenClaw's Docker sandboxes inside one zero-swap `cgroup v2` parent slice (`openclaw-sandboxes.slice`) lets `ElasticMemoryOrchestrator` shift physical RAM back and forth between `vLLM`'s Tier-2 KV slabs and active OpenClaw sandboxes with strict physical conservation (`M_sb + M_T1 + M_T2 <= M_total`, 0 OOMs).
2. **Instant proactive KV slab reaping on subagent teardown:** When `subagent_ended` or `session_end` fires, `copack-dgx-spark` emits `PHASE_CLOSED` into `PhaseMapSHM` immediately—purging dead subagent KV blocks and `munmap()`-ing freed slabs instead of letting zombie KV pollute DRAM or SSD.
3. **Real-SLO speed via unpaced native `vLLM` priority:** Uses Paper 2's winning default (`--max-inflight 0` unpaced pass-through) with `vLLM --scheduling-policy priority`, while feeding live `after_tool_call` tool-duration EWMAs into `auto_belady` eviction and pairing with `POSIX_FADV_DONTNEED` exclusive NVMe spill (`-85%` to `-95%` physical SSD write reduction).

## 60-Second Setup

### 1. Create the zero-swap Docker sandbox slice (one-time per boot)
```bash
sudo mkdir -p /sys/fs/cgroup/openclaw-sandboxes.slice
echo 0 | sudo tee /sys/fs/cgroup/openclaw-sandboxes.slice/memory.swap.max
```

### 2. Generate configs & launch `vLLM` + `copackd`
```bash
copack-agents openclaw init \
  --profile dgx-spark \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --elastic-total-ram-gb 32 \
  --elastic-kv-pinned-gb 4 \
  --elastic-slab-mb 256 \
  --out-dir ./openclaw-spark-setup

# Start copackd (unpaced native-priority + ElasticMemoryOrchestrator)
./openclaw-spark-setup/start-copackd.sh
```

Launch `vLLM` with `--scheduling-policy priority --enable-prefix-caching` and the `--kv-transfer-config` JSON printed by `copack-agents gen-vllm-config` (see the command in `openclaw init` output).

### 3. Install the plugin in OpenClaw
```bash
openclaw plugins install ./plugins/openclaw/copack-dgx-spark
```

Merge `./openclaw-spark-setup/openclaw.snippet.json` into `~/.openclaw/openclaw.json` (this points OpenClaw's provider at `copackd` and sets `agents.defaults.sandbox.docker.cgroupParent = "openclaw-sandboxes.slice"`), then restart OpenClaw.

### 4. Verify inside OpenClaw
Ask your agent to run `copack_elastic_status` to view live Tier-2 KV slabs, hit rate, sandbox `cgroup v2` working memory, and PSI pressure.
