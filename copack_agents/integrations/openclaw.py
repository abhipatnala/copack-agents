"""OpenClaw host detection and configuration generator for the `copack-agents` plugin.

Supports two capability-based profiles (both powered by the unified `copack-agents` plugin):
  1. `qos`     — Any OS (macOS, Linux, Windows/WSL) and any OpenAI-compatible local
                 LLM server (Ollama, `llama.cpp`, MLX, LM Studio, SGLang): engine-agnostic
                 auto-pacing (`--pacing-auto-engage`), heavy-tool concurrency gating,
                 and immediate `llama-server` KV slot erasure.
  2. `elastic` — Linux unified-memory or single-GPU hosts running `vLLM 0.35.0+` +
                 Docker `cgroup v2` sandboxes (`openclaw-sandboxes.slice`): bidirectional
                 `mmap`/`munmap` Tier-2 KV slabs, `PhaseMapSHM` proactive reaping, and
                 unpaced native-priority scheduling (`--max-inflight 0`).

Legacy profile aliases `laptop` -> `qos` and `dgx-spark` -> `elastic` are accepted.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from copack_agents.common.http import urlopen_direct_if_local
from copack_agents.common.posix import read_total_ram_gb as _read_total_ram_gb

PLUGIN_ID = "copack-agents"
PLUGIN_PACKAGE = "@abhipatnala/copack-agents"
PLUGIN_REL_PATH = "plugins/openclaw/copack-agents"

_PROFILE_ALIASES: dict[str, str] = {
    "qos": "qos",
    "elastic": "elastic",
    "laptop": "qos",
    "dgx-spark": "elastic",
}

_PROBE_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("vllm", "http://127.0.0.1:8000", "/health"),
    ("ollama", "http://127.0.0.1:11434", "/api/tags"),
    ("llamacpp", "http://127.0.0.1:8081", "/health"),
    ("llamacpp", "http://127.0.0.1:8080", "/slots"),
    ("sglang", "http://127.0.0.1:30000", "/health"),
    ("generic", "http://127.0.0.1:1234", "/v1/models"),
)


def _detect_nvidia_gpu() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def _probe_local_backends(timeout_s: float = 0.25) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for kind, base_url, health_path in _PROBE_TARGETS:
        if base_url in seen:
            continue
        try:
            with urlopen_direct_if_local(f"{base_url}{health_path}", timeout=timeout_s) as resp:
                if 200 <= resp.status < 300:
                    seen.add(base_url)
                    found.append({"backend_type": kind, "backend_url": base_url})
        except Exception:
            continue
    return found


def detect_openclaw_environment(probe_endpoints: bool = True) -> dict[str, Any]:
    """Inspect local hardware, OS capabilities, and running LLM servers for OpenClaw."""
    sys_name = platform.system()
    arch = platform.machine()
    ram_gb = _read_total_ram_gb()
    cg2_present = sys_name == "Linux" and Path("/sys/fs/cgroup/cgroup.controllers").exists()
    cg2_writable = cg2_present and os.access("/sys/fs/cgroup", os.W_OK)
    docker_bin = shutil.which("docker") is not None
    gpu_name = _detect_nvidia_gpu()
    backends = _probe_local_backends() if probe_endpoints else []

    supports_elastic = (
        sys_name == "Linux"
        and cg2_present
        and (
            (gpu_name is not None and any(k in gpu_name.upper() for k in ("GB10", "SPARK", "BLACKWELL", "RTX", "A100", "H100", "L4")))
            or any(b["backend_type"] == "vllm" for b in backends)
            or ram_gb >= 96.0
        )
    )
    recommended_profile = "elastic" if supports_elastic else "qos"

    if backends:
        default_backend = backends[0]["backend_type"]
        default_backend_url = backends[0]["backend_url"]
    elif recommended_profile == "elastic":
        default_backend = "vllm"
        default_backend_url = "http://127.0.0.1:8000"
    else:
        default_backend = "ollama"
        default_backend_url = "http://127.0.0.1:11434"

    return {
        "os": sys_name,
        "arch": arch,
        "total_ram_gb": ram_gb,
        "nvidia_gpu": gpu_name,
        "cgroup_v2": cg2_present,
        "cgroup_v2_writable": cg2_writable,
        "docker_installed": docker_bin,
        "detected_backends": backends,
        "recommended_profile": recommended_profile,
        "recommended_plugin_id": PLUGIN_ID,
        "plugin_package": PLUGIN_PACKAGE,
        "default_backend_type": default_backend,
        "default_backend_url": default_backend_url,
    }


def generate_openclaw_bundle(
    profile: str = "auto",
    backend_type: str | None = None,
    backend_url: str | None = None,
    listen_host: str = "127.0.0.1",
    listen_port: int = 8089,
    model_id: str | None = None,
    elastic_total_ram_gb: float = 32.0,
    elastic_kv_pinned_gb: float = 4.0,
    elastic_slab_mb: int = 256,
    max_heavy_tools: int | None = None,
    sandbox_cgroup_slice: str = "openclaw-sandboxes.slice",
    probe_endpoints: bool = False,
) -> dict[str, Any]:
    """Build ready-to-use OpenClaw config snippets and `copackd` launch commands."""
    env = detect_openclaw_environment(probe_endpoints=probe_endpoints)
    raw_profile = env["recommended_profile"] if profile == "auto" else profile.strip().lower()
    eff_profile = _PROFILE_ALIASES.get(raw_profile)
    if eff_profile is None:
        raise ValueError(f"Unsupported profile {profile!r}; expected 'auto', 'qos', or 'elastic'")

    if eff_profile == "qos":
        btype = (backend_type or (env["default_backend_type"] if env["default_backend_type"] != "vllm" else "ollama")).lower()
        default_urls = {
            "ollama": "http://127.0.0.1:11434",
            "llamacpp": "http://127.0.0.1:8081",
            "mlx": "http://127.0.0.1:8080",
            "sglang": "http://127.0.0.1:30000",
            "generic": "http://127.0.0.1:1234",
        }
        burl = backend_url or default_urls.get(btype, "http://127.0.0.1:11434")
        eff_model = model_id or ("qwen2.5-coder:14b" if btype == "ollama" else "local-model")
        heavy_cap = max_heavy_tools if max_heavy_tools is not None else 2

        copackd_cmd = [
            "copack-agents",
            "serve",
            "--listen-host",
            listen_host,
            "--listen-port",
            str(listen_port),
            "--backend-type",
            btype,
            "--backend-url",
            burl,
            "--pacing-auto-engage",
            "--max-heavy-tools",
            str(heavy_cap),
            "--heavy-tool-high-reserve",
            "1",
            "--sandbox-driver",
            "posix",
            "--idle-close-ttl-s",
            "180",
        ]

        openclaw_config = {
            "models": {
                "providers": {
                    "copack": {
                        "baseUrl": f"http://{listen_host}:{listen_port}/v1",
                        "apiKey": "copack-local",
                        "api": "openai-completions",
                        "models": [{"id": eff_model, "name": f"CoPack ({eff_model})"}],
                    }
                }
            },
            "plugins": {
                "entries": {
                    PLUGIN_ID: {
                        "enabled": True,
                        "config": {
                            "mode": "qos",
                            "copackUrl": f"http://{listen_host}:{listen_port}",
                            "backendType": btype,
                            "enableToolGate": True,
                            "heavyToolTimeoutMs": 15000,
                            "heavyTools": ["exec", "bash", "shell", "browser", "playwright", "docker"],
                            "failOpen": True,
                        },
                    }
                }
            },
        }
        extra_notes = [
            "QoS mode: engine-agnostic --pacing-auto-engage protects interactive chat (HIGH) on Ollama/llama.cpp/MLX/SGLang while shedding background cron/subagent floods.",
            "On llama-server (`--backend-type llamacpp`), subagent_ended and session_end immediately trigger POST /slots/{id}?action=erase.",
        ]
    else:
        btype = (backend_type or "vllm").lower()
        burl = backend_url or "http://127.0.0.1:8000"
        eff_model = model_id or "Qwen/Qwen2.5-Coder-7B-Instruct"
        heavy_cap = max_heavy_tools if max_heavy_tools is not None else 4
        phase_shm = "/dev/shm/copack_openclaw_phase.shm"
        budget_shm = "/dev/shm/copack_openclaw_budget.shm"
        spill_dir = "/workspace/kvcache_exclusive"

        copackd_cmd = [
            "copack-agents",
            "serve",
            "--listen-host",
            listen_host,
            "--listen-port",
            str(listen_port),
            "--backend-type",
            btype,
            "--backend-url",
            burl,
            "--max-inflight",
            "0",
            "--phase-shm",
            phase_shm,
            "--budget-shm",
            budget_shm,
            "--elastic-total-ram-gb",
            f"{elastic_total_ram_gb:g}",
            "--elastic-kv-pinned-gb",
            f"{elastic_kv_pinned_gb:g}",
            "--elastic-slab-mb",
            str(elastic_slab_mb),
            "--sandbox-driver",
            "cgroup_v2",
            "--sandbox-group",
            sandbox_cgroup_slice,
            "--max-heavy-tools",
            str(heavy_cap),
            "--heavy-tool-high-reserve",
            "2",
            "--idle-close-ttl-s",
            "300",
        ]

        openclaw_config = {
            "models": {
                "providers": {
                    "copack": {
                        "baseUrl": f"http://{listen_host}:{listen_port}/v1",
                        "apiKey": "copack-local",
                        "api": "openai-completions",
                        "models": [{"id": eff_model, "name": f"CoPack Elastic ({eff_model})"}],
                    }
                }
            },
            "agents": {
                "defaults": {
                    "sandbox": {
                        "mode": "non-main",
                        "scope": "session",
                        "docker": {
                            "memory": "2g",
                            "memorySwap": "2g",
                            "cgroupParent": sandbox_cgroup_slice,
                        },
                    }
                }
            },
            "plugins": {
                "entries": {
                    PLUGIN_ID: {
                        "enabled": True,
                        "config": {
                            "mode": "elastic",
                            "copackUrl": f"http://{listen_host}:{listen_port}",
                            "backendType": btype,
                            "sandboxCgroupSlice": sandbox_cgroup_slice,
                            "enableToolGate": True,
                            "heavyToolTimeoutMs": 20000,
                            "heavyTools": ["exec", "bash", "shell", "browser", "playwright", "docker"],
                            "reapOnSubagentEnd": True,
                            "failOpen": True,
                        },
                    }
                }
            },
        }
        extra_notes = [
            "Elastic mode (Linux unified memory / vLLM + Docker cgroup v2): defaults to unpaced native-priority pass-through (--max-inflight 0) + bidirectional mmap/munmap elastic KV slabs.",
            f"Generate vLLM kv-transfer-config with: copack-agents gen-vllm-config --model {eff_model} --cpu-gb {elastic_kv_pinned_gb:g} --elastic-max-gb {max(4.0, elastic_total_ram_gb - elastic_kv_pinned_gb - 4.0):g} --elastic-slab-mb {elastic_slab_mb} --phase-shm {phase_shm} --budget-shm {budget_shm} --no-nvme-tier --exclusive-spill-dir {spill_dir}",
            f"Create Linux cgroup slice before starting Docker sandboxes: sudo mkdir -p /sys/fs/cgroup/{sandbox_cgroup_slice} && echo 0 | sudo tee /sys/fs/cgroup/{sandbox_cgroup_slice}/memory.swap.max",
        ]

    return {
        "profile": eff_profile,
        "plugin_id": PLUGIN_ID,
        "plugin_package": PLUGIN_PACKAGE,
        "plugin_path": PLUGIN_REL_PATH,
        "copack_url": f"http://{listen_host}:{listen_port}",
        "backend_type": btype,
        "backend_url": burl,
        "copackd_command": copackd_cmd,
        "copackd_command_str": " ".join(copackd_cmd),
        "openclaw_install_cmd": f"openclaw plugins install clawhub:{PLUGIN_PACKAGE}",
        "openclaw_local_install_cmd": f"openclaw plugins install ./{PLUGIN_REL_PATH}",
        "openclaw_config_snippet": openclaw_config,
        "notes": extra_notes,
        "host_env": env,
    }


def write_openclaw_bundle(bundle: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Write `openclaw.snippet.json` and `start-copackd.sh` to `out_dir`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    cfg_path = dest / "openclaw.snippet.json"
    cfg_path.write_text(
        json.dumps(bundle["openclaw_config_snippet"], indent=2) + "\n",
        encoding="utf-8",
    )
    script_path = dest / "start-copackd.sh"
    script_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"# CoPack-Agents OpenClaw profile: {bundle['profile']}\n"
        f"exec {bundle['copackd_command_str']}\n",
        encoding="utf-8",
    )
    os.chmod(script_path, 0o755)
    return {
        "openclaw_snippet": str(cfg_path),
        "start_script": str(script_path),
    }
