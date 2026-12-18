#!/usr/bin/env python3
"""Compile vector PDF figures (for pdflatex/Overleaf) and two-column paper/main.pdf.

Uses local Google Chrome headless printing to produce crisp vector PDFs with zero
LaTeX installation required, while keeping paper/main.tex + paper/figures/*.pdf
100% ready for Overleaf or TeX Live compilation.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
)


def _find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise SystemExit("Google Chrome / Chromium not found; compile paper/main.tex via pdflatex.")


def _chrome_print(chrome: str, html_path: Path, pdf_path: Path) -> None:
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def convert_svg_figures_to_pdf(chrome: str) -> None:
    """Export each SVG figure to an exact-sized vector PDF for Overleaf/pdflatex."""
    for svg_path in sorted(FIG_DIR.glob("*.svg")):
        svg_text = svg_path.read_text(encoding="utf-8")
        m = re.search(r'width="(\d+)"\s+height="(\d+)"', svg_text)
        w, h = (int(m.group(1)), int(m.group(2))) if m else (880, 360)
        win, hin = w / 96.0, h / 96.0
        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page {{ size: {win:.4f}in {hin:.4f}in; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {w}px; height: {h}px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: {w}px; height: {h}px; }}
</style></head><body>{svg_text}</body></html>"""
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "fig.html"
            hp.write_text(html, encoding="utf-8")
            _chrome_print(chrome, hp, svg_path.with_suffix(".pdf"))
        print(f"  Exported vector {svg_path.with_suffix('.pdf').name}")


def build_paper_html() -> str:
    def _embed_svg(name: str) -> str:
        raw = (FIG_DIR / name).read_text(encoding="utf-8")
        raw = re.sub(
            r'\swidth="\d+"\s+height="\d+"',
            ' style="width:100%;height:auto;display:block;"',
            raw,
            count=1,
        )
        return raw

    fig1 = _embed_svg("fig1_architecture.svg")
    fig2 = _embed_svg("fig2_kvm_density.svg")
    fig3 = _embed_svg("fig3_vllm_autobelady_cliff.svg")
    fig4 = _embed_svg("fig4_stress_scaling.svg")
    fig5 = _embed_svg("fig5_messy_pure_scheduler.svg")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents</title>
<style>
  @page {{
    size: letter;
    margin: 0.48in 0.54in 0.50in 0.54in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 8.6pt;
      color: #475569;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 8.65pt;
    line-height: 1.25;
    color: #111827;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 11pt;
    padding-bottom: 7pt;
    border-bottom: 0.75pt solid #CBD5E1;
  }}
  .title-block h1 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 15.5pt;
    font-weight: 700;
    line-height: 1.24;
    color: #0F172A;
    margin: 0 0 7pt 0;
  }}
  .author {{
    font-size: 10.5pt;
    font-weight: 600;
    color: #1E293B;
    margin: 0;
  }}
  .affil {{
    font-size: 8.9pt;
    color: #475569;
    margin: 3pt 0 0 0;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.27in;
  }}
  .abstract {{
    margin: 0 0 10pt 0;
    padding: 0 0 7pt 0;
    border-bottom: 0.6pt solid #E2E8F0;
    font-size: 8.8pt;
    line-height: 1.31;
    break-inside: avoid;
  }}
  .abstract-title {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8.9pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    color: #0F172A;
    margin-bottom: 4pt;
  }}
  h2 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 10.2pt;
    font-weight: 700;
    color: #0F172A;
    margin: 9.5pt 0 4pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 9.1pt;
    font-weight: 700;
    color: #1E293B;
    margin: 7.5pt 0 2.5pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5.2pt 0;
    text-indent: 0;
  }}
  ul, ol {{
    margin: 1.5pt 0 5.5pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 7.9pt;
    color: #0F172A;
  }}
  .eq-block {{
    margin: 6.5pt 0;
    padding: 4.5pt 6pt;
    font-family: "Times New Roman", Times, serif;
    font-size: 8.9pt;
    text-align: center;
    break-inside: avoid;
  }}
  .eq-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6pt;
  }}
  .eq-body {{ flex: 1; text-align: center; }}
  .eq-num {{ font-size: 8.4pt; color: #334155; }}
  .span-all {{
    column-span: all;
    margin: 7.5pt 0 8.5pt 0;
    break-inside: avoid;
  }}
  .fig-box svg {{
    width: 95% !important;
    margin: 0 auto;
  }}
  .caption {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    line-height: 1.3;
    color: #334155;
    margin-top: 4.5pt;
    text-align: left;
  }}
  .caption b {{ color: #0F172A; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.95pt;
    margin: 3.5pt 0 5.5pt 0;
    break-inside: avoid;
  }}
  .tbl-wrap {{
    margin: 6.5pt 0 8.5pt 0;
    break-inside: avoid;
  }}
  .tbl-cap {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #1E293B;
    margin-bottom: 3.5pt;
    text-align: left;
  }}
  th {{
    text-align: right;
    padding: 2.8pt 2.6pt;
    border-top: 1.2pt solid #0F172A;
    border-bottom: 0.75pt solid #475569;
    font-weight: 700;
    color: #0F172A;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{
    text-align: right;
    padding: 2.2pt 2.6pt;
    border-bottom: 0.35pt solid #E2E8F0;
    color: #1E293B;
    white-space: nowrap;
  }}
  tr.subhdr td {{
    text-align: left;
    font-style: italic;
    font-weight: 600;
    background: #F8FAFC;
    color: #1E293B;
    padding-top: 3.2pt;
    padding-bottom: 2.2pt;
  }}
  tr.hl td {{
    background: #F0FDF4;
    font-weight: 700;
    color: #0F172A;
  }}
  tr.warn td {{
    background: #FEF2F2;
  }}
  table tbody tr:last-child td {{
    border-bottom: 1.2pt solid #0F172A;
  }}
  .tbl-note {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.9pt;
    color: #475569;
    margin-top: 3pt;
    text-align: left;
  }}
  .refs {{
    font-size: 7.25pt;
    line-height: 1.20;
    padding-left: 14pt;
    margin-top: 2pt;
  }}
  .refs li {{
    margin-bottom: 1.5pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>CoPack-Agents: Zero-Swap Memory Reclamation<br>and Phase-Aware KV Scheduling for Co-Located AI Agents</h1>
  <p class="author">Avinash Patnala</p>
  <p class="affil">Independent Researcher &nbsp;&middot;&nbsp; CoPack-Agents (<code>v0.0.1</code>) Technical Report</p>
</div>

<div class="columns">

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    Running dozens or hundreds of stateful AI agents alongside a local open-weights LLM on a single tight-RAM Linux host exposes three concrete bottlenecks in stock Linux and stock <code>vLLM 0.35.0</code>. First, Linux swap keeps idle microVMs alive as host processes, pinning non-swappable page tables and KVM slab metadata in RAM; inside a strict 5.0&nbsp;GiB cgroup&nbsp;v2 cap, even 32&nbsp;GiB of NVMe swap hits OOM at <i>N</i>&nbsp;=&nbsp;905 calibrated VMs because kernel metadata alone reaches 2.81&nbsp;GiB (56.1% of the cap). Second, <code>vLLM</code>&rsquo;s LRU offload policy ignores agent lifecycle state, while sizing its CPU staging buffer below 1.25&times; a single prompt&rsquo;s KV footprint slows NVMe reload to 0.79&times;&ndash;0.87&times; of cold prefill. Third, <code>vLLM</code>&rsquo;s static priority queue never re-ages waiting requests, allowing continuous streams of short turns to starve long-context Turn-0 agents under mixed workloads.
    <br><br>
    We present CoPack-Agents (<code>v0.0.1</code>), an open-source Linux prototype that coordinates zero-swap sandbox reclamation, tiered KV eviction, request scheduling, and shared NVMe I/O without turn-count hints or artificial concurrency caps. Under memory pressure, CoPack-Agents merges only dirty 4&nbsp;KiB guest pages into a sparse NVMe delta file and exits the idle VM process completely, faulting back touched pages via a C11 <code>userfaultfd</code> pager using <code>O_DIRECT</code>. Live agent phases (<code>CLOSED</code>, <code>IDLE</code>, <code>THINKING</code>, <code>ACTING</code>) are exposed to <code>vLLM</code> over a lock-free shared-memory table (<code>PhaseMapSHM</code>), with <code>CLOSED</code> emitted strictly on sandbox teardown. A quantized ETA eviction policy (<code>auto_belady</code>) uses observed queue-wait and tool-duration EWMAs, while Virtual Finish Time (VFT) deadlines bound arrival cut-in inside <code>vLLM</code>&rsquo;s static priority queue. Because GCP L4 instances lack nested <code>/dev/kvm</code>, we evaluate Firecracker KVM density and live NVIDIA L4 GPU co-location on separate GCP hosts. CoPack-Agents packs 1,024/1,024 calibrated C microVMs (512&nbsp;GiB nominal) and 512/512 Python&nbsp;3.14 microVMs in 5.0&nbsp;GiB RAM with zero OOMs, zero swap, and 256&ndash;266&nbsp;MiB end (321&ndash;331&nbsp;MiB peak) kernel RAM. On live <code>vLLM 0.35.0</code> (<code>Qwen2.5-Coder-14B-AWQ</code>), <code>auto_belady+Pri</code> reduces makespan by 5.9% and median TTFT by 17.1% vs. same-priority <code>ARC+Pri</code> (&minus;19.3% makespan and 4.10&times; median TTFT vs. <code>LRU+FCFS</code>). On a randomized mixed coding fleet at <i>N</i>&nbsp;=&nbsp;48, the combined CoPack-Agents scheduler improves makespan by 13.2%, decode throughput by 21.4%, KV hit rate by 13.6 percentage points (70.1% vs. 56.5%), and NVMe reads by 28.3% over <code>LRU+FCFS</code>, trading slower cold Complex Turn-0 (67.1 vs. 33.1&nbsp;s) for faster warm turns (9.19 vs. 11.5&nbsp;s) and &minus;11.7% Complex completion. At <i>N</i>&nbsp;=&nbsp;96, VFT completes 96/96 agents with zero timeouts while revealing a structural limit: because stock <code>vLLM</code> pins its 3.0&nbsp;GiB CPU KV buffer statically at startup, KV hits drop to 28.7% once live KV reaches ~15&nbsp;GiB, motivating future elastic slab-based RAM sharing between KV cache and sandboxes.
  </div>

  <h2>1. Introduction</h2>
  <p>Stateful AI agents spend most of their lifetime blocked rather than actively computing. A typical session cycles through three states: waiting on an LLM to prefill and decode a growing multi-turn context (<i>thinking</i>), executing local tools&mdash;such as shells, data scripts, browsers, compilers, or test suites&mdash;inside an isolated sandbox (<i>acting</i>), and pausing between turns for external APIs, background jobs, or human input (<i>idle</i>). Cloud deployments separate inference clusters from sandbox fleets across distinct pools of machines. On a single Linux server&mdash;and prospectively on high-memory unified-memory workstations such as NVIDIA DGX Spark or AMD Strix Halo&mdash;both halves share one physical RAM budget and one local NVMe SSD.</p>
  <p>Running both workloads on one Linux box works cleanly at a few agents, then breaks abruptly as concurrency grows. Because the OS kernel has no visibility into LLM prefix caches and the inference engine has no visibility into sandbox lifecycles, their default policies collide. On real Linux&nbsp;7.0/KVM and <code>vLLM 0.35.0</code> hosts, three concrete failure modes appear: Linux swap exhausts RAM via non-swappable kernel metadata from idle microVMs; <code>vLLM</code>&rsquo;s LRU offload eviction and undersized CPU staging buffers turn NVMe KV offloading into a read storm; and shortest-prefill-first scheduling inside <code>vLLM</code>&rsquo;s static priority queue starves long-context Turn-0 sessions.</p>
  <p>This technical report describes and evaluates CoPack-Agents (<code>v0.0.1</code>), an open-source Linux prototype built to study these interactions without kernel patches or core <code>vLLM</code> forks. CoPack-Agents operates strictly through Linux <code>cgroup v2</code>, <code>userfaultfd</code>, <code>O_DIRECT</code>, and <code>mmap</code>, paired with <code>vLLM 0.35.0</code>&rsquo;s pluggable CPU cache policy and native priority queue. Our design explicitly avoids turn-count hints and concurrency caps, relying on production-observable signals: per-process <code>VmRSS</code>, Linux Pressure Stall Information (PSI), prompt length, <code>vLLM</code> Prometheus metrics, and explicit sandbox teardown.</p>
  <p>Two scope boundaries apply to <code>v0.0.1</code>. First, CoPack-Agents is Linux-only (<code>/dev/kvm</code>, <code>cgroup v2</code>, <code>userfaultfd</code>, 4&nbsp;KiB pages) and targets <code>vLLM 0.35.0</code>; unified-memory workstations are motivating future targets, not tested hardware. Second, because GCP L4 GPU instances do not expose nested <code>/dev/kvm</code>, we evaluate Firecracker KVM density on <code>n2-standard-32</code> and live GPU co-location (using OS-process delta sandboxes) on <code>g2-standard-8</code>/<code>12</code>. Alongside where CoPack-Agents helps, we document every trade-off, regression, harness caveat, and the static-KV wall we hit at <i>N</i>&nbsp;=&nbsp;96 mixed agents.</p>

  <h2>2. What Breaks on One Machine</h2>
  <p>Before presenting CoPack-Agents&rsquo; design, we measure three failure modes that emerge when stock Linux and stock <code>vLLM 0.35.0</code> host dense fleets of stateful AI agents.</p>

  <h3>2.1 Kernel Metadata Exhausts RAM Under Linux Swap</h3>
  <p>Firecracker microVMs&nbsp;[1] achieve fast startup when forked from a shared golden snapshot&nbsp;[2], initially sharing read-only guest kernel and runtime pages via Copy-on-Write. As agents index repositories or run test suites, private dirty pages quickly fill a tight RAM cap (such as 5.0&nbsp;GiB inside a <code>cgroup v2</code> slice).</p>
  <p>Linux NVMe swap can page out anonymous guest memory, yet every idle microVM remains a live host process holding open file descriptors, KVM MMU shadow structures, host page tables (<code>pagetables</code>), and VFS/slab caches (<code>slab</code>). None of that kernel metadata is swappable, and cgroup&nbsp;v2 charges all of it to <code>memory.current</code>. In our calibrated Firecracker density sweep (&sect;5.1), non-swappable kernel memory grows linearly at roughly 3.18&nbsp;MiB per live VM. Even with 32&nbsp;GiB of fast NVMe swap, kernel metadata reaches 2.81&nbsp;GiB (56.1% of the 5.0&nbsp;GiB cap) by <i>N</i>&nbsp;=&nbsp;905, leaving too little room for active working sets and triggering OOM kills.</p>

  <h3>2.2 Phase-Blind KV Eviction and the Staging-Buffer Cliff</h3>
  <p>Multi-turn AI agents send long, monotonically growing prompts. <code>vLLM 0.35.0</code>&rsquo;s <code>OffloadingConnector</code> (<code>TieringOffloadingSpec</code>) extends GPU PagedAttention&nbsp;[5] with a pinned CPU RAM staging tier backed by filesystem NVMe blocks. Two pathologies emerge under multi-agent load.</p>
  <p>First, default LRU eviction treats a KV block from a destroyed sandbox identically to a block from an agent finishing a short <code>pytest</code> run. Moreover, static phase preferences are brittle across model and scheduling regimes (&sect;5.2): on <code>Qwen2.5-Coder-7B</code> under FCFS, evicting <code>THINKING</code> ahead of <code>ACTING</code> (<code>high_q</code>) achieved the shortest makespan (114.7&nbsp;s), whereas on <code>Qwen2.5-Coder-14B-AWQ</code> under priority scheduling, the same <code>high_q</code> rule regressed badly (487.8&nbsp;s, +3.5% more NVMe reads than LRU) while <code>low_q</code> ran 64.7&nbsp;s faster (423.1&nbsp;s).</p>
  <p>Second, <code>vLLM</code>&rsquo;s tiered reload path exhibits a sharp <i>staging-buffer cliff</i>. For <code>Qwen2.5-Coder-14B-Instruct-AWQ</code> (48 layers, 8 KV heads, 128 head dim, FP16 KV = 196,608&nbsp;B/tok = 192&nbsp;KiB/tok), a single 24,576-token prompt occupies 4.50&nbsp;GiB of KV state. When <code>cpu_bytes_to_use</code> is set to 2.0&nbsp;GiB (smaller than one prompt), loading later chunks of a prompt from NVMe evicts earlier chunks of the <i>same</i> prompt before prefill starts. On an NVIDIA L4, reload latency degrades to 13.46&nbsp;s (0.79&times; vs. 10.58&nbsp;s cold prefill) at 16k tokens and 19.96&nbsp;s (0.87&times; vs. 17.38&nbsp;s cold) at 24k tokens. Raising the CPU buffer to 6.0&nbsp;GiB (&ge;&nbsp;1.25&times; single-prompt KV) eliminates thrashing and restores 2.60&times;&ndash;2.85&times; reload speedups (4.09&nbsp;s and 6.01&nbsp;s).</p>

  <h3>2.3 Static Priority Queues Starve Long Turn-0 Agents</h3>
  <p>Real-world agent fleets mix short 2&ndash;3 turn tasks (1.5k&ndash;3.5k tokens) with long 8&ndash;12 turn multi-step workflows (10k&ndash;22k tokens). Scheduling shorter prompts first (SRPF) drains small tasks rapidly and frees their sandbox RAM early.</p>
  <p>However, <code>vLLM</code>&rsquo;s <code>--scheduling-policy priority</code> queue assigns each request a static integer at submission and never re-ages waiting requests inside the queue. Client-side aging only helps <i>between</i> turns, not while a heavy Turn-0 request sits waiting in the server queue. In an initial <i>N</i>&nbsp;=&nbsp;96 heterogeneous stress run using static SRPF, continuous arrivals of short and medium turns pushed 12 of 13 long-context Complex Turn-0 requests past our 300&nbsp;s HTTP socket timeout, motivating a fair-queueing priority formulation.</p>

  <div class="span-all">
    <div class="fig-box">
      {fig1}
      <div class="caption"><b>Figure 1:</b> Architecture of CoPack-Agents (<code>v0.0.1</code>) on Linux. The sandbox coordinator and <code>vLLM 0.35.0</code> exchange live agent phases via <code>PhaseMapSHM</code> and coordinate NVMe access via <code>NVMeIOGate</code>, while <code>PrioritySchedulerHelper</code> assigns Virtual Finish Time deadlines and per-agent HMAC <code>cache_salt</code> tokens. Firecracker microVMs (&sect;5.1) and OS-process delta sandboxes (&sect;5.3&ndash;&sect;5.4) were evaluated on separate GCP hosts.</div>
    </div>
  </div>

  <h2>3. Design of CoPack-Agents (<code>v0.0.1</code>)</h2>
  <p>Figure&nbsp;1 outlines how CoPack-Agents coordinates the sandbox pool, <code>vLLM 0.35.0</code>, and the shared local NVMe drive.</p>

  <h3>3.1 Zero-Swap Freezing, On-Demand Paging, and Hard Admission</h3>
  <p>To prevent kernel metadata growth, CoPack-Agents replaces OS swap with explicit freeze-and-exit reclamation inside a <code>memory.swap.max = 0</code> cgroup&nbsp;v2 slice. Each sandbox transitions across <code>COLD</code>, <code>HOT</code>, <code>TRIMMED</code>, and <code>FROZEN</code> (plus <code>ERROR</code> if a freeze merge fails after process exit), guarded by a per-agent <code>BUSY</code> lock so active tool calls are never interrupted. Firecracker microVMs fork from one shared read-only golden snapshot (<code>mem.golden</code> + XFS <code>reflink</code> CoW rootfs) with fresh entropy via <code>PUT /entropy</code>.</p>
  <p>When sandbox memory crosses the watermark, a background reaper picks victims by phase (<code>IDLE</code> before <code>THINKING</code>, LRU within phase). For Firecracker, the coordinator requests an incremental KVM dirty-page diff into a 1-slot tmpfs ring, kills the Firecracker and pager processes immediately (dropping VM RAM and page tables to 0), merges dirty 4&nbsp;KiB pages into the agent&rsquo;s sparse <code>mem.delta</code> and 1-bit/page <code>dirty.bm</code>, flushes with <code>msync</code>/<code>fdatasync</code>, and atomically replaces <code>vmstate</code>.</p>
  <p>Four C11 helpers implement the memory hot paths while keeping coordinator RSS under 32&nbsp;MiB:</p>
  <ul>
    <li><code>uffd_daemon</code> handles Linux <code>userfaultfd</code>&nbsp;[16] faults using <code>O_DIRECT</code> reads from <code>mem.delta</code> or shared <code>mem.golden</code>, keeping restored VMs out of the host page cache. Optional smart mode enables 32&nbsp;KiB same-layer fault clustering, <code>UFFDIO_ZEROPAGE</code> zero-page injection, and background prefetching of a per-agent hot bitmap (<code>hot.bm</code>) that yields during LLM KV reads.</li>
    <li><code>merge_diff</code> walks sparse diffs via <code>SEEK_DATA</code>/<code>SEEK_HOLE</code>. In smart mode it skips clean pages whose 128-bit fingerprint matches a cached <code>.h128</code> golden hash table (validated against golden inode, size, and mtime) and writes using buffered <code>pwrite</code> + <code>fdatasync</code> + <code>POSIX_FADV_DONTNEED</code> (coalescing scattered 4&nbsp;KiB diffs faster than per-page <code>O_DIRECT</code>; <code>--direct</code> remains opt-in).</li>
    <li><code>pagemap_trim</code> scans <code>/proc/&lt;pid&gt;/pagemap</code> and calls <code>process_madvise(MADV_PAGEOUT)</code> plus <code>POSIX_FADV_DONTNEED</code> on file-backed shadow pages.</li>
    <li><code>memtouch_vsock</code> runs inside calibration microVMs over <code>AF_VSOCK</code> to verify per-page <code>splitmix64</code> checksums and <code>getrandom()</code> uniqueness across forks.</li>
  </ul>
  <p>To prevent concurrent tool bursts (such as parallel <code>pytest</code> subprocesses) from spilling over <code>memory.max</code>, <code>SplitPhaseMemoryBudget</code> enforces a hard admission check before waking or spawning a sandbox:</p>
  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>cur</sub> + <i>M</i><sub>inflight</sub> + <i>M</i><sub>burst</sub> + <i>r&#770;</i><sub><i>i</i></sub> &nbsp;&le;&nbsp; &alpha;(PSI) &middot; <i>M</i><sub>max</sub></div>
      <div class="eq-num">(1)</div>
    </div>
  </div>
  <p>where <i>r&#770;</i><sub><i>i</i></sub> is the agent&rsquo;s observed <code>VmRSS</code> (or EWMA before its first run), <i>M</i><sub>burst</sub> reserves transient subprocess headroom during tool execution, and &alpha;(PSI)&nbsp;&isin;&nbsp;[0.78,&nbsp;0.90] backs off when cgroup&nbsp;v2 <code>memory.pressure</code>&nbsp;[15] detects stalls. Waiters block on a condition variable until reclamation or teardown frees capacity rather than bypassing <i>M</i><sub>max</sub>.</p>

  <h3>3.2 Lock-Free Phase Table and <code>auto_belady</code> Eviction</h3>
  <p>Rather than polling JSON files, CoPack-Agents maps a 256&nbsp;KiB lock-free shared-memory table (<code>PhaseMapSHM</code>) into both coordinator and <code>vLLM</code>: a 64-byte header holding queue-wait EWMA <i>W</i><sub><i>q</i></sub>, tool-duration EWMA <i>T</i><sub>tool</sub>, and scheduler flags, followed by 4,095 64-byte seqlock-protected agent slots (recycling <code>CLOSED</code> slots on overflow and SHA-256 hashing agent IDs longer than 32 bytes to avoid prefix collisions). <code>PHASE_CLOSED</code> is emitted strictly on explicit sandbox teardown (<code>destroy_agent()</code>), avoiding heuristic false evictions of live sessions.</p>
  <p>Inside <code>vLLM 0.35.0</code>, <code>VLLMPhaseAwareCachePolicy</code> subclasses <code>LRUCachePolicy</code>. For each evictable block, it first prunes <code>CLOSED</code> owners from the block&rsquo;s owner set: blocks with zero active owners classify as <code>CLOSED</code> (bucket &minus;1), blocks with &ge;&nbsp;2 active owners classify as <code>SHARED</code> (bucket 100), <code>IDLE</code> maps to bucket 0, and <code>UNKNOWN</code> to bucket 1. For a single active owner <i>i</i> in <code>THINKING</code> or <code>ACTING</code>, <code>auto_belady</code> computes a B&eacute;l&aacute;dy-inspired&nbsp;[10] time-to-next-reuse estimate (in seconds):</p>
  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body">
        ETA(<code>THINKING</code>, <i>i</i>) = max(0.05, <i>W</i><sub><i>q</i></sub> &middot; <i>f</i><sub>th</sub>(&tau;<sub><i>i</i></sub>) &minus; &Delta;<i>t</i><sub><i>i</i></sub>)<br>
        ETA(<code>ACTING</code>, <i>i</i>) = max(0.05, <i>t&#770;</i><sub><i>i</i></sub> &minus; &Delta;<i>t</i><sub><i>i</i></sub>) + <i>W</i><sub><i>q</i></sub> &middot; <i>f</i><sub>act</sub>(&tau;<sub><i>i</i></sub>)
      </div>
      <div class="eq-num">(2)</div>
    </div>
  </div>
  <p>where &Delta;<i>t</i><sub><i>i</i></sub> is elapsed time since entering the current phase, <i>t&#770;</i><sub><i>i</i></sub> is agent <i>i</i>&rsquo;s observed tool-duration EWMA, and when priority scheduling is enabled, <i>f</i><sub>th</sub>(&tau;<sub><i>i</i></sub>) = clamp(&tau;<sub><i>i</i></sub>/4096, 0.25, 2.0) and <i>f</i><sub>act</sub>(&tau;<sub><i>i</i></sub>) = clamp(&tau;<sub><i>i</i></sub>/6144, 0.15, 1.5) (both equal 1.0 under FCFS). The policy quantizes ETA into four buckets (&ge;&nbsp;12&nbsp;s &rarr; 2, [4, 12)&nbsp;s &rarr; 3, [1.2, 4)&nbsp;s &rarr; 4, &lt;&nbsp;1.2&nbsp;s &rarr; 5, lower bucket evicted first) and sorts candidates by (<code>retained_rank</code>, <code>bucket</code>, &minus;round(ETA, 1), <code>lru_pos</code>), preserving <code>vLLM</code>&rsquo;s preference to evict unretained chunks first and breaking ties by LRU.</p>

  <h3>3.3 Virtual Finish Time Priority and <code>cache_salt</code> Isolation</h3>
  <p>To keep short turns fast without starving Turn-0 requests inside <code>vLLM</code>&rsquo;s static priority queue, <code>PrioritySchedulerHelper</code> assigns Virtual Finish Time deadlines&nbsp;[12, 13]. Using monotonic milliseconds since startup <i>e</i>(<i>t</i>)&nbsp;=&nbsp;1000(<i>t</i>&nbsp;&minus;&nbsp;<i>t</i><sub>0</sub>), the integer priority sent to <code>vLLM</code> (smaller runs earlier) is:</p>
  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>P</i>(<i>i</i>, <i>t</i>) = round(&nbsp;<i>e</i>(<i>t</i>) + min(<i>S</i><sub>max</sub>, (&tau;<sub><i>i</i></sub>/1000)&middot;<i>w</i><sub>srpf</sub>) &minus; <i>B</i><sub>warm</sub>&middot;&#x1D7D9;[turn<sub><i>i</i></sub>&gt;0] &minus; <i>A</i>(<i>i</i>)&nbsp;)</div>
      <div class="eq-num">(3)</div>
    </div>
  </div>
  <p>with defaults <i>w</i><sub>srpf</sub>&nbsp;=&nbsp;2000&nbsp;ms/1k&nbsp;tok, <i>S</i><sub>max</sub>&nbsp;=&nbsp;20,000&nbsp;ms, <i>B</i><sub>warm</sub>&nbsp;=&nbsp;5000&nbsp;ms, and prior-deferral credit <i>A</i>(<i>i</i>)&nbsp;&le;&nbsp;25,000&nbsp;ms. Because <i>e</i>(<i>t</i>) increases at 1000&nbsp;units/s while a queued request&rsquo;s priority stays fixed (&le;&nbsp;<i>e</i>(<i>t</i><sub><i>r</i></sub>)&nbsp;+&nbsp;<i>S</i><sub>max</sub>), any new arrival <i>r&prime;</i> satisfies <i>P</i>(<i>r&prime;</i>, <i>t&prime;</i>)&nbsp;&ge;&nbsp;<i>e</i>(<i>t&prime;</i>)&nbsp;&minus;&nbsp;<i>B</i><sub>warm</sub>&nbsp;&minus;&nbsp;<i>A</i><sub>max</sub>; thus no request arriving more than (<i>S</i><sub>max</sub> + <i>B</i><sub>warm</sub> + <i>A</i><sub>max</sub>)/1000 = 50&nbsp;s later can receive a smaller priority integer. This caps the arrival cut-in window without requiring in-queue re-aging inside <code>vLLM</code> (note that total wait time still depends on the work already queued ahead).</p>
  <p>For tenant isolation, <code>CacheSaltRegistry</code> computes HMAC-SHA256(<i>K</i><sub>master</sub>, <code>agent_id</code>)[:16] and overwrites any caller-supplied <code>cache_salt</code> before dispatching to <code>vLLM</code>.</p>

  <h3>3.4 Shared NVMe Coordination and Configuration Guard</h3>
  <p><code>NVMeIOGate</code> exposes a 64-byte shared-memory atomic counter (<code>active_kv_reads</code>) held from request submission until first token; <code>merge_diff</code>, <code>uffd_daemon</code> prefetching, and the OS-process delta daemon yield briefly while live KV reads are in flight. <code>NVMeKVGarbageCollector</code> sweeps oldest block files by <code>st_mtime</code> whenever NVMe usage exceeds 70% (down to 55%, sparing files younger than 60&nbsp;s; on <code>-o noatime</code> mounts Linux freezes <code>st_atime</code>, so operators needing read-age preservation should mount <code>-o relatime</code>). In our experiments NVMe disk usage peaked at 23.9%, so the GC recorded 0 deletions. Finally, <code>copack-agents gen-vllm-config</code> statically rejects CPU KV buffers below 1.25&times; single-prompt KV size, and <code>copack-agents doctor</code> checks KVM, cgroup&nbsp;v2, sysctls, stale <code>/dev/shm</code> files, and XFS <code>-o discard</code> mounts.</p>

  <h2>4. Implementation and Experimental Setup</h2>
  <p>CoPack-Agents (<code>v0.0.1</code>) comprises a zero-dependency Python&nbsp;3.11+ package (<code>copack_agents/</code>, ~3,740&nbsp;LOC) and four C11 helpers (<code>csrc/</code>, ~2,070&nbsp;LOC, compiled with <code>-O2 -Wall -Wextra -Werror</code>), verified by 27 unit and regression tests.</p>
  <p>Because GCP L4 GPU instances do not expose nested <code>/dev/kvm</code>, experiments ran on two dedicated GCP hosts (each deleted immediately after retrieving logs):</p>
  <ol>
    <li><b>Nested-KVM Host (<code>n2-standard-32</code>):</b> 32 Ice Lake vCPUs, Linux <code>7.0.0-1021-gcp</code>, 4&times;375&nbsp;GB Local NVMe RAID-0 XFS (<code>reflink=1 -o noatime</code>), Firecracker, and strict 5.0&nbsp;GiB zero-swap cgroup&nbsp;v2 limits.</li>
    <li><b>Single-GPU Host (<code>g2-standard-8</code> / <code>12</code>):</b> 1&times; NVIDIA L4 (24&nbsp;GB VRAM, 72&nbsp;W TDP), 8&ndash;12 vCPUs, 32&ndash;48&nbsp;GB RAM, 375&nbsp;GB Local NVMe, running live <code>vLLM 0.35.0</code> with <code>--enforce-eager</code> serving <code>Qwen/Qwen2.5-Coder-7B-Instruct</code> and <code>Qwen/Qwen2.5-Coder-14B-Instruct-AWQ</code>&nbsp;[14]. For co-located coding-agent tests, agents run as OS-process sandboxes cloning four real Python repositories (<code>click</code>, <code>flask</code>, <code>httpx</code>, <code>requests</code>), building AST/symbol indexes, applying patches, and running <code>git status</code> and <code>pytest</code> inside a 3.0&nbsp;GiB zero-swap cgroup&nbsp;v2 alongside a 3.0&nbsp;GiB CPU KV pool. We note three approximations of this L4 process daemon: it pads synthetic heap chunks to reach target RSS (capped near 165&ndash;180&nbsp;MiB during the recorded runs, fixed afterward in <code>v0.0.1</code>), restores AST placeholders as <code>ast.parse("pass")</code> while verifying full SHA-256 blob digests, and keeps the shared read-only <code>golden_base_path</code> warm in host page cache on <code>LOAD_DELTA</code>.</li>
  </ol>

  <h2>5. Evaluation</h2>
  <p>We evaluate four questions: (1)&nbsp;how many stateful Firecracker microVMs fit in 5.0&nbsp;GiB RAM vs. Linux swap; (2)&nbsp;how <code>auto_belady</code> performs on live <code>vLLM 0.35.0</code> across 7B and 14B-AWQ; (3)&nbsp;how co-located coding agents scale on one L4 GPU; and (4)&nbsp;what scheduler impact CoPack-Agents achieves on a randomized mixed fleet.</p>

  <h3>5.1 Q1: Firecracker Density in Strict 5.0&nbsp;GiB RAM</h3>
  <p>Across 25 consecutive freeze/thaw integrity cycles (<code>memtouch_vsock</code>), all three Firecracker backends passed 100% of <code>splitmix64</code> page checksums (<code>OK 131072 81575 42</code>) and produced distinct <code>getrandom()</code> outputs across forks. Median wake latency was 56.2&nbsp;ms (<code>file</code>), 112.2&nbsp;ms (base <code>uffd</code>), and 86.2&nbsp;ms (clustered <code>uffd</code>), while in-guest <code>TOUCH</code> time was 390.1&nbsp;ms, 1,109.2&nbsp;ms, and 1,715.9&nbsp;ms respectively&mdash;showing that background hot-set prefetching in clustered <code>uffd</code> lowers wake latency at the cost of higher fault-time contention under heavy writes.</p>

  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 1:</b> Firecracker density inside a strict 5.0&nbsp;GiB RAM cap (<code>n2-standard-32</code>, nested KVM). Kernel RAM shows end-of-sweep values (mid-ramp peaks on C VMs: 321&nbsp;MiB base / 331&nbsp;MiB clustered).</div>
    <table>
      <thead>
        <tr><th>Configuration</th><th>VMs</th><th>OOM</th><th>Peak</th><th>Kern</th><th>SSD</th><th>Wake50</th><th>Time</th></tr>
      </thead>
      <tbody>
        <tr class="subhdr"><td colspan="8">Calibrated C MicroVMs (Target N = 1,024 = 512 GiB nominal)</td></tr>
        <tr><td>No-swap unique</td><td>11</td><td>13</td><td>5,120M</td><td>&mdash;</td><td>&mdash;</td><td>2,800ms</td><td>5.8s</td></tr>
        <tr><td>No-swap golden</td><td>128</td><td>6</td><td>5,120M</td><td>391M</td><td>&mdash;</td><td>39.8ms</td><td>4.9s</td></tr>
        <tr><td>8 GiB swap golden</td><td>320</td><td>5</td><td>5,120M</td><td>1,009M</td><td>&mdash;</td><td>44.6ms</td><td>33.5s</td></tr>
        <tr class="warn"><td>32 GiB swap golden</td><td>904</td><td>7</td><td>5,120M</td><td><b>2,873M</b></td><td>&mdash;</td><td>50.9ms</td><td>159.8s</td></tr>
        <tr><td>CoPack base <code>uffd</code></td><td><b>1,024</b></td><td><b>0</b></td><td><b>4,536M</b></td><td><b>256M</b></td><td>40.58G</td><td>369.9ms</td><td>729.3s</td></tr>
        <tr class="hl"><td>CoPack clustered</td><td>1,024</td><td>0</td><td>4,674M</td><td>266M</td><td>37.53G</td><td>676.5ms</td><td>1,149.1s</td></tr>
        <tr class="subhdr"><td colspan="8">Real Alpine Python 3.14 MicroVMs (Target N = 512; 32 GiB swap not run)</td></tr>
        <tr><td>No-swap unique</td><td>32</td><td>6</td><td>5,120M</td><td>46M</td><td>&mdash;</td><td>1,390ms</td><td>6.9s</td></tr>
        <tr><td>No-swap golden</td><td>119</td><td>1</td><td>5,120M</td><td>206M</td><td>&mdash;</td><td>61.1ms</td><td>14.2s</td></tr>
        <tr><td>8 GiB swap golden</td><td>312</td><td>7</td><td>5,120M</td><td>527M</td><td>&mdash;</td><td>66.0ms</td><td>40.4s</td></tr>
        <tr><td>CoPack base <code>uffd</code></td><td><b>512</b></td><td><b>0</b></td><td><b>3,758M</b></td><td>155M</td><td>24.65G</td><td>223.2ms</td><td>345.5s</td></tr>
        <tr class="hl"><td>CoPack clustered</td><td>512</td><td>0</td><td>4,271M</td><td>131M</td><td>18.40G</td><td>185.7ms</td><td>142.6s</td></tr>
      </tbody>
    </table>
  </div>

  <p>Table&nbsp;1 and Figure&nbsp;2 show the 5.0&nbsp;GiB density results. Without swap, golden snapshots OOM at 128 C VMs and 119 Python&nbsp;3.14 VMs. Adding 8&nbsp;GiB or 32&nbsp;GiB of NVMe swap delays failure to <i>N</i>&nbsp;=&nbsp;320 and <i>N</i>&nbsp;=&nbsp;904 respectively, where kernel metadata consumes 1.01&nbsp;GiB and 2.81&nbsp;GiB (56.1% of RAM). Exiting idle VMs lets CoPack-Agents pack all 1,024/1,024 C VMs (100/100 checksum spot-checks passed) and 512/512 Python&nbsp;3.14 VMs (64/64 verified) with zero OOMs, zero swap, and 8.7&times;&ndash;11.2&times; lower kernel RAM (256&ndash;266&nbsp;MiB end, 321&ndash;331&nbsp;MiB mid-ramp peak). Note that 32&nbsp;GiB swap was not tested on Python&nbsp;3.14; extrapolating 1.69&nbsp;MiB/VM kernel overhead (~865&nbsp;MiB at <i>N</i>&nbsp;=&nbsp;512) suggests 32&nbsp;GiB swap would likely fit 512 Python VMs before hitting the same kernel wall at larger <i>N</i>.</p>
  <p>Table&nbsp;1 also exposes a sharp workload dependence for <code>uffd</code> clustering. On real Python&nbsp;3.14 microVMs (whose interpreter and stdlib heaps have strong spatial locality), 32&nbsp;KiB clustering and hot-set prefetching cut wake p50 (223.2 &rarr; 185.7&nbsp;ms), SSD delta (24.65 &rarr; 18.40&nbsp;GiB, &minus;25.4%), and total sweep time by 2.42&times; (345.5 &rarr; 142.6&nbsp;s). On calibrated C VMs touching pages uniformly at random, the same prefetching (721,938 pages) and higher adaptive watermark (0.755) hurt wake p50 (369.9 &rarr; 676.5&nbsp;ms), wake p95 (1,130 &rarr; 8,191&nbsp;ms), and total elapsed time (729 &rarr; 1,149&nbsp;s) despite saving 7.5% SSD delta (40.58 &rarr; 37.53&nbsp;GiB).</p>
  <p><i>Methodological note on excluded simulated-KV traces:</i> We also ran co-located Firecracker traces paired with a simulated KV server (<code>e2e_t3_100.csv</code>, <code>e2e_t5.csv</code>). A post-hoc audit found that our swap baseline called <code>cp --reflink=auto</code> per VM, creating 100 distinct inodes that broke Linux page-cache sharing and manufactured an artificial 210.3&nbsp;GiB read storm, while smart mode on <code>T5</code> incurred 1 error and +14.1% longer makespan. We fixed the swap-baseline inode sharing bug in <code>v0.0.1</code> (<code>share_golden_file=True</code>) and exclude those confounded traces from our claims.</p>

  <div class="span-all">
    <div class="fig-box">
      {fig2}
      <div class="caption"><b>Figure 2:</b> Firecracker density inside a strict 5.0&nbsp;GiB cgroup&nbsp;v2 cap. (a)&nbsp;Linux swap OOMs at <i>N</i>&nbsp;=&nbsp;321 (8&nbsp;GiB) and <i>N</i>&nbsp;=&nbsp;905 (32&nbsp;GiB), whereas CoPack-Agents packs all 1,024/1,024 VMs cleanly. (b)&nbsp;Non-swappable kernel metadata climbs linearly to 2.81&nbsp;GiB under swap but stays flat at 0.25&nbsp;GiB end (0.31&nbsp;GiB mid-ramp peak) when idle VMs exit on freeze.</div>
    </div>
  </div>

  <h3>5.2 Q2: Live <code>vLLM 0.35.0</code> Policy Sweep and Cliff Guard</h3>
  <p>We first verified <code>cache_salt</code> isolation live on both models: distinct salts always incurred full cold prefill (1,674 &rarr; 105 &rarr; 1,595&nbsp;ms on 7B; 3,991 &rarr; 180 &rarr; 3,876&nbsp;ms on 14B-AWQ). Figure&nbsp;3(b) shows the Stage&nbsp;0b staging-buffer cliff on 14B-AWQ (0.79&times;&ndash;0.87&times; thrashing at 2.0&nbsp;GiB vs. 2.60&times;&ndash;2.85&times; speedup at 6.0&nbsp;GiB), statically rejected by <code>copack-agents gen-vllm-config</code>.</p>

  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 2:</b> Live <code>vLLM 0.35.0</code> 96-turn real-code sweep (<code>T4</code>) on NVIDIA L4. Scheduling mode (<code>FCFS</code> vs. <code>+Pri</code>) is shown explicitly on every row.</div>
    <table>
      <thead>
        <tr><th>Policy + Sched</th><th>Mksp</th><th>p50</th><th>p95</th><th>Shrt95</th><th>Hvy95</th><th>HvyMx</th><th>Rd</th></tr>
      </thead>
      <tbody>
        <tr class="subhdr"><td colspan="8">Qwen2.5-Coder-14B-Instruct-AWQ (8.0 GiB CPU KV; no LRU+Pri run)</td></tr>
        <tr><td>Stock LRU+FCFS</td><td>512.3s</td><td>28.5s</td><td>112.3s</td><td>72.1s</td><td>229.5s</td><td>245.9s</td><td>201.3G</td></tr>
        <tr><td>vLLM ARC+Pri</td><td>439.0s</td><td>8.39s</td><td>114.5s</td><td>55.6s</td><td>155.8s</td><td>250.8s</td><td>158.9G</td></tr>
        <tr><td>High-Q+Pri</td><td>487.8s</td><td>7.68s</td><td>123.8s</td><td>34.7s</td><td>172.0s</td><td>223.2s</td><td>208.4G</td></tr>
        <tr><td>Low-Q+Pri</td><td>423.1s</td><td>10.60s</td><td><b>98.6s</b></td><td>52.4s</td><td><b>124.6s</b></td><td><b>177.0s</b></td><td>153.6G</td></tr>
        <tr class="hl"><td>auto_belady+Pri</td><td>413.2s</td><td>6.95s</td><td>115.2s</td><td>34.6s</td><td>130.8s</td><td>183.6s</td><td>145.5G</td></tr>
        <tr class="subhdr"><td colspan="8">Qwen2.5-Coder-7B-Instruct (3.0 GiB CPU KV; baselines FCFS, CoPack +Pri)</td></tr>
        <tr><td>Stock LRU+FCFS</td><td>129.0s</td><td>3.01s</td><td>11.6s</td><td>9.55s</td><td>30.5s</td><td>39.5s</td><td>27.4G</td></tr>
        <tr><td>vLLM ARC+FCFS</td><td>117.0s</td><td>2.91s</td><td><b>7.28s</b></td><td>7.16s</td><td>9.68s</td><td><b>10.6s</b></td><td><b>14.1G</b></td></tr>
        <tr><td>High-Q+FCFS</td><td><b>114.7s</b></td><td>2.40s</td><td>9.76s</td><td>9.34s</td><td>11.0s</td><td>13.5s</td><td>15.3G</td></tr>
        <tr><td>Low-Q+FCFS</td><td>117.0s</td><td>2.79s</td><td>8.45s</td><td>8.45s</td><td>10.1s</td><td>16.1s</td><td>20.5G</td></tr>
        <tr class="hl"><td>auto_belady+Pri</td><td>119.6s</td><td>1.91s</td><td>7.48s</td><td>3.02s</td><td>9.66s</td><td>24.8s</td><td>21.3G</td></tr>
      </tbody>
    </table>
  </div>

  <p>Table&nbsp;2 and Figure&nbsp;3(a) report the 96-turn <code>T4</code> sweep. Because scheduling modes differed across several baselines, we report exact matched-scheduler comparisons alongside <code>LRU+FCFS</code>:</p>
  <ul>
    <li><b>14B-AWQ:</b> No <code>LRU+Pri</code> baseline was recorded, so the &minus;19.3% makespan / 4.10&times; TTFT p50 gap against <code>LRU+FCFS</code> reflects both priority scheduling and eviction. Against same-priority <code>ARC+Pri</code>, <code>auto_belady+Pri</code> reduces makespan by 5.9% (439.0 &rarr; 413.2&nbsp;s), TTFT p50 by 17.1% (8.39 &rarr; 6.95&nbsp;s), short-turn p95 by 37.7%, heavy-turn p95 by 16.0%, and NVMe reads by 8.5% (158.9 &rarr; 145.5&nbsp;GiB), with comparable overall p95 (115.2 vs. 114.5&nbsp;s). Against same-priority <code>Low-Q+Pri</code>, <code>auto_belady+Pri</code> achieves 2.3% faster makespan and 34.4% lower TTFT p50, while <code>Low-Q+Pri</code> achieves lower overall p95 (98.6 vs. 115.2&nbsp;s) and heavy p95 (124.6 vs. 130.8&nbsp;s). Across 4,054 evictions on 14B, <code>auto_belady</code> logged 0 unknown evictions (89.9% <code>THINKING</code>, 6.6% <code>ACTING</code>, 2.9% <code>IDLE</code>, 0.5% <code>SHARED</code>).</li>
    <li><b>7B:</b> All four baselines ran <code>FCFS</code> while <code>auto_belady</code> ran <code>+Pri</code>, so 7B is not an apples-to-apples eviction comparison. <code>High-Q+FCFS</code> achieved the best makespan (114.7&nbsp;s) and <code>ARC+FCFS</code> the lowest NVMe reads (14.1&nbsp;GiB) and heavy max (10.6&nbsp;s); <code>auto_belady+Pri</code> lowered TTFT p50 (1.91&nbsp;s) and short-turn p95 (3.02&nbsp;s) at the cost of higher heavy-turn max (24.8&nbsp;s, 2.34&times; <code>ARC+FCFS</code>) and 72.7% <code>THINKING</code> vs. 22.3% <code>ACTING</code> evictions.</li>
  </ul>
  <p><i>Recorded <code>T4</code> caveats:</i> During the recorded <code>T4</code> runs, <code>benchmarks/vllm_bench.py</code> passed the trace&rsquo;s upcoming tool sleep (<code>expected_tool_s=tslp</code>) into <code>set_agent_phase()</code> (a future-duration leak removed in <code>v0.0.1</code> so future runs use only observed EWMA) and ran with <code>cache_salt=None</code> (shared-prefix mode).</p>

  <div class="span-all">
    <div class="fig-box">
      {fig3}
      <div class="caption"><b>Figure 3:</b> Live <code>vLLM 0.35.0</code> GPU results on <code>Qwen2.5-Coder-14B-AWQ</code>. (a)&nbsp;Comparison of makespan, TTFT p50, and NVMe reads normalized to <code>LRU+FCFS</code> (note: <code>ARC</code>, <code>High-Q</code>, <code>Low-Q</code>, and <code>auto_belady</code> all ran with <code>+Pri</code>; <code>LRU</code> ran <code>FCFS</code>). (b)&nbsp;Reproduced Stage&nbsp;0b staging-buffer cliff (2.0&nbsp;GiB vs. 6.0&nbsp;GiB CPU KV buffer).</div>
    </div>
  </div>

  <h3>5.3 Q3: Co-Located Coding-Agent Scaling on One GPU</h3>
  <p>Figure&nbsp;4(a) ramps 2-turn coding agents inside a 3.0&nbsp;GiB sandbox cap alongside live <code>vLLM</code> (3.0&nbsp;GiB CPU KV, per-agent <code>cache_salt</code>). Unscheduled execution succeeds through <i>N</i>&nbsp;=&nbsp;16 and hits 3 OOM kills at <i>N</i>&nbsp;=&nbsp;24 (3.28&nbsp;GiB nominal). Zero-swap freezing sustains 0 OOM kills through <i>N</i>&nbsp;=&nbsp;128 (17.5&nbsp;GiB nominal, 8&times; higher safe capacity), holding L4 GPU utilization at 98.5%&ndash;99.0% (71.3&nbsp;W of 72&nbsp;W TDP). At <i>N</i>&nbsp;=&nbsp;192, our initial soft-admission timeout allowed waiting threads to overflow <code>memory.max</code> during <code>pytest</code> forks (4 OOM kills), motivating the hard admission invariant in Eq.&nbsp;(1).</p>
  <p>Figure&nbsp;4(b) compares CoPack-Agents&rsquo; uncapped 4-turn stack (hard admission, incremental delta checkpoints averaging 11.9&nbsp;MiB vs. 106.1&nbsp;MiB full dumps, <code>PhaseMapSHM</code>, and <code>NVMeIOGate</code>) against the full-dump soft-admission baseline. At <i>N</i>&nbsp;=&nbsp;64 (256 turns), CoPack-Agents cuts makespan by 28.4% (153.7 &rarr; 110.1&nbsp;s) and raises decode throughput by 36.0% (51.4 &rarr; 69.9&nbsp;tok/s, 68.4% total KV hit rate). At <i>N</i>&nbsp;=&nbsp;128 (512 turns), CoPack-Agents cuts makespan by 28.8% (316.1 &rarr; 225.1&nbsp;s), raises throughput by 40.4% (49.3 &rarr; 69.2&nbsp;tok/s, 99.0% GPU util), reduces NVMe writes by 56.6% (70.4 &rarr; 30.5&nbsp;GiB), holds peak kernel RAM to 12.7&nbsp;MiB, and completes 128/128 agents with zero OOMs. The latency trade-off is clear: because delta wakes are much faster than 106&nbsp;MiB full-dump wakes (and <code>golden_base_path</code> stays warm in host page cache), more agents reach <code>vLLM</code> simultaneously, increasing TTFT p50 3.20&times; (1.38 &rarr; 4.40&nbsp;s) and TTFT p95 9.80&times; (11.9 &rarr; 117.1&nbsp;s) as the single L4 GPU queue saturates.</p>

  <div class="span-all">
    <div class="fig-box">
      {fig4}
      <div class="caption"><b>Figure 4:</b> Co-located real OSS coding agents (<code>click</code>, <code>flask</code>, <code>httpx</code>, <code>requests</code> + <code>pytest</code> + live <code>vLLM</code>) inside a strict 3.0&nbsp;GiB sandbox cap. (a)&nbsp;2-turn ramp: unscheduled agents OOM at <i>N</i>&nbsp;=&nbsp;24 (safe max <i>N</i>&nbsp;=&nbsp;16), while zero-swap freezing sustains <i>N</i>&nbsp;=&nbsp;128 (0 OOM, 8&times; higher safe max) before soft admission leaks 4 OOMs at <i>N</i>&nbsp;=&nbsp;192. (b)&nbsp;4-turn uncapped ablation: CoPack-Agents&rsquo; hard admission, delta checkpoints, <code>PhaseMapSHM</code>, and <code>NVMeIOGate</code> lift throughput by +40.4% and cut makespan by 28.8% at <i>N</i>&nbsp;=&nbsp;128, while raising TTFT p95 (11.9 &rarr; 117.1&nbsp;s) as faster wakes saturate the single L4 GPU queue.</div>
    </div>
  </div>

  <h3>5.4 Q4: Heterogeneous Mixed-Fleet Evaluation</h3>
  <p>To evaluate scheduling under realistic mixed concurrency, we construct a randomized fleet (<code>seed=42</code>, per-agent <code>cache_salt</code>) mixing ~45% Simple (2&ndash;3 turns, 1.5k&rarr;3.5k tok), ~35% Medium (4&ndash;6 turns, 4k&rarr;10k tok), ~15% Complex (8&ndash;12 turns, 10k&rarr;22k tok), and ~5% Sleeper (3&ndash;5 turns, 15&ndash;26&nbsp;s idle pauses). Both <code>LRU+FCFS</code> (control) and <code>CoPack (VFT)</code> run the same zero-swap delta checkpointing and <code>destroy_agent()</code> teardown.</p>

  <div class="span-all">
    <div class="tbl-wrap" style="margin-top:0;">
      <div class="tbl-cap"><b>Table 3:</b> Randomized heterogeneous coding fleet (<code>seed=42</code>, per-agent <code>cache_salt</code>, 3.0&nbsp;GiB SB + 3.0&nbsp;GiB CPU KV, uncapped). All rows correspond directly to <code>results/messy_real_world_stress.csv</code>.</div>
      <table>
        <thead>
          <tr><th>Scheduler</th><th><i>N</i> (Turns)</th><th>OK / OOM / Err</th><th>Makespan</th><th>tok/s</th><th>TTFT p50 / p95</th><th>Smpl / Cplx Done</th><th>Cplx Cold / Warm p50</th><th>KV Hit % (Toks)</th><th>NVMe Rd</th><th>Yields</th><th>Peak / Kern</th></tr>
        </thead>
        <tbody>
          <tr class="warn"><td>Unscheduled</td><td>48 (100/216)</td><td><b>28/48 / 20 / 20</b></td><td>160.6 s*</td><td>53.8</td><td>18.3 / 68.3 s</td><td>97.2 s / <i>0 ok</i></td><td>34.0 s / <i>crash</i></td><td>44.6% (0.20M)</td><td>5.4 GiB</td><td>0</td><td><b>3,072</b> / 11.6M</td></tr>
          <tr><td>LRU+FCFS (ctrl)</td><td>48 (216/216)</td><td>48/48 / 0 / 0</td><td>568.6 s</td><td>36.5</td><td>21.6 / 73.7 s</td><td>118.6 / 487.7 s</td><td><b>33.1</b> / 11.5 s</td><td>56.5% (1.12M)</td><td>180.6 GiB</td><td>0</td><td>2,316 / 9.8M</td></tr>
          <tr class="hl"><td>CoPack (VFT)</td><td>48 (216/216)</td><td>48/48 / 0 / 0</td><td>493.4 s</td><td>44.3</td><td>14.6 / 57.0 s</td><td>79.3 / 430.6 s</td><td>67.1 / <b>9.19 s</b></td><td>70.1% (1.38M)</td><td>129.5 GiB</td><td>497</td><td>2,302 / 9.4M</td></tr>
          <tr><td>LRU+FCFS (ctrl)</td><td>96 (425/425)</td><td>96/96 / 0 / 0</td><td><b>1,293.7 s</b></td><td>29.8</td><td>97.8 / 158.0 s</td><td>267.0 / <b>1,151.7 s</b></td><td><b>85.6</b> / 81.4 s</td><td>25.8% (0.98M)</td><td>523.9 GiB</td><td>0</td><td>2,609 / 13.4M</td></tr>
          <tr class="hl"><td>CoPack (VFT)</td><td>96 (425/425)</td><td>96/96 / 0 / 0</td><td>1,312.3 s</td><td>30.5</td><td>86.0 / 148.7 s</td><td>198.0 / 1,153.0 s</td><td>115.2 / <b>75.2 s</b></td><td>28.7% (1.09M)</td><td>500.9 GiB</td><td>2,188</td><td>2,574 / 12.6M</td></tr>
        </tbody>
      </table>
      <div class="tbl-note">* Unscheduled crashed mid-run (20 OOM kills, 0/7 Complex survived). CoPack (VFT) bundles VFT priority, <code>auto_belady</code>, <code>PhaseMapSHM</code>, <code>NVMeIOGate</code>, and warm-session admit order.</div>
    </div>
  </div>

  <p>Table&nbsp;3 and Figure&nbsp;5 summarize the results. At <i>N</i>&nbsp;=&nbsp;48 (6.1&nbsp;GiB nominal sandbox RAM), unscheduled execution collapses with 20 OOM kills and 0/7 surviving Complex agents. Against <code>LRU+FCFS</code>, CoPack (VFT) cuts makespan by 13.2% (568.6 &rarr; 493.4&nbsp;s), raises decode throughput by 21.4% (36.5 &rarr; 44.3&nbsp;tok/s), lowers median TTFT by 32.3% (21.6 &rarr; 14.6&nbsp;s), and improves both Simple completion (&minus;33.1%, 118.6 &rarr; 79.3&nbsp;s) and Complex completion (&minus;11.7%, 487.7 &rarr; 430.6&nbsp;s). Ground-truth <code>vLLM /metrics</code> show total KV hit rate rising 13.6 percentage points (56.5% &rarr; 70.1%, 1.38M vs. 1.12M reused tokens) and NVMe reads dropping 28.3% (180.6 &rarr; 129.5&nbsp;GiB). As expected under VFT, cold Complex Turn-0 prefill is deferred (33.1 &rarr; 67.1&nbsp;s, 2.03&times; slower), while subsequent warm Complex turns run 1.25&times; faster (11.5 &rarr; 9.19&nbsp;s), yielding net faster end-to-end Complex completion.</p>
  <p>At <i>N</i>&nbsp;=&nbsp;96 (12.08&nbsp;GiB nominal sandbox RAM, 425 turns), VFT completes all 96/96 agents with zero timeouts and zero OOMs (whereas our preliminary static-SRPF run&mdash;whose CSV was overwritten prior to archival and is therefore omitted from Table&nbsp;3&mdash;timed out 12/13 Complex Turn-0 requests). Compared to <code>LRU+FCFS</code> at <i>N</i>&nbsp;=&nbsp;96, CoPack-Agents improves Simple completion by 25.8% (267.0 &rarr; 198.0&nbsp;s), TTFT p50/p95 by 12.1%/5.9%, GPU KV hit rate (0.5% &rarr; 1.9%), and NVMe reads (&minus;23.0&nbsp;GiB), while Complex completion (1,153.0 vs. 1,151.7&nbsp;s) and makespan (1,312.3 vs. 1,293.7&nbsp;s, +1.4%) flatten. Across the sweep (<code>stats_messy_v24.json</code>), <code>VLLMPhaseAwareCachePolicy</code> performed 59,876 evictions across 2,170 SHM reloads: 53,879 <code>THINKING</code> (90.0%), 4,300 <code>IDLE</code> (7.2%), 1,170 <code>CLOSED</code> (2.0%), 379 <code>UNKNOWN</code> (0.63%), and 148 <code>ACTING</code> (0.25%).</p>
  <p><i>Recorded Q4 caveats:</i> Three experimental controls remain open for follow-up runs: (1)&nbsp;we have not yet collected single-factor <code>LRU+VFT</code> and <code>auto_belady+FCFS</code> ablations, so Table&nbsp;3 measures the combined CoPack-Agents scheduler bundle rather than isolating eviction from VFT; (2)&nbsp;during the recorded run, <code>delta_lru_fcfs</code> still wrote unused JSON <code>fsync</code> phase files and used FIFO rather than warm-session-first sandbox admission (both now fixed/configurable in <code>v0.0.1</code>); and (3)&nbsp;the L4 process daemon capped synthetic Complex RSS near 165&ndash;180&nbsp;MiB (fixed in <code>v0.0.1</code>).</p>

  <div class="span-all">
    <div class="fig-box">
      {fig5}
      <div class="caption"><b>Figure 5:</b> Heterogeneous coding fleet (<code>seed=42</code>). (a)&nbsp;At <i>N</i>&nbsp;=&nbsp;48, the combined CoPack (VFT) scheduler improves all six aggregate metrics over <code>LRU+FCFS</code> while trading slower cold Complex Turn-0 (67.1 vs. 33.1&nbsp;s) for faster warm turns (9.19 vs. 11.5&nbsp;s). (b)&nbsp;At <i>N</i>&nbsp;=&nbsp;96, VFT completes 96/96 agents with zero timeouts while exposing the 3.0&nbsp;GiB static CPU KV wall.</div>
    </div>
  </div>

  <h2>6. Limitations, Static KV Pinning, and Next Steps</h2>
  <p>The sharp drop in KV hit rate between <i>N</i>&nbsp;=&nbsp;48 (70.1%) and <i>N</i>&nbsp;=&nbsp;96 (28.7%) in Figure&nbsp;5(b) highlights our core architectural boundary. At <i>N</i>&nbsp;=&nbsp;96, thirteen 22k-token Complex agents plus 83 other sessions produce roughly 15&nbsp;GiB of live KV state inside a fixed 3.0&nbsp;GiB CPU KV buffer. Because stock <code>vLLM 0.35.0</code>&rsquo;s <code>TieringOffloadingSpec</code> allocates one monolithic <code>pin_memory=True</code> CPU buffer at startup, it cannot borrow idle RAM sitting unused inside the separate 3.0&nbsp;GiB sandbox cgroup while sandboxes are frozen in &lt;&nbsp;13&nbsp;MiB of kernel RAM.</p>
  <p>Our repository includes an experimental, unwired prototype (<code>copack_agents/rebalancer.py</code>) that scrapes <code>vLLM /metrics</code> alongside cgroup&nbsp;v2 PSI and supports a two-phase <code>pre_shrink_hook</code>. Turning this into real elastic RAM sharing requires replacing <code>vLLM</code>&rsquo;s monolithic CPU KV allocation with independently registered 128&ndash;256&nbsp;MiB host slabs that can be drained via <code>auto_belady</code> (<code>CLOSED</code> &rarr; <code>IDLE</code> first) and handed back to cgroup&nbsp;v2 <code>memory.max</code>&mdash;and vice versa&mdash;at runtime.</p>
  <p>Three additional limitations define our roadmap beyond <code>v0.0.1</code>:</p>
  <ol>
    <li><b>Engine &amp; OS Coupling:</b> <code>VLLMPhaseAwareCachePolicy</code> subclasses <code>vLLM 0.35.0</code>&rsquo;s internal <code>LRUCachePolicy</code> (<code>_iter_evictable</code>, <code>_unindex</code>), and the sandbox layer requires Linux <code>cgroup v2</code>/<code>userfaultfd</code>/4&nbsp;KiB pages. Decoupling engine and sandbox adapters behind clean interfaces (supporting <code>vLLM</code>, SGLang, llama.cpp, Firecracker, and containers) is our next engineering milestone.</li>
    <li><b>Single-Host Combined Hardware:</b> Evaluating Firecracker microVMs and live GPU serving simultaneously on one bare-metal Linux machine (and subsequently on a unified-memory Linux workstation such as DGX Spark) will remove the separate-host and OS-process-daemon approximations.</li>
    <li><b>Clean Single-Factor Ablations:</b> Running <code>LRU+VFT</code> and <code>auto_belady+FCFS</code> with the fixed <code>v0.0.1</code> harnesses (no JSON-<code>fsync</code> asymmetry, no <code>T4</code> tool-sleep hint, full Complex RSS) will cleanly isolate each scheduler mechanism&rsquo;s individual contribution.</li>
  </ol>

  <h2>7. Related Work</h2>
  <p>Firecracker&nbsp;[1], Catalyzer&nbsp;[3], REAP&nbsp;[2], and FaaSnap&nbsp;[4] optimize microVM snapshot restoration and working-set prefetching for stateless serverless functions, while CRIU&nbsp;[17] checkpoints user-space Linux process trees. CoPack-Agents builds on golden snapshots and <code>userfaultfd</code> paging, adding dirty-page delta freezing and full process exit specifically to keep non-swappable KVM kernel metadata bounded inside a zero-swap cgroup co-located with an LLM.</p>
  <p>On the LLM serving side, vLLM&nbsp;[5], SGLang&nbsp;[6] (and its hierarchical HiCache), LMCache&nbsp;[9], CachedAttention&nbsp;[7], and CacheGen&nbsp;[8] optimize GPU KV allocation, prefix trees, compression, and multi-tier offloading, while ARC&nbsp;[11] balances recency and frequency without application hints. CoPack-Agents operates at the OS&ndash;engine boundary: it propagates authoritative sandbox lifecycle transitions (<code>PhaseMapSHM</code>, <code>destroy_agent()</code>) into tiered KV eviction, adapts fair-queueing virtual finish times&nbsp;[12, 13] to prevent Turn-0 starvation inside a static priority queue, and mediates shared NVMe contention via <code>NVMeIOGate</code>.</p>

  <h2>8. Conclusion</h2>
  <p>Co-locating stateful agent sandboxes with a local LLM on one tight-RAM Linux host exposes kernel-metadata OOM walls under swap, CPU staging-buffer cliffs and phase-blind eviction in <code>vLLM</code>, and Turn-0 starvation under static priority queues. CoPack-Agents (<code>v0.0.1</code>) demonstrates that explicit zero-swap dirty-delta freeze/exit packs 1,024 calibrated C and 512 Python&nbsp;3.14 Firecracker microVMs inside 5.0&nbsp;GiB RAM with flat kernel overhead, while combining lock-free phase signaling, <code>auto_belady</code> eviction, VFT deadlines, and an NVMe I/O gate yields meaningful gains on mixed coding fleets when active KV fits within the CPU+GPU pool. Our measurements also clarify the next structural step: replacing <code>vLLM</code>&rsquo;s startup-pinned CPU KV allocation with elastic slabs so idle RAM can shift dynamically between KV cache and sandboxes under heavy load.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>A. Agache et al. Firecracker: Lightweight Virtualization for Serverless Applications. <i>USENIX NSDI &rsquo;20</i>, pp. 419&ndash;434, 2020.</li>
    <li>D. Ustiugov et al. Benchmarking, Analysis, and Optimization of Serverless Function Snapshots. <i>ACM ASPLOS &rsquo;21</i>, pp. 559&ndash;572, 2021.</li>
    <li>D. Du et al. Catalyzer: Sub-Millisecond Startup for Serverless Computing with Initialization-Less Booting. <i>ACM ASPLOS &rsquo;20</i>, pp. 467&ndash;481, 2020.</li>
    <li>L. Ao, G. Porter, and G. M. Voelker. FaaSnap: FaaS Made Fast Using Snapshot-Based VMs. <i>ACM EuroSys &rsquo;22</i>, pp. 730&ndash;746, 2022.</li>
    <li>W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. <i>ACM SOSP &rsquo;23</i>, pp. 611&ndash;626, 2023.</li>
    <li>L. Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. <i>NeurIPS &rsquo;24</i>, 2024.</li>
    <li>B. Gao et al. Cost-Efficient Large Language Model Serving for Multi-Turn Conversations with CachedAttention. <i>USENIX ATC &rsquo;24</i>, pp. 111&ndash;126, 2024.</li>
    <li>Y. Liu et al. CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving. <i>ACM SIGCOMM &rsquo;24</i>, pp. 38&ndash;56, 2024.</li>
    <li>Y. Cheng et al. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. 2025.</li>
    <li>L. A. B&eacute;l&aacute;dy. A Study of Replacement Algorithms for a Virtual-Storage Computer. <i>IBM Systems Journal</i>, 5(2):78&ndash;101, 1966.</li>
    <li>N. Megiddo and D. S. Modha. ARC: A Self-Tuning, Low Overhead Replacement Cache. <i>USENIX FAST &rsquo;03</i>, pp. 115&ndash;130, 2003.</li>
    <li>A. Demers, S. Keshav, and S. Shenker. Analysis and Simulation of a Fair Queueing Algorithm. <i>ACM SIGCOMM &rsquo;89</i>, pp. 1&ndash;12, 1989.</li>
    <li>A. K. Parekh and R. G. Gallager. A Generalized Processor Sharing Approach to Flow Control in Integrated Services Networks. <i>IEEE/ACM Trans. Netw.</i>, 1(3):344&ndash;357, 1993.</li>
    <li>B. Hui et al. Qwen2.5-Coder Technical Report. <i>arXiv:2409.12186</i>, 2024.</li>
    <li>T. Heo and J. Weiner. Control Group v2 and Pressure Stall Information (PSI). <i>Linux Kernel Documentation</i>, 2024.</li>
    <li>A. Arcangeli et al. Userfaultfd: User-Space Page Fault Handling. <i>Linux Kernel Documentation</i>, 2024.</li>
    <li>CRIU Contributors. CRIU: Checkpoint/Restore In Userspace for Linux. 2024.</li>
  </ol>

</div>
</body>
</html>
"""


def main() -> int:
    chrome = _find_chrome()
    print(f"Using headless browser: {chrome}")
    convert_svg_figures_to_pdf(chrome)

    html_str = build_paper_html()
    out_pdf = PAPER_DIR / "main.pdf"
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "paper.html"
        hp.write_text(html_str, encoding="utf-8")
        _chrome_print(chrome, hp, out_pdf)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
